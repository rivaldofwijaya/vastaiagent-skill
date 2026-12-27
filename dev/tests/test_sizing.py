import pytest

from fixtures import load
from vastlib import hf, sizing


def llama_8b():
    return hf.parse_config(
        "meta-llama/Llama-3.1-8B-Instruct",
        load("hf_llama31_8b_config.json"),
        load("hf_safetensors_index.json"),
    )


def llama_70b_like():
    config = {
        "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 80,
        "hidden_size": 8192, "intermediate_size": 28672, "num_attention_heads": 64,
        "num_key_value_heads": 8, "vocab_size": 128256,
        "max_position_embeddings": 131072, "torch_dtype": "bfloat16",
    }
    return hf.parse_config("meta-llama/Llama-3.1-70B-Instruct", config, None)


def test_bf16_weights_for_8b_match_published_size():
    info = llama_8b()
    total = sizing.weights_bytes(info.param_count, "bf16")
    assert 15.9 < sizing.gb(total) < 16.3  # published: ~16.1 GB


def test_fp8_halves_weight_memory():
    info = llama_8b()
    assert sizing.weights_bytes(info.param_count, "fp8") * 2 == pytest.approx(
        sizing.weights_bytes(info.param_count, "bf16"), rel=1e-9
    )


def test_int4_is_a_quarter_of_bf16():
    info = llama_8b()
    assert sizing.weights_bytes(info.param_count, "awq-int4") * 4 == pytest.approx(
        sizing.weights_bytes(info.param_count, "bf16"), rel=1e-9
    )


def test_unknown_quantization_is_rejected():
    with pytest.raises(ValueError) as excinfo:
        sizing.weights_bytes(1000, "int3-magic")
    assert "int3-magic" in str(excinfo.value)


def test_kv_cache_uses_kv_heads_not_attention_heads():
    info = llama_70b_like()
    gqa = sizing.kv_cache_bytes(info, context=8192, concurrency=1)
    # the naive MHA formula would use num_attention_heads (64) instead of kv heads (8)
    mha = 2 * info.num_layers * info.num_attention_heads * info.head_dim * 2 * 8192
    assert mha / gqa == pytest.approx(8.0, rel=1e-6)


def test_kv_cache_scales_linearly_with_context_and_concurrency():
    info = llama_8b()
    base = sizing.kv_cache_bytes(info, context=4096, concurrency=1)
    assert sizing.kv_cache_bytes(info, 8192, 1) == 2 * base
    assert sizing.kv_cache_bytes(info, 4096, 4) == 4 * base


def test_kv_cache_exact_value_for_8b():
    info = llama_8b()
    # 2 * 32 layers * 8 kv heads * 128 head_dim * 2 bytes * 32768 ctx * 8 streams
    expected = 2 * 32 * 8 * 128 * 2 * 32768 * 8
    assert sizing.kv_cache_bytes(info, 32768, 8) == expected


def test_total_required_sums_its_components():
    info = llama_8b()
    breakdown = sizing.total_required_bytes(info, "bf16", 32768, 8, "vllm")
    assert breakdown["total"] == (
        breakdown["weights"] + breakdown["kv_cache"] + breakdown["recurrent_state"]
        + breakdown["overhead"]
    )
    assert breakdown["overhead"] > 0


def test_total_required_sums_its_components_for_a_hybrid_model():
    """The non-hybrid case has recurrent_state == 0, so it cannot catch a dropped term."""
    info = hybrid_64_layer()
    breakdown = sizing.total_required_bytes(info, "bf16", 32768, 8, "vllm")
    assert breakdown["recurrent_state"] > 0
    assert breakdown["total"] == (
        breakdown["weights"] + breakdown["kv_cache"] + breakdown["recurrent_state"]
        + breakdown["overhead"]
    )


def test_overhead_is_charged_per_gpu_under_tensor_parallelism():
    info = llama_8b()
    single_gpu = sizing.total_required_bytes(
        info, "bf16", 32768, 8, "vllm", num_gpus=1
    )
    four_gpus = sizing.total_required_bytes(
        info, "bf16", 32768, 8, "vllm", num_gpus=4
    )
    overhead = sizing.overhead_bytes(info, 8, "vllm")
    assert four_gpus["total"] - single_gpu["total"] == 3 * overhead


def test_tp_divisibility_rejects_bad_splits():
    info = llama_8b()  # 32 heads, 8 kv heads
    assert sizing.tp_is_valid(info, 1) is True
    assert sizing.tp_is_valid(info, 2) is True
    assert sizing.tp_is_valid(info, 8) is True
    assert sizing.tp_is_valid(info, 3) is False
    assert sizing.tp_is_valid(info, 16) is False  # 8 kv heads cannot split 16 ways


def test_viable_configs_exclude_cards_that_cannot_fit():
    info = llama_8b()
    configs = sizing.viable_configs(info, "bf16", 32768, 8, "vllm")
    keys = {(config["gpu_key"], config["num_gpus"]) for config in configs}
    assert ("RTX_3090", 1) not in keys  # 24 GiB cannot hold 16.1 GB + 8.6 GB KV + overhead
    assert any(config["gpu_key"] == "A100_80GB" for config in configs)
    for config in configs:
        assert config["required_bytes"] <= config["vram_bytes_total"]
        assert 0 < config["utilization"] <= 1.0


def test_viable_configs_only_use_valid_tensor_parallel_sizes():
    info = llama_8b()
    for config in sizing.viable_configs(info, "bf16", 8192, 4, "vllm"):
        assert sizing.tp_is_valid(info, config["num_gpus"])


def test_fp8_configs_excluded_on_cards_without_fp8_support():
    info = llama_8b()
    for config in sizing.viable_configs(info, "fp8", 8192, 4, "vllm"):
        assert sizing.GPU_CATALOG[config["gpu_key"]].supports_fp8


def test_throughput_estimate_is_bandwidth_bound_and_labelled():
    info = llama_8b()
    gpu = sizing.GPU_CATALOG["RTX_4090"]
    estimate = sizing.decode_tokens_per_second(info, "bf16", gpu, 1, concurrency=8)
    assert estimate["error_band"] == "+/-30%"
    assert "bandwidth" in estimate["basis"]
    assert 10 < estimate["per_stream"] < 200
    assert estimate["aggregate"] >= estimate["per_stream"]


def test_throughput_rises_when_weights_shrink():
    info = llama_8b()
    gpu = sizing.GPU_CATALOG["RTX_4090"]
    bf16 = sizing.decode_tokens_per_second(info, "bf16", gpu, 1, 1)["per_stream"]
    fp8 = sizing.decode_tokens_per_second(info, "fp8", gpu, 1, 1)["per_stream"]
    assert fp8 > bf16


def test_recommended_disk_leaves_room_for_the_download():
    info = llama_8b()
    disk = sizing.recommended_disk_gb(info.param_count, "bf16")
    assert disk >= 2 * sizing.gb(sizing.weights_bytes(info.param_count, "bf16"))
    assert disk >= 30


def test_recommended_disk_for_vllm_exceeds_model_only_figure_by_image_allowance():
    info = llama_8b()
    weights_gb = sizing.gb(sizing.weights_bytes(info.param_count, "bf16"))
    model_only = int(max(30, weights_gb * 2 + 20))
    vllm_disk = sizing.recommended_disk_gb(info.param_count, "bf16", "vllm")
    assert vllm_disk >= model_only + sizing.IMAGE_DISK_ALLOWANCE_GB["vllm"] - 1


def test_recommended_disk_for_llamacpp_is_smaller_than_vllm_for_same_model():
    info = llama_8b()
    vllm_disk = sizing.recommended_disk_gb(info.param_count, "bf16", "vllm")
    llamacpp_disk = sizing.recommended_disk_gb(info.param_count, "bf16", "llamacpp")
    assert llamacpp_disk < vllm_disk


def test_recommended_disk_defaults_to_vllm_allowance_when_stack_omitted():
    info = llama_8b()
    assert (sizing.recommended_disk_gb(info.param_count, "bf16") ==
            sizing.recommended_disk_gb(info.param_count, "bf16", "vllm"))


def test_gpu_catalog_carries_no_prices():
    for gpu in sizing.GPU_CATALOG.values():
        assert not hasattr(gpu, "price")
        assert not hasattr(gpu, "dph")


def test_bf16_plan_rejects_tesla_v100():
    # V100 is Volta (SM 7.0); bf16 tensor-core execution needs Ampere (SM 8.0+).
    assert sizing.gpu_supports_quant("Tesla V100", "bf16") is False


def test_bf16_plan_keeps_rtx_3090():
    assert sizing.gpu_supports_quant("RTX 3090", "bf16") is True


def test_fp8_capability_matches_catalog_supports_fp8_field():
    for gpu in sizing.GPU_CATALOG.values():
        assert sizing.gpu_supports_quant(gpu.name, "fp8") == gpu.supports_fp8


def test_unrecognised_gpu_name_is_kept_not_dropped():
    assert sizing.gpu_supports_quant("Made Up Future Card 9000", "bf16") is True
    assert sizing.gpu_supports_quant("Made Up Future Card 9000", "fp8") is True


def test_bf16_plan_rejects_tesla_p100():
    # P100 is Pascal (SM 6.0); no tensor cores at all.
    assert sizing.gpu_supports_quant("Tesla P100", "bf16") is False
    assert sizing.gpu_supports_quant("Tesla P100", "fp8") is False


def test_bf16_plan_rejects_turing_quadro_and_titan_cards():
    # Quadro RTX 6000, Quadro RTX 8000 and Titan RTX are all Turing (SM 7.5):
    # no bf16 (needs Ampere/SM 8.0+) and no fp8 (needs Ada or Hopper).
    for name in ("Q RTX 6000", "Quadro RTX 6000", "Q RTX 8000", "Titan RTX"):
        assert sizing.gpu_supports_quant(name, "bf16") is False, name
        assert sizing.gpu_supports_quant(name, "fp8") is False, name


def test_turing_quadro_pattern_does_not_swallow_ampere_rtx_a6000():
    # RTX A6000 (Ampere) must not be caught by the "RTX 6000" Turing pattern -
    # the names are visually close ("RTX A6000" vs "Q RTX 6000") but different
    # generations.
    assert sizing.gpu_supports_quant("RTX A6000", "bf16") is True
    assert sizing.gpu_supports_quant("RTX A6000", "fp8") is False


def test_turing_quadro_pattern_does_not_swallow_ada_rtx_6000():
    # RTX 6000 Ada (Ada Generation) must not be caught by the "RTX 6000"
    # Turing pattern - it is bf16 and fp8 capable.
    assert sizing.gpu_supports_quant("RTX 6000 Ada", "bf16") is True
    assert sizing.gpu_supports_quant("RTX 6000 Ada", "fp8") is True
    assert sizing.gpu_supports_quant("RTX 6000 Ada Generation", "bf16") is True
    assert sizing.gpu_supports_quant("RTX 6000 Ada Generation", "fp8") is True


def hybrid_64_layer():
    """A hybrid model: 16 full-attention layers interleaved with 48 linear ones."""
    layer_types = []
    for index in range(64):
        layer_types.append("full_attention" if index % 4 == 3 else "linear_attention")
    config = {
        "architectures": ["Qwen3NextForCausalLM"], "num_hidden_layers": 64,
        "hidden_size": 4096, "intermediate_size": 12288, "num_attention_heads": 32,
        "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936,
        "max_position_embeddings": 262144, "torch_dtype": "bfloat16",
        "full_attention_interval": 4, "layer_types": layer_types,
    }
    return hf.parse_config("vendor/hybrid-27b", config, None)


def test_kv_cache_counts_only_the_layers_that_hold_one():
    """Hybrid models cache in a minority of layers; charging all of them costs 4x here."""
    info = hybrid_64_layer()
    assert info.num_cache_layers == 16
    assert info.cache_layers_source == "layer_types"

    cache = sizing.kv_cache_bytes(info, context=262144, concurrency=4)
    all_layers = 2 * 64 * 4 * 128 * 2 * 262144 * 4
    assert cache == all_layers // 4


def test_plain_transformer_still_charges_every_layer():
    info = llama_8b()
    assert info.cache_layers_source == "all_layers"
    assert sizing.cache_layers(info) == info.num_layers


def test_full_attention_interval_is_used_when_layer_types_is_absent():
    config = {
        "architectures": ["HybridForCausalLM"], "num_hidden_layers": 64,
        "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 4,
        "head_dim": 128, "max_position_embeddings": 8192, "full_attention_interval": 4,
    }
    info = hf.parse_config("vendor/hybrid", config, None)
    assert info.num_cache_layers == 16
    assert info.cache_layers_source == "full_attention_interval"


def test_non_caching_layers_are_charged_a_fixed_recurrent_state():
    info = hybrid_64_layer()
    state = sizing.recurrent_state_bytes(info, concurrency=4)
    assert state == 48 * 4 * 128 * 128 * 2 * 4
    # Constant in context: that is the whole point of a linear-attention layer.
    short = sizing.total_required_bytes(info, "bf16", 4096, 4, "vllm")
    long = sizing.total_required_bytes(info, "bf16", 262144, 4, "vllm")
    assert short["recurrent_state"] == long["recurrent_state"]


def test_hybrid_model_fits_a_smaller_gpu_class_than_the_all_layers_formula():
    """The expensive failure: overcounting layers steers the user to a bigger card."""
    info = hybrid_64_layer()
    breakdown = sizing.total_required_bytes(info, "int8", 262144, 4, "vllm")
    naive_kv = 2 * 64 * 4 * 128 * 2.0 * 262144 * 4
    assert breakdown["kv_cache"] < naive_kv / 3
    assert breakdown["total"] < naive_kv


def test_hybrid_model_is_recommended_a_smaller_gpu_configuration():
    """The bug report's headline impact: the wrong layer count changes the GPU class."""
    info = hybrid_64_layer()
    corrected = sizing.viable_configs(info, "int8", 131072, 4, "vllm")
    # The same model with no layer_types: every layer is charged, as the old code did.
    naive = hf.parse_config(
        "vendor/hybrid-27b",
        {
            "architectures": ["Qwen3NextForCausalLM"], "num_hidden_layers": 64,
            "hidden_size": 4096, "intermediate_size": 12288, "num_attention_heads": 32,
            "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 151936,
            "max_position_embeddings": 262144, "torch_dtype": "bfloat16",
        },
        None,
    )
    naive.param_count = info.param_count
    overcounted = sizing.viable_configs(naive, "int8", 131072, 4, "vllm")

    assert corrected, "the corrected sizing must find a configuration that fits"
    assert corrected[0]["vram_bytes_total"] < overcounted[0]["vram_bytes_total"], (
        corrected[0]["gpu_name"], overcounted[0]["gpu_name"])


def test_layer_types_shorter_than_the_layer_count_is_not_trusted():
    """A truncated list would under-count KV, and under-counting OOMs a billing GPU."""
    config = {
        "architectures": ["HybridForCausalLM"], "num_hidden_layers": 64,
        "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 4,
        "head_dim": 128, "max_position_embeddings": 8192,
        "layer_types": ["linear_attention", "full_attention"],
    }
    info = hf.parse_config("vendor/truncated", config, None)
    assert info.num_cache_layers == 64
    assert info.cache_layers_source == "all_layers"


def test_a_fully_recurrent_model_caches_nowhere_and_says_so():
    config = {
        "architectures": ["MambaForCausalLM"], "num_hidden_layers": 24,
        "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 4,
        "head_dim": 128, "max_position_embeddings": 8192,
        "layer_types": ["mamba"] * 24,
    }
    info = hf.parse_config("vendor/mamba", config, None)
    assert info.num_cache_layers == 0
    # Zero is a read fact, not the unread fallback: the report must not claim otherwise.
    assert info.cache_layers_source == "layer_types"
    assert sizing.cache_layers(info) == 0
    assert sizing.kv_cache_bytes(info, 131072, 8) == 0
    assert sizing.recurrent_state_bytes(info, 8) > 0


def test_ssm_and_rwkv_layer_names_are_recognised_as_non_caching():
    for name in ("mamba", "mamba2", "rwkv6", "recurrent", "ssm", "conv", "linear_attention"):
        config = {
            "architectures": ["X"], "num_hidden_layers": 2, "hidden_size": 512,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64,
            "max_position_embeddings": 4096,
            "layer_types": [name, "full_attention"],
        }
        info = hf.parse_config("vendor/x", config, None)
        assert info.num_cache_layers == 1, name


def test_layer_type_matching_is_case_insensitive():
    config = {
        "architectures": ["X"], "num_hidden_layers": 4, "hidden_size": 512,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64,
        "max_position_embeddings": 4096,
        "layer_types": ["Mamba2", "Linear_Attention", "Full_Attention", "FULL_ATTENTION"],
    }
    info = hf.parse_config("vendor/x", config, None)
    assert info.num_cache_layers == 2


def test_sliding_window_layers_are_charged_as_caching():
    """A windowed cache is still a cache; over-charging is the safe direction."""
    config = {
        "architectures": ["Gemma3ForCausalLM"], "num_hidden_layers": 4, "hidden_size": 512,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64,
        "max_position_embeddings": 4096,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    }
    assert hf.parse_config("vendor/g", config, None).num_cache_layers == 4


def test_full_attention_interval_rounds_up():
    """An uneven stride leaves a partial block; charging it beats under-charging it."""
    config = {
        "architectures": ["HybridForCausalLM"], "num_hidden_layers": 62,
        "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 4,
        "head_dim": 128, "max_position_embeddings": 8192, "full_attention_interval": 4,
    }
    assert hf.parse_config("vendor/h", config, None).num_cache_layers == 16


class _FakeGeometry:
    """Minimal stand-in: download_gb reads only these three attributes."""

    def __init__(self, param_count, file_sizes=()):
        self.param_count = param_count
        self.file_sizes = tuple(file_sizes)

    def file_size(self, name):
        for filename, size in self.file_sizes:
            if filename == name:
                return size
        return None


def test_image_download_allowance_is_separate_from_the_disk_allowance():
    """The disk figure is padded so a pull cannot fill the volume. Billing a padded
    number as transfer would overstate the bill in the same way excluding it
    understated it."""
    for stack in ("vllm", "sglang", "llamacpp"):
        assert sizing.IMAGE_DOWNLOAD_GB[stack] < sizing.IMAGE_DISK_ALLOWANCE_GB[stack]


def test_safetensors_download_is_weights_plus_the_image_allowance():
    geometry = _FakeGeometry(param_count=8_000_000_000)
    total, source = sizing.download_gb(geometry, "int8", "vllm")
    # 8e9 params x 1 byte = 8.0 GB, plus the vLLM image allowance.
    assert total == pytest.approx(8.0 + sizing.IMAGE_DOWNLOAD_GB["vllm"], rel=1e-6)
    assert "weights_bytes(int8)" in source
    assert "image allowance" in source


def test_gguf_download_sums_only_the_selected_files():
    """The reported session's repository held five quantizations. Charging all of them
    would overstate the download several-fold."""
    geometry = _FakeGeometry(param_count=27_000_000_000, file_sizes=(
        ("Model-Q4_K_M.gguf", 16_000_000_000),
        ("Model-Q8_0.gguf", 28_000_000_000),
        ("mmproj-Model-F16.gguf", 600_000_000),
    ))
    total, source = sizing.download_gb(
        geometry, "gguf-q4_k_m", "llamacpp",
        hf_file="Model-Q4_K_M.gguf", mmproj_file="mmproj-Model-F16.gguf")
    assert total == pytest.approx(
        16.0 + 0.6 + sizing.IMAGE_DOWNLOAD_GB["llamacpp"], rel=1e-6)
    assert source.startswith("hf file sizes")


def test_no_mmproj_excludes_the_projector_from_the_download():
    geometry = _FakeGeometry(param_count=27_000_000_000, file_sizes=(
        ("Model-Q4_K_M.gguf", 16_000_000_000),
        ("mmproj-Model-F16.gguf", 600_000_000),
    ))
    total, _ = sizing.download_gb(
        geometry, "gguf-q4_k_m", "llamacpp",
        hf_file="Model-Q4_K_M.gguf", mmproj_file="mmproj-Model-F16.gguf",
        no_mmproj=True)
    assert total == pytest.approx(16.0 + sizing.IMAGE_DOWNLOAD_GB["llamacpp"], rel=1e-6)


def test_gguf_without_a_named_file_falls_back_and_says_so():
    """-hf with no --hf-file resolves server-side to Q4_K_M or the first file; we do not
    know which, so we must not claim a file's size as if we did."""
    geometry = _FakeGeometry(param_count=27_000_000_000, file_sizes=(
        ("Model-Q4_K_M.gguf", 16_000_000_000),
    ))
    total, source = sizing.download_gb(geometry, "gguf-q4_k_m", "llamacpp")
    assert "weights_bytes(gguf-q4_k_m)" in source
    assert "no --hf-file named" in source
    assert total > sizing.IMAGE_DOWNLOAD_GB["llamacpp"]


def test_a_missing_hf_size_falls_back_rather_than_charging_zero():
    """A gated or failed size lookup must not fail sizing, and must not report free
    transfer."""
    geometry = _FakeGeometry(param_count=27_000_000_000, file_sizes=())
    total, source = sizing.download_gb(
        geometry, "gguf-q4_k_m", "llamacpp", hf_file="Model-Q4_K_M.gguf")
    assert "weights_bytes(gguf-q4_k_m)" in source
    assert total == pytest.approx(
        sizing.gb(sizing.weights_bytes(27_000_000_000, "gguf-q4_k_m"))
        + sizing.IMAGE_DOWNLOAD_GB["llamacpp"], rel=1e-6)


def test_an_unknown_stack_uses_the_default_image_allowance():
    geometry = _FakeGeometry(param_count=1_000_000_000)
    total, _ = sizing.download_gb(geometry, "bf16", "not-a-stack")
    assert total == pytest.approx(2.0 + sizing.DEFAULT_IMAGE_DOWNLOAD_GB, rel=1e-6)


def test_max_gpus_caps_the_configurations_enumerated():
    geo = llama_70b_like()  # the file's existing large-model helper
    unbounded = sizing.viable_configs(geo, "bf16", 32768, 4, "vllm")
    capped = sizing.viable_configs(geo, "bf16", 32768, 4, "vllm", max_gpus=1)
    assert any(config["num_gpus"] > 1 for config in unbounded)
    assert all(config["num_gpus"] == 1 for config in capped)


def test_max_gpus_is_a_ceiling_not_a_pin():
    """--max-gpus 2 must still let a single-card answer win when one exists.

    bf16 forces every catalog card into a >=2-GPU configuration for this geometry (the
    smallest, an H200 pair, still needs 2 cards), which would make this assertion
    impossible to satisfy - so this test uses int8, where a single H200 already fits.
    """
    geo = llama_70b_like()
    capped = sizing.viable_configs(geo, "int8", 32768, 4, "vllm", max_gpus=2)
    assert any(config["num_gpus"] == 1 for config in capped)
    assert all(config["num_gpus"] <= 2 for config in capped)


def test_omitting_max_gpus_reproduces_the_current_enumeration():
    geo = llama_70b_like()
    assert (sizing.viable_configs(geo, "bf16", 32768, 4, "vllm")
            == sizing.viable_configs(geo, "bf16", 32768, 4, "vllm", max_gpus=None))


@pytest.mark.parametrize("bad_ceiling", [0, -1])
def test_a_max_gpus_ceiling_below_one_is_rejected_up_front(bad_ceiling):
    """0 or negative cannot fit any configuration; this must not silently fall through to
    a no-fit error that never mentions --max-gpus."""
    geo = llama_70b_like()
    with pytest.raises(ValueError) as excinfo:
        sizing.viable_configs(geo, "bf16", 32768, 4, "vllm", max_gpus=bad_ceiling)
    message = str(excinfo.value)
    assert "--max-gpus" in message
    assert str(bad_ceiling) in message


def test_max_gpus_one_still_works_after_the_ceiling_guard():
    geo = llama_70b_like()
    capped = sizing.viable_configs(geo, "int8", 32768, 4, "vllm", max_gpus=1)
    assert all(config["num_gpus"] == 1 for config in capped)
    assert any(config["num_gpus"] == 1 for config in capped)


@pytest.mark.parametrize("name", [
    "Tesla V100-SXM2-32GB", "Tesla P100", "Quadro RTX 6000", "Tesla T4", "GTX 1080 Ti",
])
def test_pre_ampere_cards_are_recognised_as_legacy(name):
    assert sizing.is_legacy_arch(name) is True


@pytest.mark.parametrize("name", ["RTX 4090", "A100 SXM4", "H100 SXM", "RTX A6000"])
def test_catalog_cards_are_not_legacy(name):
    assert sizing.is_legacy_arch(name) is False


def test_an_unrecognised_name_is_not_annotated():
    """Same posture as gpu_supports_quant: the unclassifiable is not silently labelled."""
    assert sizing.is_legacy_arch("SuperGPU 9000") is False
    assert sizing.is_legacy_arch(None) is False


@pytest.mark.parametrize("quant", sorted(sizing.BYTES_PER_PARAM))
def test_quantizing_the_weights_does_not_shrink_the_kv_cache(quant):
    """No launch command sets a KV dtype, so every server keeps it at 16 bits."""
    info = llama_8b()
    breakdown = sizing.total_required_bytes(info, quant, 32768, 8, "vllm")
    assert breakdown["kv_cache"] == sizing.kv_cache_bytes(info, 32768, 8)


@pytest.mark.parametrize("key", sorted(sizing.GPU_CATALOG))
def test_every_catalog_card_passes_the_search_made_for_it(key):
    """A floor at the nominal size excluded every fp8-capable card in the catalog."""
    from vastlib import api

    gpu = sizing.GPU_CATALOG[key]
    chosen = {"gpu_key": key, "num_gpus": 1, "vram_bytes_total": gpu.vram_bytes}
    floor = sizing.min_vram_gib([chosen], chosen)
    query = api.build_offer_query({"gpu": {"min_vram_gb": floor, "tensor_parallel": 1}})
    assert query["gpu_ram"]["gte"] <= gpu.reported_mib
    assert query["gpu_ram"]["gte"] > gpu.reported_mib - 2


def test_a_configuration_must_fit_the_servers_share_of_the_card():
    from vastlib import stacks

    info = llama_8b()
    for stack in stacks.STACKS:
        for config in sizing.viable_configs(info, "bf16", 32768, 8, stack):
            gpu = sizing.GPU_CATALOG[config["gpu_key"]]
            assert config["required_bytes"] <= (
                gpu.reported_bytes * config["num_gpus"] * stacks.memory_fraction(stack))
    assert stacks.memory_fraction("vllm") == 0.90
    assert stacks.memory_fraction("llamacpp") == 1.0
