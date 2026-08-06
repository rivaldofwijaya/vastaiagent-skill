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


def test_total_required_sums_the_three_components():
    info = llama_8b()
    breakdown = sizing.total_required_bytes(info, "bf16", 32768, 8, "vllm")
    assert breakdown["total"] == (
        breakdown["weights"] + breakdown["kv_cache"] + breakdown["overhead"]
    )
    assert breakdown["overhead"] > 0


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
