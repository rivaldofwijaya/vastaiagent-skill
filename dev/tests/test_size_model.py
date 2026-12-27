import dataclasses
import json

import pytest

import size_model

from fixtures import load
from vastlib import hf, paths


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


def geometry():
    return hf.parse_config(
        "meta-llama/Llama-3.1-8B-Instruct",
        load("hf_llama31_8b_config.json"),
        load("hf_safetensors_index.json"),
    )


def requirements(**overrides):
    base = {"max_context": 32768, "concurrency": 8, "quantization": "fp8",
            "stack": "vllm", "prompt_completion_ratio": 10}
    base.update(overrides)
    return base


def test_plan_matches_the_documented_schema():
    plan = size_model.build_plan(geometry(), requirements())
    assert set(plan) >= {
        "model", "quantization", "stack", "requirements", "memory", "gpu",
        "disk_gb", "server_args", "estimates",
    }
    assert set(plan["memory"]) == {
        "weights_gb", "kv_cache_gb", "recurrent_state_gb", "overhead_gb", "total_required_gb"
    }
    assert set(plan["gpu"]) >= {"min_vram_gb", "tensor_parallel", "reference_gpus"}
    assert set(plan["estimates"]) == {"decode_tok_s_per_stream", "aggregate_tok_s", "basis"}


def test_plan_memory_numbers_are_gb_and_consistent():
    plan = size_model.build_plan(geometry(), requirements())
    memory = plan["memory"]
    assert abs(
        memory["weights_gb"] + memory["kv_cache_gb"] + memory["recurrent_state_gb"]
        + memory["overhead_gb"] - memory["total_required_gb"]
    ) < 0.05


def test_plan_memory_numbers_reconcile_for_a_multi_gpu_plan():
    plan = size_model.build_plan(
        geometry(), requirements(quantization="bf16", max_context=8192, concurrency=32)
    )
    assert plan["gpu"]["tensor_parallel"] == 2
    memory = plan["memory"]
    assert abs(
        memory["weights_gb"] + memory["kv_cache_gb"] + memory["recurrent_state_gb"]
        + memory["overhead_gb"] - memory["total_required_gb"]
    ) < 0.05


def test_plan_context_setting_reaches_the_launch_command_exactly_once():
    from vastlib import stacks

    plan = size_model.build_plan(geometry(), requirements(max_context=16384))

    # plan["server_args"] is reserved for user extras; the flag is derived, not stored.
    assert "16384" not in plan["server_args"]
    assert plan["requirements"]["max_context"] == 16384

    # stacks derives it, so it reaches the launch command exactly once.
    launch_args = stacks.server_args(plan)
    assert "--max-model-len" in launch_args
    assert launch_args[launch_args.index("--max-model-len") + 1] == "16384"
    assert launch_args.count("--max-model-len") == 1


def test_three_options_are_distinct_and_labelled():
    options = size_model.three_options(geometry(), requirements())
    kinds = [option["kind"] for option in options]
    expected_kinds = ["cheapest", "best-value", "headroom"]
    assert kinds == expected_kinds[:len(kinds)]
    for option in options:
        assert option["tradeoff"]
        assert option["config"]["required_bytes"] <= option["config"]["vram_bytes_total"]
    identities = [
        (option["config"]["gpu_name"], option["config"]["num_gpus"])
        for option in options
    ]
    assert len(identities) == len(set(identities))


def test_headroom_option_has_the_most_spare_vram():
    options = size_model.three_options(geometry(), requirements())
    headroom = [o for o in options if o["kind"] == "headroom"][0]
    cheapest = [o for o in options if o["kind"] == "cheapest"][0]
    assert headroom["config"]["headroom_bytes"] >= cheapest["config"]["headroom_bytes"]


def test_report_shows_formula_inputs_for_audit():
    options = size_model.three_options(geometry(), requirements())
    report = size_model.render_report(geometry(), options)
    assert "num_key_value_heads" in report
    assert "num_hidden_layers" in report or "layers" in report
    assert "8.03" in report or "param" in report.lower()


def test_report_names_the_model_architecture():
    options = size_model.three_options(geometry(), requirements())
    report = size_model.render_report(geometry(), options)
    assert "LlamaForCausalLM" in report


def test_report_labels_throughput_as_an_estimate_with_a_band():
    options = size_model.three_options(geometry(), requirements())
    report = size_model.render_report(geometry(), options)
    assert "estimate" in report.lower()
    assert "+/-30%" in report


def test_report_states_no_prices():
    """Prices come from a live offer search, never from the sizing model."""
    options = size_model.three_options(geometry(), requirements())
    report = size_model.render_report(geometry(), options)
    assert "$/hr" not in report
    assert "$0." not in report


def test_main_writes_plan_file_and_prints_its_path(monkeypatch, capsys):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    exit_code = size_model.main([
        "--model", "meta-llama/Llama-3.1-8B-Instruct",
        "--quant", "fp8", "--context", "32768", "--concurrency", "8",
        "--label", "llama31-8b-fp8",
    ])
    assert exit_code == 0
    written = paths.plan_path("llama31-8b-fp8")
    assert written.is_file()
    stored = json.loads(written.read_text(encoding="utf-8"))
    assert stored["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert str(written) in capsys.readouterr().out


def test_main_reports_gated_model_error_as_hf_token(monkeypatch, capsys):
    def gated(*args, **kwargs):
        raise size_model.hf.GatedModelError("set HF_TOKEN: gated repository")

    monkeypatch.setattr(size_model.hf, "fetch_geometry", gated)
    assert size_model.main(["--model", "meta-llama/Llama-3.1-8B-Instruct"]) == 1
    assert "HF_TOKEN" in capsys.readouterr().err


def test_main_errors_when_nothing_fits(monkeypatch, capsys):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    # 8x H200 fits at concurrency 64, so use 96 for a genuinely infeasible case.
    exit_code = size_model.main([
        "--model", "x/y", "--quant", "bf16", "--context", "131072",
        "--concurrency", "96",
    ])
    assert exit_code == 1
    output = capsys.readouterr()
    assert "no gpu configuration" in (output.out + output.err).lower()
    assert "context" in (output.out + output.err).lower()  # names the binding constraint


def test_plan_stores_no_stack_specific_tuning_flag():
    """A vLLM flag stored in the plan reaches every stack's launch command verbatim."""
    for stack in ("vllm", "sglang", "llamacpp"):
        plan = size_model.build_plan(geometry(), requirements(stack=stack))
        assert plan["server_args"] == []


def test_each_stack_gets_its_own_memory_tuning_flag():
    from vastlib import stacks

    assert "--gpu-memory-utilization" in stacks.server_args(
        size_model.build_plan(geometry(), requirements(stack="vllm")))
    assert "--mem-fraction-static" in stacks.server_args(
        size_model.build_plan(geometry(), requirements(stack="sglang")))
    llamacpp = stacks.server_args(
        size_model.build_plan(geometry(), requirements(stack="llamacpp")))
    assert "--gpu-memory-utilization" not in llamacpp


def test_plan_separates_the_geometry_source_from_the_served_artifact():
    plan = size_model.build_plan(
        geometry(), requirements(serving_model="vendor/Model-GGUF", stack="llamacpp",
                                 hf_file="Model-Q8_0.gguf"))
    assert plan["model"] == "vendor/Model-GGUF"
    assert plan["geometry_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert plan["hf_file"] == "Model-Q8_0.gguf"


def test_plan_defaults_the_served_artifact_to_the_repo_that_was_sized():
    plan = size_model.build_plan(geometry(), requirements())
    assert plan["model"] == plan["geometry_model"] == "meta-llama/Llama-3.1-8B-Instruct"


def test_report_states_how_many_layers_hold_a_kv_cache():
    options = size_model.three_options(geometry(), requirements())
    report = size_model.render_report(geometry(), options)
    assert "layers holding KV" in report
    # The assumption must be visible when the config does not declare layer_types.
    assert "assumed" in report


def borrowed_geometry():
    """A GGUF repo sized against a different base repo, as fetch_geometry returns it."""
    from dataclasses import replace

    return replace(
        geometry(),
        repo_id="vendor/Model-GGUF",
        geometry_repo_id="meta-llama/Llama-3.1-8B-Instruct",
        gguf_files=("Model-Q4_K_M.gguf", "Model-Q8_0.gguf"),
        mmproj_files=("mmproj-Model-F16.gguf",),
    )


def hybrid_geometry():
    config = dict(load("hf_llama31_8b_config.json"))
    config["layer_types"] = (["linear_attention"] * 3 + ["full_attention"]) * 8
    return hf.parse_config("vendor/hybrid", config, None)


def test_a_gguf_repo_is_never_planned_onto_a_stack_that_cannot_load_it():
    """vLLM needs a config.json the GGUF repo does not have: a boot failure while billing."""
    plan = size_model.build_plan(
        borrowed_geometry(), requirements(stack=None, quantization="int8"))
    assert plan["stack"] == "llamacpp"


def test_asking_for_vllm_with_a_gguf_repo_is_refused_rather_than_silently_changed():
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(
            borrowed_geometry(), requirements(stack="vllm", quantization="int8"))
    message = str(excinfo.value)
    assert "GGUF" in message
    assert "llamacpp" in message


def test_naming_a_gguf_file_also_forces_the_llamacpp_stack():
    plan = size_model.build_plan(
        geometry(), requirements(stack=None, hf_file="Model-Q8_0.gguf"))
    assert plan["stack"] == "llamacpp"


def test_borrowed_geometry_is_recorded_as_the_sizing_source_not_the_served_repo():
    plan = size_model.build_plan(borrowed_geometry(), requirements(stack="llamacpp"))
    assert plan["model"] == "vendor/Model-GGUF"
    assert plan["geometry_model"] == "meta-llama/Llama-3.1-8B-Instruct"


def test_report_discloses_a_borrowed_geometry_and_lists_the_servable_files():
    info = borrowed_geometry()
    options = size_model.three_options(info, requirements(stack="llamacpp"))
    report = size_model.render_report(info, options)
    assert "no config.json" in report
    assert "meta-llama/Llama-3.1-8B-Instruct" in report
    assert "Model-Q8_0.gguf" in report
    assert "--hf-file" in report          # more than one file: the operator must choose
    assert "mmproj-Model-F16.gguf" in report


def test_report_warns_loudly_when_serve_model_points_somewhere_unverified():
    """--serve-model is never fetched, so the whole report describes another repository."""
    info = geometry()
    plan = size_model.build_plan(
        info, requirements(stack="llamacpp", serving_model="vendor/Typo-GGUF"))
    report = size_model.render_report(info, size_model.three_options(
        info, requirements(stack="llamacpp")), plan)
    assert "vendor/Typo-GGUF" in report
    assert "DIFFERENT REPOSITORY" in report


def test_report_shows_the_hybrid_layer_split_with_its_source():
    info = hybrid_geometry()
    options = size_model.three_options(info, requirements())
    report = size_model.render_report(info, options)
    assert "8 of 32" in report
    assert "layer_types" in report
    assert "24 keep a fixed-size recurrent state" in report
    assert "recurrent =" in report


def test_plan_records_the_layer_count_used_for_the_kv_formula():
    plan = size_model.build_plan(hybrid_geometry(), requirements())
    assert plan["geometry"]["num_cache_layers"] == 8
    assert plan["geometry"]["num_hidden_layers"] == 32
    assert plan["geometry"]["cache_layers_source"] == "layer_types"


def stub_probe(monkeypatch, is_gguf=True):
    monkeypatch.setattr(
        size_model.hf, "probe_serving_repo",
        lambda repo_id, **k: {
            "repo_id": repo_id, "has_config": not is_gguf, "is_gguf": is_gguf,
            "gguf_files": ("Model-Q8_0.gguf",) if is_gguf else (),
            "mmproj_files": (),
        })


def test_cli_flags_reach_the_plan(monkeypatch, capsys):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    stub_probe(monkeypatch)
    exit_code = size_model.main([
        "--model", "meta-llama/Llama-3.1-8B-Instruct", "--quant", "int8",
        "--context", "8192", "--concurrency", "4", "--stack", "llamacpp",
        "--serve-model", "vendor/Model-GGUF",
        "--hf-file", "Model-Q8_0.gguf",
        "--mmproj-file", "mmproj-F16.gguf",
        "--label", "cli-wiring",
    ])
    assert exit_code == 0
    stored = json.loads(paths.plan_path("cli-wiring").read_text(encoding="utf-8"))
    assert stored["model"] == "vendor/Model-GGUF"
    assert stored["geometry_model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert stored["hf_file"] == "Model-Q8_0.gguf"
    assert stored["mmproj_file"] == "mmproj-F16.gguf"
    assert "no_mmproj" not in stored


def test_no_mmproj_cli_flag_reaches_the_plan(monkeypatch):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    size_model.main([
        "--model", "x/y", "--quant", "int8", "--context", "8192",
        "--stack", "llamacpp", "--no-mmproj", "--label", "no-mmproj",
    ])
    stored = json.loads(paths.plan_path("no-mmproj").read_text(encoding="utf-8"))
    assert stored["no_mmproj"] is True


def test_the_generated_plan_launches_cleanly_on_every_stack():
    """Whatever build_plan writes must survive validate_plan for its own stack."""
    from vastlib import stacks

    for stack in stacks.STACKS:
        plan = size_model.build_plan(geometry(), requirements(stack=stack))
        stacks.validate_plan(plan)
        assert stacks.server_args(plan)


def test_serve_model_pointing_at_a_gguf_repo_forces_llamacpp(monkeypatch):
    """The --serve-model door onto the same crash: a GGUF repo handed to vLLM."""
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    stub_probe(monkeypatch, is_gguf=True)
    assert size_model.main([
        "--model", "meta-llama/Llama-3.1-8B-Instruct", "--quant", "int8",
        "--context", "8192", "--serve-model", "vendor/Model-GGUF", "--label", "forced",
    ]) == 0
    stored = json.loads(paths.plan_path("forced").read_text(encoding="utf-8"))
    assert stored["stack"] == "llamacpp"


def test_serve_model_gguf_with_an_explicit_vllm_stack_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    stub_probe(monkeypatch, is_gguf=True)
    exit_code = size_model.main([
        "--model", "meta-llama/Llama-3.1-8B-Instruct", "--quant", "int8",
        "--context", "8192", "--stack", "vllm",
        "--serve-model", "vendor/Model-GGUF", "--label", "refused",
    ])
    assert exit_code == 1
    error = capsys.readouterr().err
    assert "vendor/Model-GGUF" in error
    assert "llamacpp" in error


def test_serve_model_pointing_at_safetensors_leaves_the_stack_alone(monkeypatch):
    """A non-GGUF --serve-model target must not be dragged onto llama.cpp."""
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    stub_probe(monkeypatch, is_gguf=False)
    assert size_model.main([
        "--model", "meta-llama/Llama-3.1-8B-Instruct", "--quant", "fp8",
        "--context", "8192", "--serve-model", "vendor/Mirror", "--label", "mirror",
    ]) == 0
    stored = json.loads(paths.plan_path("mirror").read_text(encoding="utf-8"))
    assert stored["stack"] == "vllm"


def test_a_serve_model_typo_is_caught_before_any_plan_is_written(monkeypatch, capsys):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())

    def missing(repo_id, **kwargs):
        raise size_model.hf.RepoNotFoundError("404 for {}".format(repo_id))

    monkeypatch.setattr(size_model.hf, "probe_serving_repo", missing)
    exit_code = size_model.main([
        "--model", "meta-llama/Llama-3.1-8B-Instruct", "--quant", "fp8",
        "--serve-model", "vendor/Typo", "--label", "typo",
    ])
    assert exit_code == 1
    assert "vendor/Typo" in capsys.readouterr().err
    assert not paths.plan_path("typo").exists()


def test_contradictory_mmproj_flags_are_refused(monkeypatch, capsys):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    exit_code = size_model.main([
        "--model", "x/y", "--stack", "llamacpp", "--quant", "int8",
        "--mmproj-file", "mmproj-F16.gguf", "--no-mmproj", "--label", "conflict",
    ])
    assert exit_code == 1
    assert "--no-mmproj" in capsys.readouterr().err


def test_hf_file_with_a_non_llamacpp_stack_says_which_flag_caused_the_refusal():
    """The repo is plain safetensors; blaming the repo would mislead."""
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(
            geometry(), requirements(stack="vllm", hf_file="Model-Q8_0.gguf"))
    assert "--hf-file" in str(excinfo.value)


def test_sizing_never_probes_a_serve_model_equal_to_the_sized_model(monkeypatch):
    """No pointless request when --serve-model just repeats --model."""
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: geometry())
    calls = []
    monkeypatch.setattr(
        size_model.hf, "probe_serving_repo",
        lambda repo_id, **k: calls.append(repo_id) or {"is_gguf": False})
    size_model.main([
        "--model", "meta-llama/Llama-3.1-8B-Instruct", "--quant", "fp8",
        "--serve-model", "meta-llama/Llama-3.1-8B-Instruct", "--label", "same",
    ])
    assert calls == []


def test_plan_records_the_download_estimate_and_its_basis():
    """The measured index size is the basis whenever the repository publishes one: what
    is transferred is the checkpoint as published, not as this plan intends to serve it."""
    plan = size_model.build_plan(geometry(), {"quantization": "int8"})
    artifact = plan["artifact"]
    assert artifact["download_gb"] > 0
    assert "hf index total_size" in artifact["download_gb_source"]


def test_the_download_estimate_falls_back_to_arithmetic_without_an_index():
    geo = dataclasses.replace(geometry(), checkpoint_bytes=None)
    plan = size_model.build_plan(geo, {"quantization": "int8"})
    assert "weights_bytes(int8)" in plan["artifact"]["download_gb_source"]


def test_the_download_estimate_is_a_separate_field_from_the_disk_figure():
    """disk_gb is a provisioning number with padding in it; download_gb is a billed
    volume. Folding one into the other is what made the bill wrong."""
    plan = size_model.build_plan(geometry(), {"quantization": "int8"})
    assert plan["artifact"]["download_gb"] != plan["disk_gb"]


def test_the_report_labels_the_download_estimate_as_an_estimate():
    geo = geometry()
    plan = size_model.build_plan(geo, {"quantization": "int8"})
    report = size_model.render_report(geo, size_model.three_options(
        geo, {"quantization": "int8"}), plan)
    assert "~" in report
    assert "one-off download" in report
    assert plan["artifact"]["download_gb_source"] in report


def test_context_at_the_native_maximum_is_accepted():
    geo = geometry()          # max_position_embeddings == 131072
    plan = size_model.build_plan(
        geo, {"quantization": "int8", "max_context": geo.max_position_embeddings})
    assert "context_extension" not in plan


def test_one_token_past_native_is_refused():
    geo = geometry()
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(
            geo, {"quantization": "int8",
                  "max_context": geo.max_position_embeddings + 1})
    message = str(excinfo.value)
    assert str(geo.max_position_embeddings) in message
    assert str(geo.max_position_embeddings + 1) in message
    # Both remediations, in the style of the existing no-fit error.
    assert "--context {}".format(geo.max_position_embeddings) in message
    assert "--allow-context-extension" in message


def test_three_options_refuses_on_the_same_terms():
    geo = geometry()
    with pytest.raises(ValueError):
        size_model.three_options(
            geo, {"quantization": "int8",
                  "max_context": geo.max_position_embeddings + 1})


def test_the_opt_in_records_the_extension_block():
    geo = geometry()
    requested = geo.max_position_embeddings * 2
    plan = size_model.build_plan(geo, {
        "quantization": "int8", "max_context": requested,
        "allow_context_extension": True})
    extension = plan["context_extension"]
    assert extension["native"] == geo.max_position_embeddings
    assert extension["requested"] == requested
    assert extension["factor"] == pytest.approx(2.0)


def test_the_report_warns_prominently_when_the_context_was_extended():
    geo = geometry()
    requirements = {"quantization": "int8",
                    "max_context": geo.max_position_embeddings + 100_000,
                    "allow_context_extension": True}
    plan = size_model.build_plan(geo, requirements)
    report = size_model.render_report(
        geo, size_model.three_options(geo, requirements), plan)
    assert "CONTEXT EXTENDED BEYOND THE TRAINED MAXIMUM" in report
    assert str(geo.max_position_embeddings) in report
    assert "YaRN" in report or "RoPE" in report
    assert "degrad" in report.lower()
    assert plan["artifact"]["download_gb_source"] in report


def big_geometry():
    """A model that needs more than one catalog card at bf16."""
    return hf.parse_config("vendor/Big", {
        "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 80,
        "hidden_size": 8192, "num_attention_heads": 64, "num_key_value_heads": 8,
        "vocab_size": 128256, "max_position_embeddings": 131072,
        "torch_dtype": "bfloat16",
    }, None)


def test_max_gpus_one_yields_tensor_parallel_one():
    geo = big_geometry()
    wanted = {"quantization": "int8", "concurrency": 2}
    unbounded = size_model.build_plan(geo, wanted)
    assert unbounded["gpu"]["tensor_parallel"] > 1
    capped = size_model.build_plan(geo, dict(wanted, max_gpus=1))
    assert capped["gpu"]["tensor_parallel"] == 1


def test_a_model_that_fits_on_no_single_card_names_the_ceiling_in_the_error():
    geo = big_geometry()
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(
            geo, {"quantization": "fp32", "max_context": 131072, "max_gpus": 1})
    message = str(excinfo.value)
    assert "--max-gpus" in message
    assert "1" in message


@pytest.mark.parametrize("bad_ceiling", [0, -1])
def test_a_max_gpus_ceiling_below_one_is_rejected_rather_than_read_as_a_no_fit(bad_ceiling):
    """max_gpus=0 must not be treated as falsy-and-therefore-unset: it must be rejected by
    name, not silently produce a no-fit error that never mentions --max-gpus."""
    geo = big_geometry()
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(geo, {"quantization": "int8", "max_gpus": bad_ceiling})
    message = str(excinfo.value)
    assert "--max-gpus" in message
    assert str(bad_ceiling) in message


def test_max_gpus_none_is_unaffected_by_the_ceiling_guard():
    geo = big_geometry()
    plan = size_model.build_plan(
        geo, {"quantization": "int8", "concurrency": 2, "max_gpus": None})
    assert plan["gpu"]["tensor_parallel"] > 1


def test_the_plan_names_reference_gpus_not_candidates():
    """A populated list named `candidates` reads as an enforced filter. Only min_vram_gb
    and tensor_parallel ever reach the API."""
    plan = size_model.build_plan(geometry(), {"quantization": "int8"})
    assert "candidates" not in plan["gpu"]
    assert plan["gpu"]["reference_gpus"]


def published(quantization_config=None, info=None, config=None):
    """Geometry as fetch_geometry returns it once the Hub metadata has been read."""
    base = dict(load("hf_llama31_8b_config.json"), **(config or {}))
    if quantization_config:
        base["quantization_config"] = quantization_config
    metadata = {"weight_format": "safetensors", "gated": False,
                "safetensors_params": 8_030_261_248, "safetensors_bytes": 16_060_580_326}
    metadata.update(info or {})
    return hf.parse_config("vendor/Model", base, None, metadata)


def gguf_geometry(**sizes):
    """A GGUF repository that ships its own config.json."""
    files = {"Model-Q4_K_M.gguf": 5_000_000_000, "Model-Q8_0.gguf": 8_700_000_000}
    files.update(sizes)
    return dataclasses.replace(
        published(info={"weight_format": "gguf", "safetensors_params": None,
                        "safetensors_bytes": None, "gguf_params": 8_030_261_312}),
        gguf_files=tuple(sorted(files)), file_sizes=tuple(sorted(files.items())))


def test_a_gguf_repo_with_its_own_config_is_still_routed_to_llamacpp():
    plan = size_model.build_plan(gguf_geometry(), {})
    assert plan["stack"] == "llamacpp"
    with pytest.raises(ValueError):
        size_model.build_plan(gguf_geometry(), {"stack": "vllm"})


def test_gguf_weights_are_the_size_of_the_file_that_gets_loaded():
    """bf16 was the default for a Q4 file: four times its real weight memory."""
    default = size_model.build_plan(gguf_geometry(), {})
    assert default["quantization"] == "gguf-q4_k_m"
    assert default["memory"]["weights_gb"] == pytest.approx(5.0)    # what -hf picks
    named = size_model.build_plan(gguf_geometry(), {"hf_file": "Model-Q8_0.gguf"})
    assert named["memory"]["weights_gb"] == pytest.approx(8.7)


def test_a_split_gguf_is_charged_for_every_shard():
    geo = gguf_geometry(**{"M-00001-of-00002.gguf": 40_000_000_000,
                           "M-00002-of-00002.gguf": 9_000_000_000})
    plan = size_model.build_plan(geo, {"hf_file": "M-00001-of-00002.gguf"})
    assert plan["memory"]["weights_gb"] == pytest.approx(49.0)
    assert plan["artifact"]["download_gb"] == pytest.approx(51.0)


def test_an_hf_file_that_is_not_in_the_repository_is_refused():
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(gguf_geometry(), {"hf_file": "Model-Q5_K_M.gguf"})
    assert "Model-Q8_0.gguf" in str(excinfo.value)


def test_a_prequantized_checkpoint_is_sized_at_its_bytes_on_disk():
    """gpt-oss ships mxfp4: --quant bf16 would size it at four times what it loads."""
    from vastlib import stacks

    geo = published({"quant_method": "mxfp4"}, {"safetensors_bytes": 4_500_000_000})
    plan = size_model.build_plan(geo, {"quantization": "bf16", "stack": "vllm"})
    assert plan["memory"]["weights_gb"] == pytest.approx(4.5)
    assert plan["checkpoint_quant_method"] == "mxfp4"
    assert plan["disk_gb"] < 60
    assert "--quantization" not in stacks.server_args(plan)


def test_a_prequantized_fp8_checkpoint_is_planned_onto_fp8_capable_cards():
    from vastlib import sizing

    plan = size_model.build_plan(published({"quant_method": "fp8"}), {"stack": "vllm"})
    assert plan["quantization"] == "fp8"
    assert all(sizing.GPU_CATALOG[key].supports_fp8
               for key in plan["gpu"]["reference_gpus"])


@pytest.mark.parametrize("quant", ["int8", "awq-int4", "gptq-int4"])
@pytest.mark.parametrize("stack", ["vllm", "sglang"])
def test_a_quantization_the_server_cannot_apply_is_sized_but_not_launchable(quant, stack):
    from vastlib import stacks

    geo = published()
    wanted = {"quantization": quant, "stack": stack}
    plan = size_model.build_plan(geo, wanted)
    assert quant in plan["launch_blocker"]
    assert "CANNOT BE DEPLOYED" in size_model.render_report(
        geo, size_model.three_options(geo, wanted), plan)
    with pytest.raises(ValueError):
        stacks.validate_plan(plan)


def test_a_checkpoint_already_in_that_format_is_launchable():
    from vastlib import stacks

    geo = published({"quant_method": "awq", "bits": 4}, {"safetensors_bytes": 5_570_000_000})
    plan = size_model.build_plan(geo, {"quantization": "awq-int4", "stack": "vllm"})
    assert "launch_blocker" not in plan
    stacks.validate_plan(plan)


def test_safetensors_on_llamacpp_are_not_launchable():
    plan = size_model.build_plan(published(), {"stack": "llamacpp"})
    assert "no .gguf file" in plan["launch_blocker"]


def test_every_plan_fits_the_share_of_the_card_the_server_may_fill():
    from vastlib import sizing, stacks

    for concurrency in (1, 2, 4, 8, 16):
        plan = size_model.build_plan(
            published(), {"stack": "vllm", "concurrency": concurrency})
        usable = (plan["gpu"]["min_vram_gb"] * sizing.BYTES_PER_GIB
                  * plan["gpu"]["tensor_parallel"] * stacks.memory_fraction("vllm"))
        assert plan["memory"]["total_required_gb"] * 1e9 <= usable * 1.0001


def test_an_extended_context_avoids_sglang_and_records_rope_theta():
    geo = published(config={"rope_theta": 500000.0})
    wanted = {"max_context": geo.max_position_embeddings * 2, "concurrency": 16,
              "allow_context_extension": True, "quantization": "fp8"}
    plan = size_model.build_plan(geo, wanted)
    assert plan["stack"] == "vllm"      # concurrency 16 would otherwise pick sglang
    assert plan["context_extension"]["rope_theta"] == 500000.0
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(geo, dict(wanted, stack="sglang"))
    assert "--stack vllm" in str(excinfo.value)


def test_a_nested_rope_configuration_cannot_be_extended():
    geo = published(config={"rope_parameters": {"full_attention": {"rope_theta": 1e6}}})
    with pytest.raises(ValueError) as excinfo:
        size_model.build_plan(geo, {"max_context": geo.max_position_embeddings * 2,
                                    "allow_context_extension": True})
    assert "RoPE" in str(excinfo.value)


def test_gating_is_recorded_from_the_repository_metadata(monkeypatch):
    monkeypatch.setattr(size_model.hf, "fetch_geometry",
                        lambda *a, **k: published(info={"gated": True}))
    assert size_model.main(["--model", "vendor/Model", "--label", "gated"]) == 0
    stored = json.loads(paths.plan_path("gated").read_text(encoding="utf-8"))
    assert stored["artifact"]["weights_are_gated"] is True


def test_json_stdout_is_parseable(monkeypatch, capsys):
    monkeypatch.setattr(size_model.hf, "fetch_geometry", lambda *a, **k: published())
    assert size_model.main(["--model", "vendor/Model", "--json", "--label", "j"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["model"] == "vendor/Model"
    assert "Deploy plan written to:" in captured.err
