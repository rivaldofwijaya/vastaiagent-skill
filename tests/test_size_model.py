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
        "weights_gb", "kv_cache_gb", "overhead_gb", "total_required_gb"
    }
    assert set(plan["gpu"]) >= {"min_vram_gb", "tensor_parallel", "candidates"}
    assert set(plan["estimates"]) == {"decode_tok_s_per_stream", "aggregate_tok_s", "basis"}


def test_plan_memory_numbers_are_gb_and_consistent():
    plan = size_model.build_plan(geometry(), requirements())
    memory = plan["memory"]
    assert abs(
        memory["weights_gb"] + memory["kv_cache_gb"] + memory["overhead_gb"]
        - memory["total_required_gb"]
    ) < 0.05


def test_plan_memory_numbers_reconcile_for_a_multi_gpu_plan():
    plan = size_model.build_plan(
        geometry(), requirements(quantization="bf16", max_context=8192, concurrency=32)
    )
    assert plan["gpu"]["tensor_parallel"] == 2
    memory = plan["memory"]
    assert abs(
        memory["weights_gb"] + memory["kv_cache_gb"] + memory["overhead_gb"]
        - memory["total_required_gb"]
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
