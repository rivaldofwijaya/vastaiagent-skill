import pytest

from vastlib import stacks


def plan(**overrides):
    base = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "quantization": "fp8",
        "stack": "vllm",
        "requirements": {"max_context": 32768, "concurrency": 8},
        "gpu": {"min_vram_gb": 24, "tensor_parallel": 1},
        "disk_gb": 60,
        "server_args": [],
    }
    base.update(overrides)
    return base


def test_image_for_each_stack():
    assert stacks.image_for("vllm") == "vllm/vllm-openai:latest"
    assert stacks.image_for("sglang") == "lmsysorg/sglang:latest"
    assert stacks.image_for("llamacpp") == "ghcr.io/ggml-org/llama.cpp:server-cuda"


def test_unknown_stack_is_rejected():
    with pytest.raises(ValueError) as excinfo:
        stacks.image_for("tensorrt")
    assert "tensorrt" in str(excinfo.value)


def test_vllm_args_carry_context_tp_and_quantization():
    args = stacks.server_args(plan())
    assert "--max-model-len" in args
    assert args[args.index("--max-model-len") + 1] == "32768"
    assert args[args.index("--tensor-parallel-size") + 1] == "1"
    assert args[args.index("--quantization") + 1] == "fp8"
    assert "--enable-prefix-caching" in args


def test_vllm_bf16_omits_quantization_flag():
    args = stacks.server_args(plan(quantization="bf16"))
    assert "--quantization" not in args


def test_plan_server_args_are_appended_verbatim():
    args = stacks.server_args(plan(server_args=["--gpu-memory-utilization", "0.85"]))
    assert args[-2:] == ["--gpu-memory-utilization", "0.85"]


def test_sglang_args_use_its_own_flag_names():
    args = stacks.server_args(plan(stack="sglang"))
    assert "--context-length" in args
    assert args[args.index("--tp") + 1] == "1"
    assert "--max-model-len" not in args


def test_llamacpp_args_use_its_own_flag_names():
    args = stacks.server_args(plan(stack="llamacpp"))
    assert args[args.index("-c") + 1] == "32768"
    assert args[args.index("-np") + 1] == "8"
    assert "-ngl" in args


def test_env_flags_are_docker_flag_format():
    flags = stacks.env_flags(plan(), api_key="sk-vast-abc", hf_token="hf_xyz")
    assert "-p 8000:8000" in flags
    assert "-e VLLM_API_KEY=sk-vast-abc" in flags
    assert "-e HF_TOKEN=hf_xyz" in flags


def test_env_flags_omit_hf_token_when_absent():
    flags = stacks.env_flags(plan(), api_key="sk-vast-abc", hf_token=None)
    assert "HF_TOKEN" not in flags


def test_env_flags_use_stack_specific_key_variable():
    flags = stacks.env_flags(plan(stack="sglang"), api_key="sk-a", hf_token=None)
    assert "-e SGLANG_API_KEY=sk-a" in flags


def test_onstart_always_enables_authentication():
    for stack in stacks.STACKS:
        stack_plan = plan(stack=stack)
        script = stacks.onstart_script(stack_plan)
        assert "--api-key" not in script
        assert "sk-vast-abc" in stacks.env_flags(stack_plan, api_key="sk-vast-abc")


def test_onstart_script_quotes_user_supplied_server_args():
    script = stacks.onstart_script(plan(server_args=["--foo", "bar; rm -rf /"]))
    assert "'bar; rm -rf /'" in script
    assert "bar; rm -rf /" not in script.replace("'bar; rm -rf /'", "")


def test_api_key_is_not_on_the_command_line():
    api_key = "sk-vast-abc"
    stack_plan = plan()
    assert api_key not in stacks.onstart_script(stack_plan)
    assert api_key in stacks.env_flags(stack_plan, api_key)


def test_create_body_shape_matches_the_api():
    body = stacks.create_body(plan(), api_key="sk-a", hf_token=None, disk_gb=60)
    assert body["image"] == "vllm/vllm-openai:latest"
    assert body["disk"] == 60
    assert body["runtype"] == "ssh"
    assert body["env"].startswith("-p 8000:8000")
    assert "onstart" in body
    assert "client_id" in body and body["client_id"] == "me"


def test_select_stack_prefers_sglang_for_heavy_prefix_reuse():
    choice = stacks.select_stack({"concurrency": 32, "prompt_completion_ratio": 20})
    assert choice["stack"] == "sglang"
    assert "prefix" in choice["reason"].lower()


def test_select_stack_prefers_llamacpp_for_gguf():
    choice = stacks.select_stack({"quantization": "gguf-q4_k_m", "concurrency": 2})
    assert choice["stack"] == "llamacpp"


def test_select_stack_defaults_to_vllm():
    choice = stacks.select_stack({"concurrency": 4, "prompt_completion_ratio": 3})
    assert choice["stack"] == "vllm"
