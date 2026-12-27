import json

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
    # Spelled in full: "--tp" resolves only through argparse prefix matching upstream.
    assert args[args.index("--tensor-parallel-size") + 1] == "1"
    assert "--tp" not in args
    assert "--max-model-len" not in args


def test_llamacpp_args_use_its_own_flag_names():
    args = stacks.server_args(plan(stack="llamacpp"))
    assert args[args.index("-np") + 1] == "8"
    assert "-ngl" in args
    assert "-hf" in args


def test_llamacpp_ctx_size_is_the_total_across_slots_not_per_slot():
    """llama.cpp divides -c across -np slots; the plan's max_context is per sequence."""
    args = stacks.server_args(plan(stack="llamacpp"))
    assert args[args.index("-c") + 1] == str(32768 * 8)


def test_per_sequence_context_is_the_same_for_every_stack():
    """The same plan must buy every slot the same context regardless of stack."""
    per_sequence = {}
    for stack, flag in (("vllm", "--max-model-len"), ("sglang", "--context-length")):
        args = stacks.server_args(plan(stack=stack))
        per_sequence[stack] = int(args[args.index(flag) + 1])
    llamacpp = stacks.server_args(plan(stack="llamacpp"))
    slots = int(llamacpp[llamacpp.index("-np") + 1])
    per_sequence["llamacpp"] = int(llamacpp[llamacpp.index("-c") + 1]) // slots
    assert len(set(per_sequence.values())) == 1, per_sequence


def test_llamacpp_serves_a_named_gguf_file_when_the_plan_picks_one():
    args = stacks.server_args(plan(stack="llamacpp", hf_file="model-Q8_0.gguf"))
    assert args[args.index("--hf-file") + 1] == "model-Q8_0.gguf"


def test_llamacpp_omits_hf_file_when_the_plan_does_not_name_one():
    assert "--hf-file" not in stacks.server_args(plan(stack="llamacpp"))


def test_llamacpp_can_opt_out_of_the_multimodal_projector():
    assert "--no-mmproj" in stacks.server_args(plan(stack="llamacpp", no_mmproj=True))
    assert "--no-mmproj" not in stacks.server_args(plan(stack="llamacpp"))


def test_llamacpp_serves_the_plans_model_not_its_geometry_source():
    """plan["model"] is the artifact to serve; geometry_model is only a sizing source."""
    args = stacks.server_args(plan(
        stack="llamacpp",
        model="somebody/Model-GGUF",
        geometry_model="original/Model",
    ))
    assert args[args.index("-hf") + 1] == "somebody/Model-GGUF"
    assert "original/Model" not in args


def test_memory_tuning_flag_is_spelled_per_stack_and_never_leaks():
    """A vLLM-only flag reaching llama-server crash-loops a billing container."""
    vllm = stacks.server_args(plan(stack="vllm"))
    assert vllm[vllm.index("--gpu-memory-utilization") + 1] == "0.90"

    sglang = stacks.server_args(plan(stack="sglang"))
    assert sglang[sglang.index("--mem-fraction-static") + 1] == "0.90"
    assert "--gpu-memory-utilization" not in sglang

    llamacpp = stacks.server_args(plan(stack="llamacpp"))
    assert "--gpu-memory-utilization" not in llamacpp
    assert "--mem-fraction-static" not in llamacpp


def test_foreign_flag_in_plan_server_args_is_rejected_before_deploying():
    with pytest.raises(ValueError) as excinfo:
        stacks.server_args(plan(stack="llamacpp",
                                server_args=["--gpu-memory-utilization", "0.90"]))
    message = str(excinfo.value)
    assert "--gpu-memory-utilization" in message
    assert "llama-server" in message


def test_foreign_flag_check_accepts_equals_form():
    with pytest.raises(ValueError):
        stacks.server_args(plan(stack="llamacpp",
                                server_args=["--max-model-len=32768"]))


def test_validate_plan_allows_a_stacks_own_extra_flags():
    stacks.validate_plan(plan(stack="llamacpp", server_args=["-fa", "on"]))
    stacks.validate_plan(plan(stack="vllm", server_args=["--swap-space", "4"]))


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
        assert "sk-vast-abc" not in script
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


def test_llamacpp_offloads_every_layer():
    args = stacks.server_args(plan(stack="llamacpp"))
    assert args[args.index("-ngl") + 1] == "999"


def test_llamacpp_advertises_the_plan_model_over_the_api():
    """verify_endpoint matches plan["model"] against /v1/models; without an alias it fails."""
    args = stacks.server_args(plan(stack="llamacpp", model="vendor/Model-GGUF"))
    assert args[args.index("--alias") + 1] == "vendor/Model-GGUF"


def test_llamacpp_flags_are_rejected_in_a_vllm_plan():
    """The symmetric case: llama.cpp flags reaching vLLM crash it just as hard."""
    for flag in ("-ngl", "-np", "-c", "--hf-file", "--ctx-size"):
        with pytest.raises(ValueError) as excinfo:
            stacks.server_args(plan(stack="vllm", server_args=[flag, "1"]))
        assert flag in str(excinfo.value)


def test_llamacpp_flags_are_rejected_in_an_sglang_plan():
    for flag in ("-ngl", "-np", "--hf-file"):
        with pytest.raises(ValueError):
            stacks.server_args(plan(stack="sglang", server_args=[flag, "1"]))


def test_sglang_flags_are_rejected_in_a_llamacpp_plan():
    for flag in ("--mem-fraction-static", "--context-length", "--model-path", "--tp"):
        with pytest.raises(ValueError):
            stacks.server_args(plan(stack="llamacpp", server_args=[flag, "1"]))


def test_foreign_flag_is_caught_anywhere_in_the_list_not_just_first():
    with pytest.raises(ValueError) as excinfo:
        stacks.server_args(plan(
            stack="llamacpp",
            server_args=["-fa", "on", "--gpu-memory-utilization", "0.90"]))
    assert "--gpu-memory-utilization" in str(excinfo.value)


def test_kv_unified_is_rejected_because_it_breaks_the_context_arithmetic():
    """-c is multiplied by the slot count; a unified buffer is not divided by it."""
    with pytest.raises(ValueError) as excinfo:
        stacks.server_args(plan(stack="llamacpp", server_args=["--kv-unified"]))
    message = str(excinfo.value)
    assert "--kv-unified" in message
    assert "sized" in message


def test_vllm_gets_no_on_the_fly_int8():
    """int8_per_channel_weight_only leaves linear layers at bf16, so a dense model loaded
    at twice its planned size. Only a published int8 checkpoint is served as int8."""
    args = stacks.server_args(plan(stack="vllm", quantization="int8"))
    assert "--quantization" not in args


def test_sglang_omits_quantization_for_int8_rather_than_inventing_a_name():
    args = stacks.server_args(plan(stack="sglang", quantization="int8"))
    assert "--quantization" not in args


def test_awq_and_gptq_keep_their_short_names():
    for quant, expected in (("awq-int4", "awq"), ("gptq-int4", "gptq")):
        args = stacks.server_args(plan(stack="vllm", quantization=quant))
        assert args[args.index("--quantization") + 1] == expected


def test_llamacpp_never_receives_a_quantization_flag():
    """The GGUF file already is the quantization."""
    for quant in ("int8", "fp8", "awq-int4", "gguf-q4_k_m"):
        assert "--quantization" not in stacks.server_args(
            plan(stack="llamacpp", quantization=quant))


def test_mmproj_file_is_passed_as_a_resolvable_url():
    args = stacks.server_args(plan(
        stack="llamacpp", model="vendor/Model-GGUF", mmproj_file="mmproj-F16.gguf"))
    url = args[args.index("--mmproj-url") + 1]
    assert url == "https://huggingface.co/vendor/Model-GGUF/resolve/main/mmproj-F16.gguf"


def test_no_mmproj_wins_over_a_named_projector():
    args = stacks.server_args(plan(
        stack="llamacpp", mmproj_file="mmproj-F16.gguf", no_mmproj=True))
    assert "--no-mmproj" in args
    assert "--mmproj-url" not in args


def test_plan_without_a_model_is_rejected_before_deploying():
    broken = plan()
    del broken["model"]
    with pytest.raises(ValueError) as excinfo:
        stacks.validate_plan(broken)
    assert "model" in str(excinfo.value)


def test_onstart_line_buffers_the_server_when_stdbuf_exists():
    """Block-buffered stderr hid a fatal load error for 22 billed minutes."""
    for stack in stacks.STACKS:
        script = stacks.onstart_script(plan(stack=stack))
        assert "command -v stdbuf" in script
        assert "exec stdbuf -oL -eL " in script


def test_onstart_falls_back_to_the_unbuffered_form_without_stdbuf():
    """stdbuf is coreutils and is not guaranteed in the serving images. Under
    `set -euo pipefail` an unguarded call to a missing binary would fail the whole
    onstart at boot - a deployment problem traded for a diagnosis problem."""
    for stack in stacks.STACKS:
        script = stacks.onstart_script(plan(stack=stack))
        lines = [line for line in script.splitlines() if line.startswith("exec ")]
        assert len(lines) == 1, script          # the guarded one is indented
        guarded = [line for line in script.splitlines()
                   if line.strip().startswith("exec stdbuf ")]
        assert len(guarded) == 1
        # Byte-identical apart from the prefix: one command, two spellings.
        assert guarded[0].strip()[len("exec stdbuf -oL -eL "):] == \
            lines[0][len("exec "):]


def test_onstart_still_tees_to_the_log_file_in_both_branches():
    script = stacks.onstart_script(plan())
    assert script.count("| tee /var/log/onstart.log") == 2


def extended_plan(stack):
    base = plan(stack=stack)
    base["requirements"]["max_context"] = 500_000
    base["context_extension"] = {"native": 262_144, "requested": 500_000,
                                 "factor": 500_000 / 262_144, "rope_theta": 1000000.0}
    return base


def test_each_stack_gets_its_own_extension_spelling_and_no_others():
    """A plan-level list reaches every server verbatim; that is what crash-looped a
    billing GPU in bug 1. These are derived per stack instead."""
    # vLLM gets --hf-overrides, not --rope-scaling: the thin --rope-scaling wrapper was
    # removed in a later vLLM, and IMAGES pins a floating :latest tag, so the launch
    # command has to use the spelling that survives the image moving.
    vllm = stacks.server_args(extended_plan("vllm"))
    assert "--hf-overrides" in vllm
    assert "--rope-scaling" not in vllm
    override = json.loads(vllm[vllm.index("--hf-overrides") + 1])
    rope = override["rope_parameters"]
    assert rope["rope_type"] == "yarn"
    assert rope["original_max_position_embeddings"] == 262144
    # The override replaces the model's whole block, so a missing theta is a lost theta.
    assert rope["rope_theta"] == 1000000.0
    # vLLM checks --max-model-len against this without applying the YaRN factor.
    assert override["max_position_embeddings"] == 500_000
    assert rope["factor"] * 262144 >= 500_000
    assert "--yarn-orig-ctx" not in vllm

    # SGLang has no spelling for it, so it is refused instead of crash-looping.
    with pytest.raises(ValueError):
        stacks.server_args(extended_plan("sglang"))

    llamacpp = stacks.server_args(extended_plan("llamacpp"))
    assert llamacpp[llamacpp.index("--rope-scaling") + 1] == "yarn"
    assert llamacpp[llamacpp.index("--yarn-orig-ctx") + 1] == "262144"
    # Without a scale, llama.cpp caps every slot at the trained length and says nothing.
    assert float(llamacpp[llamacpp.index("--rope-scale") + 1]) >= 500_000 / 262_144


def test_a_plan_without_an_extension_is_byte_identical_to_today():
    for stack in stacks.STACKS:
        args = stacks.server_args(plan(stack=stack))
        assert "--rope-scaling" not in args
        assert "--yarn-orig-ctx" not in args


def test_yarn_orig_ctx_is_foreign_to_the_python_stacks():
    for stack in ("vllm", "sglang"):
        bad = plan(stack=stack)
        bad["server_args"] = ["--yarn-orig-ctx", "262144"]
        with pytest.raises(ValueError) as excinfo:
            stacks.validate_plan(bad)
        assert "--yarn-orig-ctx" in str(excinfo.value)


def test_a_hand_written_rope_scaling_on_an_extended_plan_is_refused():
    """vLLM accepts --rope-scaling, so it is not a foreign flag - but a second copy on a
    plan that already emits one is passed twice, and the server takes the wrong one."""
    for stack in ("vllm", "llamacpp"):
        bad = extended_plan(stack)
        bad["server_args"] = ["--rope-scaling", "linear"]
        with pytest.raises(ValueError) as excinfo:
            stacks.validate_plan(bad)
        assert "context_extension" in str(excinfo.value)


def test_a_hand_written_rope_scaling_without_an_extension_is_still_allowed():
    allowed = plan(stack="vllm")
    allowed["server_args"] = ["--rope-scaling", "linear"]
    stacks.validate_plan(allowed)      # must not raise


def test_a_hand_written_hf_overrides_is_refused_next_to_a_context_extension():
    """The generated --hf-overrides carries the rope config; a second copy is passed to
    vLLM with no error and no way to tell which one won."""
    plan = extended_plan("vllm")
    plan["server_args"] = ["--hf-overrides", '{"rope_scaling": {"factor": 2}}']
    with pytest.raises(ValueError) as excinfo:
        stacks.validate_plan(plan)
    assert "--hf-overrides" in str(excinfo.value)


def test_a_hand_written_rope_scaling_is_still_refused_on_vllm():
    plan = extended_plan("vllm")
    plan["server_args"] = ["--rope-scaling", "{}"]
    with pytest.raises(ValueError):
        stacks.validate_plan(plan)


def test_sglang_is_given_its_key_through_a_config_file():
    """SGLang never reads SGLANG_API_KEY itself; the variable alone left it open."""
    script = stacks.onstart_script(plan(stack="sglang"))
    setup = [line for line in script.splitlines() if "umask 077" in line]
    assert len(setup) == 1
    assert "api-key" in setup[0] and "${SGLANG_API_KEY:?" in setup[0]
    assert script.index(setup[0]) < script.index("sglang.launch_server")
    assert script.count("--config {}".format(stacks.SGLANG_CONFIG_FILE)) == 2
    with pytest.raises(ValueError):
        stacks.validate_plan(plan(stack="sglang", server_args=["--config", "x.yaml"]))


def test_vllm_is_launched_through_its_supported_command():
    """vLLM 0.37 deletes the api_server module, and the image tag floats."""
    script = stacks.onstart_script(plan())
    assert "vllm serve meta-llama/Llama-3.1-8B-Instruct " in script
    assert "api_server" not in script


def test_a_published_quantization_is_left_to_the_checkpoint():
    for stack in ("vllm", "sglang"):
        args = stacks.server_args(plan(stack=stack, checkpoint_quant_method="fp8"))
        assert "--quantization" not in args


def test_a_plan_marked_unlaunchable_is_refused():
    with pytest.raises(ValueError) as excinfo:
        stacks.validate_plan(plan(launch_blocker="not published as awq-int4"))
    assert "not published as awq-int4" in str(excinfo.value)


def test_a_bid_price_is_sent_only_when_there_is_one():
    assert "price" not in stacks.create_body(plan(), "k", None, 60)
    assert stacks.create_body(plan(), "k", None, 60, bid_price=0.25)["price"] == 0.25


def test_rope_scaling_is_foreign_to_sglang():
    with pytest.raises(ValueError):
        stacks.validate_plan(plan(stack="sglang", server_args=["--rope-scaling", "{}"]))
