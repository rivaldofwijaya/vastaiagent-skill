"""Serving-stack images, launch arguments, and the vast.ai create payload.

All three stacks expose an OpenAI-compatible HTTP API, so the connect recipes are
uniform. Authentication is always on: there is no unauthenticated mode. verify_endpoint.py
checks that from outside, because a server that ignores its key still answers correctly.
"""

import json
import math
import shlex
import urllib.parse


STACKS = ("vllm", "sglang", "llamacpp")

IMAGES = {
    "vllm": "vllm/vllm-openai:latest",
    "sglang": "lmsysorg/sglang:latest",
    "llamacpp": "ghcr.io/ggml-org/llama.cpp:server-cuda",
}

API_KEY_ENV_VAR = {
    "vllm": "VLLM_API_KEY",
    "sglang": "SGLANG_API_KEY",
    "llamacpp": "LLAMA_API_KEY",
}

# vLLM and llama.cpp read their key variable themselves. SGLang does not: it takes a key
# only as --api-key or from a --config file, and with neither it serves everyone. The
# onstart script writes the variable into this file, which keeps the key off the command line.
SGLANG_CONFIG_FILE = "/root/sglang-auth.yaml"

CONTAINER_PORT = 8000

# Plan quantization -> the name each server actually accepts. A plan quant absent from a
# map gets no --quantization flag at all, which lets the server read the checkpoint's own
# quantization config. vLLM validates this value against a fixed list and exits if it does
# not match, so a plausible-looking name that is not on the list is a boot crash. int8 is
# absent on purpose: vLLM's only on-the-fly spelling, int8_per_channel_weight_only, leaves
# linear layers unquantized, so a dense model loads at twice the size it was planned at.
VLLM_QUANTIZATION = {
    "fp8": "fp8",
    "awq-int4": "awq",
    "gptq-int4": "gptq",
}
SGLANG_QUANTIZATION = {
    "fp8": "fp8",
    "awq-int4": "awq",
    "gptq-int4": "gptq",
}

ENTRYPOINT_NAME = {
    "vllm": "vllm serve",
    "sglang": "sglang.launch_server",
    "llamacpp": "llama-server",
}

# Memory-headroom tuning, spelled the way each server spells it. This is derived per stack
# rather than stored in the plan: a plan-level list is appended verbatim to every stack, so
# a vLLM-only flag placed there reaches llama-server too and crash-loops the container on a
# billing GPU. llama.cpp has no equivalent knob - it allocates what -c and -ngl imply.
TUNING_ARGS = {
    "vllm": ("--gpu-memory-utilization", "0.90"),
    "sglang": ("--mem-fraction-static", "0.90"),
    "llamacpp": (),
}

# Flags that belong to a different server in this bundle. All three exit on an unrecognised
# argument, so an extra flag in a plan's server_args is a boot crash that bills until it is
# noticed. Only flags confirmed absent from the receiving server are listed; the check is a
# guard against known cross-stack mistakes, not a whitelist of every valid argument.
_LLAMACPP_ONLY = (
    "-hf", "-hfr", "--hf-repo", "-hff", "--hf-file", "-ngl", "--n-gpu-layers",
    "--gpu-layers", "-np", "--parallel", "-c", "--ctx-size", "--no-mmproj", "-a", "--alias",
    "--yarn-orig-ctx",
)
FOREIGN_FLAGS = {
    "vllm": frozenset(
        _LLAMACPP_ONLY + ("--mem-fraction-static", "--context-length", "--model-path")
    ),
    "sglang": frozenset(
        _LLAMACPP_ONLY + ("--gpu-memory-utilization", "--max-model-len", "--rope-scaling")
    ),
    "llamacpp": frozenset((
        "--gpu-memory-utilization", "--max-model-len", "--tensor-parallel-size",
        "--max-num-seqs", "--enable-prefix-caching", "--served-model-name",
        "--mem-fraction-static", "--context-length", "--model-path", "--tp",
        "--quantization",
    )),
}

# How each stack spells rope scaling, for the duplicate-emission check in validate_plan.
# vLLM accepts both spellings on the releases that still have --rope-scaling, so both
# have to be caught: passing one by hand next to the generated --hf-overrides hands the
# server two rope configurations with no error and no way to tell which one won.
_ROPE_FLAGS = {
    "vllm": ("--hf-overrides", "--rope-scaling"),
    "llamacpp": ("--rope-scaling", "--rope-scale"),
}

# Flags a server does accept, but which invalidate an assumption this builder made. The
# value is the reason shown to the operator.
INCOMPATIBLE_FLAGS = {
    "llamacpp": {
        flag: "-c is emitted as max_context x concurrency because llama.cpp divides it "
              "across the -np slots. A unified KV buffer is not divided, so this flag "
              "would make every slot {concurrency}x larger than the plan was sized for."
        for flag in ("-kvu", "--kv-unified")
    },
    "sglang": {
        "--config": "SGLang takes one --config file, and the launch command already uses it "
                    "to turn authentication on. Pass the setting as its own flag instead."
    },
}


def memory_fraction(stack):
    """Share of the card the server will use for weights, KV cache and activations.

    Read from the launch flag itself, so sizing cannot promise memory the server was told
    not to touch.
    """
    tuning = TUNING_ARGS.get(stack, ())
    return float(tuning[1]) if tuning else 1.0


def image_for(stack):
    if stack not in IMAGES:
        raise ValueError(
            "unknown stack {!r}; supported: {}".format(stack, ", ".join(STACKS))
        )
    return IMAGES[stack]


HF_RESOLVE_URL = "https://huggingface.co/{}/resolve/main/{}"


def mmproj_url(repo_id, filename):
    """Direct download URL for one file in a Hugging Face repository."""
    return HF_RESOLVE_URL.format(
        urllib.parse.quote(str(repo_id), safe="/"),
        urllib.parse.quote(str(filename), safe="/"),
    )


def context_extension_args(plan, stack):
    """RoPE/YaRN arguments for one stack, derived from plan["context_extension"].

    Derived rather than stored, for the reason TUNING_ARGS exists: server_args is appended
    verbatim to every stack, so a vLLM-only flag placed there boots llama-server into an
    unrecognised argument and a crash loop on a billing GPU.

    vLLM is given --hf-overrides rather than --rope-scaling, which later releases removed.
    The override replaces the model's whole rope_parameters block, so rope_theta has to be
    in it, and max_position_embeddings has to be raised with it because vLLM does not apply
    a YaRN factor to that value when it checks --max-model-len.

    llama.cpp needs --rope-scale as well as the method: without it nothing is scaled and
    every slot is silently capped at the trained length. validate_plan refuses SGLang.
    """
    extension = plan.get("context_extension")
    if not extension:
        return []
    native = int(extension["native"])
    # Rounded up: a factor rounded down derives a maximum just short of the requested
    # context, which the server then refuses.
    factor = math.ceil(float(extension["factor"]) * 10000) / 10000
    if stack == "llamacpp":
        return ["--rope-scaling", "yarn", "--rope-scale", str(factor),
                "--yarn-orig-ctx", str(native)]
    return ["--hf-overrides", json.dumps({
        "max_position_embeddings": int(extension["requested"]),
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": native,
            "rope_theta": extension["rope_theta"],
        },
    })]


def validate_plan(plan):
    """Reject a plan whose extra server_args would not survive contact with the server.

    Raised before anything is created. The alternative is discovering it from a
    crash-looping container on an instance that is already billing.
    """
    stack = plan.get("stack", "vllm")
    if stack not in IMAGES:
        raise ValueError(
            "unknown stack {!r}; supported: {}".format(stack, ", ".join(STACKS))
        )
    if "model" not in plan:
        raise ValueError("plan has no `model`: there is nothing to serve.")
    if plan.get("launch_blocker"):
        raise ValueError("this plan cannot be launched: {}".format(plan["launch_blocker"]))
    extension = plan.get("context_extension")
    if extension and stack == "sglang":
        raise ValueError(
            "context extension is not supported on sglang: it has no --rope-scaling "
            "argument and would exit at boot. Re-run size_model.py with --stack vllm.")
    if extension and stack == "vllm" and not extension.get("rope_theta"):
        raise ValueError(
            "plan context_extension has no rope_theta, and vLLM would load the model "
            "without one. Re-run size_model.py to regenerate the plan.")
    foreign = FOREIGN_FLAGS.get(stack, frozenset())
    incompatible = INCOMPATIBLE_FLAGS.get(stack, {})
    concurrency = int(plan.get("requirements", {}).get("concurrency", 4))
    for arg in plan.get("server_args") or []:
        flag = str(arg).split("=", 1)[0]
        if flag in foreign:
            raise ValueError(
                "plan server_args contain {!r}, which is not a {} argument. {} exits on an "
                "unrecognised flag, so this would crash the container on boot while the "
                "instance bills. Edit server_args in the plan JSON, or re-run "
                "size_model.py to regenerate it.".format(
                    flag, stack, ENTRYPOINT_NAME[stack])
            )
        if flag in incompatible:
            raise ValueError(
                "plan server_args contain {!r}, which conflicts with the generated launch "
                "command: {}".format(
                    flag, incompatible[flag].format(concurrency=concurrency))
            )
        if (flag in _ROPE_FLAGS.get(stack, ("--rope-scaling",))
                and plan.get("context_extension")):
            # Not a foreign flag - vLLM and llama.cpp both accept some spelling of it. But
            # this plan's context_extension block already emits one, and a second copy is
            # passed to the server twice with no error and no way to tell which one won.
            raise ValueError(
                "plan server_args contain {!r}, but this plan has a context_extension "
                "block, so the launch command already emits rope scaling for it. Remove "
                "the hand-written flag, or remove context_extension from the plan and "
                "take full responsibility for the scaling arguments.".format(flag)
            )
    return plan


def server_args(plan):
    validate_plan(plan)
    stack = plan.get("stack", "vllm")
    requirements = plan.get("requirements", {})
    # max_context is PER SEQUENCE in every plan. Each stack spells that differently and
    # llama.cpp does not take it per sequence at all - see the llamacpp branch below.
    context_per_sequence = int(requirements.get("max_context", 8192))
    context = str(context_per_sequence)
    concurrency = str(int(requirements.get("concurrency", 4)))
    tp = str(int(plan.get("gpu", {}).get("tensor_parallel", 1)))
    quant = plan.get("quantization", "bf16")
    # A pre-quantized checkpoint declares its own method, and both servers exit when
    # --quantization names a different one, so it is left to speak for itself.
    published_quantized = bool(plan.get("checkpoint_quant_method"))
    # The artifact that gets served. plan["geometry_model"] is where the sizing geometry
    # was read from, which for a GGUF deployment is a different repository entirely.
    model = plan["model"]

    if stack == "vllm":
        args = [
            # `vllm serve` takes the model as its positional argument.
            model,
            "--served-model-name", model,
            "--host", "0.0.0.0",
            "--port", str(CONTAINER_PORT),
            "--max-model-len", context,
            "--tensor-parallel-size", tp,
            "--max-num-seqs", str(max(int(concurrency) * 2, 8)),
            "--enable-prefix-caching",
        ]
        if quant in VLLM_QUANTIZATION and not published_quantized:
            args += ["--quantization", VLLM_QUANTIZATION[quant]]
    elif stack == "sglang":
        args = [
            "--model-path", model,
            "--host", "0.0.0.0",
            "--port", str(CONTAINER_PORT),
            "--context-length", context,
            # Spelled in full: "--tp" only works through argparse prefix matching, and one
            # more "--tp..." option upstream would make it ambiguous and fail at boot.
            "--tensor-parallel-size", tp,
        ]
        if quant in SGLANG_QUANTIZATION and not published_quantized:
            args += ["--quantization", SGLANG_QUANTIZATION[quant]]
    else:
        # llama.cpp's -c is the TOTAL KV context, split evenly across the -np slots:
        # llama_context computes n_ctx_seq = n_ctx / n_seq_max whenever the KV buffer is
        # not unified. The server defaults -np to -1 ("auto"), and only that auto value
        # turns unification on; any explicit -np N leaves it off, so the division applies
        # to every command this builder emits. Passing a per-sequence figure straight
        # through would silently give each slot max_context / concurrency, with no error
        # and no sign of it until requests truncate. Note --kv-unified in server_args
        # would restore unification and make this multiplication wrong.
        args = [
            "-hf", model,
            "--alias", model,
            "--host", "0.0.0.0",
            "--port", str(CONTAINER_PORT),
            "-c", str(context_per_sequence * int(concurrency)),
            "-np", concurrency,
            "-ngl", "999",
        ]
        hf_file = plan.get("hf_file")
        if hf_file:
            # A multi-quant GGUF repository holds several servable files; -hf alone
            # resolves to Q4_K_M or, failing that, whatever file happens to come first.
            args += ["--hf-file", str(hf_file)]
        mmproj_file = plan.get("mmproj_file")
        if plan.get("no_mmproj"):
            # -hf pulls a repository's mmproj projector automatically when one exists.
            args += ["--no-mmproj"]
        elif mmproj_file:
            # There is no "pick this projector from the -hf repo" flag, so name it by URL.
            # Needed whenever a repository ships more than one, since the automatic pick
            # would otherwise choose for us.
            args += ["--mmproj-url", mmproj_url(model, mmproj_file)]

    return (args + context_extension_args(plan, stack) + list(TUNING_ARGS[stack])
            + list(plan.get("server_args", [])))


def env_flags(plan, api_key, hf_token=None):
    """vast.ai's `env` field takes Docker flags as a single string, not a dict."""
    stack = plan.get("stack", "vllm")
    parts = [
        "-p {}:{}".format(CONTAINER_PORT, CONTAINER_PORT),
        "-e {}={}".format(API_KEY_ENV_VAR[stack], shlex.quote(api_key)),
    ]
    if hf_token:
        parts.append("-e HF_TOKEN={}".format(shlex.quote(hf_token)))
    parts.append("-e HF_HUB_ENABLE_HF_TRANSFER=1")
    return " ".join(parts)


def onstart_script(plan):
    stack = plan.get("stack", "vllm")
    args = " ".join(shlex.quote(arg) for arg in server_args(plan))
    setup = []
    if stack == "vllm":
        command = "vllm serve {}".format(args)
    elif stack == "sglang":
        command = "python3 -m sglang.launch_server --config {} {}".format(
            SGLANG_CONFIG_FILE, args)
        # `:?` plus `set -e` stops the boot if the variable is missing: no server is
        # better than an open one.
        setup = ["(umask 077; printf 'api-key: \"%s\"\\n' "
                 "\"${{{}:?no endpoint key}}\" > {})".format(
                     API_KEY_ENV_VAR["sglang"], SGLANG_CONFIG_FILE)]
    else:
        command = "/app/llama-server {}".format(args)
    return "\n".join([
        "#!/bin/bash",
        "set -euo pipefail",
    ] + setup + [
        # Piping to tee makes stdout a pipe, so libc switches from line buffering to
        # 4 KB block buffering and a fatal startup error sits invisible in the buffer
        # until the process exits. stdbuf restores line buffering - but it is
        # coreutils and is not guaranteed present in the vLLM, SGLang, or llama.cpp
        # images, and under `set -euo pipefail` an unguarded call to a missing binary
        # would fail the whole onstart at boot. The guard degrades to exactly the old
        # behaviour. `exec` inside the `if` replaces the shell, so control never
        # reaches the second exec and no `else` is needed.
        "if command -v stdbuf >/dev/null 2>&1; then",
        "  exec stdbuf -oL -eL {} 2>&1 | tee /var/log/onstart.log".format(command),
        "fi",
        "exec {} 2>&1 | tee /var/log/onstart.log".format(command),
    ])


def create_body(plan, api_key, hf_token, disk_gb, bid_price=None):
    """The create request. `bid_price` ($/hr) is what makes the rental interruptible:
    without it vast.ai rents the offer on demand, whichever search found it."""
    body = {
        "client_id": "me",
        "image": image_for(plan.get("stack", "vllm")),
        "disk": int(disk_gb),
        "runtype": "ssh",
        "env": env_flags(plan, api_key, hf_token),
        "onstart": onstart_script(plan),
    }
    if bid_price is not None:
        body["price"] = bid_price
    return body


def select_stack(workload):
    """Choose a serving stack from workload shape. See references/stack-selection.md."""
    quant = workload.get("quantization") or "bf16"
    concurrency = int(workload.get("concurrency", 4))
    ratio = float(workload.get("prompt_completion_ratio", 3))

    if quant.startswith("gguf"):
        return {
            "stack": "llamacpp",
            "reason": "GGUF weights are llama.cpp's native format; it also runs on the "
                      "cheapest small-VRAM cards.",
        }
    if concurrency >= 16 and ratio >= 8:
        return {
            "stack": "sglang",
            "reason": "High concurrency with long prompts and short completions - "
                      "SGLang's RadixAttention prefix reuse dominates this shape.",
        }
    return {
        "stack": "vllm",
        "reason": "Default: best throughput and the widest model coverage.",
    }
