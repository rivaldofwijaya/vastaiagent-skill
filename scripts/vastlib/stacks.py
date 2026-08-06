"""Serving-stack images, launch arguments, and the vast.ai create payload.

All three stacks expose an OpenAI-compatible HTTP API, so the connect recipes are
uniform. Authentication is always on: there is no unauthenticated mode.
"""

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

CONTAINER_PORT = 8000


def image_for(stack):
    if stack not in IMAGES:
        raise ValueError(
            "unknown stack {!r}; supported: {}".format(stack, ", ".join(STACKS))
        )
    return IMAGES[stack]


def server_args(plan):
    stack = plan.get("stack", "vllm")
    if stack not in IMAGES:
        raise ValueError("unknown stack {!r}".format(stack))
    requirements = plan.get("requirements", {})
    context = str(int(requirements.get("max_context", 8192)))
    concurrency = str(int(requirements.get("concurrency", 4)))
    tp = str(int(plan.get("gpu", {}).get("tensor_parallel", 1)))
    quant = plan.get("quantization", "bf16")
    model = plan["model"]

    if stack == "vllm":
        args = [
            "--model", model,
            "--served-model-name", model,
            "--host", "0.0.0.0",
            "--port", str(CONTAINER_PORT),
            "--max-model-len", context,
            "--tensor-parallel-size", tp,
            "--max-num-seqs", str(max(int(concurrency) * 2, 8)),
            "--enable-prefix-caching",
        ]
        if quant in ("fp8", "awq-int4", "gptq-int4", "int8"):
            args += ["--quantization", {"awq-int4": "awq", "gptq-int4": "gptq"}.get(quant, quant)]
    elif stack == "sglang":
        args = [
            "--model-path", model,
            "--host", "0.0.0.0",
            "--port", str(CONTAINER_PORT),
            "--context-length", context,
            "--tp", tp,
        ]
        if quant in ("fp8", "awq-int4", "gptq-int4"):
            args += ["--quantization", {"awq-int4": "awq", "gptq-int4": "gptq"}.get(quant, quant)]
    else:
        args = [
            "-hf", model,
            "--host", "0.0.0.0",
            "--port", str(CONTAINER_PORT),
            "-c", context,
            "-np", concurrency,
            "-ngl", "999",
        ]

    return args + list(plan.get("server_args", []))


def env_flags(plan, api_key, hf_token=None):
    """vast.ai's `env` field takes Docker flags as a single string, not a dict."""
    stack = plan.get("stack", "vllm")
    parts = [
        "-p {}:{}".format(CONTAINER_PORT, CONTAINER_PORT),
        "-e {}={}".format(API_KEY_ENV_VAR[stack], api_key),
    ]
    if hf_token:
        parts.append("-e HF_TOKEN={}".format(hf_token))
    parts.append("-e HF_HUB_ENABLE_HF_TRANSFER=1")
    return " ".join(parts)


def onstart_script(plan, api_key):
    stack = plan.get("stack", "vllm")
    args = " ".join(server_args(plan))
    if stack == "vllm":
        command = "python3 -m vllm.entrypoints.openai.api_server {} --api-key {}".format(
            args, api_key
        )
    elif stack == "sglang":
        command = "python3 -m sglang.launch_server {} --api-key {}".format(args, api_key)
    else:
        command = "/app/llama-server {} --api-key {}".format(args, api_key)
    return "\n".join([
        "#!/bin/bash",
        "set -euo pipefail",
        "exec {} 2>&1 | tee /var/log/onstart.log".format(command),
    ])


def create_body(plan, api_key, hf_token, disk_gb):
    return {
        "client_id": "me",
        "image": image_for(plan.get("stack", "vllm")),
        "disk": int(disk_gb),
        "runtype": "ssh",
        "env": env_flags(plan, api_key, hf_token),
        "onstart": onstart_script(plan, api_key),
    }


def select_stack(workload):
    """Choose a serving stack from workload shape. See references/stack-selection.md."""
    quant = workload.get("quantization", "bf16")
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
