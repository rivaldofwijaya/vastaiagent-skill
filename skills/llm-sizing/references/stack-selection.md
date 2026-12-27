# Choosing a serving stack

| Stack | Image | Choose when |
|---|---|---|
| vLLM | `vllm/vllm-openai:latest` | Default. Best throughput and the widest model coverage. |
| SGLang | `lmsysorg/sglang:latest` | High concurrency with heavy prefix reuse — agent and coding workloads that resend a large shared prompt. |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda` | GGUF weights, small or cheap GPUs, budget floor, or CPU offload. |

All three expose an OpenAI-compatible HTTP API, so the connect recipes are identical
regardless of choice.

## Decision rules

1. **GGUF weights → llama.cpp.** It is the native format; nothing else runs it well.
2. **Concurrency >= 16 AND prompt:completion ratio >= 8 → SGLang.** RadixAttention's prefix
   reuse is the dominant effect at that shape; it can multiply effective throughput when many
   requests share a long system prompt.
3. **Everything else → vLLM.** Prefix caching (`--enable-prefix-caching`) recovers much of
   SGLang's advantage at moderate concurrency, and vLLM supports more architectures.

## Things that decide it in practice

- **Architecture support.** A brand-new model architecture usually lands in vLLM first. If
  vLLM does not support it, no amount of throughput analysis matters.
- **Quantization format.** AWQ and GPTQ are best supported in vLLM, from a checkpoint already
  in that format. fp8 is supported in both vLLM and SGLang on Ada/Hopper/Blackwell.
- **Context extension.** vLLM and llama.cpp only. The script never picks SGLang for one.
- **Startup time.** llama.cpp starts in seconds; vLLM and SGLang spend minutes on weight
  download and CUDA graph capture. For a short experiment on a small model, that matters.
- **Memory ceiling.** vLLM's `--gpu-memory-utilization` is set to 0.90 (SGLang's equivalent is
  `--mem-fraction-static`; llama.cpp has none). Lower it to 0.85
  when the card is shared or the model is close to the limit.
