# SGLang launch arguments

Image: `lmsysorg/sglang:latest`. Entrypoint: `python3 -m sglang.launch_server`.

These are the arguments assembled by `scripts/vastlib/stacks.py` for an SGLang plan:

| Argument | Purpose |
|---|---|
| `--model-path <repo-id>` | Hugging Face repo to serve; note: not `--model` |
| `--host 0.0.0.0 --port 8000` | bind inside the container |
| `--context-length <n>` | context from the plan; note: not `--max-model-len` |
| `--tp <n>` | tensor parallel size |
| `--quantization fp8\|awq\|gptq` | emitted for the matching fp8, awq-int4, or gptq-int4 plan |

Authentication is not a server argument in the shipped builder. The create payload passes the
generated key through `-e SGLANG_API_KEY=...` in the Docker `env` string. The current builder
does not add `--api-key`, `--mem-fraction-static`, or `--schedule-policy`; do not report those
as flags that this deployment path sets.

RadixAttention can provide automatic prefix reuse across requests. The sizing and launch
builders do not select a scheduling policy; any extra server arguments must be supplied in the
plan and validated against the selected image first.

The current `size_model.py` plan builder places `--gpu-memory-utilization 0.90` in
`server_args` for every stack, and `stacks.py` appends that list verbatim. It is a vLLM-style
flag, not the SGLang `--mem-fraction-static` equivalent; inspect a non-vLLM plan before
deploying it.
