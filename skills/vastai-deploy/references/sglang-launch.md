# SGLang launch arguments

Image: `lmsysorg/sglang:latest`. Entrypoint: `python3 -m sglang.launch_server`.

These are the arguments assembled by `scripts/vastlib/stacks.py` for an SGLang plan:

| Argument | Purpose |
|---|---|
| `--model-path <repo-id>` | Hugging Face repo to serve; note: not `--model` |
| `--host 0.0.0.0 --port 8000` | bind inside the container |
| `--context-length <n>` | context from the plan; note: not `--max-model-len` |
| `--tensor-parallel-size <n>` | tensor parallel size; spelled in full because `--tp` resolves only through argparse prefix matching |
| `--quantization fp8\|awq\|gptq` | emitted for the matching fp8, awq-int4, or gptq-int4 plan |
| `--mem-fraction-static 0.90` | memory headroom; SGLang's spelling of vLLM's `--gpu-memory-utilization` |

`--context-length` is per sequence, matching the plan's `max_context` exactly.

Authentication is not a server argument in the shipped builder. The create payload passes the
generated key through `-e SGLANG_API_KEY=...` in the Docker `env` string. The current builder
does not add `--api-key` or `--schedule-policy`; do not report those as flags that this
deployment path sets.

RadixAttention can provide automatic prefix reuse across requests. The sizing and launch
builders do not select a scheduling policy; any extra server arguments must be supplied in the
plan and validated against the selected image first.

Memory-headroom tuning is derived per stack by `stacks.py`, not stored in the plan: a plan
level list is appended verbatim to whichever server the plan names, so a vLLM-only flag placed
there would reach SGLang too. `stacks.validate_plan()` rejects a plan whose `server_args`
carry `--gpu-memory-utilization` or `--max-model-len` for this reason.
