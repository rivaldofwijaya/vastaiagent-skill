# vLLM launch arguments

Image: `vllm/vllm-openai:latest`. Entrypoint: `vllm serve`.

These are the arguments assembled by `scripts/vastlib/stacks.py` for a vLLM plan:

| Argument | Purpose |
|---|---|
| `<repo-id>` (positional, first) | Hugging Face repo to serve |
| `--served-model-name <name>` | what clients pass as `model`; the generated plan uses the repo id |
| `--host 0.0.0.0 --port 8000` | bind all interfaces inside the container |
| `--max-model-len <n>` | context window from the plan; the dominant KV-cache lever |
| `--tensor-parallel-size <n>` | tensor parallel size from the plan; both head counts must divide evenly |
| `--max-num-seqs <n>` | generated as `max(2 * concurrency, 8)` |
| `--enable-prefix-caching` | enabled by the generated plan for shared prompts |
| `--quantization fp8\|awq\|gptq` | emitted for the matching fp8, awq-int4, or gptq-int4 plan; omitted for a checkpoint that is already quantized |
| `--gpu-memory-utilization 0.90` | derived per stack by `stacks.py`; append a lower value in the plan's `server_args` if startup OOMs |
| `--hf-overrides <json>` | emitted only for a `context_extension` plan: YaRN `rope_parameters` with the model's own `rope_theta`, and a raised `max_position_embeddings` |

vLLM validates `--quantization` against a fixed list of method names and exits if the value is
not on it. Only `fp8` is applied while loading. There is no usable on-the-fly int8
(`int8_per_channel_weight_only` leaves linear layers unquantized), and `awq` and `gptq` need a
checkpoint already in that format, so a plan asking for one of those on any other repository is
marked not deployable.

`--max-model-len` and `--gpu-memory-utilization` are both vLLM spellings. They are derived
from the plan rather than stored in it, because a plan's `server_args` list is appended
verbatim to whichever server the plan names — SGLang and llama.cpp both exit on an
unrecognised flag. `stacks.validate_plan()` rejects a plan carrying another stack's flags.

Authentication is not a server argument in the shipped builder. The create payload passes the
generated key through `-e VLLM_API_KEY=...` in the Docker `env` string. Do not add an
unauthenticated launch. The key covers the API paths (`/v1` and a few others), not every route
vLLM serves, which is one more reason to offer the tunnel.

The builder does not add `--dtype auto`; it leaves the checkpoint dtype to the image unless a
user-supplied plan adds a server argument explicitly.

Notes:

- `--quantization fp8` requires a GPU that the sizing catalog marks as fp8-capable. On Ampere
  the sizing path will not propose an fp8 configuration.
- `--max-model-len` is the plan's requested context. A value above the model's supported
  maximum can be rejected by the server at startup.
- Startup order is image pull, weight download, and CUDA graph capture. `/v1/models` answers
  only after the server is ready; the wait is normal, not a hang.
