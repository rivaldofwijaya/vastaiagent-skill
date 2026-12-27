# llama.cpp server launch arguments

Image: `ghcr.io/ggml-org/llama.cpp:server-cuda`. Entrypoint: `/app/llama-server`.

These are the arguments assembled by `scripts/vastlib/stacks.py` for a llama.cpp plan:

| Argument | Purpose |
|---|---|
| `-hf <repo-id>` | pull GGUF directly from Hugging Face; taken from the plan's `model` |
| `--alias <repo-id>` | name the model reports over the API, so `verify_endpoint.py` can match it |
| `--host 0.0.0.0 --port 8000` | bind inside the container |
| `-c <n>` | **total** KV context, computed as `max_context x concurrency` — see below |
| `-np <n>` | parallel slots, from the plan's `concurrency` |
| `-ngl 999` | offload all layers to GPU; lower it with an additional server argument to split work with CPU RAM |
| `--hf-file <name>` | emitted only when the plan sets `hf_file` |
| `--mmproj-url <url>` | emitted only when the plan sets `mmproj_file` |
| `--no-mmproj` | emitted only when the plan sets `no_mmproj`; wins over `mmproj_file` |
| `--rope-scaling yarn --rope-scale <factor> --yarn-orig-ctx <n>` | emitted only for a `context_extension` plan. Without the scale, llama.cpp caps every slot at the trained length |

## `-c` is total, not per slot

`-c` is the whole KV context, split evenly across the `-np` slots: llama.cpp computes
`n_ctx_seq = n_ctx / n_seq_max` whenever the KV buffer is not unified. The server defaults
`-np` to `-1` ("auto") and only that auto value turns unification on, so any explicit `-np N`
leaves the division in force — which is every command this builder emits. A plan's
`max_context` is **per sequence** for every stack in this bundle, so the builder multiplies by
the slot count. Passing the per-sequence figure straight through would silently give each slot
`max_context / concurrency` — no error, no warning, just requests truncating at a quarter of
the length that was sized and priced.

`--kv-unified` in `server_args` would restore a shared buffer and make that multiplication
wrong in the other direction, so `stacks.validate_plan()` rejects it.

## Selecting a file from a multi-quant repository

`-hf <repo>` alone resolves to `Q4_K_M`, or to whatever file comes first if that quant is
absent. GGUF repositories routinely ship several quantizations, and sometimes two different
models at the same quant. Set the plan's `hf_file` (`size_model.py --hf-file <name>`) to name
the exact file. `--hf-file` overrides the quant implied by `-hf`.

Multimodal projectors are downloaded automatically when the repository has one, and
`--no-mmproj` opts out. There is no "pick this projector from the `-hf` repo" flag, so when a
repository ships more than one, set the plan's `mmproj_file` (`size_model.py --mmproj-file
<name>`) and the builder names it by URL through `--mmproj-url`. Without that, llama.cpp's
automatic pick chooses for you.

## GGUF repositories often have no geometry

Many GGUF conversions carry no `config.json`, or a stub. `size_model.py` then reads the
`base_model` the model card names, sizes against that repository, and records the two roles
separately in the plan: `geometry_model` is what was measured, `model` is what gets served. Only
`model` reaches `-hf`. If the card names no base model, size against the base repository
explicitly with `--model <base-repo> --serve-model <gguf-repo>` — the sizing report then warns
that its architecture figures come from a different repository than the one being launched.
The served repository is checked to exist and to suit the stack; whether it is really a
conversion of the same model is not.

Because only llama.cpp can load GGUF, sizing forces `--stack llamacpp` for a GGUF plan, and
refuses outright if `--stack vllm` or `--stack sglang` was asked for explicitly.

## Authentication and extra arguments

Authentication is not a server argument in the shipped builder. The create payload passes the
generated key through `-e LLAMA_API_KEY=...` in the Docker `env` string, which llama.cpp reads
as `--api-key`.

The builder emits `-hf` rather than `-m`, and it does not add `-fa`. The OpenAI-compatible API
lives at `/v1`, so the connect recipes are unchanged.

`server_args` in a plan is for operator extras and is appended verbatim after the generated
arguments. Memory-headroom tuning is **not** stored there: it is spelled differently by each
server, so `stacks.py` derives it per stack. llama.cpp gets none — it allocates what `-c` and
`-ngl` imply. `stacks.validate_plan()` rejects a plan whose `server_args` carry another
stack's flags, because `llama-server` exits on an unrecognised argument and the container
would crash-loop while the instance bills.
