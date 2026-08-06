# llama.cpp server launch arguments

Image: `ghcr.io/ggml-org/llama.cpp:server-cuda`. Entrypoint: `/app/llama-server`.

These are the arguments assembled by `scripts/vastlib/stacks.py` for a llama.cpp plan:

| Argument | Purpose |
|---|---|
| `-hf <repo-id>` | pull GGUF directly from Hugging Face |
| `--host 0.0.0.0 --port 8000` | bind inside the container |
| `-c <n>` | context size; the plan's total context is shared across slots |
| `-np <n>` | parallel slots; context per slot is approximately `-c / -np` |
| `-ngl 999` | offload all layers to GPU; lower it with an additional server argument to split work with CPU RAM |

Authentication is not a server argument in the shipped builder. The create payload passes the
generated key through `-e LLAMA_API_KEY=...` in the Docker `env` string.

The builder emits `-hf` rather than `-m`, and it does not add `-fa`. The OpenAI-compatible API
lives at `/v1`, so the connect recipes are unchanged. The server arguments in a plan are
appended verbatim after these generated arguments; validate any extra flag against the image
before deploying.

The current `size_model.py` plan builder places `--gpu-memory-utilization 0.90` in
`server_args` for every stack, and `stacks.py` appends that list verbatim. It is not a
llama.cpp flag; inspect a llama.cpp plan before deploying it.
