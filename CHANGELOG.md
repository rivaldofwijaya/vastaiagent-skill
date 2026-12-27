# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- **SGLang deployments were served with no authentication.** The bundle passed the key as
  `SGLANG_API_KEY`, which SGLang never reads. The onstart script now writes it into a private
  config file and starts the server with `--config`. SGLang is picked automatically at
  concurrency 16 and above, so **check any SGLang instance that is still running** and
  redeploy it.
- `verify_endpoint.py` sends one request with a wrong key and fails when it is answered.
  Every earlier check sent the right key, which an open server accepts too.

### Fixed

- **An interruptible plan was rented on demand.** vast.ai decides by the `price` in the create
  request, not by the search, and none was sent. Offers for such a plan are now ranked at
  their `min_bid`, and that bid, or the new `--bid-price`, is quoted, sent, and recorded. A
  plan and a cached offer of different rental types are refused.
- **The offer search excluded the card it was made for.** The floor was the nominal size, and
  most cards report less: 24564 MiB for an RTX 4090. The catalog now carries the reported
  size, and the fit and the search both use it. `gpu.min_vram_gb` is therefore fractional.
- A configuration must fit the 0.90 of the card that vLLM and SGLang are launched with. It
  could previously use all of it, which left less KV cache than the plan promised.
- fp8 and int8 plans counted the KV cache at one byte. No launch command sets a KV dtype, so
  it stays at two.
- Parameter counts and checkpoint sizes come from the Hugging Face metadata first.
  gpt-oss-120b was sized at 3B parameters and DeepSeek-V3 at twice its size. The geometry
  estimate is refused for mixture-of-experts models, which it cannot describe.
- A checkpoint that is already quantized is sized at its published bytes and launched without
  `--quantization`, whatever `--quant` says.
- `int8`, `awq-int4` and `gptq-int4` on a repository not published that way are still sized,
  but the plan is marked not deployable and `deploy.py` refuses it. vLLM's on-the-fly int8
  left linear layers unquantized, and neither server can apply AWQ or GPTQ while loading.
- A GGUF repository that ships a `config.json` is recognised by its files. It used to be
  planned onto vLLM at bf16. GGUF weight memory is the size of the file that gets loaded,
  shards included; the quantization defaults to `gguf-q4_k_m`, whose width is corrected from
  0.55 to 0.62 bytes per parameter; and an `--hf-file` that does not exist is refused.
- Gated repositories are recognised from the `gated` field. Their metadata answers 200 to
  anyone, so the check for a missing `HF_TOKEN` never fired.
- A reply made up entirely of reasoning tokens no longer fails verification.
- Context extension now emits arguments that take effect on vLLM and llama.cpp. vLLM was given a RoPE override without
  `rope_theta` and without a raised maximum; llama.cpp was given no `--rope-scale`, so it
  capped every slot at the trained length. SGLang has no such argument and is refused.
- vLLM is started with `vllm serve`; the module used before is removed in vLLM 0.37.
- `deploy.py --label` may differ from the plan's label. The offers cache was looked up under
  the deployment's label, so the documented `--force` command could not work.
- `--json` leaves only JSON on stdout in `size_model.py` and `find_offers.py`.
- An outbid instance is described as stopped and still billing for storage, not as destroyed,
  and `status.py` warns about stopped instances.
- **Pre-quantized checkpoints were counted at half their parameters (or a quarter).**
  `config.json` reports `torch_dtype` as the COMPUTE dtype, so an fp8 checkpoint still
  says `bfloat16`; dividing the safetensors index's `total_size` by 2 halved the count,
  and every VRAM figure downstream came from it. The error direction was
  under-provisioning a billing GPU. The storage width now comes from
  `quantization_config` (fp8, AWQ/GPTQ, compressed-tensors, bitsandbytes); a format the
  bundle cannot read falls back to the architecture estimate and labels itself, rather
  than reporting the miscount as measured.
- The download and disk estimates now use the measured index `total_size` when the
  repository publishes one. What is transferred is the checkpoint as published, not as
  the plan intends to serve it: a bf16 repository served with `--quant fp8` is still
  downloaded at bf16.
- vLLM is launched with `--hf-overrides` instead of `--rope-scaling` for an extended
  context. A later vLLM removed that wrapper, and `IMAGES` pins a floating `:latest`
  tag, so the launch command has to use the spelling that survives the image moving
  underneath it. `validate_plan` refuses a hand-written copy of either spelling next to
  a `context_extension` block.
- Every `console` line is flushed as it is written. Python block-buffers stdout when it
  is a pipe or a file but never buffers stderr, so a captured run (`cmd > log 2>&1`)
  showed errors interleaved ahead of the output they followed - which reads as though a
  command carried on after failing.
- `preflight.py` now checks Hugging Face, which it never did: `--model <repo-id>`
  confirms the repository is readable with the current `HF_TOKEN`, and without a model
  it validates the token itself. `size_model.py` records whether the weights are gated,
  and `deploy.py` refuses offline when they are and `HF_TOKEN` is unset. That failure
  otherwise lands inside the container, after the full inbound transfer is billed and
  while the GPU is renting.
- `status.py logs` takes `--tail N` and `--grep PATTERN`. A crash-looping server prints
  its whole `--help` before dying; the reason is the last line of tens of kilobytes.
- The preflight SSH line says plainly that it ADDED the key to the user's vast.ai
  account. It always did that; it read as a passive inspection.
- A transient vast.ai `HTTP 429` no longer fails a command outright. The REST
  client now retries a rate-limited request up to 4 times with a short backoff,
  honoring a `Retry-After` header when the server sends one (capped at 30s). A
  429 was never served, so this is safe for the instance-create `PUT` as well.
  A `5xx` is retried only on `GET`: a write that 5xx'd may still have been
  accepted server-side, and retrying it could create a second billing instance.

### Added

- `status.py connect --write-env FILE` saves the endpoint key, base URL and model to a new
  private file. There was no documented way to get the key without opening the registry.
- `deploy.py --offer` takes a comma-separated ranked list. Offers on a popular GPU tier
  are routinely rented by someone else between the search and the create, and a single
  id meant the whole command failed. Every candidate is priced in the approval banner
  before anything is created, and at most one instance is ever created. The fall-through
  happens only when the refused attempt is PROVEN to have created nothing - the
  account's instance list is compared across the attempt - because a create that may
  have been accepted and lost its answer must not be followed by a second one. An
  attempt proven to have created nothing also stops leaving a breadcrumb behind.

## [1.1.0] - 2026-09-05

### Changed

- The deploy skill reconciles an uncertain create before anything is retried or destroyed,
  reports a long wait from observed state, and restates the approval, with the cost, on every
  path that reaches a create or a destroy.
- The sizing skill separates catalog hardware candidates from live prices and availability.

### Fixed

- `deploy.py` refuses an offer that was priced for a relaxed plan, including the interruptible
  relaxation, until the plan itself is re-sized.
- One listing without an instance no longer marks it gone, and `destroy.py --all` confirms
  each teardown the way a single one does.
- The registry's read-modify-write cycle is serialized with a lock.
- An unknown compute rate never prints or ranks as free, and a check that could not run never
  prints as a pass.

## [1.0.2] - 2026-08-11

### Changed

- The project is now named `vastaiagent-skill` throughout: the Python package,
  the Claude Code plugin, the repository, and the documented checkout paths.
  The repository moved to
  `https://github.com/rivaldofwijaya/vastaiagent-skill`; GitHub redirects the
  old URL, so an existing clone keeps working, but a remote pointing at
  `vastai-agent-skill` is worth updating with
  `git remote set-url origin https://github.com/rivaldofwijaya/vastaiagent-skill.git`.
  Nothing else changed — no script, flag, plan format, or output moved, and the
  three skill names (`llm-sizing`, `vastai-deploy`, `vastai-manage`) are
  unchanged.

## [1.0.1] - 2026-08-08

### Fixed

- `deploy.py`'s approval gate quoted compute only. It is the screen shown
  immediately before a billing instance is created and the last point at which
  the operator can decline, and every other surface already reported the whole
  bill. It now also shows the estimated one-off inbound transfer — stating that
  it is billed once at startup and paid in full even by a run that fails to
  load — and a first-day all-in figure. The hourly, daily, and monthly figures
  keep their compute-only meaning.

### Documentation

- The README now covers what 1.0 actually does: the compute/transfer/storage
  breakdown, the trained-context refusal and `--allow-context-extension`,
  `--max-gpus`, preflight's SSH-key and state checks, that the download is
  billed once at startup and paid even by a failed run, and that `status.py`
  and `destroy.py` accept a positional instance id as well as `--instance`.

## [1.0.0] - 2026-08-07

First stable release. The bundle sizes an LLM deployment from the model's real
config, prices it against live vast.ai offers, deploys and verifies it, and
reports what it actually cost — without ever creating a billing instance
without explicit approval.

### Added

- **Sizing from real model geometry.** `size_model.py` reads the model's own
  `config.json` from Hugging Face — layers, heads, GQA ratio, head dim, trained
  context — and computes weights, KV cache, and per-GPU overhead into a deploy
  plan. Throughput figures are estimates and say so; every one carries its
  basis.
- **Live offer search.** `find_offers.py` ranks rentable offers by real hourly
  price from the vast.ai API. No price in this bundle is ever recalled from
  memory.
- **Deployment, verification, and lifecycle.** `preflight.py` (interpreter,
  credentials, auth, balance, SSH key), `deploy.py` (registers the instance
  before waiting, verifies before reporting), `verify_endpoint.py` (measured
  TTFT, throughput, and a context probe), `status.py`, and `destroy.py`.
- **A deployment registry** that reconciles local state against live instances
  and surfaces drift, including instances it cannot identify.
- **Three agent skills** — `llm-sizing`, `vastai-deploy`, `vastai-manage` —
  with a Claude Code adapter.
- **Whole-bill cost reporting.** Compute, estimated one-off inbound transfer,
  and estimated storage are each reported separately, with an all-in total.
  Transfer volume is estimated from the repository's real per-file blob sizes
  where available, falling back to `params x bytes-per-param` and saying which
  basis it used. `preflight.py --projected-transfer-usd` breaks the balance
  gate down the same way. Previously the tool reported compute alone, which
  understated one measured session's bill by 37%.
- **`--max-gpus`**, a ceiling (not a pin) on the GPU count the sizing search
  will consider. `--max-gpus 1` prices the model on a single card; `--max-gpus 2`
  still lets a one-card answer win.
- **`--allow-context-extension`.** A `--context` beyond the model's trained
  `max_position_embeddings` is now refused by default, naming both numbers and
  both remediations. With the flag, the plan records a `context_extension`
  block, the report warns prominently, and each stack's launch command emits
  the RoPE/YaRN arguments it spells differently.
- **Both argument forms** for `status.py` and `destroy.py`: a positional
  instance id and `--instance`. `--yes` is still required to destroy anything.
- **`VASTAI_LLM_ROOT`** and a four-step bundle-root ladder that resolves in a
  split install, where the skills and the scripts live in separate trees.

### Changed

- `plan["gpu"]["candidates"]` is now `plan["gpu"]["reference_gpus"]`. The old
  name read as an enforced filter when only `min_vram_gb` and `tensor_parallel`
  ever reach the API.
- Offers on pre-Ampere hardware are annotated `legacy arch - slow long-context
  prefill` and rank below current-generation cards at equal price. Nothing is
  hidden: those cards do run the workload, just slowly at long context.
- `registry.final_or_accrued_cost_usd`'s docstring no longer implies
  `final_cost_usd` is authoritative. It is this tool's own
  `dph_total x uptime` arithmetic, and it covers compute only.

### Fixed

- Transfer cost was overstated by 7.4%: vast.ai's per-GB network rate is
  binary (GiB), while the download volume is decimal GB by design. The
  conversion now happens at the money multiplication, and the displayed basis
  states it.
- A real, nonzero charge could be presented as `$0.00` — a claim that it was
  free. Rounding no longer collapses a known nonzero value to zero, and a
  sub-cent amount renders `<$0.01` when measured and `~<$0.01` when estimated.
  Unknown (`None`), genuinely free (exact zero), and real-but-below-precision
  are now distinguishable at every site.
- `status.py cost` crashed on an unidentifiable live instance — the exact
  condition its own integrity checks exist to detect.
- A cost line could fabricate `0.00 h x $0.000/hr` next to a real total when
  the rate or interval was unknown.
- The bundle-root walk was unbounded and could scan the filesystem root.
- A malformed local SSH key is reported with a remediation instead of crashing.

### Security

- The API key never reaches a container command line, and every user-facing
  string carrying a secret goes through redaction.
- No instance is created or destroyed without explicit approval; `destroy.py`
  requires `--yes` by either argument form.

### Notes

- Python 3.9+ and the standard library only. No runtime dependencies; a
  contract lint fails the build on any import outside its allowlist.
- 659 tests, no skips.
- The vLLM/SGLang `--rope-scaling` payload uses the key `"rope_type"`. Some
  `transformers` versions expect `"type"`; only a live deploy can settle it. A
  fatal-log marker aborts fast rather than idling out the wait if it is wrong,
  and `skills/vastai-deploy/references/troubleshooting.md` documents the
  remedy.

[1.0.2]: https://github.com/rivaldofwijaya/vastaiagent-skill/releases/tag/v1.0.2
[1.0.1]: https://github.com/rivaldofwijaya/vastaiagent-skill/releases/tag/v1.0.1
[1.0.0]: https://github.com/rivaldofwijaya/vastaiagent-skill/releases/tag/v1.0.0
