# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
