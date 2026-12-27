---
name: llm-sizing
description: Use when a user asks which GPU or how much VRAM is needed to serve a specific LLM, or asks for the cheapest way to host a model at a given context length and concurrency. Reads the model's real config from Hugging Face, computes the memory and throughput math in a script, renders up to three candidate configurations, checks live vast.ai prices for the recommended configuration, and produces a deploy plan.
---

# LLM sizing consultation

## Step 0 — resolve the bundle and the interpreter (do this once per session)

**Bundle root.** Find it in this order and stop at the first that works:

1. If the environment variable `VASTAI_LLM_ROOT` is set, that is the root. This is the
   recommended answer for a **split install**, where the skills and the scripts live in
   separate trees.
2. Otherwise, starting from the directory containing this file, walk upward until you reach
   a directory containing `scripts/vastlib/`. That directory is the root. Stop the walk at
   the filesystem root (`/` on POSIX, or a drive's root directory on Windows) without
   searching inside it — do not walk into the filesystem root. Remember every directory you
   visited before that boundary — step 3 needs them.
3. Otherwise, from each directory the walk visited (never the filesystem root itself), glob
   one level down for `*/scripts/vastlib/`, including inside your harness's own convention
   directory if it has one (a dot-prefixed directory such as `.claude/` is one example):
   `.claude/*/scripts/vastlib/`. This is what finds a split install, where the walk goes up
   past a harness's skills directory (such as `.claude/skills/`) while the scripts sit in a
   sibling branch (such as `.claude/vastaiagent-skill/scripts/vastlib/`). If exactly one
   directory matches, its `scripts/vastlib/` parent is the root. If several match,
   ask the user which one, listing them — do not pick silently.
4. Otherwise, ask the user for the path to their checkout. Do not guess.

Call the resolved root `<BUNDLE>` below.

**Interpreter.** Try these in order and use the first that reports version 3.9 or later:

```
python3 --version
python --version
py -3 --version
```

Call the working one `<PY>` below.

**State it back.** Tell the user once, in one line: the bundle root you resolved and the
interpreter you will use. A wrong resolution must be visible, not silent.

## Step 1 — collect requirements

Ask only for what the user has not already told you. Default the rest and **say the default
out loud**.

| Variable | Default |
|---|---|
| Model (Hugging Face repo id) | required — no default |
| Quantization | `bf16`; `fp8` if the user is budget-constrained; `gguf-q4_k_m` for a GGUF repository |
| Max context length | the model's native maximum, capped at 32768 |
| Peak concurrency | 4 |
| Latency target (TTFT) | none — optimise for throughput |
| Workload shape (prompt:completion ratio) | 10:1 (coding/agentic) |
| Budget ceiling ($/hr) | none |
| On-demand vs interruptible | on-demand |

Workload shape matters more than it looks. A coding agent sends enormous prompts and gets
short completions, which makes prefill and prefix caching dominant and can favour SGLang. A
chatbot is the opposite. The same nominal concurrency leads to different answers.

Nothing in this skill spends money, and Step 2 needs no vast.ai account. Preflight belongs to
the `vastai-deploy` skill; do not run it to answer a sizing question.

## Step 2 — run the sizing script

```
<PY> <BUNDLE>/scripts/size_model.py --model <repo-id> --quant <quant> --context <n> --concurrency <n> --workload-ratio <n> --label <short-name>
```

Add `--budget-usd-hr <n>` and `--interruptible` when the user gave them. Add
`--ttft-ms <n>` to record a TTFT target, and `--stack vllm`, `--stack sglang`, or
`--stack llamacpp` when the user has selected a serving stack. The TTFT target is stored in
the plan; it does not change the sizing arithmetic. If the model is gated, the script will
tell you to set `HF_TOKEN`; pass that instruction on with the command for the user's shell
(POSIX `export`, PowerShell `$env:`, cmd `set`). `--hf-token <token>` is also accepted for
the sizing request.

Show the script's report. Do not paraphrase its numbers into different ones. The report
contains no prices: it writes a plan under the state directory and prints that path. With
`--json`, stdout is the plan JSON alone and the path goes to stderr.

The sizing CLI accepts `--model` (required), `--quant` (default `bf16`, or `gguf-q4_k_m` for a
GGUF repository), `--context` (the default is the native maximum capped at 32768),
`--concurrency` (default `4`), `--max-gpus` (default: no ceiling beyond the catalog's own
limit), `--workload-ratio` (default `10.0`), `--label` (the plan-file label), and `--json`. The
supported quantization values are `fp32`, `bf16`, `fp16`, `fp8`, `int8`, `awq-int4`,
`gptq-int4`, and `gguf-q4_k_m`.

`--quant` only matters when the server does the quantizing, and vLLM and SGLang can do that
for `fp8` alone. A checkpoint that is already quantized is sized at its published bytes and
the flag is ignored. Asking for `int8`, `awq-int4` or `gptq-int4` on a repository not
published that way still answers the memory question, but the report says the plan cannot be
deployed and `deploy.py` refuses it: find a repository in that format instead.

`--max-gpus N` is a **ceiling**, not a pin, on GPUs per instance: sizing's job is to find
what fits, so `--max-gpus 1` prices the model on a single card while `--max-gpus 2` still
lets a one-card answer win when one exists. Reach for it when the user wants one larger
card rather than a tensor split - llama.cpp's multi-GPU tensor split is materially less
efficient than vLLM's tensor parallelism, so an operator may rationally prefer a single
larger card even at a premium.

`--context` beyond the model's trained `max_position_embeddings` is **refused**. The script
names both numbers and offers two remediations: re-run at the native maximum, or pass
`--allow-context-extension`. With the flag the plan records a `context_extension` block, the
report carries a prominent warning, and the launch command emits the RoPE/YaRN arguments. vLLM
and llama.cpp only: SGLang has none, so it is refused there. Relay the refusal as printed — an
over-requested context prices hardware the user may not need, and silently accepting it is what
produced a ~2.1× cost with no rope-scaling in the launch command at all.

`--context` is **per sequence**, on every stack. Each of `--concurrency` slots gets that
much. Do not divide it by the concurrency to compensate for anything.

### GGUF models

Pass a GGUF repository to `--model` directly; it is recognised by its files. Many ship no usable
`config.json`. The script then reads the `base_model` the model card names, sizes against that
repository, and records both roles in the plan — `geometry_model` is what was measured, `model`
is what gets served. The report says when it did this. If the card names no base model, the
script refuses rather than guessing; size against the base repository explicitly with
`--model <base-repo> --serve-model <gguf-repo>`.

Add `--hf-file <name>` when the repository ships more than one `.gguf`, which is the common
case: without it llama.cpp resolves to `Q4_K_M`, or to whichever file happens to come first. The
report lists the servable files, and weight memory is the named file's real size, so `--quant`
is not needed. `--mmproj-file <name>` picks a specific multimodal projector when the repository
ships several, and `--no-mmproj` skips the projector that `-hf` otherwise pulls automatically.
These flags apply to the llama.cpp path only.

Only llama.cpp can load GGUF, so a GGUF plan is routed to `--stack llamacpp` automatically. If
`--stack vllm` or `--stack sglang` was asked for with a GGUF repository, the script refuses
rather than writing a plan that cannot boot.

`--serve-model` names a repository the sizing never measured, so the script checks it live: it
must exist, and if it is a GGUF distribution the plan is routed to llama.cpp (or refused, if a
different stack was named). What is *not* checked is whether its weights are really a
conversion of the model that was sized — the report says so in a banner, and confirming that
is the operator's job.

## Step 3 — ground the recommended configuration in live prices

```
<PY> <BUNDLE>/scripts/find_offers.py --plan <short-name>
```

`--plan` accepts either a plan label or a path to a deploy-plan JSON file. Add `--limit <n>`
to control how many offers the API query may return (the text table displays at most its
first ten). Add `--json` for the ranked result object, including `daily_usd`, `monthly_usd`,
and `over_budget` fields. Relaxations are on by default. Add `--no-relaxations` to search
only the original requirements; this flag opts out of the fallback searches.

`find_offers.py` prices the recommended configuration recorded in `deploy-plan.json`: its
`gpu.min_vram_gb` and `tensor_parallel` values are the requirements sent to the live API (the
floor is fractional because a card reports slightly less than its nominal size). It does not
price every row rendered by the sizing report. If a configuration has no rentable offers, flag
it — do not invent a price or availability claim. When relaxations are enabled, the script tries
halved context, fp8 quantization, and interruptible instances in that order, and reports the
first relaxation that finds an offer. If no offer matches after every attempted relaxation, the
script says so and exits non-zero. Successful text output states **“Ranked cheapest first”** and
shows live hourly, daily, and monthly values. If the script applied a relaxation, tell the user
which one and what it cost them.

To price a different candidate from the sizing report, re-run `size_model.py` with that
candidate's parameters — a different `--quant` or `--context`, or a different `--max-gpus` —
then run `find_offers.py` against the resulting plan. If nothing fits under a `--max-gpus`
ceiling, the script's no-fit error names it as one of the binding constraints. There is no
separate offer-search flag for selecting a rendered candidate row.

## Step 4 — present the candidate configurations

Use the sizing report's labels: cheapest, best-value, and headroom. The report can contain
fewer than three options when fewer viable GPU configurations exist. Sizing's “cheapest” is
the smallest total-VRAM configuration that fits, not a rental-price claim. The sizing report
prints one formula breakdown for its first option and per-option VRAM/used/throughput rows. Do
not present that single breakdown as if it were independently rendered for every option.

The sizing report renders up to three candidate configurations — cheapest, best-value, and
headroom — so the user can compare memory headroom and estimated throughput. Present each
candidate's VRAM, used/headroom ("used" is the share of the memory the server may fill, not of
the whole card), throughput estimate, and tradeoff. The recommended configuration is the one
persisted in `deploy-plan.json`; show its live $/hr and projected daily/monthly cost from
`find_offers.py`, then recommend it and say why. Do not describe the other rendered candidates
as costed unless you have re-run sizing and offer search for one of them as described above.

The plan file the script wrote is the input to the `vastai-deploy` skill. Name its path.

## Grounding rules — these are not negotiable

1. **Never state a price or an availability figure that did not come from a live API response
   in this session.** GPU prices move weekly and rentable stock turns over hourly. If you did
   not run the offer search, you do not know either one, and you do not know that any
   particular card is rentable right now.
   A hardware candidate comes from the catalog; a price and an availability figure come from the live search.
   Naming a card the catalog says can hold this model is the sizing step doing its job —
   name the source in the same breath ("catalog candidate, not yet priced or confirmed
   available") and never let it read as an offer. The search is given `gpu.min_vram_gb` and
   `tensor_parallel`, not the candidate list, so the offers that come back routinely include
   cards the sizing never named.
2. **Never state a parameter count recalled from memory.** The script takes it from the
   repository's published metadata, then from `model.safetensors.index.json`, and only then from
   a geometry-derived estimate. The report names which source was used in `param_count_source`.
   The estimate describes dense models only, so a mixture-of-experts model with no published
   count is refused rather than under-sized. Layer count and head counts come from the
   repository's `config.json`. If a required repository value is missing, report the script's
   failure instead of guessing.
3. **Show the formula inputs** so the arithmetic can be audited. The script's report already
   does this; keep it in your answer.
4. **Label every throughput and latency number an estimate**, with its basis and error band.
   Numbers measured by `verify_endpoint.py` after a deployment may be stated as fact.
   Predictions may not.

If a script fails, report what it said. Do not answer from memory in its place.

## References

- `references/memory-math.md` — the formulas, quantization byte tables, GQA/MLA notes
- `references/gpu-catalog.md` — VRAM, bandwidth, and architecture constraints per GPU
- `references/stack-selection.md` — vLLM vs SGLang vs llama.cpp decision rules
