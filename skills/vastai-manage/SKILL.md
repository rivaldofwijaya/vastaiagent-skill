---
name: vastai-manage
description: Use when a user wants to see, cost, connect to, or tear down LLM instances they deployed on vast.ai. Joins the local deployment registry against live API state, reports accrued spend and budget or idle warnings, emits ready-to-paste client configuration, and destroys instances after showing what they cost.
---

# Manage vast.ai deployments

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

**State it back.** Tell the user, in one line, the bundle root and interpreter you resolved.

## Step 1 — inspect the deployment

**List everything, reconciled against live state:**

```
<PY> <BUNDLE>/scripts/status.py list --budget-usd-hr <n> --idle-hours <n>
```

Add `--json` for machine-readable output. This joins the registry to the live vast.ai
instance list, reports each tracked deployment's rate, accrued spend, status, and drift, and
also includes live instances that have no local registry row. Budget and idle thresholds are
warnings; they never trigger teardown.

**Detail on one:**

```
<PY> <BUNDLE>/scripts/status.py status <instance-id>
```

Add `--json` for the detail object. This reports the label, model, live status, uptime, rate,
spend, and last verified time. It does not print the endpoint bearer key.

`status`, `logs`, and `connect` all accept either a positional instance id or
`--instance <instance-id>` (e.g. `status.py status --instance <instance-id>`); naming the same
id both ways is fine, naming two different ids is an error.

**Cost rollup:**

```
<PY> <BUNDLE>/scripts/status.py cost
```

Add `--json` for the rollup object. The text view shows current billable rate, projected daily
and monthly spend, accrued spend, and each deployment's billing basis.

**Container logs:**

```
<PY> <BUNDLE>/scripts/status.py logs <instance-id>
```

A crash-looping server prints its whole `--help` before it dies, which is tens of kilobytes
of output with the one useful line at the end. `--tail <n>` prints only the last n lines and
`--grep <pattern>` keeps only matching lines (plain substring, case-insensitive, applied
before the tail). When you are diagnosing an unexpected failure, read the untrimmed log at
least once: a keyword filter only shows the failures you already predicted.

**Check and describe one endpoint:**

```
<PY> <BUNDLE>/scripts/status.py connect <instance-id> --consumer <name>
```

`--consumer` is optional. The command checks `/v1/models` and prints the base URL and served
model. It never prints the API key; add `--write-env <file>` to hand it over (see Connecting).

**Re-verify an endpoint is still serving:**

```
<PY> <BUNDLE>/scripts/verify_endpoint.py --instance <instance-id>
```

Add `--json` for machine-readable checks and measurements. A successful verification measures
time to first token and decode rate against the live endpoint. These are measurements, not
sizing estimates.

## Cost and drift rules

- The registry is reconciled against the live API. Drift is reported, never silently swallowed.
  A live instance missing locally is `missing_locally` and is not adopted automatically;
  `unidentifiable_live` means the live response could not be matched to a registry row. Drift
  can also show an instance stopped or destroyed outside this tool; say that plainly.
- A row missing `dph_total` or `created_at` renders the affected cost as `unknown`, never
  `$0.00`, and emits a warning naming the missing or non-numeric field. Do not turn an unknown
  cost into a price claim.
- A leftover `deploy-attempt-*.json` breadcrumb means an instance may exist that was never
  recorded and may still be billing. Check it with `status.py` or in the vast.ai console
  before retrying. After a confirmed teardown, `destroy.py` removes only breadcrumbs whose
  exact `instance_id` matches the target; other or unidentified breadcrumbs stay in place.
- **Status exit codes are load-bearing.** `status.py list` and `status.py cost` exit non-zero
  for `missing_locally`, `unidentifiable_live`, or leftover `deploy-attempt-*.json`
  breadcrumbs. A live API failure also exits non-zero after showing a registry snapshot.
  Budget and idle warnings are informational and exit 0 when no integrity condition is
  present. Other displayed reconciliation drift is not silently hidden, but does not itself
  change the exit code. Unknown-cost warnings are also informational.
- `status.py status`, `connect`, and `logs` return non-zero for their operational failures and
  for leftover breadcrumbs; successful calls return 0. Missing API credentials return 1.
  Invalid argparse usage returns 2.

## Deployment handoff

`deploy.py` refuses a duplicate non-destroyed `--label` by default and prints the existing
instance id, status, and rate. `--force` is the deliberate override for creating a second
billing instance under that label; use it only after explicit cost approval. A deployment
attempt writes `deploy-attempt-*.json` before the create request, stamps the returned instance
id into that breadcrumb, and keeps it until the registry row is committed. A retained
breadcrumb means the create may have succeeded even if no row was recorded.

The deliberate duplicate-label override is:

```
<PY> <BUNDLE>/scripts/deploy.py --plan <label> --offer <offer-id> --label <short-name> --force --yes
```

## Guardrails

- **Never destroy anything without explicit confirmation**, and always show what is being torn
  down and what it has cost first. Without `--yes` the script only prints; that is the gate.
- **Never create anything without explicit approval**, always with cost shown.
- **Warnings only.** Budget and idle conditions are reported to the user. This bundle never
  destroys an instance on its own — a heuristic teardown eventually kills something the user
  cared about.
- Interruptible (bid) pricing is cheaper and can be stopped at any time by a higher bid. The
  endpoint goes down but the disk survives and **keeps billing for storage**; raising the bid
  in the vast.ai console resumes it, destroying it ends the charge. Offer it for experiments,
  state the risk plainly, and keep on-demand as the default.

## Destroy

Show the summary first. After the user explicitly confirms, destroy one instance. The
`--yes` command still prints the full teardown summary before acting:

```
<PY> <BUNDLE>/scripts/destroy.py --instance <instance-id> --yes
```

`destroy.py` also accepts the instance id as a positional, matching `status.py`:
`destroy.py <instance-id> --yes`. Naming the same id both ways is fine, naming two different
ids is an error, and `--yes` is required to destroy anything either way.

Use `--all` instead of `--instance` to target every billable deployment in the registry, and
add `--json` when the completed results need to be machine-readable:

```
<PY> <BUNDLE>/scripts/destroy.py --all --yes --json
```

After the teardown request is accepted, destruction has three distinct outcomes:

| Outcome | What it means | Exit and registry effect |
|---|---|---|
| **CONFIRMED GONE** | The instance is absent, or its state is `destroyed`, `gone`, `evicted`, `deleted`, `removed`, or `terminated`. | Exit 0; records `destroyed_at` and records `final_cost_usd` when the cost inputs are known. |
| **TEARDOWN IN PROGRESS** | The state is `deleting`, `destroying`, or `terminating`. | Exit 0, but claims nothing is gone and records neither completion field; confirm with `status.py`. |
| **UNCONFIRMED** | Any other state, including a confirmation query failure. | Exit non-zero; changes nothing. The instance may still be billing. |

A stopped instance is **not** a destroyed one. `stopped`, `stopping`, `shutdown`, and `exited`
are unconfirmed: the machine still exists, may still incur charges, and can be restarted. Do
not treat a stopped machine as safe to forget.

## Connecting

When the user asks how to point a tool at their endpoint, use
`references/connect-recipes.md` and give the recipe in the shell dialect for their platform.
The deploy report and `status.py connect <instance-id>` provide the base URL and model.

The generated API key lives in `deployments.json` in the state directory (`~/.vastai-llm/`, or
`$VASTAI_LLM_HOME`). **Never open, print or search that file**: it holds every endpoint's key.
To give the user theirs, write it to a new private file, then tell them to load it in their own
shell as the recipes show. Do not read that file either:

```
<PY> <BUNDLE>/scripts/status.py connect <instance-id> --write-env <file>
```

It refuses to overwrite an existing file. Every deployment is plain HTTP over a mapped public
port — say so, and offer the `ssh -L` tunnel when confidentiality matters.

## Grounding rules

1. State rates, accrued spend, projected spend, and live status only from the current script
   output or live API response in this session.
2. If live state is unavailable, label the registry snapshot as such and do not present its
   status as current remote truth.
3. Treat unknown costs as unknown. The scripts deliberately avoid substituting zero for a
   missing `dph_total` or `created_at`.
4. Treat `verify_endpoint.py` measurements as facts measured against that endpoint just now;
   treat sizing throughput and latency predictions as estimates.
5. Never put a real endpoint key in a recipe, command history example, or configuration file.
   Load it through the consumer's secret mechanism as shown in the recipes.
