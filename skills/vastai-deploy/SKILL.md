---
name: vastai-deploy
description: Use when a user wants to actually deploy an LLM to a vast.ai GPU instance and get a working OpenAI-compatible endpoint. Runs preflight checks, searches live offers, gets explicit cost approval, creates and registers the instance, waits for the model server, verifies it with a real completion, and reports the connection details.
---

# Deploy an LLM to vast.ai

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

## Step 1 — preflight

**Tell the user first that preflight registers their SSH public key with their vast.ai account
if it is not already there, and get a yes.** `deploy.py --yes` does the same.

Before an operation that could spend money, run:

```
<PY> <BUNDLE>/scripts/preflight.py --projected-usd <compute-plus-transfer> --projected-transfer-usd <transfer>
```

> `--projected-usd` is the **all-in** figure for the run: the offer's `$/hr` times the hours
> you expect, **plus** its `transfer_usd_once`. `--projected-transfer-usd` is that transfer
> portion again on its own, so a refusal can say which part the credit failed to cover; it is
> never added on top. Both come from `find_offers.py --json` (`dph_total` and
> `transfer_usd_once`). Quoting compute alone is what let a near-limit account past this
> gate: the one-off download is paid in full even by a run that fails to load, and in one
> measured session it was 37% of the bill. Run Step 3 first when you do not have these
> numbers yet; `--projected-usd 0` is honest only when you genuinely have no projection.

Pass `--model <repo-id>` so preflight also checks Hugging Face: that the repository is
readable with the current `HF_TOKEN`, or that the token is valid when no model is named. A
gated repository with no token fails **inside the container**, after the whole checkpoint
transfer has been billed and while the GPU is renting by the hour — this is the cheapest
check in the bundle guarding the most expensive failure. Without a token and without
`--model` it reports `could-not-verify` rather than a pass.

The CLI also accepts `--json` for machine-readable checks and `--offline` to skip live
authentication and balance checks intentionally. If any check fails, relay its remediation
exactly as printed — it is already written for the user's platform. Also relay any
`could-not-verify` check exactly as printed; for endpoint context verification, explain that
the requested context was not exercised. Do not continue in a degraded mode and do not work
around a TLS failure.

The key is the first of `id_ed25519.pub`, `id_rsa.pub` and `id_ecdsa.pub` in `~/.ssh`. **It
fails when there is no local public key**, and the remediation is `ssh-keygen -t ed25519`. Do
not work around this: every instance is created with `runtype: "ssh"`, and without a registered
key a container that dies at boot leaves no way in and no diagnosis. This bundle never writes to
`~/.ssh` and never generates key material; the user runs `ssh-keygen` themselves. `deploy.py`
repeats the same check before it creates anything, so skipping this step does not skip the
check.

## Step 2 — get a plan

If the user does not already have a deploy plan, run the `llm-sizing` skill first. A plan
lives in the state directory as `deploy-plan-<label>.json`. The sizing script is
`size_model.py`; it reads the model's real configuration, writes the plan, and reports
estimates without prices. Do not invent a plan or a price.

## Step 3 — find live offers

```
<PY> <BUNDLE>/scripts/find_offers.py --plan <label>
```

`--plan` accepts a plan label or a path to a deploy-plan JSON file. Add `--limit <n>` to
control how many offers the API query may return, `--json` for the ranked result object, or
`--no-relaxations` to search only the original requirements. Relaxations are enabled by
default and are tried in this order: halve context, quantize to fp8, then allow interruptible
instances. With `--json`, stdout is the result object alone.

Present the top offers with live $/hr, projected daily and monthly cost, location,
reliability, and the other fields shown by the script. If an offer was found only after a
relaxation, say which one and what the user gave up. If nothing matched after all attempted
relaxations, say so and include the script's non-zero result; do not present an unavailable
price.

Before seeking approval for a relaxed result, re-run `size_model.py` with the relaxed
parameters because `deploy.py` will reject offers priced against a different plan.

For an interruptible plan the $/hr shown is each machine's current minimum bid, and that is
the bid `deploy.py` places. The minimum is also the easiest bid to beat: `--bid-price <usd-hr>`
places a higher one, and the approval gate then quotes that rate. Say what being outbid means
before asking for approval: the instance **stops**, the endpoint goes down, and its storage
keeps billing until it is destroyed.

> `deploy-plan.json` records `gpu.reference_gpus`: the GPU keys sizing considered. It is
> **not sent to the offer search** — only `gpu.min_vram_gb` and `gpu.tensor_parallel` become
> API requirements, so returned offers routinely include cards absent from that list. Offers
> on pre-Ampere hardware are marked `legacy arch — slow long-context prefill` in the table and
> carry `legacy_arch: true` in `--json`. Nothing is hidden: those cards do run the workload,
> just slowly at long context, and at equal price they rank below a current-generation offer.

## Step 4 — approval gate

**Never create an instance without explicit user approval.** Show the total cost per hour, per
day, and per month, and wait for a clear yes.

To show exactly what would happen without creating anything:

```
<PY> <BUNDLE>/scripts/deploy.py --plan <label> --offer <offer-id> --dry-run
```

Only after the user approves:

```
<PY> <BUNDLE>/scripts/deploy.py --plan <label> --offer <offer-id> --yes
```

`--offer` also takes a comma-separated ranked list (`--offer 471,418,475`). Offers on a
popular GPU tier are routinely rented by someone else between the search and the create, and
a list lets deploy fall through to the next candidate instead of failing the whole command.
Every candidate is priced in the approval banner before anything is created, because a
fallback the user was never shown a price for is a fallback they did not approve, and **at
most one instance is ever created**. The fall-through happens only when the refused attempt
is *proven* to have created nothing: deploy compares the account's instance list across the
attempt, and an outcome it cannot confirm stops the run rather than risking a second billing
instance. Relay that distinction if it happens — "refused, nothing created, trying the next"
and "could not confirm, stopped" mean very different things for the user's bill.

If the plan's weights are gated on Hugging Face and `HF_TOKEN` is not set, deploy refuses
before creating anything. `size_model.py` records gatedness in the plan when it sizes, so
this refusal is offline and costs nothing.

After plan, API-key, offer, and duplicate-label validation succeed, running without `--yes`
prints the cost and exits with status 2 without creating anything. Validation failures such as
a missing API key or duplicate label return 1 before reaching that approval branch. That is the
gate; do not bypass it by other means. `--force` is a separate, deliberate opt-in that permits a
second billing instance when the registry already has a non-destroyed instance with the same
label. Without `--force`, deploy refuses and prints the existing instance id, status, and rate.

## Step 5 — wait and verify

Before the create request, `deploy.py` writes a deployment breadcrumb in the state directory.
It creates the instance, then commits its registry row, and removes the breadcrumb only after
that registry write succeeds. A failed or uncertain create response retains the breadcrumb.
At startup, leftover breadcrumbs produce a warning because an instance may exist and still be
billing. Reconcile the uncertain attempt before you retry it or destroy anything. Run
`status.py list` (a bare `status.py` has no default subcommand and exits 2), or read the
account's instance list in the vast.ai console, and establish whether the attempt created an
instance at all.

- **Nothing was created.** Retry the create — a retry is a fresh billing instance, possibly
  on a different offer at a different price, so show that cost and get a clear yes again
  before `--yes`.
- **An instance exists.** An instance you find may be healthy — the create can succeed and
  only the registry write fail — so check its state and its endpoint before deciding. A
  running instance that serves the model is the deployment you were about to pay for a second
  time; recover it rather than replacing it. There is no command that adds a found instance to
  the registry, so a recovered instance has no registry row and never gets one:
  it is billing either way, so say so, with its id and its rate — `status.py list` reports it
  as `missing_locally` drift carrying its live $/hr, and `status.py cost` counts it as an
  untracked cost row. The per-instance commands (`status.py status`, `status.py logs`,
  `status.py connect`, and every form of `destroy.py`) all refuse an instance that has no
  registry row, so from here on it is watched with `status.py list` and torn down in the
  vast.ai console.
- **Its state cannot be established.** Say that plainly and do not create a second instance
  while the first attempt's outcome is unknown.

If the recovered instance is to be torn down, that is a separate decision from finding it, and
not one to take at all while the third bullet leaves the first attempt's outcome unknown.
Destroying it needs the same explicit approval as creating it: show what it is and what it
costs, then wait for a clear yes. It has no registry row, so `destroy.py --instance <id> --yes`
refuses it and says so; the teardown for an unregistered instance is the vast.ai console.

After the registry row is committed, the script polls `actual_status` until it is `running`.
It then reconciles the mapped host port, waits for `/v1/models`, and uses the verification
function from `verify_endpoint.py` as the gate. Weight download and CUDA graph capture can take
more than ten minutes, so a long wait is not by itself evidence of failure. While it waits, the
script checks the container's state on every poll and reads the container log tail about once a
minute. It aborts as soon as the container reaches `exited` or `error`, disappears from the
account's instance list, or its log contains a known-fatal line (`exiting due to model loading
error`, `error loading model`, `failed to load model`, `CUDA out of memory`,
`torch.OutOfMemoryError`, `unrecognized argument`). On abort it prints the log tail *before*
returning, while the container still exists, then names the reason and the destroy command.
Report what was actually observed while it waits: the container state and the elapsed
time against the timeout. Absence of a recognised error is not evidence of progress — the
checks rule out the failures on that list and the states the API reports, not a stalled
download or a wedged process that never writes a matching line. Say what is known and what
is not, and remember that it is renting by the hour while you wait, so a wait with no
observable movement is worth raising with the user rather than sitting through in silence.

The heartbeat line reports only what was checked: elapsed time, the timeout, the container
state, and the endpoint's own error. It does not claim weights are downloading unless the log
says so.

An abort never destroys anything. The instance keeps billing until the user chooses to destroy
it with the `destroy.py --instance <id> --yes` command the script printed — show what it is,
show the cost, and get the same explicit confirmation. Match the log output against
`references/troubleshooting.md` and propose a specific fix. Do not guess.

If verification fails, the instance is not destroyed.
It keeps running and keeps billing until it is destroyed, and that is the user's
decision: **never destroy anything without explicit confirmation.**
Show the user what it is, what it has cost so far, and the command the output printed -
`destroy.py --instance <id> --yes` - then wait for a clear yes.
A failed verification is a reason to look at the logs, not a standing authorisation to
tear down: the fix is often a launch argument away, and a destroyed instance takes the
evidence with it.

Verification also sends one request with a wrong key and fails if it is answered: "THE ENDPOINT
IS OPEN" means anyone who finds the port can use the GPU, so treat it as urgent and offer the
destroy command at once. A reply made up entirely of reasoning tokens counts as working.

The verify context probe confirms that a real completion request with the requested
`max_tokens` is accepted. `accepted_tokens` is taken from the server's `usage` when the
server supplies `completion_tokens` or `total_tokens`; it is `None` otherwise. This probe does
not measure the model's true context ceiling.

## Step 6 — report

Hand the user the base URL, the model id, measured TTFT, measured decode rate, $/hr, and a
connect recipe for whatever they said they will use (see the `vastai-manage` skill's
`references/connect-recipes.md`) in the shell dialect for their platform. The deployment
report stores the generated endpoint API key in the protected deployment registry instead of
printing it; JSON output redacts it.

`tokens_per_second` comes from the server's reported completion-token usage when available and
has `tokens_exact: true`. Otherwise it is a streamed-chunk count and is approximate, marked
with `tokens_exact: false`; never present that fallback as an exact token rate.

**Always state this caveat**: the endpoint is exposed over vast.ai's mapped public port,
which is plain HTTP. The generated API key controls access, but traffic is unencrypted.
For anyone who needs confidentiality, offer the `ssh -L` tunnel — **copy the exact command
out of the deployment report** rather than typing one. The report builds it from the
instance's `ssh_host` and `ssh_port`; vast.ai reaches instances through a proxy host, not
their public IP, so a command built from the IP and the mapped API port does not work. When
vast.ai has not reported those two fields the report says so instead of printing a command,
and the user reads them from the instance's page in the vast.ai console.

Then use `http://localhost:8000/v1` as the base URL. This bundle does not do TLS termination.

Always end by naming the hourly cost and the destroy command. A forgotten instance bills until
it is destroyed.

## Exit status

The normal CLIs return 0 on success and 1 on an operational failure. `find_offers.py` returns
1 when no offers match after all enabled searches. `deploy.py` returns 0 for a successful
dry-run or completed deployment, 1 for deployment/setup failure, and 2 for the explicit
no-`--yes` approval refusal. Argument-parser usage errors use argparse's status 2.

## References

- `references/vast-api.md` — the REST fields that bite
- `references/vllm-launch.md`, `references/sglang-launch.md`, `references/llamacpp-launch.md`
- `references/troubleshooting.md` — startup OOM, gated models, unreachable ports, and the rest
