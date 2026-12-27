# vastaiagent-skill

Deploy and manage an LLM inference endpoint on [vast.ai](https://vast.ai) from your AI coding
agent. It picks a cost-effective GPU configuration for a given model, rents the machine, starts
vLLM, SGLang, or llama.cpp behind an OpenAI-compatible API, checks that the endpoint really
answers, and then tracks what it is costing you until you tear it down.

It is a bundle of agent skills plus plain Python CLIs. Any agent harness that can read a
markdown file and run a shell command can use it, on Windows, macOS, and Linux. You can also
run every command yourself without an agent.

## Requirements

A Python 3.9 or newer interpreter. That is the whole runtime dependency list.

There is no pip install, no virtualenv, no Node.js, no `ssh` binary on the core path, no `git`
needed at runtime, and no vast.ai CLI. Every vast.ai operation goes through the vast.ai REST
API using only the standard library, and model metadata is read from Hugging Face over HTTPS
the same way. For live operations you need a vast.ai account and API key, plus an `HF_TOKEN` if
you want to serve a gated model. `pytest` is used for development only.

## Install

Clone the repository anywhere you like:

```
git clone https://github.com/rivaldofwijaya/vastaiagent-skill.git
```

Without git, download the repository zip from the project page and unpack it. Nothing in the
bundle needs `.git` to exist or the checkout to be writable, because all state is written to
`~/.vastai-llm/`.

Set your vast.ai key for live operations:

```
POSIX shell:  export VASTAI_API_KEY=<your-key>
PowerShell:   $env:VASTAI_API_KEY="<your-key>"
cmd.exe:      set VASTAI_API_KEY=<your-key>
```

That is runtime configuration, not an install step. A gated Hugging Face model also needs
`HF_TOKEN`, which you supply to the sizing or deploy workflow when it asks.

Check that everything is in place:

```
python3 scripts/preflight.py
```

This also registers the first SSH public key in `~/.ssh` with your vast.ai account if it is not
there yet. Use whatever the Python 3.9+ command is called on your platform if it is not `python3`.

## Install matrix

| Harness | What to do |
|---|---|
| Claude Code | Install it as a plugin: `claude plugin marketplace add rivaldofwijaya/vastaiagent-skill`, then `claude plugin install vastaiagent-skill@vastaiagent-skill`. The manifest in `.claude-plugin/` is a convenience; you can also point the harness straight at `skills/`. |
| Codex | Make the checkout path available to your `AGENTS.md` discovery configuration, or reference the bundle root `AGENTS.md` from your project's own `AGENTS.md`. |
| opencode | Add the checkout to the instructions or skills paths in `opencode.json`, pointing at `skills/`. |
| Hermes | Register the bundle root as a skills directory. It discovers `skills/*/SKILL.md`. |
| openclaw | Register the bundle root as a skills directory. It discovers `skills/*/SKILL.md`. |
| Any other harness | If it can read a markdown file and run a shell command, it can use this bundle. Point it at `skills/` (three `SKILL.md` files) or at `AGENTS.md`, a short index of the three. No harness-specific step is required. |

If a harness needs something extra, such as the Claude Code manifest in `.claude-plugin/`, it is
additive and lives outside `skills/` and `scripts/`. The bundle itself contains no harness-specific identifiers or tool names. Third-party client tools
named in the connect recipes are examples, not dependencies.

`VASTAI_LLM_ROOT` is an optional override for unusual installs, such as a system-wide or
read-only deployment where the skill file has been moved away from the scripts. No documented
install path needs it: the skills find the scripts by walking upward from the skill file until
they hit `scripts/vastlib/`.

**Split install** — skills under your harness's convention directory (e.g. `.claude/skills/`
for Claude Code) and this checkout elsewhere (e.g. `.claude/vastaiagent-skill/`). Set
`VASTAI_LLM_ROOT` to the checkout so the skills resolve it in one step instead of searching:
`export VASTAI_LLM_ROOT=/path/to/vastaiagent-skill` (PowerShell:
`$env:VASTAI_LLM_ROOT="..."`; cmd: `set VASTAI_LLM_ROOT=...`). Without it the skills still
find the checkout by globbing one level down from each directory the upward walk visited,
but the environment variable is unambiguous and survives any repackaging.

## What it does

### Sizing

Reads the model's real `config.json`, published parameter count, and file sizes from Hugging
Face. It computes weight, KV cache, and overhead memory using `num_key_value_heads`, so
grouped-query-attention models are not overestimated by 4 to 8 times. It filters GPUs by
tensor-parallel divisibility and gives you up to three options: cheapest, best value, and one
with headroom, along with a deploy plan.

A `--context` beyond the model's trained `max_position_embeddings` is refused. The script names
both numbers and offers two ways forward: re-run at the native maximum, or pass
`--allow-context-extension` to accept RoPE/YaRN extension, which degrades quality and prices
hardware you may not need. `--max-gpus` caps the GPU count the search will consider; it is a
ceiling, not a pin, so `--max-gpus 1` prices the model on a single card while `--max-gpus 2`
still lets a one-card answer win.

Sizing does not invent or include prices. It does estimate the one-off download volume the
deployment will be billed for, from the repository's real per-file sizes where the API reports
them. `find_offers.py` prices the recommended configuration stored in
`deploy-plan-<label>.json`. To price a different option, re-run `size_model.py` with that
option's requirements.

### Deployment

Preflight covers interpreter, credentials, state setup, live authentication, account balance,
and a registered SSH key. Given a projected cost it can break the balance check down by compute
and transfer, so a refusal says which part your credit failed to cover. Then comes a live offer
search, an approval gate that shows hourly, daily, and monthly cost, and instance creation with
a generated endpoint bearer token passed in through a container environment variable. The deployment is registered before the wait begins, so a crash mid-wait still leaves
you a record of what is billing. Finally it waits for the model server and runs a real
completion with measured time to first token and tokens per second.

### Management

The registry is joined against live API state with drift reconciliation. You get cost rollups,
budget and idle warnings, container logs, connect recipes for common clients, and teardown that
confirms against remote state. Warnings are only warnings. Nothing is ever destroyed
automatically.

### Cost

`status.py` and `destroy.py` report compute, one-off inbound transfer, and storage as separate
figures with an all-in total. Only compute is measured; transfer and storage are estimates, so
they carry a `~` and name the inputs they were derived from. Quoting compute alone understated
one measured session's bill by 37%.

Unknown is never reported as zero. A rate the tool does not have reads `unknown`, and a real
charge too small to show in cents reads `<$0.01` rather than `$0.00`, which would claim it was
free. A total missing any component is labelled incomplete, so a partial figure is never
presented as the whole bill.

## Command-line tools

| CLI | Purpose |
|---|---|
| `scripts/preflight.py` | Check interpreter, credentials, state setup, live authentication, balance, and SSH key. |
| `scripts/size_model.py` | Read a model configuration and write a sizing and deploy plan. |
| `scripts/find_offers.py` | Search and rank live rentable vast.ai offers for a plan. |
| `scripts/verify_endpoint.py` | Verify endpoint health, completion behavior, and measurements. |
| `scripts/deploy.py` | Create, register, wait for, and verify a billable deployment. |
| `scripts/status.py` | Reconcile deployments, costs, live status, warnings, and connection details. |
| `scripts/destroy.py` | Preview and explicitly confirm teardown of billable deployments. |

## Skills

Three portable skills, one per stage of the job:

| Skill | Entry point |
|---|---|
| `llm-sizing` | `skills/llm-sizing/SKILL.md` |
| `vastai-deploy` | `skills/vastai-deploy/SKILL.md` |
| `vastai-manage` | `skills/vastai-manage/SKILL.md` |

## State and secrets

State lives in `$VASTAI_LLM_HOME`, which defaults to `~/.vastai-llm/`. It holds the deployment
registry, deploy plans, and deployment-attempt breadcrumbs. Nothing is ever written inside the
bundle directory.

The registry file is `deployments.json` and it contains endpoint bearer tokens. A newly created
POSIX state directory gets mode `0700`, and registry writes attempt mode `0600`. On Windows the
file is restricted with `icacls`. If hardening fails, the tool warns you, names the file, and
continues. It never claims protection it did not achieve. The registry is a single-user local
file with no concurrency control.

## Security

TLS verification is never disabled for the HTTPS API clients. A missing or unusable CA bundle
fails with remediation instead of downgrading the connection.

The vast.ai account API key is sent in the REST `Authorization` header. The generated endpoint
API key reaches the container through its stack-specific environment variable (`VLLM_API_KEY`,
`SGLANG_API_KEY`, or `LLAMA_API_KEY`), never on the server command line. SGLang does not read
its variable, so the startup script moves the key into a private config file for it.
Verification sends a wrong key as well and fails if the endpoint answers it. Both the endpoint
bearer token and the vast.ai API key are redacted from CLI output and JSON, and the endpoint
bearer key is not printed by reports or management commands; `status.py connect <id> --write-env
<file>` saves it to a new private file for you to load.

Deployed endpoints are exposed on vast.ai's mapped public port, which is plain HTTP. The
generated API key controls access, but traffic is unencrypted and the port is reachable from
the internet unless you tunnel it. For confidentiality, use the tunnel:

```
ssh -N -L 8000:localhost:8000 -p <ssh-port> root@<ssh-host>
```

The deployment report prints this command filled in; the host is vast.ai's proxy, not the
instance's public IP. Then use `http://localhost:8000/v1` as your base URL. This bundle does not provision TLS.

## Money and lifecycle

`deploy.py` is the only script that creates a billable instance. It shows hourly, daily, and
monthly cost before creation and refuses to proceed without `--yes`. `--dry-run` creates
nothing. It refuses a duplicate non-destroyed `--label` unless you pass `--force`, so use
`--force` only when you have deliberately approved a second billing instance.

The hourly rate is not the whole bill. The model download is inbound transfer, billed once at
startup at the offer's per-GB rate, and it is paid in full even by a run that fails to load.
Storage is billed against the provisioned disk for as long as the instance exists.
`find_offers.py` shows the estimated one-off transfer in its own column, and `status.py` and
`destroy.py` report both alongside compute.

If endpoint verification fails, the instance stays running and keeps billing. Destroy it with
`destroy.py <id> --yes` or `destroy.py --instance <id> --yes` — both tools take either form —
once you have reviewed the failure.

`status.py` exits non-zero on integrity warnings, such as a live instance with no registry row,
an unidentifiable live instance, or leftover deployment breadcrumbs. Budget and idle warnings
are informational.

A stopped instance is not a destroyed instance. It still exists and may still cost you money.
That includes an interruptible instance that was outbid: it is stopped, and its storage keeps
billing. `deploy.py` bids the offer's minimum on an interruptible plan unless you pass
`--bid-price`.

## Not in scope

Fine-tuning and training, multi-node clustering, load balancing across instances, TLS
termination with owned domains, vast.ai Serverless and autoscaler groups, non-vast.ai
providers, and running quantization yourself.

`deploy-plan-<label>.json` records only the recommended configuration. `find_offers.py` prices
that one, so pricing an alternative means re-running `size_model.py` with the alternative
requirements.

## Development

```
python3 -m pip install pytest
python3 -m pytest
```

The suite passes with no `VASTAI_API_KEY` set and no network access, and no test ever creates a
billable instance. `dev/tests/test_contract_lint.py` enforces the portability contract
mechanically and fails the build on any violation: harness identifiers, `open()` without an
explicit encoding, `shell=True`, string-concatenated paths, hardcoded temporary-directory
paths, developer absolute paths, or a non-stdlib import under `scripts/`.
