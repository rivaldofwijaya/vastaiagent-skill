# llm-vastai-deployer

A portable agent-skill bundle that recommends the most cost-effective GPU configuration for
serving a given LLM, then deploys it on [vast.ai](https://vast.ai), verifies it serves real
traffic, and manages its cost and lifecycle.

It works on any agent harness that can read a markdown file and run a shell command, on
Windows, macOS, and Linux.

## Requirements

**A Python 3.9 or newer interpreter. That is the entire runtime dependency list.**

No pip install, no virtualenv, no Node.js, no `ssh` binary on the core path, no `git` needed
at runtime, and no vast.ai CLI — every vast.ai operation goes through its REST API using only
the standard library. Model metadata is fetched from Hugging Face over HTTPS using the same
standard-library runtime. You also need a vast.ai account and API key for live operations, and
an `HF_TOKEN` if you want to serve a gated model. `pytest` is development-only.

## Install

Clone (or download and unpack — see below) anywhere you like:

```
git clone https://github.com/<owner>/llm-vastai-deployer.git
```

**Without git:** download the repository zip from the project page and unpack it. Nothing in
the bundle needs `.git` to exist or the checkout to be writable — all state is written to
`~/.vastai-llm/`.

For live vast.ai operations, set your vast.ai key:

```
POSIX shell:  export VASTAI_API_KEY=<your-key>
PowerShell:   $env:VASTAI_API_KEY="<your-key>"
cmd.exe:      set VASTAI_API_KEY=<your-key>
```

This is runtime configuration, not an installation requirement. A gated Hugging Face model
also needs `HF_TOKEN`, supplied to the sizing/deploy workflow when requested.

Verify everything is in place:

```
python3 scripts/preflight.py
```

Use the Python 3.9+ interpreter available on your platform if its command is not `python3`.

## Install matrix

| Harness | What to do |
|---|---|
| **Claude Code** | Use `adapters/claude-code/` as an optional plugin directory, or point the harness directly at `skills/`. The adapter is a convenience only — the bundle works without it. |
| **Codex** | Make the checkout path available to your `AGENTS.md` discovery configuration, or reference `AGENTS.md` at the bundle root from your project's own `AGENTS.md`. |
| **opencode** | Add the checkout to the instructions/skills paths in `opencode.json`, pointing at `skills/`. |
| **Hermes** | Register the bundle root as a skills directory; it discovers `skills/*/SKILL.md`. |
| **openclaw** | Register the bundle root as a skills directory; it discovers `skills/*/SKILL.md`. |
| **Any other harness** | If it can read a markdown file and run a shell command, it can use this bundle. Point it at `skills/` (three `SKILL.md` files) or at `AGENTS.md` (a short index of the three). No harness-specific step is required. |

If a harness needs something extra, that adapter belongs under `adapters/` and is additive.
The bundle contains no harness-specific identifiers or tool names. Third-party client tools
named in connect recipes are examples, not dependencies.

`VASTAI_LLM_ROOT` is supported as an **optional** override for unusual installs (a
system-wide or read-only deployment where the skill file has been relocated away from the
scripts). No documented install path requires setting it: the skills locate the scripts by
walking upward from the skill file until they find `scripts/vastlib/`.

## What it does

**Sizing.** Reads the model's real `config.json` and, when present, its safetensors index from
Hugging Face; computes weight, KV cache, and overhead memory (using `num_key_value_heads`, so
GQA models are not overestimated by 4-8x); filters GPUs by tensor-parallel divisibility; and
renders up to three options — cheapest, best value, and one with headroom — plus a deploy plan.
Sizing itself does not invent or include prices. `find_offers.py` prices the recommended
configuration recorded in the state directory's `deploy-plan-<label>.json`; pricing an
alternative means re-running `size_model.py` with that alternative's requirements.

**Deployment.** Preflight (interpreter, credentials, live auth, balance), live offer search,
an approval gate showing hourly, daily, and monthly cost, instance creation with a generated
endpoint bearer token passed through a container environment variable, registration *before*
waiting, a wait for the model server, and a real completion with measured TTFT and tokens/sec.

**Management.** The registry joined against live API state with drift reconciliation, cost
rollups, budget and idle warnings (warnings only — nothing is ever destroyed automatically),
container logs, connect recipes for common clients, and teardown with remote-state
confirmation.

## Shipped command-line tools

The bundle ships these seven standard-library CLIs:

| CLI | Purpose |
|---|---|
| `scripts/preflight.py` | Check interpreter, credentials, live authentication, balance, and state setup. |
| `scripts/size_model.py` | Read a model configuration and write a sizing/deploy plan. |
| `scripts/find_offers.py` | Search and rank live rentable vast.ai offers for a plan. |
| `scripts/verify_endpoint.py` | Verify endpoint health, completion behavior, and measurements. |
| `scripts/deploy.py` | Create, register, wait for, and verify a billable deployment. |
| `scripts/status.py` | Reconcile deployments, costs, live status, warnings, and connection details. |
| `scripts/destroy.py` | Preview and explicitly confirm teardown of billable deployments. |

## Skills

The three portable skills are `llm-sizing`, `vastai-deploy`, and `vastai-manage`; their entry
points are `skills/llm-sizing/SKILL.md`, `skills/vastai-deploy/SKILL.md`, and
`skills/vastai-manage/SKILL.md`.

## State and secrets

State lives in `$VASTAI_LLM_HOME`, defaulting to `~/.vastai-llm/`. It holds the deployment
registry, deploy plans, and deployment-attempt breadcrumbs. Nothing is ever written inside the
bundle directory.

The registry file is `deployments.json` and contains endpoint bearer tokens. A newly created
POSIX state directory is given mode `0700`; registry writes attempt mode `0600`. Windows uses
`icacls` to restrict the file. **If hardening fails, the tool warns you, names the file, and
continues** — it never claims protection it did not achieve. The registry is a single-user
local file with no concurrency control.

## Security

TLS verification is never disabled for the HTTPS API clients. A missing or unusable CA bundle
fails with remediation; the connection is never downgraded. The vast.ai account API key is
sent in the REST `Authorization` header. The generated endpoint API key is passed to the
container through its stack-specific environment variable (`VLLM_API_KEY`, `SGLANG_API_KEY`,
or `LLAMA_API_KEY`), never on the server command line. The endpoint bearer token and the
vast.ai API key are redacted from CLI output and JSON. The endpoint bearer key is not printed
by reports or management commands.

Deployed endpoints are exposed over vast.ai's mapped public port, which is **plain HTTP**. The
generated API key controls access, but traffic is unencrypted and the port is reachable from
the internet unless the user tunnels it. For confidentiality, use the recommended tunnel:

```
ssh -N -L 8000:localhost:8000 -p <ssh-port> root@<ip>
```

Then use `http://localhost:8000/v1` as the base URL. This bundle does not do TLS provisioning.

## Money and lifecycle warnings

`deploy.py` is the only script that creates a billable instance. It shows hourly, daily, and
monthly cost before creation and refuses to proceed without `--yes`; `--dry-run` does not
create anything. It refuses a duplicate non-destroyed `--label` unless `--force` is supplied.
Use `--force` only after deliberately approving the second billing instance.

If endpoint verification fails, the instance remains running and billing. Destroy it with
`destroy.py --instance <id> --yes` after reviewing the failure. `status.py` exits non-zero on
integrity warnings such as missing registry rows for live instances, unidentifiable live
instances, or leftover deployment breadcrumbs; budget and idle warnings are informational.
A stopped instance is **not** a destroyed instance: it still exists and may still incur
charges.

## Not in scope

Fine-tuning or training, multi-node clustering, load balancing across instances, TLS
termination with owned domains, vast.ai Serverless / autoscaler groups, non-vast.ai providers,
and performing quantization.

The `deploy-plan-<label>.json` file records only the recommended configuration. `find_offers.py`
prices that one; pricing an alternative requires re-running `size_model.py` with the
alternative requirements. The registry is a single-user local file with no concurrency
control.

## Development

```
python3 -m pip install pytest
python3 -m pytest
```

The suite passes with no `VASTAI_API_KEY` set and no network access, and no test ever creates a
billable instance. `tests/test_contract_lint.py` mechanically enforces the portability
contract and fails the build on any violation — harness identifiers, `open()` without an
explicit encoding, `shell=True`, string-concatenated paths, hardcoded temporary-directory
paths, developer absolute paths, or a non-stdlib import under `scripts/`.
