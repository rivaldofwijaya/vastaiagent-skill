"""Preflight checks that run before any operation that costs money.

Each failing check reports the exact remediation for the caller's platform and
stops the run. There is no degraded mode.
"""

import argparse
import json
import os
import sys

from vastlib import api, console, hf, paths, sshkeys
from vastlib.redaction import redact

MIN_PYTHON = (3, 9)


def env_set_command(name, value_placeholder):
    """The same variable assignment in all three shell dialects we support."""
    return (
        "  POSIX shell:  export {name}={value}\n"
        "  PowerShell:   $env:{name}=\"{value}\"\n"
        "  cmd.exe:      set {name}={value}"
    ).format(name=name, value=value_placeholder)


def _result(name, ok, detail, remediation="", status=None):
    result = {"name": name, "ok": ok, "detail": detail, "remediation": remediation}
    if status is not None:
        result["status"] = status
    return result


def check_interpreter():
    version = sys.version_info
    detail = "Python {}.{}.{} at {}".format(
        version[0], version[1], version[2], sys.executable
    )
    if tuple(version[:2]) < MIN_PYTHON:
        return _result(
            "interpreter", False, detail,
            "This bundle requires Python 3.9 or later. Install it from python.org "
            "(Windows/macOS) or your package manager (Linux: `sudo apt-get install "
            "python3`), then re-run using that interpreter. Do not guess a path.",
        )
    return _result("interpreter", True, detail)


def check_credentials():
    key = api.load_api_key()
    if not key:
        return _result(
            "credentials", False, "no vast.ai API key found",
            "Create a key at https://cloud.vast.ai/account/ and set it:\n"
            + env_set_command("VASTAI_API_KEY", "<your-key>")
            + "\n(A ~/.vast_api_key file from the official CLI is also read, if present.)",
        )
    return _result("credentials", True, "API key found ({} characters)".format(len(key)))


def check_state_dir():
    try:
        directory = paths.state_dir()
    except OSError as exc:
        return _result(
            "state_dir", False, "cannot create state directory: {}".format(exc),
            "Set VASTAI_LLM_HOME to a writable directory:\n"
            + env_set_command("VASTAI_LLM_HOME", "<writable-path>"),
        )
    return _result("state_dir", True, "state directory: {}".format(directory))


def check_auth(client):
    api_key = getattr(client, "api_key", None) or api.load_api_key()
    try:
        user = client.current_user()
    except api.TlsError as exc:
        return _result("auth", False, redact(str(exc), api_key), api.tls_remediation())
    except api.AuthError as exc:
        return _result(
            "auth", False, "vast.ai rejected the API key: {}".format(
                redact(str(exc), api_key)),
            "The key is present but not valid. Re-copy it from "
            "https://cloud.vast.ai/account/ and set it again:\n"
            + env_set_command("VASTAI_API_KEY", "<your-key>"),
        )
    except api.ApiError as exc:
        return _result(
            "auth", False, "could not reach the vast.ai API: {}".format(
                redact(str(exc), api_key)),
            "Check network connectivity. If you are behind a proxy, set HTTPS_PROXY:\n"
            + env_set_command("HTTPS_PROXY", "http://proxy:8080"),
        )
    amount, field = spendable_balance(user)
    balance_text = "{} ${:.2f}".format(field, amount) if amount is not None else "balance unknown"
    result = _result(
        "auth", True,
        "authenticated as {}, {}".format(
            user.get("email", "unknown"), balance_text
        ),
    )
    result["user"] = user
    return result


def check_ssh_access(client, home=None):
    """Confirm the account has a usable SSH key, registering the local one if needed.

    `runtype: "ssh"` is sent on every instance this bundle creates, but a key is a
    vast.ai *account* setting: without one the instance has no way in and a boot
    failure leaves the container log as the only evidence. Failing here is
    deliberate - the alternative is billing an instance with no diagnostic path.
    """
    keys = sshkeys.local_public_keys(home=home)
    if not keys:
        return _result(
            "ssh_access", False, "no SSH public key found in ~/.ssh",
            sshkeys.KEYGEN_REMEDIATION,
        )
    chosen = keys[0]
    try:
        outcome = sshkeys.ensure_registered(client, chosen["key"])
    except ValueError:
        return _result(
            "ssh_access", False,
            "{} could not be parsed as an SSH public key".format(chosen["path"].name),
            sshkeys.KEYGEN_REMEDIATION,
        )
    except api.TlsError as exc:
        return _result("ssh_access", False, redact(str(exc), _client_key(client)),
                       api.tls_remediation())
    except api.ApiError as exc:
        return _result(
            "ssh_access", False,
            "could not check the account's SSH keys: {}".format(
                redact(str(exc), _client_key(client))),
            "Retry, and check https://cloud.vast.ai/manage-keys/ if it persists. The key "
            "is what makes a failed deployment diagnosable; do not deploy without it.",
        )
    return _result(
        "ssh_access", True,
        "{} is {}".format(chosen["path"].name, outcome["detail"]),
    )


def check_hugging_face(model=None, token=None, opener=None):
    """Confirm the weights this run needs can actually be fetched, before renting a GPU.

    This is the cheapest check in the file and guards the most expensive failure mode:
    a gated repository 401s inside the container, which happens AFTER the full inbound
    transfer has been billed and while the instance is already renting by the hour.
    Nothing else in this file looks at Hugging Face at all.

    With --model it settles the question outright. Without one it can only validate the
    token, so a missing token is reported as could-not-verify rather than as a pass: an
    ungated model genuinely does not need one.
    """
    token = token if token is not None else os.environ.get("HF_TOKEN")
    if model:
        try:
            hf.probe_serving_repo(model, token=token, opener=opener)
        except hf.GatedModelError as exc:
            return _result(
                "hugging_face", False,
                "{} cannot be read with the current credentials".format(model), str(exc))
        except hf.RepoNotFoundError as exc:
            return _result("hugging_face", False, str(exc),
                           "Check the repository id against the model page.")
        except hf.ModelInfoError as exc:
            return _result(
                "hugging_face", True, str(exc),
                "Hugging Face could not be reached to check {}. The deployment will "
                "download from it on a billing instance; re-run this check before "
                "spending.".format(model),
                status="could-not-verify")
        detail = "{} is readable".format(model)
        return _result("hugging_face", True,
                       detail + (" with HF_TOKEN" if token else " without a token"))
    if not token:
        return _result(
            "hugging_face", True, "no HF_TOKEN set and no --model given to check",
            "An ungated model needs no token. A gated one 401s inside the container "
            "after the transfer is billed, so pass --model <repo> here to settle it, or "
            "set HF_TOKEN:\n" + env_set_command("HF_TOKEN", "hf_..."),
            status="could-not-verify")
    try:
        account = hf.whoami(token, opener=opener)
    except hf.ModelInfoError as exc:
        return _result("hugging_face", True, str(exc),
                       "Hugging Face could not be reached to validate HF_TOKEN.",
                       status="could-not-verify")
    if account is None:
        return _result(
            "hugging_face", False, "HF_TOKEN is set but Hugging Face rejected it",
            "The token is revoked, mistyped, or truncated. Create a read token at "
            "https://huggingface.co/settings/tokens and set it again:\n"
            + env_set_command("HF_TOKEN", "hf_..."))
    return _result("hugging_face", True, "HF_TOKEN is valid ({})".format(account))


def _client_key(client):
    return getattr(client, "api_key", None) or api.load_api_key()


def spendable_balance(user):
    """Return (amount, field_name) for the account's spendable balance.

    vast.ai's credit-only accounts report their real spendable figure in
    `credit`, not `balance` (`balance` is 0 and unrelated on those accounts).
    Prefer `credit` when it is present and numeric, falling back to `balance`.
    Never sum the two. Returns (None, None) when neither field is a usable
    number, so callers can report "unable to determine" instead of $0.00.
    """
    for field in ("credit", "balance"):
        value = user.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value), field
    return None, None


def _projection_detail(projected_usd, projected_transfer_usd):
    """Describe the projection, naming the transfer portion when the caller gave one.

    projected_usd is the caller's SINGLE TOTAL - compute plus transfer. The transfer
    figure is the portion of it, shown so a refusal can say which part the credit failed
    to cover. It is never added on top: that would double-count and refuse affordable
    deployments.
    """
    if projected_transfer_usd is None:
        return "projected run cost ${:.2f}".format(projected_usd)
    compute = projected_usd - projected_transfer_usd
    return ("projected run cost ${:.2f} (compute ${:.2f} + estimated one-off transfer "
            "{})".format(projected_usd, compute,
                         console.money_estimate(projected_transfer_usd)))


def check_balance(user, projected_usd, projected_transfer_usd=None):
    amount, field = spendable_balance(user)
    projection = _projection_detail(projected_usd, projected_transfer_usd)
    if amount is None:
        detail = (
            "balance unknown (no numeric `credit` or `balance` field in the account "
            "response), {}".format(projection)
        )
        return _result(
            "balance", True, detail,
            "vast.ai did not return a usable credit or balance figure, so this could not "
            "be checked. Confirm you have enough funds at "
            "https://cloud.vast.ai/billing/ before deploying.",
            status="could-not-verify",
        )
    detail = "{} ${:.2f}, {}".format(field, amount, projection)
    if projected_usd and amount < projected_usd:
        return _result(
            "balance", False, detail,
            "Add credit at https://cloud.vast.ai/billing/ before deploying, or choose a "
            "cheaper offer. vast.ai destroys instances when the balance runs out. Note "
            "the one-off transfer is paid in full even by a run that fails to load.",
            status="failed",
        )
    return _result("balance", True, detail, status="verified")


def run_all(projected_usd=0.0, client=None, projected_transfer_usd=None, model=None,
            hf_token=None):
    checks = []

    for check in (check_interpreter, check_credentials, check_state_dir):
        result = check()
        checks.append(result)
        if not result["ok"]:
            return {"ok": False, "checks": checks}

    live_client = client or api.VastClient(api.load_api_key())
    auth = check_auth(live_client)
    user = auth.pop("user", None)
    checks.append(auth)
    if not auth["ok"]:
        return {"ok": False, "checks": checks}

    ssh_access = check_ssh_access(live_client)
    checks.append(ssh_access)
    if not ssh_access["ok"]:
        return {"ok": False, "checks": checks}

    hugging_face = check_hugging_face(model=model, token=hf_token)
    checks.append(hugging_face)
    if not hugging_face["ok"]:
        return {"ok": False, "checks": checks}

    balance = check_balance(user, projected_usd, projected_transfer_usd)
    checks.append(balance)
    return {"ok": balance["ok"], "checks": checks}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check everything needed before spending money.")
    parser.add_argument("--projected-usd", type=float, default=0.0,
                        help="projected cost of the run being prepared")
    parser.add_argument("--projected-transfer-usd", type=float, default=None,
                        help="the estimated one-off transfer portion OF --projected-usd "
                             "(find_offers.py reports it as transfer_usd_once); shown as "
                             "a breakdown, never added on top")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    parser.add_argument("--model", default=None,
                        help="Hugging Face repo id the run will serve; checked for "
                             "readability with the current HF_TOKEN before any GPU is "
                             "rented")
    parser.add_argument("--offline", action="store_true",
                        help="skip the live auth and balance checks")
    options = parser.parse_args(argv)

    if options.offline:
        checks = [check_interpreter(), check_credentials(), check_state_dir()]
        result = {"ok": all(check["ok"] for check in checks), "checks": checks}
    else:
        result = run_all(options.projected_usd,
                         projected_transfer_usd=options.projected_transfer_usd,
                         model=options.model)

    if options.json:
        console.emit(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1

    console.emit(console.heading("Preflight"))
    for check in result["checks"]:
        if check.get("status") == "could-not-verify":
            console.warn("{}: {}".format(check["name"], check["detail"]))
            console.emit(check["remediation"])
        elif check["ok"]:
            console.ok("{}: {}".format(check["name"], check["detail"]))
        else:
            console.emit("✗ {}: {}".format(check["name"], check["detail"]))
            console.emit(check["remediation"])
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
