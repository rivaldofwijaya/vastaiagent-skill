"""Tear down a deployment, with the cost of the decision shown first.

The registry row is kept after destruction, marked `destroyed` with its final cost.
It is the only record of what the instance cost.
"""

import argparse
import json
import sys
import time

import status
from status import format_utc
from vastlib import api, console, paths, registry
from vastlib.registry import TERMINATED_STATES
from vastlib.redaction import redact

CONFIRM_ATTEMPTS = 3
CONFIRM_POLL_S = 1
CONFIRMED_GONE = "confirmed_gone"
TEARDOWN_IN_PROGRESS = "teardown_in_progress"
UNCONFIRMED = "unconfirmed"

CONFIRMED_GONE_STATES = frozenset(TERMINATED_STATES) | frozenset({
    "deleted", "removed", "terminated",
})
TEARDOWN_IN_PROGRESS_STATES = frozenset({
    "deleting", "destroying", "terminating",
})
STOPPED_FAMILY_STATES = frozenset({
    "stopped", "stopping", "shutdown", "exited",
})


def _redact(text, *secrets_to_hide):
    return redact(text, *secrets_to_hide)


def _row_secrets(row, client=None):
    secrets_to_hide = [row.get("api_key")]
    if client is not None:
        secrets_to_hide.append(getattr(client, "api_key", None))
    return tuple(secret for secret in secrets_to_hide if secret)


def _format_cost(value):
    if value is None:
        return "unknown"
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return "unknown"
    return console.money_measured(value)


def _format_rate(row):
    rate = registry.hourly_rate_usd(row)
    if rate is None:
        return "unknown"
    return "${:.3f}/hr".format(rate)


def teardown_summary(row: dict, now: int) -> str:
    created_at = registry.created_at_epoch(row)
    if created_at is None:
        created = "unknown (uptime unknown)"
    else:
        uptime_hours = max(0, int(now) - created_at) / 3600.0
        created = "{} ({:.1f} hours ago)".format(
            format_utc(created_at), uptime_hours)
    text = "\n".join([
        "  instance : {} ({})".format(row.get("instance_id"), row.get("label")),
        "  model    : {}".format(row.get("model")),
        "  gpu      : {} x{}".format(row.get("gpu_name"), row.get("num_gpus")),
        "  created  : {}".format(created),
        "  rate     : {}".format(_format_rate(row)),
        "  cost so far:",
    ] + status._cost_breakdown_lines(row, now, indent="    ") + [
        "  endpoint : http://{}:{}/v1 (will stop answering immediately)".format(
            row.get("public_ipaddr"), row.get("external_port")),
    ])
    return _redact(text, row.get("api_key"))


def _is_not_found(exc):
    return getattr(exc, "status", None) == 404


def _breadcrumb_matches_instance(payload, instance_id):
    if not isinstance(payload, dict):
        return False
    recorded_id = payload.get("instance_id")
    if recorded_id is None or recorded_id == "" or isinstance(recorded_id, bool):
        return False
    try:
        return int(recorded_id) == int(instance_id)
    except (TypeError, ValueError, OverflowError):
        return False


def _cleanup_breadcrumbs(instance_id, secrets_to_hide):
    try:
        breadcrumbs = sorted(paths.state_dir().glob("deploy-attempt-*.json"))
    except OSError as exc:
        return " Could not inspect deployment breadcrumbs: {}. Left them in place. " \
               "Check status.py.".format(_redact(str(exc), *secrets_to_hide))
    if not breadcrumbs:
        return ""

    unresolved = []
    for breadcrumb in breadcrumbs:
        if not breadcrumb.is_file():
            unresolved.append(breadcrumb.name)
            continue
        try:
            payload = paths.read_json(breadcrumb, default=None)
        except (OSError, TypeError, ValueError):
            unresolved.append(breadcrumb.name)
            continue
        if not _breadcrumb_matches_instance(payload, instance_id):
            unresolved.append(breadcrumb.name)
            continue
        try:
            breadcrumb.unlink()
        except OSError:
            unresolved.append(breadcrumb.name)

    cleanup_note = ""
    if unresolved:
        names = ", ".join(_redact(name, *secrets_to_hide) for name in sorted(unresolved))
        cleanup_note = " Breadcrumb(s) {} left in place; only a breadcrumb with " \
                       "matching instance_id is removed. Check status.py.".format(names)
    removed = len(breadcrumbs) - len(unresolved)
    if removed:
        cleanup_note = " Resolved and removed {} matching breadcrumb(s).".format(removed) + \
                       cleanup_note
    return cleanup_note


def _failure_detail(row, instance_id, exc, secrets_to_hide):
    status = row.get("status") or "unknown"
    return _redact(
        "DESTROY FAILED for instance {}: {}. The registry row remains marked as {} "
        "and may still be billing. Check status.py before retrying.".format(
            instance_id, str(exc), status),
        *secrets_to_hide)


def _record_confirmed_gone(row, instance_id, now, secrets_to_hide):
    final_cost = registry.accrued_cost_usd(row, now)
    fields = {
        "status": "destroyed",
        "destroyed_at": int(now),
        "last_seen_at": int(now),
    }
    if final_cost is not None:
        fields["final_cost_usd"] = final_cost
    try:
        updated = registry.update(instance_id, **fields)
    except Exception as exc:
        return {"ok": False, "destroyed": True,
                "detail": _redact(
                    "instance {} was confirmed gone remotely, but registry reconciliation "
                    "failed: {}. Check status.py.".format(instance_id, exc),
                    *secrets_to_hide)}
    if updated is None:
        return {"ok": False, "destroyed": True,
                "detail": "instance {} was confirmed gone remotely, but its registry row "
                          "could not be marked destroyed. Check status.py.".format(instance_id)}
    detail = "instance {} was confirmed gone remotely; registry marked destroyed".format(
        instance_id)
    if final_cost is not None:
        detail += " after {} of billing".format(_format_cost(final_cost))
    detail += "." + _cleanup_breadcrumbs(instance_id, secrets_to_hide)
    return {"ok": True, "destroyed": True, "detail": _redact(
        detail, *secrets_to_hide)}


def _record_teardown_in_progress(instance_id, state, secrets_to_hide):
    try:
        updated = registry.update(instance_id, status=state)
    except Exception as exc:
        return {"ok": False, "destroyed": False,
                "detail": _redact(
                    "instance {} teardown is underway in state {!r}, but its registry "
                    "status could not be updated: {}. Check status.py.".format(
                        instance_id, state, exc),
                    *secrets_to_hide)}
    if updated is None:
        return {"ok": False, "destroyed": False,
                "detail": "instance {} teardown is underway in state {!r}, but its "
                          "registry status could not be updated. Check status.py.".format(
                              instance_id, state)}
    return {"ok": True, "destroyed": False,
            "detail": _redact(
                "instance {} teardown is underway in state {!r}; destruction is not yet "
                "confirmed. No destroyed_at or final_cost_usd was recorded. Confirm with "
                "status.py.".format(instance_id, state),
                *secrets_to_hide)}


def _remote_instance(client, instance_id, row, secrets_to_hide):
    checker = getattr(client, "get_instance", None)
    if not callable(checker):
        return {"ok": True, "available": False}
    try:
        instance = checker(instance_id)
    except Exception as exc:
        if _is_not_found(exc):
            return {"ok": True, "available": True, "instance": None}
        return {"ok": False, "available": True,
                "detail": _unconfirmed_detail(
                    row, instance_id, None, exc, secrets_to_hide,
                    request_accepted=False)}
    return {"ok": True, "available": True, "instance": instance}


def _instance_state(instance):
    if not isinstance(instance, dict):
        return str(instance or "unknown").strip().lower()
    state = (instance.get("actual_status") or instance.get("cur_state") or
             instance.get("status") or "unknown")
    return str(state).strip().lower()


def _instance_outcome(instance):
    if instance is None:
        return CONFIRMED_GONE
    state = _instance_state(instance)
    if state in CONFIRMED_GONE_STATES:
        return CONFIRMED_GONE
    if state in TEARDOWN_IN_PROGRESS_STATES:
        return TEARDOWN_IN_PROGRESS
    return UNCONFIRMED


def _unconfirmed_detail(row, instance_id, instance, error, secrets_to_hide,
                        request_accepted=True):
    if error is not None:
        evidence = "confirmation API error: {}".format(str(error))
    elif instance is not None:
        state = _instance_state(instance)
        if state in STOPPED_FAMILY_STATES:
            evidence = (
                "the instance is still present in state {!r}; a stopped instance is not "
                "destroyed, it still exists, and it may still incur charges"
            ).format(state)
        else:
            evidence = "the instance is still present in state {!r}".format(state)
    else:
        evidence = "the remote teardown state could not be verified"
    status = row.get("status") or "unknown"
    if request_accepted:
        opening = "destroy request for instance {} was accepted, but teardown is " \
                  "unconfirmed".format(instance_id)
    else:
        opening = "destruction of instance {} is unconfirmed".format(instance_id)
    return _redact(
        "{}: {}. "
        "The instance may still be billing and the registry row remains marked as {}. "
        "Check status.py.".format(opening, evidence, status),
        *secrets_to_hide)


def _confirm_teardown(client, instance_id, row, secrets_to_hide):
    checker = getattr(client, "get_instance", None)
    if not callable(checker):
        return {"ok": False, "detail": _unconfirmed_detail(
            row, instance_id, None, "client has no get_instance confirmation method",
            secrets_to_hide)}

    last_instance = None
    last_error = None
    for attempt in range(CONFIRM_ATTEMPTS):
        try:
            instance = checker(instance_id)
        except Exception as exc:
            if _is_not_found(exc):
                return {"ok": True, "outcome": CONFIRMED_GONE, "instance": None}
            last_error = exc
        else:
            last_error = None
            last_instance = instance
            outcome = _instance_outcome(instance)
            if outcome != UNCONFIRMED:
                return {"ok": True, "outcome": outcome, "instance": instance}
        if attempt + 1 < CONFIRM_ATTEMPTS:
            time.sleep(CONFIRM_POLL_S)

    return {"ok": False, "detail": _unconfirmed_detail(
        row, instance_id, last_instance, last_error, secrets_to_hide)}


def _is_confirmed_teardown(row):
    # is_billable deliberately treats inferred gone/evicted rows as non-billable for
    # cost reporting, but that inference is not remote teardown confirmation. Only a
    # confirmed destroyed state or destruction timestamp may bypass remote teardown.
    status = str(row.get("status") or "").strip().lower()
    destroyed_at = row.get("destroyed_at")
    return status == "destroyed" or (destroyed_at is not None and destroyed_at != "")


def destroy(client, instance_id: int, now: int, confirmed: bool) -> dict:
    row = registry.get(instance_id)
    if row is None:
        return {"ok": False, "destroyed": False,
                "detail": "instance {} is not tracked in the registry. Check `status.py list` "
                          "for drift, or destroy it in the vast.ai console.".format(instance_id)}
    if not confirmed:
        return {"ok": False, "destroyed": False,
                "detail": "not confirmed; nothing was destroyed"}

    secrets_to_hide = _row_secrets(row, client)
    if _is_confirmed_teardown(row):
        detail = "instance {} is already marked {} in the registry; nothing to destroy.".format(
            instance_id, row.get("status") or "terminated")
        return {"ok": True, "destroyed": False,
                "detail": _redact(detail, *secrets_to_hide)}

    remote = _remote_instance(client, instance_id, row, secrets_to_hide)
    if not remote["ok"]:
        return {"ok": False, "destroyed": False, "detail": remote["detail"]}
    if remote.get("available") and remote.get("instance") is None:
        return _record_confirmed_gone(row, instance_id, now, secrets_to_hide)
    if remote.get("available"):
        initial_outcome = _instance_outcome(remote.get("instance"))
        if initial_outcome == CONFIRMED_GONE:
            return _record_confirmed_gone(row, instance_id, now, secrets_to_hide)
        if initial_outcome == TEARDOWN_IN_PROGRESS:
            return _record_teardown_in_progress(
                instance_id, _instance_state(remote["instance"]), secrets_to_hide)

    try:
        client.destroy_instance(instance_id)
    except Exception as exc:
        if _is_not_found(exc):
            return _record_confirmed_gone(row, instance_id, now, secrets_to_hide)
        return {"ok": False, "destroyed": False,
                "detail": _failure_detail(row, instance_id, exc, secrets_to_hide)}

    confirmation = _confirm_teardown(client, instance_id, row, secrets_to_hide)
    if not confirmation["ok"]:
        return {"ok": False, "destroyed": False,
                "detail": confirmation["detail"]}

    if confirmation["outcome"] == CONFIRMED_GONE:
        return _record_confirmed_gone(row, instance_id, now, secrets_to_hide)
    if confirmation["outcome"] == TEARDOWN_IN_PROGRESS:
        return _record_teardown_in_progress(
            instance_id, _instance_state(confirmation["instance"]), secrets_to_hide)
    return {"ok": False, "destroyed": False,
            "detail": _unconfirmed_detail(
                row, instance_id, confirmation.get("instance"), None, secrets_to_hide)}


def _resolve_selection(options):
    """Which instance(s) this invocation names: (instance_id_or_None, error_message).

    Three failure cases, each with its own message, because the argparse group that used
    to enforce this cannot hold a positional:

      nothing supplied              - the user meant something and typed it wrong
      positional and --instance
        naming DIFFERENT ids        - ambiguous; guessing could destroy the wrong instance
      an instance selector + --all  - contradictory scope

    A positional and --instance naming the SAME id is accepted; it is redundant, not wrong.
    """
    positional = options.instance
    flag = options.instance_flag
    if positional is not None and flag is not None and positional != flag:
        return None, ("two different instance ids were given: {} as a positional and {} "
                      "via --instance. Pass one.".format(positional, flag))
    chosen = positional if positional is not None else flag
    if options.all and chosen is not None:
        return None, ("--all destroys every tracked deployment and cannot be combined "
                      "with instance {}. Pass one or the other.".format(chosen))
    if not options.all and chosen is None:
        return None, ("no instance id given. Pass it either way: destroy.py <id> --yes  "
                      "or  destroy.py --instance <id> --yes. Use --all --yes to destroy "
                      "every tracked deployment.")
    return chosen, None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Destroy a tracked vast.ai deployment.")
    # No argparse mutually exclusive group: a positional cannot join one, and accepting
    # the positional is the whole point. The exclusivity is validated after parse instead,
    # with a distinct message per case.
    parser.add_argument("instance", type=int, nargs="?", default=None)
    parser.add_argument("--instance", dest="instance_flag", type=int, default=None)
    parser.add_argument("--all", action="store_true",
                        help="destroy every tracked deployment")
    parser.add_argument("--yes", action="store_true",
                        help="confirm; without this nothing happens")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)

    targets_or_error = _resolve_selection(options)
    if targets_or_error[1] is not None:
        console.error(targets_or_error[1])
        return 1
    selected_instance = targets_or_error[0]

    key = api.load_api_key()
    if not key:
        console.error("no vast.ai API key. Run preflight.py for setup instructions.")
        return 1
    client = api.VastClient(key)
    now = int(time.time())

    if options.all:
        targets = [row["instance_id"] for row in registry.load()["deployments"]
                   if not _is_confirmed_teardown(row)]
    else:
        targets = [selected_instance]

    if not targets:
        console.emit("Nothing to destroy.")
        return 0

    console.emit(console.heading("About to destroy {} deployment(s)".format(len(targets))))
    for instance_id in targets:
        row = registry.get(instance_id)
        if row is None:
            console.warn("instance {} is not tracked; skipping".format(instance_id))
            continue
        console.emit(_redact(teardown_summary(row, now), key, row.get("api_key")))
        console.emit("")

    if not options.yes:
        console.emit("Nothing was destroyed. Re-run with --yes to confirm.")
        return 2

    results = []
    for instance_id in targets:
        result = destroy(client, instance_id, now, confirmed=True)
        results.append({"instance_id": instance_id, **result})
        if result["ok"]:
            console.ok(result["detail"])
        else:
            console.error(result["detail"])

    if options.json:
        console.emit(_redact(
            json.dumps(results, indent=2, ensure_ascii=False),
            key,
            *(row.get("api_key") for row in registry.load().get("deployments", []))))
    return 0 if all(item["ok"] for item in results) else 1


if __name__ == "__main__":
    sys.exit(main())
