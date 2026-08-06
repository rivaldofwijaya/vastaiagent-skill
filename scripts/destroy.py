"""Tear down a deployment, with the cost of the decision shown first.

The registry row is kept after destruction, marked `destroyed` with its final cost.
It is the only record of what the instance cost.
"""

import argparse
import json
import sys
import time

from status import format_utc
from vastlib import api, console, paths, registry


def _redact(text, *secrets_to_hide):
    """Redact bearer tokens without replacing short ordinary values."""
    redacted = str(text)
    for secret in secrets_to_hide:
        if secret is None:
            continue
        secret = str(secret)
        if len(secret) < 8:
            continue
        redacted = redacted.replace(secret, "***redacted***")
    return redacted


def _row_secrets(row, client=None):
    secrets_to_hide = [row.get("api_key")]
    if client is not None:
        secrets_to_hide.append(getattr(client, "api_key", None))
    return tuple(secret for secret in secrets_to_hide if secret)


def _format_cost(value):
    if value is None:
        return "unknown"
    try:
        return "${:.2f}".format(float(value))
    except (TypeError, ValueError, OverflowError):
        return "unknown"


def _format_rate(row):
    rate = registry.hourly_rate_usd(row)
    if rate is None:
        return "unknown"
    return "${:.3f}/hr".format(rate)


def _accrued_for_display(row, now):
    final_cost = row.get("final_cost_usd")
    if final_cost is not None and not registry.is_billable(row):
        return final_cost
    return registry.accrued_cost_usd(row, now)


def teardown_summary(row, now):
    accrued = _accrued_for_display(row, now)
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
        "  cost so far: {}".format(_format_cost(accrued)),
        "  endpoint : http://{}:{}/v1 (will stop answering immediately)".format(
            row.get("public_ipaddr"), row.get("external_port")),
    ])
    return _redact(text, row.get("api_key"))


def _is_not_found(exc):
    status = getattr(exc, "status", None)
    if status == 404:
        return True
    detail = str(exc).lower()
    return ("404" in detail or "not found" in detail or
            "no longer exists" in detail or "already gone" in detail)


def _breadcrumb_matches(row, payload):
    if not isinstance(payload, dict):
        return False
    if not row.get("label") or payload.get("label") != row.get("label"):
        return False
    if not row.get("model") or payload.get("model") != row.get("model"):
        return False

    row_rate = registry.hourly_rate_usd(row)
    breadcrumb_rate = payload.get("dph_total", payload.get("dph"))
    breadcrumb_rate = registry.hourly_rate_usd({"dph_total": breadcrumb_rate})
    if row_rate is None or breadcrumb_rate is None or row_rate != breadcrumb_rate:
        return False

    created_at = registry.created_at_epoch(row)
    started_at = registry.created_at_epoch({"created_at": payload.get("started_at")})
    return (created_at is not None and started_at is not None and
            started_at <= created_at)


def _cleanup_breadcrumbs(row, secrets_to_hide):
    try:
        breadcrumbs = sorted(paths.state_dir().glob("deploy-attempt-*.json"))
    except OSError as exc:
        return " Could not inspect deployment breadcrumbs: {}. Left them in place. " \
               "Check status.py.".format(_redact(str(exc), *secrets_to_hide))
    if not breadcrumbs:
        return ""

    matches = []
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
        if _breadcrumb_matches(row, payload):
            matches.append(breadcrumb)
        else:
            unresolved.append(breadcrumb.name)

    cleanup_note = ""
    if len(matches) == 1:
        breadcrumb = matches[0]
        try:
            breadcrumb.unlink()
            cleanup_note = " Resolved and removed breadcrumb {}.".format(
                _redact(breadcrumb.name, *secrets_to_hide))
        except OSError as exc:
            cleanup_note = " Could not remove resolved breadcrumb {}: {}.".format(
                _redact(breadcrumb.name, *secrets_to_hide),
                _redact(str(exc), *secrets_to_hide))
    elif matches:
        unresolved.extend(breadcrumb.name for breadcrumb in matches)

    if unresolved:
        names = ", ".join(_redact(name, *secrets_to_hide) for name in sorted(unresolved))
        cleanup_note += " Could not account for breadcrumb(s) {}; left them in place. " \
                        "Check status.py.".format(names)
    return cleanup_note


def _failure_detail(row, instance_id, exc, secrets_to_hide):
    status = row.get("status") or "unknown"
    return _redact(
        "DESTROY FAILED for instance {}: {}. The registry row remains marked as {} "
        "and may still be billing. Check status.py before retrying.".format(
            instance_id, str(exc), status),
        *secrets_to_hide)


def _reconcile_gone(row, instance_id, now, secrets_to_hide):
    final_cost = registry.accrued_cost_usd(row, now)
    fields = {"status": "gone", "last_seen_at": int(now)}
    if final_cost is not None:
        fields["final_cost_usd"] = final_cost
    try:
        updated = registry.update(instance_id, **fields)
    except Exception as exc:
        return {"ok": False, "destroyed": False,
                "detail": _redact(
                    "instance {} was already gone remotely, but registry reconciliation "
                    "failed: {}. Check status.py.".format(instance_id, exc),
                    *secrets_to_hide)}
    if updated is None:
        return {"ok": False, "destroyed": False,
                "detail": "instance {} was already gone remotely, but its registry row "
                          "could not be reconciled. Check status.py.".format(instance_id)}
    detail = "instance {} was already gone remotely; registry reconciled as gone".format(
        instance_id)
    if final_cost is not None:
        detail += " after {} of billing".format(_format_cost(final_cost))
    detail += "." + _cleanup_breadcrumbs(row, secrets_to_hide)
    return {"ok": True, "destroyed": False, "detail": _redact(
        detail, *secrets_to_hide)}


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
                "detail": _failure_detail(row, instance_id, exc, secrets_to_hide)}
    return {"ok": True, "available": True, "instance": instance}


def destroy(client, instance_id, now, confirmed):
    row = registry.get(instance_id)
    if row is None:
        return {"ok": False, "destroyed": False,
                "detail": "instance {} is not tracked in the registry. Check `status.py list` "
                          "for drift, or destroy it in the vast.ai console.".format(instance_id)}
    if not confirmed:
        return {"ok": False, "destroyed": False,
                "detail": "not confirmed; nothing was destroyed"}

    secrets_to_hide = _row_secrets(row, client)
    if not registry.is_billable(row):
        detail = "instance {} is already marked {} in the registry; nothing to destroy.".format(
            instance_id, row.get("status") or "terminated")
        return {"ok": True, "destroyed": False,
                "detail": _redact(detail, *secrets_to_hide)}

    remote = _remote_instance(client, instance_id, row, secrets_to_hide)
    if not remote["ok"]:
        return {"ok": False, "destroyed": False, "detail": remote["detail"]}
    if remote.get("available") and remote.get("instance") is None:
        return _reconcile_gone(row, instance_id, now, secrets_to_hide)

    try:
        client.destroy_instance(instance_id)
    except Exception as exc:
        if _is_not_found(exc):
            return _reconcile_gone(row, instance_id, now, secrets_to_hide)
        return {"ok": False, "destroyed": False,
                "detail": _failure_detail(row, instance_id, exc, secrets_to_hide)}

    final_cost = registry.accrued_cost_usd(row, now)
    fields = {"status": "destroyed", "destroyed_at": int(now)}
    if final_cost is not None:
        fields["final_cost_usd"] = final_cost
    try:
        updated = registry.update(instance_id, **fields)
    except Exception as exc:
        return {"ok": False, "destroyed": True,
                "detail": _redact(
                    "INSTANCE {} DESTROYED BUT REGISTRY UPDATE FAILED: {}. Check status.py "
                    "and the vast.ai console.".format(instance_id, exc),
                    *secrets_to_hide)}
    if updated is None:
        return {"ok": False, "destroyed": True,
                "detail": "INSTANCE {} DESTROYED BUT ITS REGISTRY ROW COULD NOT BE UPDATED. "
                          "Check status.py and the vast.ai console.".format(instance_id)}

    detail = "instance {} destroyed after {} of billing".format(
        instance_id, _format_cost(final_cost))
    detail += "." + _cleanup_breadcrumbs(row, secrets_to_hide)
    return {"ok": True, "destroyed": True,
            "detail": _redact(detail, *secrets_to_hide)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Destroy a tracked vast.ai deployment.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--instance", type=int)
    group.add_argument("--all", action="store_true", help="destroy every tracked deployment")
    parser.add_argument("--yes", action="store_true", help="confirm; without this nothing happens")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)

    key = api.load_api_key()
    if not key:
        console.error("no vast.ai API key. Run preflight.py for setup instructions.")
        return 1
    client = api.VastClient(key)
    now = int(time.time())

    if options.all:
        targets = [row["instance_id"] for row in registry.load()["deployments"]
                   if registry.is_billable(row)]
    else:
        targets = [options.instance]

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
