"""Lifecycle and cost view over tracked deployments.

Warnings only. This script never destroys anything - an automatic teardown that
fires on a bad heuristic destroys work the user cared about.
"""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import verify_endpoint
from vastlib import api, console, registry
from vastlib import paths
from vastlib.redaction import redact

HOURS_PER_DAY = 24
DAYS_PER_MONTH = 30
LIVE_STATES = ("running", "loading", "creating", "starting")
STOPPED_STATES = ("stopped", "stopping")
INTEGRITY_DRIFT_KINDS = ("missing_locally", "unidentifiable_live")


def _redact(text, *secrets_to_hide):
    return redact(text, *secrets_to_hide)


def _public_row(row):
    safe = dict(row)
    if "api_key" in safe:
        safe["api_key"] = "REDACTED"
    # registry.last_seen_at is the time a missing instance was noticed, not
    # the time it was last confirmed alive. Keep that internal rather than
    # presenting it as a health fact.
    safe.pop("last_seen_at", None)
    return safe


def _public_drift(entry):
    safe = dict(entry)
    # The live API object is retained internally for the cost rollup, but the
    # public result only needs the classified discrepancy and its safe detail.
    safe.pop("live", None)
    return safe


def _row_secrets(rows):
    return tuple(row.get("api_key") for row in rows if row.get("api_key"))


def _leftover_attempts():
    return [breadcrumb for breadcrumb in sorted(
        paths.state_dir().glob("deploy-attempt-*.json")) if breadcrumb.is_file()]


def _warn_leftover_attempts(secrets_to_hide=(), breadcrumbs=None):
    breadcrumbs = _leftover_attempts() if breadcrumbs is None else breadcrumbs
    for breadcrumb in breadcrumbs:
        console.warn(_redact(
            "leftover deployment breadcrumb {} means an instance may exist and still be "
            "billing. Check it with status.py or in the vast.ai console before retrying."
            .format(breadcrumb.name),
            *secrets_to_hide))


def _drift_warnings(drift):
    warnings = []
    for entry in drift:
        if entry["kind"] == "missing_locally":
            warnings.append({
                "instance_id": entry["instance_id"],
                "kind": "untracked",
                "message": entry["detail"],
            })
        elif entry["kind"] == "unidentifiable_live":
            warnings.append({
                "instance_id": entry.get("instance_id"),
                "kind": "unidentifiable_live",
                "message": entry["detail"],
            })
    return warnings


def _warnings_for_result(result, now, budget_usd_hr=None, idle_seconds=None):
    warnings = warnings_for(result["rows"], now,
                            budget_usd_hr=budget_usd_hr,
                            idle_seconds=idle_seconds)
    for entry in result["drift"]:
        if entry.get("kind") in INTEGRITY_DRIFT_KINDS:
            identifier = entry.get("instance_id")
            if identifier is None:
                identifier = entry.get("detail") or "unknown"
            warnings.extend(_unknown_cost_warnings(
                _untracked_cost_row(entry), identifier=identifier))
    warnings.extend(_drift_warnings(result["drift"]))
    return warnings


def _warn_drift(drift, secrets_to_hide=()):
    for entry in drift:
        instance_id = entry.get("instance_id")
        instance_id = "unknown" if instance_id is None else instance_id
        console.warn(_redact(
            "live state drift for instance {} [{}]: {}".format(
                instance_id, entry["kind"], entry["detail"]),
            *secrets_to_hide))


def format_utc(epoch):
    """Stored times are UTC epoch integers; formatting happens only here."""
    if epoch is None:
        return "unknown"
    try:
        epoch = int(epoch)
    except (TypeError, ValueError, OverflowError):
        return "unknown"
    if not epoch:
        return "never"
    moment = datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc)
    return moment.strftime("%Y-%m-%d %H:%M:%S UTC")


def list_deployments(client, now):
    return registry.reconcile(client.list_instances(), now=now)


def _status_for_billing(row):
    if "live_status" in row:
        return row.get("live_status")
    return row.get("status")


def _billing_basis(row):
    if not registry.is_billable(row):
        return "confirmed_not_billing"
    status = str(_status_for_billing(row) or "").strip().lower()
    if status in LIVE_STATES and not row.get("untracked"):
        return "confirmed_billable"
    if row.get("untracked"):
        return "untracked_assumed"
    return "assumed_billable"


def _status_label(row, billing_basis):
    status = _status_for_billing(row)
    status = "unknown" if status is None or str(status).strip() == "" else str(status)
    if billing_basis == "assumed_billable":
        return "{} [billing assumed]".format(status)
    if billing_basis == "untracked_assumed":
        return "{} [untracked; billing assumed]".format(status)
    return status


def _format_money(value, decimals=2):
    return console.money_measured(value, decimals)


def _format_rate(row):
    rate = registry.hourly_rate_usd(row)
    return "unknown" if rate is None else "${:.3f}/hr".format(rate)


def _epoch_value(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if isinstance(value, float) and value != parsed:
        return None
    return parsed


def _unknown_cost_warnings(row, identifier=None):
    warnings = []
    if identifier is None:
        identifier = row.get("instance_id")
    if identifier is None:
        identifier = "unknown"
    for field in registry.unknown_cost_fields(row):
        warnings.append({
            "instance_id": row.get("instance_id"),
            "kind": "unknown_cost",
            "message": "instance {} has unknown cost because {} is missing or "
                       "non-numeric; billing totals are not shown as zero".format(
                           identifier, field),
        })
    return warnings


def _untracked_cost_row(entry):
    live = entry.get("live") if isinstance(entry.get("live"), dict) else {}
    live_status = live.get("actual_status") or live.get("cur_state") or "unknown"
    unidentifiable = entry.get("kind") == "unidentifiable_live"
    return {
        "instance_id": entry.get("instance_id"),
        "label": "untracked (unidentifiable live)" if unidentifiable else "untracked",
        "model": live.get("model"),
        "stack": live.get("stack"),
        "gpu_name": live.get("gpu_name") or live.get("gpu"),
        "num_gpus": live.get("num_gpus"),
        "dph_total": live.get("dph_total", live.get("dph")),
        "public_ipaddr": live.get("public_ipaddr") or live.get("public_ip"),
        "created_at": live.get("created_at"),
        "status": live_status,
        "live_status": live_status,
        "untracked": True,
    }


def _rows_for_cost(rows, drift):
    cost_rows = list(rows)
    for entry in drift or ():
        if entry.get("kind") in INTEGRITY_DRIFT_KINDS:
            cost_rows.append(_untracked_cost_row(entry))
    return cost_rows


def cost_rollup(rows, now, drift=None):
    per_deployment = []
    hourly = 0.0
    hourly_unknown = False
    accrued = 0.0
    accrued_unknown = False
    for row in _rows_for_cost(rows, drift):
        row_accrued = registry.final_or_accrued_cost_usd(row, now)
        if row_accrued is None:
            accrued_unknown = True
        else:
            accrued += row_accrued
        if registry.is_billable(row):
            rate = registry.hourly_rate_usd(row)
            if rate is None:
                hourly_unknown = True
            else:
                hourly += rate
        billing_basis = _billing_basis(row)
        per_deployment.append({
            "instance_id": row.get("instance_id"),
            "label": row.get("label"),
            "dph_total": row.get("dph_total"),
            "accrued_usd": row_accrued,
            "status": row.get("status"),
            "live_status": _status_for_billing(row),
            "billing_basis": billing_basis,
            "untracked": bool(row.get("untracked")),
            "unknown_cost_fields": registry.unknown_cost_fields(row),
            "total_cost": registry.total_cost_usd(row, now),
        })
    hourly = None if hourly_unknown else round(hourly, 4)
    accrued = None if accrued_unknown else round(accrued, 4)
    return {
        "hourly": hourly,
        "accrued": accrued,
        "daily_projection": (None if hourly is None else
                             round(hourly * HOURS_PER_DAY, 2)),
        "monthly_projection": (None if hourly is None else
                               round(hourly * HOURS_PER_DAY * DAYS_PER_MONTH, 2)),
        "per_deployment": per_deployment,
    }


def warnings_for(rows, now, budget_usd_hr=None, idle_seconds=None):
    """Report budget and idle conditions. Never acts on them."""
    warnings = []
    for row in rows:
        warnings.extend(_unknown_cost_warnings(row))
        if row.get("untracked") or row.get("status") == "untracked":
            warnings.append({
                "instance_id": row.get("instance_id"),
                "kind": "untracked",
                "message": "instance {} is live on vast.ai but has no registry row; its "
                               "billing is not managed by this tool".format(
                               row.get("instance_id")),
            })
        if not registry.is_billable(row):
            status = str(row.get("status") or "").strip().lower()
            if status not in ("gone", "evicted"):
                continue
            if status == "evicted":
                message = ("instance {} was evicted by vast.ai; its endpoint is gone. "
                           "Nothing in this tool destroyed it. Confirm in the vast.ai "
                           "console that its storage is gone too: an outbid instance is "
                           "stopped, not destroyed, and keeps billing for storage."
                           .format(row.get("instance_id")))
            else:
                message = ("instance {} is no longer listed by vast.ai; its endpoint is "
                           "gone and it may have been destroyed outside this tool. Confirm "
                           "its billing state in the vast.ai console."
                           .format(row.get("instance_id")))
            warnings.append({
                "instance_id": row.get("instance_id"),
                "kind": "evicted",
                "message": message,
            })
            continue
        if str(_status_for_billing(row) or "").strip().lower() in STOPPED_STATES:
            warnings.append({
                "instance_id": row.get("instance_id"),
                "kind": "stopped",
                "message": "instance {} is stopped, not destroyed: its storage keeps "
                           "billing. {}Restart it in the vast.ai console, or destroy it. "
                           "The spend shown here assumes the full hourly rate throughout."
                           .format(row.get("instance_id"),
                                   "It was rented as a bid, so it was probably outbid; "
                                   "raising the bid resumes it. "
                                   if row.get("bid_usd_hr") is not None else ""),
            })
        dph = registry.hourly_rate_usd(row)
        if budget_usd_hr is not None and dph is not None and dph > float(budget_usd_hr):
            warnings.append({
                "instance_id": row["instance_id"],
                "kind": "over_budget",
                "message": "{} bills ${}/hr, above the ${}/hr budget you set".format(
                    row.get("label"), dph, budget_usd_hr),
            })
        if idle_seconds is not None:
            last = _epoch_value(row.get("last_verified_at"))
            if last is None:
                last = registry.created_at_epoch(row)
            if last is None:
                continue
            idle = max(0, int(now) - last)
            if idle > int(idle_seconds):
                accrued = registry.accrued_cost_usd(row, now)
                cost_text = "unknown" if accrued is None else "${:.2f}".format(accrued)
                warnings.append({
                    "instance_id": row["instance_id"],
                    "kind": "idle",
                    "message": "{} has served no verified request for {:.1f} hours "
                               "({} seconds) and has cost {} so far".format(
                                   row.get("label"), idle / 3600.0, idle,
                                   cost_text),
                })
    return warnings


def status_one(client, instance_id, now):
    row = registry.get(instance_id)
    if row is None:
        return {"ok": False, "detail": "instance {} is not tracked in the registry".format(
            instance_id)}
    live = client.get_instance(instance_id)
    created_at = registry.created_at_epoch(row)
    uptime = None if created_at is None else max(0, int(now) - created_at)
    if live is None:
        live_status = "gone"
    else:
        live_status = live.get("actual_status") or live.get("cur_state") or "unknown"
    return {
        "ok": True,
        "row": row,
        "live_status": live_status,
        "uptime_seconds": uptime,
        "accrued_usd": registry.final_or_accrued_cost_usd(row, now),
        "last_verified_at": row.get("last_verified_at"),
        "warnings": warnings_for([row], now),
        "detail": "",
    }


def connect_one(client, instance_id, consumer=None, checker=None):
    """Check and describe a tracked endpoint without returning its bearer token."""
    row = registry.get(instance_id)
    if row is None:
        return {"ok": False, "detail": "instance {} is not tracked in the registry".format(
            instance_id)}
    if not row.get("public_ipaddr") or not row.get("external_port"):
        return {"ok": False, "detail": "instance {} has no public endpoint mapping".format(
            instance_id)}
    base_url = "http://{}:{}".format(row["public_ipaddr"], row["external_port"])
    checker = checker or verify_endpoint.check_models
    health = checker(base_url, row.get("api_key"))
    return {
        "ok": bool(health.get("ok")),
        "row": row,
        "base_url": base_url + "/v1",
        "model": row.get("model"),
        "consumer": consumer or "generic",
        "models": health.get("models", []),
        "detail": health.get("detail", ""),
    }


def write_env_file(detail, target):
    """Hand the endpoint key to the user as a private KEY=value file, never on screen.

    Returns an error message, or None. An existing file is left alone: it may be a
    project's own .env.
    """
    if not detail["row"].get("api_key"):
        return "no endpoint key is recorded for this instance."
    path = Path(target).expanduser()
    lines = "VASTAI_ENDPOINT_API_KEY={}\nOPENAI_BASE_URL={}\nMODEL={}\n".format(
        detail["row"].get("api_key"), detail["base_url"], detail["model"])
    try:
        # Private and empty before the key goes in.
        path.touch(mode=0o600, exist_ok=False)
        paths.harden(path)
        path.write_text(lines, encoding="utf-8")
    except FileExistsError:
        return "{} already exists and was not touched. Name a new file.".format(path)
    except OSError as exc:
        return "could not write {}: {}".format(path, exc)
    return None


def render_list(result, rollup, warnings, now):
    lines = [console.heading("Tracked deployments")]
    if not result["rows"]:
        lines.append("Nothing tracked. Deploy something with deploy.py, or if you created an "
                     "instance outside this tool it will show as untracked drift below.")
    else:
        rollup_by_id = {
            item.get("instance_id"): item for item in rollup["per_deployment"]
            if not item.get("untracked")
        }
        rows = []
        for row in result["rows"]:
            cost = rollup_by_id.get(row.get("instance_id"), {})
            rows.append([
                row.get("instance_id"),
                row.get("label"),
                row.get("model"),
                "{} x{}".format(row.get("gpu_name"), row.get("num_gpus")),
                _status_label(row, cost.get("billing_basis", _billing_basis(row))),
                _format_rate(row),
                _format_money(cost.get("accrued_usd"), 2),
                format_utc(row.get("created_at")),
            ])
        lines.append(console.table(
            ["id", "label", "model", "gpu", "status", "rate", "spent", "created"], rows))

    if rollup["per_deployment"]:
        lines.append("\nBilling totals: {}/hr running now = {} /day = {} /month. "
                     "Accrued to date: {}.".format(
                         _format_money(rollup["hourly"], 3),
                         _format_money(rollup["daily_projection"], 2),
                         _format_money(rollup["monthly_projection"], 2),
                         _format_money(rollup["accrued"], 2)))

    if result["drift"]:
        lines.append("\nDrift against live vast.ai state:")
        for entry in result["drift"]:
            marker = "WARNING: " if entry["kind"] in INTEGRITY_DRIFT_KINDS else ""
            instance_id = entry.get("instance_id")
            instance_id = "unknown" if instance_id is None else instance_id
            lines.append("  {}{} [{}]: {}".format(
                marker, instance_id, entry["kind"], entry["detail"]))

    if warnings:
        lines.append("\nWarnings (nothing was destroyed - these are informational):")
        for warning in warnings:
            lines.append("  ⚠ {}".format(warning["message"]))

    if result["rows"]:
        lines.append("\nTo tear one down: destroy.py --instance <id> --yes")
    return _redact("\n".join(lines), *_row_secrets(result["rows"]))


def _has_integrity_warning(drift, breadcrumbs):
    return bool(breadcrumbs) or any(
        entry.get("kind") in INTEGRITY_DRIFT_KINDS for entry in drift
    )


def _registry_snapshot():
    rows = []
    for row in registry.load().get("deployments", []):
        snapshot = dict(row)
        snapshot["live_status"] = "unknown"
        rows.append(snapshot)
    return {"rows": rows, "drift": []}


def _live_unavailable_banner(exc):
    return ("LIVE STATE UNAVAILABLE: could not fetch live state; showing the registry "
            "snapshot. {}".format(exc))


def _cost_breakdown_lines(row, now, indent="  "):
    """Compute, transfer, storage, and an all-in total, one per line.

    Kept in one function and reused by destroy.py so the two tools cannot drift into
    quoting different figures for the same instance. The measured part (compute) carries
    no tilde; both estimates do, and each names its inputs so the arithmetic is auditable
    - the same discipline the sizing report applies to throughput.
    """
    total = registry.total_cost_usd(row, now)
    rate = registry.hourly_rate_usd(row)
    hours = registry._billed_hours(row, now)
    lines = []

    if total["compute"] is None:
        lines.append("{}compute  : unknown ({})".format(
            indent, ", ".join(registry.unknown_cost_fields(row)) or "no rate"))
    elif hours is None or rate is None:
        # A destroyed row can carry a frozen final_cost_usd (registry.final_or_
        # accrued_cost_usd) even when dph_total/created_at are missing. Showing the
        # equation would fabricate 0.00 h / $0.000/hr for inputs that are genuinely
        # unknown - "unknown is not zero" applies here too.
        lines.append("{}compute  : {}  (recorded final cost; rate and interval "
                     "unknown)".format(indent, console.money_measured(total["compute"])))
    else:
        lines.append("{}compute  : {:.2f} h x ${:.3f}/hr = {}".format(
            indent, hours, rate, console.money_measured(total["compute"])))

    if total["transfer"] is None:
        lines.append("{}transfer : unknown (no inbound-transfer rate recorded for this "
                     "instance)".format(indent))
    else:
        lines.append("{}transfer : {}  (estimated one-off download at "
                     "${}/GB)".format(indent, console.money_estimate(total["transfer"]),
                                      row.get("inet_down_cost")))

    if total["storage"] is None:
        lines.append("{}storage  : unknown (no storage rate or disk size recorded)".format(
            indent))
    else:
        lines.append("{}storage  : {}  (estimated: ${}/GB/mo x {} GB, "
                     "pro-rated)".format(indent, console.money_estimate(total["storage"]),
                                          row.get("storage_cost"), row.get("disk_gb")))

    if total["total"] is None:
        lines.append("{}total    : unknown".format(indent))
    elif total["incomplete"]:
        lines.append("{}total    : {}  (INCOMPLETE - a component above is "
                     "unknown, so this is a floor, not the bill)".format(
                         indent, console.money_estimate(total["total"])))
    else:
        lines.append("{}total    : {}  (compute is measured; transfer and storage "
                     "are estimated)".format(indent, console.money_estimate(total["total"])))
    return lines


def _emit_cost_text(rollup, warnings, now):
    console.emit(console.heading("Cost rollup"))
    console.emit("  billable now : {}/hr".format(_format_money(rollup["hourly"], 3)))
    console.emit("  projected   : {}/day, {}/month".format(
        _format_money(rollup["daily_projection"], 2),
        _format_money(rollup["monthly_projection"], 2)))
    console.emit("  spent total : {} (compute only; per-deployment all-in below)".format(
        _format_money(rollup["accrued"], 2)))
    for item in rollup["per_deployment"]:
        label = item.get("label") or item.get("instance_id") or "unknown"
        console.emit("  {} [{}; live status={}]: {}/hr, spent {}".format(
            label, item.get("billing_basis"),
            item.get("live_status") or "unknown",
            _format_money(registry.hourly_rate_usd(item), 3)
            if registry.hourly_rate_usd(item) is not None else "unknown",
            _format_money(item.get("accrued_usd"), 2)))
        instance_id = item.get("instance_id")
        row = registry.get(instance_id) if instance_id is not None else None
        if row is not None:
            for line in _cost_breakdown_lines(row, now, indent="    "):
                console.emit(line)
    for warning in warnings:
        if warning.get("kind") == "unknown_cost":
            console.warn(warning["message"])


def _resolve_instance(options):
    """One instance id from either argument form: (instance_id, error_message).

    destroy.py took --instance while these subcommands took a positional, and the two
    appear in adjacent commands in the same documented workflows. Both forms now work in
    both tools; naming the same id twice is fine, naming two different ones is not.
    """
    positional = getattr(options, "instance", None)
    flag = getattr(options, "instance_flag", None)
    if positional is None and flag is None:
        return None, ("no instance id given. Pass it either way: "
                      "status.py {} <id>  or  status.py {} --instance <id>".format(
                          options.command, options.command))
    if positional is not None and flag is not None and positional != flag:
        return None, ("two different instance ids were given: {} as a positional and {} "
                      "via --instance. Pass one.".format(positional, flag))
    return (positional if positional is not None else flag), None


def _filter_logs(logs, pattern=None, tail=None):
    """Narrow a container log to what the operator asked for.

    Filtering happens BEFORE the tail: the interesting line in a crash loop is usually
    buried under the server printing its whole --help, so tailing first would throw away
    the very lines a pattern was meant to find.
    """
    lines = str(logs).splitlines()
    if pattern:
        needle = pattern.lower()
        lines = [line for line in lines if needle in line.lower()]
        if not lines:
            return ("(no log line contains {!r}; re-run without --grep to see the "
                    "whole log)".format(pattern))
    if tail and tail > 0 and len(lines) > tail:
        dropped = len(lines) - tail
        lines = ["... {} earlier lines not shown (--tail {})".format(dropped, tail)] + \
            lines[-tail:]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Inspect and cost tracked deployments. Integrity warnings "
                    "(missing_locally, unidentifiable_live, or leftover breadcrumbs) "
                    "exit non-zero; budget and idle warnings are informational and exit 0."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser(
        "list",
        help="registry joined against live state; integrity warnings exit non-zero, "
             "budget/idle warnings exit 0",
    )
    list_parser.add_argument("--budget-usd-hr", type=float, default=None)
    list_parser.add_argument("--idle-hours", type=float, default=None)
    list_parser.add_argument("--json", action="store_true")

    status_parser = sub.add_parser("status", help="detail for one deployment")
    status_parser.add_argument("instance", type=int, nargs="?", default=None)
    status_parser.add_argument("--instance", dest="instance_flag", type=int, default=None)
    status_parser.add_argument("--json", action="store_true")

    cost_parser = sub.add_parser(
        "cost",
        help="cost rollup; integrity warnings exit non-zero, budget/idle warnings exit 0",
    )
    cost_parser.add_argument("--json", action="store_true")

    logs_parser = sub.add_parser("logs", help="container logs for one deployment")
    logs_parser.add_argument("instance", type=int, nargs="?", default=None)
    logs_parser.add_argument("--instance", dest="instance_flag", type=int, default=None)
    logs_parser.add_argument(
        "--tail", type=int, default=None, metavar="N",
        help="print only the last N lines; a crash-loop log is mostly the server's "
             "own --help output and the reason is at the end")
    logs_parser.add_argument(
        "--grep", default=None, metavar="PATTERN",
        help="print only lines containing PATTERN (case-insensitive, plain substring). "
             "Applied before --tail")

    connect_parser = sub.add_parser("connect", help="describe and check one endpoint")
    connect_parser.add_argument("instance", type=int, nargs="?", default=None)
    connect_parser.add_argument("--instance", dest="instance_flag", type=int, default=None)
    connect_parser.add_argument("--consumer", default=None)
    connect_parser.add_argument(
        "--write-env", default=None, metavar="FILE",
        help="write the endpoint key, base URL and model to a new private KEY=value file; "
             "the key is still never printed")

    options = parser.parse_args(argv)

    if options.command in ("status", "logs", "connect"):
        instance_id, error = _resolve_instance(options)
        if error:
            console.error(error)
            return 1
        options.instance = instance_id

    key = api.load_api_key()
    known_rows = registry.load().get("deployments", [])
    leftover_attempts = _leftover_attempts()
    _warn_leftover_attempts((key,) + _row_secrets(known_rows),
                            breadcrumbs=leftover_attempts)
    if not key:
        console.error("no vast.ai API key. Run preflight.py for setup instructions.")
        return 1
    now = int(time.time())

    try:
        client = api.VastClient(key)
        if options.command == "list":
            result = list_deployments(client, now)
            rollup = cost_rollup(result["rows"], now, drift=result["drift"])
            idle_seconds = int(options.idle_hours * 3600) if options.idle_hours else None
            warnings = _warnings_for_result(
                result, now, budget_usd_hr=options.budget_usd_hr,
                idle_seconds=idle_seconds)
            secrets_to_hide = (key,) + _row_secrets(result["rows"])
            if options.json:
                public_result = dict(result)
                public_result["rows"] = [_public_row(row) for row in result["rows"]]
                public_result["drift"] = [_public_drift(entry) for entry in result["drift"]]
                console.emit(_redact(json.dumps(
                    {"result": public_result, "rollup": rollup, "warnings": warnings},
                    indent=2, ensure_ascii=False), *secrets_to_hide))
            else:
                console.emit(_redact(render_list(result, rollup, warnings, now),
                                     *secrets_to_hide))
            return 1 if _has_integrity_warning(result["drift"], leftover_attempts) else 0

        if options.command == "status":
            detail = status_one(client, options.instance, now)
            if not detail["ok"]:
                console.error(_redact(detail["detail"], key))
                return 1
            secrets_to_hide = (key, detail["row"].get("api_key"))
            if options.json:
                public_detail = dict(detail)
                public_detail["row"] = _public_row(detail["row"])
                console.emit(_redact(
                    json.dumps(public_detail, indent=2, ensure_ascii=False),
                    *secrets_to_hide))
            else:
                row = detail["row"]
                lines = [console.heading("Deployment {}".format(options.instance))]
                lines.append("  label       : {}".format(row.get("label")))
                lines.append("  model       : {}".format(row.get("model")))
                lines.append("  live status : {}".format(detail["live_status"]))
                uptime = ("unknown" if detail["uptime_seconds"] is None else
                           "{:.1f} hours".format(detail["uptime_seconds"] / 3600.0))
                lines.append("  uptime      : {}".format(uptime))
                lines.append("  rate        : {}".format(_format_rate(row)))
                lines.append("  cost:")
                lines.extend(_cost_breakdown_lines(row, now, indent="    "))
                lines.append("  last verified: {}".format(
                    format_utc(detail["last_verified_at"])))
                if detail["warnings"]:
                    lines.append("\nWarnings:")
                    for warning in detail["warnings"]:
                        lines.append("  ⚠ {}".format(warning["message"]))
                console.emit(_redact("\n".join(lines), *secrets_to_hide))
            return 1 if leftover_attempts else 0

        if options.command == "cost":
            result = list_deployments(client, now)
            rollup = cost_rollup(result["rows"], now, drift=result["drift"])
            warnings = _warnings_for_result(result, now)
            secrets_to_hide = (key,) + _row_secrets(result["rows"])
            if result["drift"]:
                _warn_drift(result["drift"], secrets_to_hide)
            if options.json:
                public_rollup = dict(rollup)
                public_rollup["warnings"] = warnings
                console.emit(_redact(
                    json.dumps(public_rollup, indent=2, ensure_ascii=False),
                    *secrets_to_hide))
            else:
                _emit_cost_text(rollup, warnings, now)
            return 1 if _has_integrity_warning(result["drift"], leftover_attempts) else 0

        if options.command == "connect":
            detail = connect_one(client, options.instance, consumer=options.consumer)
            secrets_to_hide = (key, (detail.get("row") or {}).get("api_key"))
            if not detail["ok"]:
                console.error(_redact(detail["detail"], *secrets_to_hide))
                return 1
            console.emit(_redact(console.heading(
                "Connect to deployment {}".format(options.instance)), *secrets_to_hide))
            console.emit(_redact("  consumer : {}".format(detail["consumer"]),
                                 *secrets_to_hide))
            console.emit(_redact("  base URL : {}".format(detail["base_url"]),
                                 *secrets_to_hide))
            console.emit(_redact("  model    : {}".format(detail["model"]),
                                 *secrets_to_hide))
            console.emit(_redact("  health   : {}".format(detail["detail"]),
                                 *secrets_to_hide))
            if options.write_env:
                failure = write_env_file(detail, options.write_env)
                if failure:
                    console.error(_redact(failure, *secrets_to_hide))
                    return 1
                console.emit("  API key  : written to {} as VASTAI_ENDPOINT_API_KEY, with "
                             "the base URL and model. Load it into your shell; do not "
                             "commit it.".format(options.write_env))
            else:
                console.emit("  API key  : stored in the protected deployment registry; "
                             "never printed. --write-env FILE saves it to a private file "
                             "you can load.")
            return 1 if leftover_attempts else 0

        if options.command == "logs":
            row = registry.get(options.instance)
            if row is None:
                console.error(_redact(
                    "instance {} is not tracked in the registry".format(options.instance),
                    key))
                return 1
            logs = client.instance_logs(options.instance)
            console.emit(_redact(
                _filter_logs(logs, getattr(options, "grep", None),
                             getattr(options, "tail", None)),
                key, row.get("api_key")))
            return 1 if leftover_attempts else 0
    except (api.ApiError, registry.RegistryLockTimeoutError) as exc:
        if options.command in ("list", "cost"):
            snapshot = _registry_snapshot()
            banner = _live_unavailable_banner(exc)
            snapshot_rows = snapshot["rows"]
            secrets_to_hide = (key,) + _row_secrets(snapshot_rows)
            console.warn(_redact(banner, *secrets_to_hide))
            rollup = cost_rollup(snapshot_rows, now)
            warnings = warnings_for(snapshot_rows, now)
            if options.command == "list":
                if options.json:
                    public_result = {
                        "rows": [_public_row(row) for row in snapshot_rows],
                        "drift": [],
                    }
                    console.emit(_redact(json.dumps(
                        {"result": public_result, "rollup": rollup,
                         "warnings": warnings, "banner": banner},
                        indent=2, ensure_ascii=False), *secrets_to_hide))
                else:
                    console.emit(_redact(render_list(snapshot, rollup, warnings, now),
                                         *secrets_to_hide))
            else:
                if options.json:
                    public_rollup = dict(rollup)
                    public_rollup["warnings"] = warnings
                    public_rollup["banner"] = banner
                    console.emit(_redact(json.dumps(
                        public_rollup, indent=2, ensure_ascii=False), *secrets_to_hide))
                else:
                    console.emit(_redact(render_list(snapshot, rollup, warnings, now),
                                         *secrets_to_hide))
            return 1
        console.error(_redact(str(exc), key))
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
