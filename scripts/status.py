"""Lifecycle and cost view over tracked deployments.

Warnings only. This script never destroys anything - an automatic teardown that
fires on a bad heuristic destroys work the user cared about.
"""

import argparse
import datetime
import json
import sys
import time

import verify_endpoint
from vastlib import api, console, registry
from vastlib import paths

HOURS_PER_DAY = 24
DAYS_PER_MONTH = 30
LIVE_STATES = ("running", "loading", "creating", "starting")


def _redact(text, *secrets_to_hide):
    redacted = str(text)
    for secret in secrets_to_hide:
        if secret:
            redacted = verify_endpoint._redact(redacted, str(secret))
    return redacted


def _public_row(row):
    safe = dict(row)
    if "api_key" in safe:
        safe["api_key"] = "REDACTED"
    # registry.last_seen_at is the time a missing instance was noticed, not
    # the time it was last confirmed alive. Keep that internal rather than
    # presenting it as a health fact.
    safe.pop("last_seen_at", None)
    return safe


def _row_secrets(rows):
    return tuple(row.get("api_key") for row in rows if row.get("api_key"))


def _leftover_attempts():
    return [breadcrumb for breadcrumb in sorted(
        paths.state_dir().glob("deploy-attempt-*.json")) if breadcrumb.is_file()]


def _warn_leftover_attempts(secrets_to_hide=()):
    for breadcrumb in _leftover_attempts():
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
    return warnings


def _warnings_for_result(result, now, budget_usd_hr=None, idle_seconds=None):
    warnings = warnings_for(result["rows"], now,
                            budget_usd_hr=budget_usd_hr,
                            idle_seconds=idle_seconds)
    warnings.extend(_drift_warnings(result["drift"]))
    return warnings


def _warn_drift(drift, secrets_to_hide=()):
    for entry in drift:
        console.warn(_redact(
            "live state drift for instance {} [{}]: {}".format(
                entry["instance_id"], entry["kind"], entry["detail"]),
            *secrets_to_hide))


def format_utc(epoch):
    """Stored times are UTC epoch integers; formatting happens only here."""
    if not epoch:
        return "never"
    moment = datetime.datetime.utcfromtimestamp(int(epoch))
    return moment.strftime("%Y-%m-%d %H:%M:%S UTC")


def list_deployments(client, now):
    return registry.reconcile(client.list_instances(), now=now)


def cost_rollup(rows, now):
    per_deployment = []
    hourly = 0.0
    accrued = 0.0
    for row in rows:
        row_accrued = registry.accrued_cost_usd(row, now)
        accrued += row_accrued
        if row.get("status") in LIVE_STATES:
            hourly += float(row.get("dph_total") or 0.0)
        per_deployment.append({
            "instance_id": row["instance_id"],
            "label": row.get("label"),
            "dph_total": row.get("dph_total"),
            "accrued_usd": row_accrued,
            "status": row.get("status"),
        })
    return {
        "hourly": round(hourly, 4),
        "accrued": round(accrued, 4),
        "daily_projection": round(hourly * HOURS_PER_DAY, 2),
        "monthly_projection": round(hourly * HOURS_PER_DAY * DAYS_PER_MONTH, 2),
        "per_deployment": per_deployment,
    }


def warnings_for(rows, now, budget_usd_hr=None, idle_seconds=None):
    """Report budget and idle conditions. Never acts on them."""
    warnings = []
    for row in rows:
        if row.get("untracked") or row.get("status") == "untracked":
            warnings.append({
                "instance_id": row.get("instance_id"),
                "kind": "untracked",
                "message": "instance {} is live on vast.ai but has no registry row; its "
                           "billing is not managed by this tool".format(
                               row.get("instance_id")),
            })
            continue
        if row.get("status") in ("gone", "evicted"):
            warnings.append({
                "instance_id": row.get("instance_id"),
                "kind": "evicted",
                "message": "instance {} is no longer listed by vast.ai; it may have been "
                           "evicted or destroyed outside this tool. Confirm its billing "
                           "state in the vast.ai console.".format(row.get("instance_id")),
            })
            continue
        if row.get("status") not in LIVE_STATES:
            continue
        dph = float(row.get("dph_total") or 0.0)
        if budget_usd_hr is not None and dph > float(budget_usd_hr):
            warnings.append({
                "instance_id": row["instance_id"],
                "kind": "over_budget",
                "message": "{} bills ${}/hr, above the ${}/hr budget you set".format(
                    row.get("label"), dph, budget_usd_hr),
            })
        if idle_seconds is not None:
            last = int(row.get("last_verified_at") or row.get("created_at") or now)
            idle = max(0, int(now) - last)
            if idle > int(idle_seconds):
                warnings.append({
                    "instance_id": row["instance_id"],
                    "kind": "idle",
                    "message": "{} has served no verified request for {:.1f} hours "
                               "({} seconds) and has cost ${:.2f} so far".format(
                                   row.get("label"), idle / 3600.0, idle,
                                   registry.accrued_cost_usd(row, now)),
                })
    return warnings


def status_one(client, instance_id, now):
    row = registry.get(instance_id)
    if row is None:
        return {"ok": False, "detail": "instance {} is not tracked in the registry".format(
            instance_id)}
    live = client.get_instance(instance_id)
    uptime = max(0, int(now) - int(row.get("created_at") or now))
    return {
        "ok": True,
        "row": row,
        "live_status": (live or {}).get("actual_status") or
                       (live or {}).get("cur_state", "gone"),
        "uptime_seconds": uptime,
        "accrued_usd": registry.accrued_cost_usd(row, now),
        "last_verified_at": row.get("last_verified_at"),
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


def render_list(result, rollup, warnings, now):
    lines = [console.heading("Tracked deployments")]
    if not result["rows"]:
        lines.append("Nothing tracked. Deploy something with deploy.py, or if you created an "
                     "instance outside this tool it will show as untracked drift below.")
    else:
        rows = []
        for row in result["rows"]:
            rows.append([
                row["instance_id"],
                row.get("label"),
                row.get("model"),
                "{} x{}".format(row.get("gpu_name"), row.get("num_gpus")),
                row.get("status"),
                "${:.3f}/hr".format(float(row.get("dph_total") or 0)),
                "${:.2f}".format(registry.accrued_cost_usd(row, now)),
                format_utc(row.get("created_at")),
            ])
        lines.append(console.table(
            ["id", "label", "model", "gpu", "status", "rate", "spent", "created"], rows))

        lines.append("\nTracked totals: ${:.3f}/hr running now = ${:.2f}/day = ${:.2f}/month. "
                     "Accrued to date: ${:.2f}.".format(
                         rollup["hourly"], rollup["daily_projection"],
                         rollup["monthly_projection"], rollup["accrued"]))

    if result["drift"]:
        lines.append("\nDrift against live vast.ai state:")
        for entry in result["drift"]:
            marker = "WARNING: " if entry["kind"] == "missing_locally" else ""
            lines.append("  {}{} [{}]: {}".format(
                marker, entry["instance_id"], entry["kind"], entry["detail"]))

    if warnings:
        lines.append("\nWarnings (nothing was destroyed - these are informational):")
        for warning in warnings:
            lines.append("  ⚠ {}".format(warning["message"]))

    if result["rows"]:
        lines.append("\nTo tear one down: destroy.py --instance <id>")
    return _redact("\n".join(lines), *_row_secrets(result["rows"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect and cost tracked deployments.")
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="registry joined against live state")
    list_parser.add_argument("--budget-usd-hr", type=float, default=None)
    list_parser.add_argument("--idle-hours", type=float, default=None)
    list_parser.add_argument("--json", action="store_true")

    status_parser = sub.add_parser("status", help="detail for one deployment")
    status_parser.add_argument("instance", type=int)
    status_parser.add_argument("--json", action="store_true")

    cost_parser = sub.add_parser("cost", help="cost rollup across all deployments")
    cost_parser.add_argument("--json", action="store_true")

    logs_parser = sub.add_parser("logs", help="container logs for one deployment")
    logs_parser.add_argument("instance", type=int)

    connect_parser = sub.add_parser("connect", help="describe and check one endpoint")
    connect_parser.add_argument("instance", type=int)
    connect_parser.add_argument("--consumer", default=None)

    options = parser.parse_args(argv)

    key = api.load_api_key()
    known_rows = registry.load().get("deployments", [])
    _warn_leftover_attempts((key,) + _row_secrets(known_rows))
    if not key:
        console.error("no vast.ai API key. Run preflight.py for setup instructions.")
        return 1
    client = api.VastClient(key)
    now = int(time.time())

    try:
        if options.command == "list":
            result = list_deployments(client, now)
            rollup = cost_rollup(result["rows"], now)
            idle_seconds = int(options.idle_hours * 3600) if options.idle_hours else None
            warnings = _warnings_for_result(
                result, now, budget_usd_hr=options.budget_usd_hr,
                idle_seconds=idle_seconds)
            secrets_to_hide = (key,) + _row_secrets(result["rows"])
            if options.json:
                public_result = dict(result)
                public_result["rows"] = [_public_row(row) for row in result["rows"]]
                console.emit(_redact(json.dumps(
                    {"result": public_result, "rollup": rollup, "warnings": warnings},
                    indent=2, ensure_ascii=False), *secrets_to_hide))
            else:
                console.emit(_redact(render_list(result, rollup, warnings, now),
                                     *secrets_to_hide))
            return 0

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
                lines.append("  uptime      : {:.1f} hours".format(
                    detail["uptime_seconds"] / 3600.0))
                lines.append("  rate        : ${:.3f}/hr".format(
                    float(row.get("dph_total") or 0)))
                lines.append("  spent       : ${:.2f}".format(detail["accrued_usd"]))
                lines.append("  last verified: {}".format(
                    format_utc(detail["last_verified_at"])))
                console.emit(_redact("\n".join(lines), *secrets_to_hide))
            return 0

        if options.command == "cost":
            result = list_deployments(client, now)
            rollup = cost_rollup(result["rows"], now)
            secrets_to_hide = (key,) + _row_secrets(result["rows"])
            if result["drift"]:
                _warn_drift(result["drift"], secrets_to_hide)
            if options.json:
                console.emit(_redact(
                    json.dumps(rollup, indent=2, ensure_ascii=False),
                    *secrets_to_hide))
            else:
                console.emit(console.heading("Cost rollup"))
                console.emit("  tracked now : ${:.3f}/hr".format(rollup["hourly"]))
                console.emit("  projected   : ${:.2f}/day, ${:.2f}/month".format(
                    rollup["daily_projection"], rollup["monthly_projection"]))
                console.emit("  spent total : ${:.2f}".format(rollup["accrued"]))
            return 0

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
            console.emit("  API key  : stored in the protected deployment registry")
            console.emit("  Supply that stored key through your consumer's secret mechanism; "
                         "it is never printed by this command.")
            return 0

        if options.command == "logs":
            row = registry.get(options.instance)
            if row is None:
                console.error(_redact(
                    "instance {} is not tracked in the registry".format(options.instance),
                    key))
                return 1
            logs = client.instance_logs(options.instance)
            console.emit(_redact(logs, key, row.get("api_key")))
            return 0
    except api.ApiError as exc:
        console.error(_redact(str(exc), key))
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
