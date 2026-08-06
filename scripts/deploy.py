"""Create a vast.ai instance from a deploy plan, then prove it serves traffic.

Two invariants:
  - No instance is created without explicit approval (--yes, after the cost is shown).
  - The registry row is written before the wait loop starts, so a timeout or a crash
    can never leave a billing instance untracked.
"""

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

import verify_endpoint
from vastlib import api, console, paths, registry, stacks

DEFAULT_WAIT_S = 1800
DEFAULT_POLL_S = 10
HOURS_PER_DAY = 24
DAYS_PER_MONTH = 30


def generate_api_key():
    return "sk-vast-" + secrets.token_urlsafe(32)


def plan_projection(plan, offer):
    hourly = float(offer.get("dph_total") or 0.0)
    return {
        "hourly": round(hourly, 4),
        "daily": round(hourly * HOURS_PER_DAY, 2),
        "monthly": round(hourly * HOURS_PER_DAY * DAYS_PER_MONTH, 2),
    }


def _redact(text, *secrets_to_hide):
    redacted = str(text)
    for secret in secrets_to_hide:
        if secret:
            redacted = verify_endpoint._redact(redacted, secret)
    return redacted


def dry_run_payload(plan, offer_id, api_key, hf_token):
    body = stacks.create_body(plan, api_key, hf_token, plan.get("disk_gb", 40))
    redacted = dict(body)
    redacted["env"] = body["env"].replace(api_key, "REDACTED")
    if hf_token:
        redacted["env"] = redacted["env"].replace(hf_token, "REDACTED")
    redacted["onstart"] = body["onstart"].replace(api_key, "REDACTED")
    return {"method": "PUT", "path": "/api/v0/asks/{}/".format(offer_id), "body": redacted}


def create(client, plan, offer, api_key, hf_token, label):
    """Create the instance, then register it immediately - before any waiting."""
    body = stacks.create_body(plan, api_key, hf_token, plan.get("disk_gb", 40))
    instance_id = client.create_instance(int(offer["id"]), body)
    try:
        registry.add({
            "instance_id": instance_id,
            "label": label,
            "model": plan["model"],
            "stack": plan.get("stack", "vllm"),
            "gpu_name": offer.get("gpu_name"),
            "num_gpus": offer.get("num_gpus"),
            "dph_total": offer.get("dph_total"),
            "public_ipaddr": offer.get("public_ipaddr"),
            "external_port": None,
            "container_port": stacks.CONTAINER_PORT,
            "api_key": api_key,
            "created_at": int(time.time()),
            "status": "creating",
            "last_verified_at": None,
            "plan_ref": "deploy-plan-{}.json".format(label),
        })
    except Exception as exc:
        detail = _redact(str(exc), api_key, hf_token)
        console.error(
            "INSTANCE {} CREATED BUT REGISTRATION FAILED: {}".format(instance_id, detail)
        )
        console.emit("Destroy this billing instance by hand: destroy.py --instance {}".format(
            instance_id))
        raise RuntimeError(
            "instance {} was created but registry registration failed: {}".format(
                instance_id, detail)
        ) from exc
    return instance_id


def _instance_detail(instance):
    if not instance:
        return "no instance state returned"
    state = instance.get("actual_status") or instance.get("cur_state") or "unknown"
    reason = (instance.get("status_msg") or instance.get("error") or
              instance.get("error_msg"))
    if reason and str(reason) != str(state):
        return "{} ({})".format(state, reason)
    return state


def wait_for_running(client, instance_id, timeout_s=DEFAULT_WAIT_S, poll_s=DEFAULT_POLL_S,
                     sleeper=None, clock=None):
    sleeper = sleeper or time.sleep
    clock = clock or time.monotonic
    started = clock()
    last = None
    last_detail = "no instance state returned"
    while True:
        instance = client.get_instance(instance_id)
        if instance:
            last = instance.get("actual_status") or instance.get("cur_state")
            last_detail = _instance_detail(instance)
            if last == "running":
                return {"ok": True, "instance": instance, "detail": "running"}
            if last in ("exited", "error"):
                return {"ok": False, "instance": instance,
                        "detail": "instance entered state {!r}: {}".format(last, last_detail)}
        if clock() - started >= timeout_s:
            return {"ok": False, "instance": instance,
                    "detail": "timed out after {}s; last state was {!r}: {}".format(
                        timeout_s, last, last_detail)}
        console.emit("  waiting for instance {} (state: {})...".format(instance_id, last_detail))
        sleeper(poll_s)


def wait_for_server(base_url, api_key, timeout_s=DEFAULT_WAIT_S, poll_s=DEFAULT_POLL_S,
                    sleeper=None, clock=None, opener=None):
    """Weight download routinely exceeds ten minutes. Report progress, do not guess."""
    sleeper = sleeper or time.sleep
    clock = clock or time.monotonic
    started = clock()
    last_detail = ""
    while True:
        result = verify_endpoint.check_models(base_url, api_key, opener=opener)
        if result["ok"]:
            return {"ok": True, "detail": result["detail"]}
        last_detail = _redact(result["detail"], api_key)
        if clock() - started >= timeout_s:
            return {"ok": False, "detail": "server never answered /v1/models within {}s: "
                                           "{}".format(timeout_s, last_detail)}
        console.emit("  waiting for the model server (downloading weights?): {}".format(
            last_detail))
        sleeper(poll_s)


def render_report(row, verification, plan):
    base_url = "http://{}:{}/v1".format(row["public_ipaddr"], row["external_port"])
    measured = (verification or {}).get("measured") or {}
    lines = [console.heading("Deployment ready: {}".format(row["label"]))]
    lines.append("  base URL   : {}".format(base_url))
    lines.append("  API key    : stored in the protected deployment registry")
    lines.append("  model id   : {}".format(row["model"]))
    lines.append("  instance   : {} ({} x{}, {})".format(
        row["instance_id"], row["gpu_name"], row["num_gpus"], row["stack"]))
    lines.append("  cost       : ${:.3f}/hr  =  ${:.2f}/day  =  ${:.2f}/month".format(
        float(row["dph_total"]), float(row["dph_total"]) * HOURS_PER_DAY,
        float(row["dph_total"]) * HOURS_PER_DAY * DAYS_PER_MONTH))
    if measured:
        lines.append("\nMeasured just now against this endpoint:")
        lines.append("  time to first token : {} ms".format(measured.get("ttft_ms")))
        lines.append("  decode rate         : {} tok/s".format(measured.get("tokens_per_second")))
    if (verification or {}).get("estimate_delta"):
        lines.append("  vs sizing model     : {}".format(
            verification["estimate_delta"]["summary"]))

    lines.append(
        "\nSECURITY: this endpoint is exposed over vast.ai's mapped public port, which is "
        "plain HTTP. The API key protects access but the traffic itself is unencrypted and "
        "the port is reachable from the internet. For confidentiality, tunnel instead:")
    lines.append("  ssh -N -L 8000:localhost:8000 -p <ssh-port> root@{}".format(
        row["public_ipaddr"]))
    lines.append("  then use http://localhost:8000/v1 as the base URL.")
    lines.append(
        "\nThis instance bills at ${:.3f}/hr until you destroy it:".format(
            float(row["dph_total"])))
    lines.append("  destroy.py --instance {}".format(row["instance_id"]))
    return "\n".join(lines)


def _load_plan(reference):
    candidate = Path(reference)
    if candidate.is_file():
        return paths.read_json(candidate)
    by_label = paths.plan_path(reference)
    if by_label.is_file():
        return paths.read_json(by_label)
    return None


def _search_offer(client, plan, offer_id):
    for offer in client.search_offers(api.build_offer_query(plan), limit=50):
        if int(offer["id"]) == int(offer_id):
            return offer
    return None


def _public_row(row):
    safe = dict(row)
    if "api_key" in safe:
        safe["api_key"] = "REDACTED"
    return safe


def _emit_instance_failure(client, instance_id, detail, secrets_to_hide, still_running=False):
    safe_detail = _redact(detail, *secrets_to_hide)
    console.error(safe_detail)
    try:
        console.emit(console.heading("Container logs"))
        logs = client.instance_logs(instance_id)
        console.emit(_redact(logs, *secrets_to_hide))
    except Exception as exc:
        console.warn("could not fetch logs: {}".format(_redact(str(exc), *secrets_to_hide)))
    if still_running:
        console.emit("DEPLOYMENT VERIFICATION FAILED: the instance is still running and still "
                     "billing. Destroy it with:")
    else:
        console.emit("The instance is registered and still billing. Destroy it with:")
    console.emit("  destroy.py --instance {}".format(instance_id))


def main(argv=None):
    import os

    parser = argparse.ArgumentParser(description="Deploy a plan to vast.ai.")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--offer", required=True, type=int)
    parser.add_argument("--label", default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact API call and exit without creating anything")
    parser.add_argument("--yes", action="store_true", help="approve creation and billing")
    parser.add_argument("--timeout", type=int, default=DEFAULT_WAIT_S)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)

    plan = _load_plan(options.plan)
    if plan is None:
        console.error("no deploy plan found for {!r}; run size_model.py first".format(
            options.plan))
        return 1
    label = options.label or plan.get("label") or "deployment"
    hf_token = os.environ.get("HF_TOKEN")
    generated_key = generate_api_key()

    if options.dry_run:
        payload = dry_run_payload(plan, options.offer, generated_key, hf_token)
        console.emit(console.heading("Dry run - nothing was created"))
        console.emit(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    key = api.load_api_key()
    if not key:
        console.error("no vast.ai API key. Run preflight.py for setup instructions.")
        return 1
    client = api.VastClient(key)

    try:
        offer = _search_offer(client, plan, options.offer)
    except api.ApiError as exc:
        console.error(_redact(str(exc), key, generated_key, hf_token))
        return 1
    if offer is None:
        console.error(
            "offer {} is no longer available for this plan. Re-run find_offers.py; vast.ai "
            "inventory changes hourly.".format(options.offer))
        return 1

    projection = plan_projection(plan, offer)
    console.emit(console.heading("About to create a billing instance"))
    console.emit("  model : {} ({})".format(plan["model"], plan.get("quantization")))
    console.emit("  gpu   : {} x{}".format(offer.get("gpu_name"), offer.get("num_gpus")))
    console.emit("  cost  : ${:.3f}/hr = ${:.2f}/day = ${:.2f}/month".format(
        projection["hourly"], projection["daily"], projection["monthly"]))
    if not options.yes:
        console.emit("\nNothing was created. Re-run with --yes to approve this cost.")
        return 2

    try:
        instance_id = create(client, plan, offer, generated_key, hf_token, label)
    except api.ApiError as exc:
        console.error("vast.ai rejected the request: {}".format(
            _redact(str(exc), key, generated_key, hf_token)))
        console.emit("Nothing was created. Do not retry against a different offer without "
                     "checking why this one failed.")
        return 1
    except Exception as exc:
        console.error("deployment failed: {}".format(
            _redact(str(exc), key, generated_key, hf_token)))
        return 1

    console.ok("instance {} created and registered".format(instance_id))

    try:
        running = wait_for_running(client, instance_id, timeout_s=options.timeout)
    except Exception as exc:
        _emit_instance_failure(
            client, instance_id, "waiting for the instance failed: {}".format(exc),
            (key, generated_key, hf_token))
        return 1
    if not running["ok"]:
        _emit_instance_failure(
            client, instance_id, running["detail"], (key, generated_key, hf_token))
        return 1

    instance = running["instance"]
    port = api.external_port(instance, stacks.CONTAINER_PORT)
    public_ipaddr = instance.get("public_ipaddr")
    if not port or not public_ipaddr:
        _emit_instance_failure(
            client, instance_id,
            "instance is running but has no public endpoint mapping (address={!r}, port={!r})".format(
                public_ipaddr, port),
            (key, generated_key, hf_token))
        return 1
    try:
        updated = registry.update(instance_id, status="running", external_port=port,
                                  public_ipaddr=public_ipaddr)
    except Exception as exc:
        _emit_instance_failure(
            client, instance_id,
            "instance is running but registry update failed: {}".format(exc),
            (key, generated_key, hf_token))
        return 1
    if updated is None:
        _emit_instance_failure(
            client, instance_id,
            "instance is running but its registry row disappeared before endpoint setup",
            (key, generated_key, hf_token))
        return 1
    row = registry.get(instance_id)
    base_url = "http://{}:{}".format(row["public_ipaddr"], port)

    try:
        served = wait_for_server(base_url, generated_key, timeout_s=options.timeout)
    except Exception as exc:
        _emit_instance_failure(
            client, instance_id, "waiting for the model server failed: {}".format(exc),
            (key, generated_key, hf_token))
        return 1
    if not served["ok"]:
        _emit_instance_failure(
            client, instance_id, served["detail"], (key, generated_key, hf_token))
        return 1

    try:
        verification = verify_endpoint.verify(
            base_url, generated_key, plan["model"], expected=plan.get("estimates"),
            requested_context=plan["requirements"]["max_context"])
    except Exception as exc:
        _emit_instance_failure(
            client, instance_id, "endpoint verification could not complete: {}".format(exc),
            (key, generated_key, hf_token), still_running=True)
        return 1
    try:
        registry.update(instance_id, last_verified_at=int(time.time()))
    except Exception as exc:
        _emit_instance_failure(
            client, instance_id, "verification completed but registry update failed: {}".format(
                exc), (key, generated_key, hf_token), still_running=True)
        return 1
    row = registry.get(instance_id)

    if not verification["ok"]:
        console.error("DEPLOYMENT VERIFICATION FAILED")
        console.emit(_redact(verify_endpoint.render(verification), generated_key, hf_token, key))
        console.emit("The instance is still running and still billing. Destroy it with:")
        console.emit("  destroy.py --instance {}".format(instance_id))
        if options.json:
            payload = {"row": _public_row(row), "verification": verification}
            console.emit(_redact(json.dumps(payload, indent=2, ensure_ascii=False),
                                 generated_key, hf_token, key))
        return 1

    if options.json:
        payload = {"row": _public_row(row), "verification": verification}
        console.emit(_redact(json.dumps(payload, indent=2, ensure_ascii=False),
                             generated_key, hf_token, key))
    else:
        console.emit(render_report(row, verification, plan))
    return 0


if __name__ == "__main__":
    sys.exit(main())
