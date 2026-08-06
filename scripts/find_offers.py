"""Query vast.ai for offers that satisfy a deploy plan.

Every price shown came from the API in this session. A configuration with no
rentable offers is reported as such, with the binding constraint named and the
relaxations that would open it up - never quietly replaced with a guess.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from vastlib import api, console, paths, sizing
from vastlib.redaction import redact

HOURS_PER_DAY = 24
DAYS_PER_MONTH = 30


def rank(offers, plan):
    budget = (plan.get("requirements") or {}).get("budget_usd_hr")
    ranked = []
    for offer in offers:
        dph = float(offer.get("dph_total") or 0.0)
        annotated = dict(offer)
        annotated["daily_usd"] = round(dph * HOURS_PER_DAY, 2)
        annotated["monthly_usd"] = round(dph * HOURS_PER_DAY * DAYS_PER_MONTH, 2)
        annotated["over_budget"] = bool(budget and dph > float(budget))
        ranked.append(annotated)
    ranked.sort(key=lambda item: float(item.get("dph_total") or 0.0))
    return ranked


def _drop_incapable_offers(offers, plan):
    """Post-filter offers to GPUs hardware-capable of the plan's quantization.

    The vast.ai search API has no compute-capability field, so this cannot be
    expressed in the query itself; it is applied after the fact here.
    """
    quant = plan.get("quantization", "bf16")
    capable = []
    dropped = 0
    for offer in offers:
        if sizing.gpu_supports_quant(offer.get("gpu_name"), quant):
            capable.append(offer)
        else:
            dropped += 1
    return capable, dropped


def search_with_relaxations(client, plan, limit=20, allow_relaxations=True):
    tried = []
    dropped_incapable = 0
    query = api.build_offer_query(plan)
    offers = client.search_offers(query, limit=limit)
    offers, dropped = _drop_incapable_offers(offers, plan)
    dropped_incapable += dropped
    tried.append({"name": "strict", "count": len(offers)})
    if offers or not allow_relaxations:
        return {
            "offers": rank(offers, plan), "used_relaxation": None, "tried": tried,
            "dropped_incapable": dropped_incapable,
        }

    for option in api.relaxations(plan):
        relaxed_query = api.build_offer_query(option["plan"])
        offers = client.search_offers(relaxed_query, limit=limit)
        offers, dropped = _drop_incapable_offers(offers, option["plan"])
        dropped_incapable += dropped
        tried.append({"name": option["name"], "count": len(offers)})
        if offers:
            return {
                "offers": rank(offers, option["plan"]),
                "used_relaxation": option,
                "tried": tried,
                "dropped_incapable": dropped_incapable,
            }
    return {
        "offers": [], "used_relaxation": None, "tried": tried,
        "dropped_incapable": dropped_incapable,
    }


def render(result, plan):
    gpu = plan.get("gpu", {})
    lines = [console.heading("Offers for {} ({})".format(
        plan.get("model", "?"), plan.get("quantization", "?")))]

    if result["used_relaxation"]:
        lines.append(
            "No offer met the original requirements. Relaxation applied: {}".format(
                result["used_relaxation"]["description"]))

    if result.get("dropped_incapable"):
        lines.append(
            "{} offer(s) dropped: GPU not capable of {} (older architecture).".format(
                result["dropped_incapable"], plan.get("quantization", "?")))

    if not result["offers"]:
        lines.append(
            "No rentable offers matched. The binding constraints were: gpu_ram >= {} GiB "
            "x {} GPU(s), disk >= {} GB, direct_port_count >= 2, reliability > 0.98.".format(
                gpu.get("min_vram_gb"), gpu.get("tensor_parallel"), plan.get("disk_gb")))
        lines.append("Relaxations tried: " + ", ".join(
            "{} ({} offers)".format(entry["name"], entry["count"]) for entry in result["tried"]))
        lines.append(
            "Options: lower --context, raise quantization to fp8/int4, allow interruptible "
            "instances, or wait - vast.ai inventory changes hourly.")
        return "\n".join(lines)

    lines.append("Ranked cheapest first ($/hr, live prices from vast.ai).")
    rows = []
    for offer in result["offers"][:10]:
        rows.append([
            offer["id"],
            "{} x{}".format(offer.get("gpu_name"), offer.get("num_gpus")),
            "{:.0f} GiB".format(float(offer.get("gpu_ram", 0)) / 1024),
            "${:.3f}".format(float(offer.get("dph_total", 0))),
            "${:.2f}".format(offer["daily_usd"]),
            "${:.2f}".format(offer["monthly_usd"]),
            "{:.3f}".format(float(offer.get("reliability2", 0))),
            "{:.0f} Mbps".format(float(offer.get("inet_down", 0))),
            offer.get("geolocation", "?"),
            "OVER BUDGET" if offer["over_budget"] else "",
        ])
    lines.append(console.table(
        ["offer", "gpu", "vram", "$/hr", "$/day", "$/mo", "rel", "down", "location", ""],
        rows))
    lines.append(
        "\nPrices above are live values returned by the vast.ai API in this session. "
        "They change hourly; re-run before deciding.")
    return "\n".join(lines)


def _load_plan(reference):
    candidate = Path(reference)
    if candidate.is_file():
        return paths.read_json(candidate)
    by_label = paths.plan_path(reference)
    if by_label.is_file():
        return paths.read_json(by_label)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Find live rentable offers for a deploy plan.")
    parser.add_argument("--plan", required=True, help="plan label or path to deploy-plan JSON")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-relaxations", action="store_true")
    options = parser.parse_args(argv)

    plan = _load_plan(options.plan)
    if plan is None:
        console.error(
            "no deploy plan found for {!r}. Create one first with size_model.py "
            "--model <repo-id>.".format(options.plan))
        return 1

    key = api.load_api_key()
    if not key:
        console.error("no vast.ai API key. Run preflight.py for setup instructions.")
        return 1

    client = api.VastClient(key)
    try:
        result = search_with_relaxations(
            client, plan, limit=options.limit,
            allow_relaxations=not options.no_relaxations)
    except api.ApiError as exc:
        console.error(redact(str(exc), key))
        return 1

    label = plan.get("label") or options.plan
    offers_file = paths.offers_path(label)
    paths.write_json_atomic(offers_file, {
        "label": label,
        "fetched_at": int(time.time()),
        "offers": result["offers"],
    }, restrict=False)

    if options.json:
        console.emit(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        console.emit(render(result, plan))
    console.emit("\nOffers written to: {}".format(offers_file))
    return 0 if result["offers"] else 1


if __name__ == "__main__":
    sys.exit(main())
