"""Query vast.ai for offers that satisfy a deploy plan.

Every price shown came from the API in this session. A configuration with no
rentable offers is reported as such, with the binding constraint named and the
relaxations that would open it up - never quietly replaced with a guess.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from vastlib import api, console, money, paths, registry, sizing
from vastlib.redaction import redact

HOURS_PER_DAY = 24
DAYS_PER_MONTH = 30


def _rate(offer, field):
    """A numeric rate from an offer, or None when it is absent or unusable.

    None, not 0.0. A zero would be displayed as "$0.00 transfer", which is a claim that
    the transfer was free; the truth is that we do not know what it cost.
    """
    value = offer.get(field)
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _compute_rate(offer, plan=None):
    """$/hr this plan would pay for the offer, or None when it cannot be quoted.

    An interruptible rental is billed at the bid, not at dph_total, so its rate is
    min_bid: the lowest bid that currently wins the machine.
    """
    if plan is not None and _is_interruptible(plan):
        bid = registry._coerce_nonnegative_float(offer.get("min_bid"))
        return bid or None
    return registry._coerce_nonnegative_float(offer.get("dph_total"))


def _is_interruptible(plan):
    return bool((plan.get("requirements") or {}).get("interruptible"))


def _product(*values):
    """Multiply, propagating None: any unknown factor makes the product unknown."""
    total = 1.0
    for value in values:
        if value is None:
            return None
        total *= value
    return total


def _sum_or_none(*values):
    """Add, propagating None: an all-in total with an unknown part is not a total."""
    if any(value is None for value in values):
        return None
    return sum(values)


def rank(offers, plan):
    budget = (plan.get("requirements") or {}).get("budget_usd_hr")
    download_gb = ((plan.get("artifact") or {}).get("download_gb"))
    disk_gb = plan.get("disk_gb")
    ranked = []
    for offer in offers:
        dph = _compute_rate(offer, plan)
        if dph is None:
            continue
        annotated = dict(offer)
        annotated["dph_total"] = dph
        if _is_interruptible(plan):
            # deploy.py sends this as the bid. Without one the create call rents the same
            # machine on demand, at a rate nobody was shown.
            annotated["bid_usd_hr"] = dph
        # Compute-only, and deliberately so: daily_usd and monthly_usd are RATES, and a
        # one-off download charge is not a rate. The all-in figures are separate fields.
        annotated["daily_usd"] = round(dph * HOURS_PER_DAY, 2)
        annotated["monthly_usd"] = round(dph * HOURS_PER_DAY * DAYS_PER_MONTH, 2)
        # over_budget compares dph_total against --budget-usd-hr, which is documented as
        # an hourly rate. Folding a one-off charge in would change what that number means.
        annotated["over_budget"] = bool(budget and dph > float(budget))

        down_cost = _rate(offer, "inet_down_cost")
        annotated["inet_down_cost"] = down_cost
        annotated["inet_up_cost"] = _rate(offer, "inet_up_cost")
        storage_cost = _rate(offer, "storage_cost")
        annotated["storage_cost"] = storage_cost

        # inet_down_cost is $/GiB, not $/decimal-GB (vast.ai's "TB" is 1024 of its "GB",
        # so its "GB" is binary). download_gb stays decimal everywhere it is a volume the
        # operator reads; only here, at the point the rate is applied, is it converted.
        download_gib = (
            None if download_gb is None
            else sizing.gib(download_gb * sizing.BYTES_PER_GB))
        transfer_once = _product(download_gib, down_cost)
        # round_nonzero, not round: a real, tiny charge must not be stored as an exact
        # 0.0, which every downstream consumer (console.money_estimate, --json,
        # teardown_summary) would then read as a claim the charge was free.
        annotated["transfer_usd_once"] = money.round_nonzero(transfer_once)
        # vast.ai reports storage_cost as $/GB/month; the volume is the plan's disk_gb.
        storage_month = _product(storage_cost, disk_gb)
        annotated["storage_usd_month"] = money.round_nonzero(storage_month)

        storage_day = None if storage_month is None else storage_month / DAYS_PER_MONTH
        first_day = _sum_or_none(annotated["daily_usd"], transfer_once, storage_day)
        first_month = _sum_or_none(
            annotated["monthly_usd"], transfer_once, storage_month)
        annotated["first_day_usd"] = None if first_day is None else round(first_day, 2)
        annotated["first_month_usd"] = (
            None if first_month is None else round(first_month, 2))

        # Advisory only - nothing is dropped. A pre-Ampere card is slow at long-context
        # prefill, which is invisible in a $/hr column and was how a V100 x2 ranked first
        # for a long-context int8 workload.
        annotated["legacy_arch"] = sizing.is_legacy_arch(offer.get("gpu_name"))

        ranked.append(annotated)
    # Price first, exactly as before; the legacy flag only breaks a tie, so a cheaper
    # legacy card still ranks above a pricier current one.
    ranked.sort(key=lambda item: (item["dph_total"],
                                  bool(item.get("legacy_arch"))))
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


def _drop_unpriced_offers(offers, plan):
    """Post-filter offers whose compute price cannot be quoted safely."""
    priced = []
    dropped = 0
    for offer in offers:
        if _compute_rate(offer, plan) is None:
            dropped += 1
        else:
            priced.append(offer)
    return priced, dropped


def search_with_relaxations(client, plan, limit=20, allow_relaxations=True):
    tried = []
    dropped_incapable = 0
    dropped_unpriced = 0
    query = api.build_offer_query(plan)
    offers = client.search_offers(query, limit=limit)
    offers, dropped = _drop_incapable_offers(offers, plan)
    dropped_incapable += dropped
    offers, dropped = _drop_unpriced_offers(offers, plan)
    dropped_unpriced += dropped
    tried.append({"name": "strict", "count": len(offers)})
    if offers or not allow_relaxations:
        return {
            "offers": rank(offers, plan), "used_relaxation": None, "tried": tried,
            "dropped_incapable": dropped_incapable,
            "dropped_unpriced": dropped_unpriced,
        }

    for option in api.relaxations(plan):
        relaxed_query = api.build_offer_query(option["plan"])
        offers = client.search_offers(relaxed_query, limit=limit)
        offers, dropped = _drop_incapable_offers(offers, option["plan"])
        dropped_incapable += dropped
        offers, dropped = _drop_unpriced_offers(offers, option["plan"])
        dropped_unpriced += dropped
        tried.append({"name": option["name"], "count": len(offers)})
        if offers:
            return {
                "offers": rank(offers, option["plan"]),
                "used_relaxation": option,
                "tried": tried,
                "dropped_incapable": dropped_incapable,
                "dropped_unpriced": dropped_unpriced,
            }
    return {
        "offers": [], "used_relaxation": None, "tried": tried,
        "dropped_incapable": dropped_incapable,
        "dropped_unpriced": dropped_unpriced,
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

    if result.get("dropped_unpriced"):
        lines.append(
            "{} offer(s) dropped: compute price unknown (missing or invalid dph_total, or min_bid "
            "for an interruptible search).".format(
                result["dropped_unpriced"]))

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
    if any(offer.get("bid_usd_hr") is not None for offer in result["offers"]):
        lines.append("INTERRUPTIBLE: $/hr is each machine's current minimum bid. A higher "
                     "bid or an on-demand renter stops the instance, and a stopped instance "
                     "still bills for storage.")
    rows = []
    for offer in result["offers"][:10]:
        dph = _compute_rate(offer)
        one_off = offer.get("transfer_usd_once")
        rows.append([
            offer["id"],
            "{} x{}".format(offer.get("gpu_name"), offer.get("num_gpus")),
            "{:.0f} GiB".format(float(offer.get("gpu_ram", 0)) / 1024),
            console.money_measured(dph, decimals=3),
            "${:.2f}".format(offer["daily_usd"]),
            "${:.2f}".format(offer["monthly_usd"]),
            # Separate column, ~-prefixed: this is the only estimated money on the row.
            console.money_estimate(one_off),
            "{:.3f}".format(float(offer.get("reliability2", 0))),
            "{:.0f} Mbps".format(float(offer.get("inet_down", 0))),
            offer.get("geolocation", "?"),
            "OVER BUDGET" if offer["over_budget"] else (
                "legacy arch - slow long-context prefill"
                if offer.get("legacy_arch") else ""),
        ])
    lines.append(console.table(
        ["offer", "gpu", "vram", "$/hr", "$/day", "$/mo", "+ one-off", "rel", "down",
         "location", ""],
        rows))
    lines.append(
        "\nPrices above are live values returned by the vast.ai API in this session. "
        "They change hourly; re-run before deciding.")
    download = (plan.get("artifact") or {}).get("download_gb")
    if download is not None:
        lines.append(
            "'+ one-off' is ESTIMATED inbound transfer, billed once at startup: "
            "~{:.1f} GB (basis: {}), converted to GiB (vast.ai's $/GB rate is actually "
            "per-GiB: 1 GiB = 1.073741824 GB) x the offer's rate. $/day and $/mo above "
            "are compute only. A failed load still pays the one-off in full. Egress is "
            "not estimated; --json carries inet_up_cost as a rate.".format(
                download, (plan.get("artifact") or {}).get("download_gb_source", "?")))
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
    # A fallback changes the plan that sized the offers. Keep that effective plan beside
    # the records so deploy.py can refuse to launch a stricter server on the cheaper fit.
    paths.write_json_atomic(offers_file, {
        "label": label,
        "fetched_at": int(time.time()),
        "offers": result["offers"],
        "used_relaxation": result["used_relaxation"],
    }, restrict=False)

    if options.json:
        console.emit(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        console.emit(render(result, plan))
    # stdout stays parseable under --json.
    console.emit("\nOffers written to: {}".format(offers_file),
                 stream=sys.stderr if options.json else None)
    return 0 if result["offers"] else 1


if __name__ == "__main__":
    sys.exit(main())
