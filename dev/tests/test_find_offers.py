import json

import pytest

import find_offers
from fixtures import load
from vastlib import paths


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


def plan(**overrides):
    base = {
        "label": "llama31-8b-fp8", "model": "meta-llama/Llama-3.1-8B-Instruct",
        "quantization": "fp8", "stack": "vllm", "disk_gb": 60,
        "memory": {"weights_gb": 8.0, "kv_cache_gb": 8.0,
                    "overhead_gb": 3.0, "total_required_gb": 19.0},
        "gpu": {"min_vram_gb": 24, "tensor_parallel": 1, "reference_gpus": ["RTX_4090"]},
        "requirements": {"max_context": 32768, "concurrency": 8, "budget_usd_hr": 0.60},
        "artifact": {"download_gb": 28.6, "download_gb_source": "hf file sizes"},
    }
    base.update(overrides)
    return base


class StubClient:
    """Returns a canned offer list per call, recording the queries it was given."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.queries = []

    def search_offers(self, query, order="dph_total", limit=20):
        self.queries.append(query)
        return self.responses.pop(0)


def offers():
    return load("offers_search.json")["offers"]


def test_rank_adds_daily_and_monthly_cost():
    ranked = find_offers.rank(offers(), plan())
    cheapest = ranked[0]
    assert cheapest["dph_total"] == 0.34
    assert cheapest["daily_usd"] == pytest.approx(0.34 * 24, rel=1e-6)
    assert cheapest["monthly_usd"] == pytest.approx(0.34 * 24 * 30, rel=1e-6)


def test_rank_sorts_cheapest_first():
    assert [o["id"] for o in find_offers.rank(offers(), plan())] == [111, 222]


def test_rank_flags_over_budget_without_dropping():
    ranked = find_offers.rank(offers(), plan())
    assert ranked[0]["over_budget"] is False
    assert ranked[1]["over_budget"] is True  # 0.85 > 0.60 budget
    assert len(ranked) == 2


def test_strict_query_is_used_first_and_relaxation_skipped_on_success():
    client = StubClient([offers()])
    result = find_offers.search_with_relaxations(client, plan())
    assert result["used_relaxation"] is None
    assert len(client.queries) == 1
    assert client.queries[0]["gpu_ram"] == {"gte": 24 * 1024}


def test_relaxations_are_tried_in_order_when_nothing_matches():
    client = StubClient([[], [], offers()])
    result = find_offers.search_with_relaxations(
        client,
        plan(
            quantization="bf16",
            memory={"weights_gb": 16.0, "kv_cache_gb": 8.0,
                    "overhead_gb": 3.0, "total_required_gb": 27.0},
        ),
    )
    assert result["used_relaxation"]["name"] == "quantize_fp8"
    assert [entry["name"] for entry in result["tried"]] == [
        "strict", "halve_context", "quantize_fp8",
    ]


def test_no_offers_at_all_reports_the_binding_constraint():
    client = StubClient([[], [], [], []])
    result = find_offers.search_with_relaxations(client, plan())
    assert result["offers"] == []
    text = find_offers.render(result, plan())
    assert "no rentable offers" in text.lower()
    assert "24" in text  # names the VRAM floor that bound the search


def test_render_shows_live_prices_and_says_they_are_live():
    client = StubClient([offers()])
    text = find_offers.render(find_offers.search_with_relaxations(client, plan()), plan())
    assert "0.34" in text
    assert "live" in text.lower()
    assert "RTX 4090" in text


def test_main_reads_plan_by_label(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    monkeypatch.setattr(find_offers.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(find_offers.api, "VastClient",
                        lambda *a, **k: StubClient([offers()]))
    assert find_offers.main(["--plan", "llama31-8b-fp8"]) == 0
    assert "0.34" in capsys.readouterr().out


def test_main_exits_non_zero_when_no_offers_are_found(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    monkeypatch.setattr(find_offers.api, "load_api_key", lambda: "k")

    class EmptyClient:
        def search_offers(self, query, order="dph_total", limit=20):
            return []

    monkeypatch.setattr(find_offers.api, "VastClient", lambda *a, **k: EmptyClient())
    assert find_offers.main(["--plan", "llama31-8b-fp8"]) == 1
    assert "binding constraints" in capsys.readouterr().out.lower()


def test_main_fails_clearly_when_plan_missing(capsys):
    assert find_offers.main(["--plan", "nonexistent"]) == 1
    assert "size_model.py" in capsys.readouterr().err


def bf16_offers():
    return [
        {"id": 333, "gpu_name": "Tesla V100", "num_gpus": 1, "gpu_ram": 32768,
         "dph_total": 0.20, "dlperf_per_dphtotal": 40.0, "reliability2": 0.99,
         "disk_space": 200.0, "inet_down": 500.0, "direct_port_count": 4,
         "geolocation": "US", "rentable": True, "verified": True},
        {"id": 111, "gpu_name": "RTX 3090", "num_gpus": 1, "gpu_ram": 24576,
         "dph_total": 0.34, "dlperf_per_dphtotal": 42.5, "reliability2": 0.995,
         "disk_space": 200.0, "inet_down": 850.0, "direct_port_count": 8,
         "geolocation": "Poland, PL", "rentable": True, "verified": True},
    ]


def test_bf16_plan_drops_tesla_v100_offer_as_incapable():
    client = StubClient([bf16_offers()])
    result = find_offers.search_with_relaxations(client, plan(quantization="bf16"))
    assert [o["id"] for o in result["offers"]] == [111]
    assert result["dropped_incapable"] == 1


def test_find_offers_reports_how_many_offers_were_dropped():
    client = StubClient([bf16_offers()])
    result = find_offers.search_with_relaxations(client, plan(quantization="bf16"))
    text = find_offers.render(result, plan(quantization="bf16"))
    assert "1 offer" in text
    assert "dropped" in text.lower()


def test_main_writes_offers_cache_with_displayed_records_and_fetched_at(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    monkeypatch.setattr(find_offers.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(find_offers.api, "VastClient",
                        lambda *a, **k: StubClient([offers()]))
    assert find_offers.main(["--plan", "llama31-8b-fp8"]) == 0

    cache_path = paths.offers_path("llama31-8b-fp8")
    assert cache_path.is_file()
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert cached["label"] == "llama31-8b-fp8"
    assert isinstance(cached["fetched_at"], int)
    assert [o["id"] for o in cached["offers"]] == [111, 222]
    assert cached["offers"][0]["dph_total"] == 0.34
    assert cached["used_relaxation"] is None

    assert "offers-llama31-8b-fp8.json" in capsys.readouterr().out


def test_main_writes_relaxation_and_effective_plan_to_cache(monkeypatch, capsys):
    monkeypatch.setattr(find_offers.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(find_offers.api, "VastClient",
                        lambda *a, **k: StubClient([[], [], offers()]))

    relaxed_plan = plan(
        quantization="bf16",
        memory={"weights_gb": 16.0, "kv_cache_gb": 8.0,
                "overhead_gb": 3.0, "total_required_gb": 27.0},
    )
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), relaxed_plan,
                            restrict=False)

    assert find_offers.main(["--plan", "llama31-8b-fp8"]) == 0

    cached = json.loads(
        paths.offers_path("llama31-8b-fp8").read_text(encoding="utf-8"))
    relaxation = cached["used_relaxation"]
    assert relaxation["name"] == "quantize_fp8"
    assert relaxation["description"]
    effective = relaxation["plan"]
    assert effective["quantization"] == "fp8"
    assert effective["requirements"]["max_context"] == 32768
    # 19 GB is 17.695 GiB, over the 0.90 of the card vLLM may fill.
    assert effective["gpu"]["min_vram_gb"] == pytest.approx(19.662)
    assert effective["memory"]["total_required_gb"] == 19.0

    assert "Offers written to:" in capsys.readouterr().out


def priced_offer(**overrides):
    """An offer carrying the transfer and storage rate fields vast.ai returns."""
    base = {
        "id": 222, "gpu_name": "RTX 4090", "num_gpus": 1, "gpu_ram": 24576,
        "dph_total": 1.069, "reliability2": 0.99, "inet_down": 900.0,
        "geolocation": "Sweden, SE",
        "inet_down_cost": 0.0078125, "inet_up_cost": 0.0078125,
        "storage_cost": 0.10,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize("rate", [None, "", "abc", float("nan"), float("inf"),
                                   float("-inf"), -0.01, True, False])
def test_rank_drops_offers_with_unknown_compute_rates(rate):
    ranked = find_offers.rank([priced_offer(dph_total=rate)], plan())
    assert ranked == []


def test_rank_drops_an_offer_with_a_missing_compute_rate():
    missing = priced_offer()
    del missing["dph_total"]
    assert find_offers.rank([missing], plan()) == []


def test_unknown_compute_rates_are_counted_and_do_not_sort_ahead_of_a_real_rate():
    missing = priced_offer(id=1)
    del missing["dph_total"]
    client = StubClient([[missing, priced_offer(id=2, dph_total=0.40)]])

    result = find_offers.search_with_relaxations(
        client, plan(), allow_relaxations=False)

    assert [row["id"] for row in result["offers"]] == [2]
    assert result["dropped_unpriced"] == 1


def test_a_genuine_zero_compute_rate_is_ranked_as_free():
    ranked = find_offers.rank([priced_offer(id=1, dph_total=0.0)], plan())
    assert [row["id"] for row in ranked] == [1]
    assert ranked[0]["dph_total"] == 0.0
    assert ranked[0]["daily_usd"] == 0.0
    assert ranked[0]["monthly_usd"] == 0.0


def test_render_names_offers_with_unknown_compute_rates():
    missing = priced_offer(id=1)
    del missing["dph_total"]
    result = find_offers.search_with_relaxations(
        StubClient([[missing, priced_offer(id=2, dph_total=0.40)]]),
        plan(), allow_relaxations=False)

    text = find_offers.render(result, plan())

    assert "1 offer(s) dropped: compute price unknown" in text
    assert "dph_total" in text


def test_json_output_carries_the_unknown_compute_rate_drop_count(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    missing = priced_offer(id=1)
    del missing["dph_total"]
    monkeypatch.setattr(find_offers.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(find_offers.api, "VastClient",
                        lambda *a, **k: StubClient(
                            [[missing, priced_offer(id=2, dph_total=0.40)]]))

    assert find_offers.main(["--plan", "llama31-8b-fp8", "--json",
                             "--no-relaxations"]) == 0

    assert '"dropped_unpriced": 1' in capsys.readouterr().out


def test_rank_carries_the_three_rate_fields_through():
    ranked = find_offers.rank([priced_offer()], plan())
    row = ranked[0]
    assert row["inet_down_cost"] == pytest.approx(0.0078125)
    assert row["inet_up_cost"] == pytest.approx(0.0078125)
    assert row["storage_cost"] == pytest.approx(0.10)


def test_rank_computes_the_one_off_transfer_from_the_plans_download_estimate():
    """inet_down_cost is $/GiB, not $/decimal-GB (vast.ai's "GB" is binary); the plan's
    28.6 decimal-GB volume is converted to GiB before pricing. See
    test_rank_converts_the_download_volume_to_gib_before_pricing_it for the derivation."""
    ranked = find_offers.rank([priced_offer()], plan())
    expected = 28.6 * 1_000_000_000 / (1024 ** 3) * 0.0078125
    assert ranked[0]["transfer_usd_once"] == pytest.approx(expected, abs=0.001)


def test_a_missing_rate_field_yields_none_not_zero():
    """$0.00 is a claim that transfer was free. None is the truth: we do not know."""
    offer = priced_offer()
    del offer["inet_down_cost"]
    del offer["storage_cost"]
    ranked = find_offers.rank([offer], plan())
    assert ranked[0]["inet_down_cost"] is None
    assert ranked[0]["transfer_usd_once"] is None
    assert ranked[0]["storage_usd_month"] is None
    assert ranked[0]["first_day_usd"] is None


def test_a_plan_without_a_download_estimate_yields_none_transfer():
    stale = plan()
    del stale["artifact"]
    ranked = find_offers.rank([priced_offer()], stale)
    assert ranked[0]["transfer_usd_once"] is None


def test_daily_and_monthly_stay_compute_only():
    """A rate is a rate. The all-in figures live in their own fields."""
    ranked = find_offers.rank([priced_offer()], plan())
    row = ranked[0]
    assert row["daily_usd"] == pytest.approx(1.069 * 24, abs=0.01)
    assert row["monthly_usd"] == pytest.approx(1.069 * 24 * 30, abs=0.01)
    assert row["first_day_usd"] > row["daily_usd"]
    assert row["first_month_usd"] > row["monthly_usd"]


def test_first_day_is_compute_plus_transfer_plus_prorated_storage():
    ranked = find_offers.rank([priced_offer()], plan())
    row = ranked[0]
    transfer = 28.6 * 1_000_000_000 / (1024 ** 3) * 0.0078125  # decimal GB -> GiB, then priced
    expected = (1.069 * 24) + transfer + (0.10 * 60 * (1 / 30.0))
    assert row["first_day_usd"] == pytest.approx(expected, abs=0.01)


def test_over_budget_is_unaffected_by_a_large_one_off_transfer():
    """--budget-usd-hr is documented as an hourly rate. Folding a one-off charge into it
    would change what the operator's own number means."""
    cheap = priced_offer(dph_total=0.10)
    huge = plan()
    huge["artifact"]["download_gb"] = 100_000
    ranked = find_offers.rank([cheap], huge)
    assert ranked[0]["over_budget"] is False
    assert ranked[0]["transfer_usd_once"] > 100


def test_the_table_shows_the_one_off_transfer_in_its_own_column():
    result = {"offers": find_offers.rank([priced_offer()], plan()),
              "used_relaxation": None, "tried": [], "dropped_incapable": 0}
    text = find_offers.render(result, plan())
    assert "+ one-off" in text
    # 28.6 decimal GB -> GiB, then priced at 0.0078125 $/GiB; see
    # test_rank_converts_the_download_volume_to_gib_before_pricing_it for the derivation.
    assert "~$0.21" in text


def test_a_legacy_card_is_annotated_and_not_dropped():
    """A V100 does run int8 - slowly. Hiding it would state a hardware fact more strongly
    than the catalog supports; not saying anything hid a real generational gap."""
    offers = [priced_offer(id=1, gpu_name="Tesla V100-SXM2-32GB", dph_total=0.297),
              priced_offer(id=2, gpu_name="RTX 4090", dph_total=0.297)]
    ranked = find_offers.rank(offers, plan(quantization="int8"))
    assert len(ranked) == 2
    by_id = {row["id"]: row for row in ranked}
    assert by_id[1]["legacy_arch"] is True
    assert by_id[2]["legacy_arch"] is False


def test_at_equal_price_a_legacy_offer_ranks_below_a_current_one():
    offers = [priced_offer(id=1, gpu_name="Tesla V100-SXM2-32GB", dph_total=0.297),
              priced_offer(id=2, gpu_name="RTX 4090", dph_total=0.297)]
    ranked = find_offers.rank(offers, plan(quantization="int8"))
    assert [row["id"] for row in ranked] == [2, 1]


def test_ranking_is_still_by_price_first():
    offers = [priced_offer(id=1, gpu_name="RTX 4090", dph_total=0.90),
              priced_offer(id=2, gpu_name="Tesla V100-SXM2-32GB", dph_total=0.30)]
    ranked = find_offers.rank(offers, plan(quantization="int8"))
    assert [row["id"] for row in ranked] == [2, 1]


def test_annotation_changes_no_offer_set():
    offers = [priced_offer(id=1, gpu_name="Tesla V100-SXM2-32GB"),
              priced_offer(id=2, gpu_name="SuperGPU 9000"),
              priced_offer(id=3, gpu_name="RTX 4090")]
    ranked = find_offers.rank(offers, plan(quantization="int8"))
    assert sorted(row["id"] for row in ranked) == [1, 2, 3]


def test_the_table_shows_the_legacy_note():
    # dph_total is pinned under plan()'s default $0.60/hr budget so the OVER BUDGET
    # marker (which shares this column) does not mask the legacy-arch note under test.
    result = {"offers": find_offers.rank(
                  [priced_offer(gpu_name="Tesla V100-SXM2-32GB", dph_total=0.30)],
                  plan(quantization="int8")),
              "used_relaxation": None, "tried": [], "dropped_incapable": 0}
    text = find_offers.render(result, plan(quantization="int8"))
    assert "legacy arch" in text
    assert "slow long-context prefill" in text


def test_rank_converts_the_download_volume_to_gib_before_pricing_it():
    """inet_down_cost is a $/GiB rate (vast.ai reports its "TB" as 1024 of its "GB", so
    its "GB" is binary). download_gb is decimal (10^9 bytes), as it must stay for the
    volume shown to the operator. Multiplying decimal GB directly by a per-GiB rate
    overstates the charge by 2^30/10^9 = 1.073741824 (~7.4%).

    Derivation, auditable: 28.6 decimal GB = 28.6 * 1e9 / 2**30 GiB
    = 26.635825634002686 GiB; 26.635825634002686 * 0.0078125 $/GiB
    = 0.20809238776564598, which rounds to 0.2081.
    """
    ranked = find_offers.rank([priced_offer()], plan())
    expected = round(28.6 * 1_000_000_000 / (1024 ** 3) * 0.0078125, 4)
    assert expected == pytest.approx(0.2081, abs=0.0001)
    assert ranked[0]["transfer_usd_once"] == pytest.approx(expected, abs=1e-9)


def test_the_closing_notes_stated_gib_conversion_matches_the_arithmetic_performed():
    """The basis string must be checkable: a reader following its literal recipe must
    land on the same number rank() actually produced, not the old (wrong) GB-direct
    multiplication."""
    result = {"offers": find_offers.rank([priced_offer()], plan()),
              "used_relaxation": None, "tried": [], "dropped_incapable": 0}
    text = find_offers.render(result, plan())
    assert "GiB" in text

    row = result["offers"][0]
    download_gb = plan()["artifact"]["download_gb"]
    recomputed = round(
        (download_gb * 1_000_000_000 / (1024 ** 3)) * row["inet_down_cost"], 4)
    assert recomputed == row["transfer_usd_once"]


def test_a_known_nonzero_subcent_transfer_does_not_render_as_free():
    """Live evidence: offer 24936690 carried inet_down_cost=1.3020833333333334e-05.
    Fed through rank() with the plan's default 28.6 decimal-GB download, that produces
    a real, nonzero, sub-cent transfer_usd_once, which naive "~${:.2f}" formatting would
    render as "~$0.00" - a false claim the transfer was free. It must render
    distinguishably from both unknown and a genuine $0.00.

    Derivation, auditable: 28.6 decimal GB = 26.635825634002686 GiB (see
    test_rank_converts_the_download_volume_to_gib_before_pricing_it); 26.635825634002686
    GiB * 1.3020833333333334e-05 $/GiB = 0.00034682064627607667, which rounds to 0.0003.
    """
    rate = 1.3020833333333334e-05
    ranked = find_offers.rank([priced_offer(id=24936690, inet_down_cost=rate)], plan())
    expected = round(28.6 * 1_000_000_000 / (1024 ** 3) * rate, 4)
    assert expected == pytest.approx(0.0003, abs=0.00001)
    assert ranked[0]["transfer_usd_once"] == pytest.approx(expected, abs=1e-9)
    assert 0 < ranked[0]["transfer_usd_once"] < 0.01

    result = {"offers": ranked, "used_relaxation": None, "tried": [], "dropped_incapable": 0}
    text = find_offers.render(result, plan())
    assert "~$0.00" not in text
    assert "~<$0.01" in text


def test_rank_does_not_round_an_even_tinier_known_transfer_down_to_free():
    """Live evidence: offer 35822237 carried inet_down_cost=1.3020833333333333e-06 against
    a 12.0 decimal-GB download. round(transfer_once, 4) collapses that true charge to
    exactly 0.0 - a stored claim of "free" for a real, known, nonzero amount - and
    money_estimate never gets a chance to catch it, because it only ever sees the
    already-collapsed 0.0.

    Derivation, auditable: 12.0 decimal GB = 12.0 * 1e9 / 2**30 GiB = 11.175870895385742
    GiB; 11.175870895385742 GiB * 1.3020833333333333e-06 $/GiB = 1.4551915228366852e-05,
    which round(x, 4) turns into exactly 0.0 (confirmed below) but must not.
    """
    rate = 1.3020833333333333e-06
    small_plan = plan()
    small_plan["artifact"]["download_gb"] = 12.0
    gib = 12.0 * 1_000_000_000 / (1024 ** 3)
    true_charge = gib * rate
    assert round(true_charge, 4) == 0.0  # confirms the collapse this guards against

    ranked = find_offers.rank([priced_offer(id=35822237, inet_down_cost=rate)], small_plan)
    assert ranked[0]["transfer_usd_once"] != 0.0
    assert ranked[0]["transfer_usd_once"] == pytest.approx(true_charge)

    result = {"offers": ranked, "used_relaxation": None, "tried": [], "dropped_incapable": 0}
    text = find_offers.render(result, small_plan)
    assert "~$0.00" not in text
    assert "~<$0.01" in text


def test_an_unknown_transfer_still_renders_unknown_not_the_subcent_marker():
    offer = priced_offer()
    del offer["inet_down_cost"]
    ranked = find_offers.rank([offer], plan())
    result = {"offers": ranked, "used_relaxation": None, "tried": [], "dropped_incapable": 0}
    text = find_offers.render(result, plan())
    assert "unknown" in text
    assert "~<$0.01" not in text


def bid_plan(**overrides):
    return plan(requirements={"max_context": 32768, "concurrency": 8,
                              "budget_usd_hr": 0.60, "interruptible": True}, **overrides)


def test_an_interruptible_offer_is_priced_at_its_minimum_bid():
    """dph_total is what the machine costs on demand; a bid is billed at the bid."""
    row = find_offers.rank([priced_offer(min_bid=0.25)], bid_plan())[0]
    assert row["dph_total"] == row["bid_usd_hr"] == 0.25
    assert row["daily_usd"] == pytest.approx(6.0)


def test_an_interruptible_offer_without_a_minimum_bid_is_dropped():
    client = StubClient([[priced_offer(id=1), priced_offer(id=2, min_bid=0.25)]])
    result = find_offers.search_with_relaxations(client, bid_plan())
    assert [row["id"] for row in result["offers"]] == [2]
    assert result["dropped_unpriced"] == 1
    assert "INTERRUPTIBLE" in find_offers.render(result, bid_plan())


def test_an_on_demand_offer_never_carries_a_bid():
    row = find_offers.rank([priced_offer(min_bid=0.25)], plan())[0]
    assert "bid_usd_hr" not in row
    assert row["dph_total"] == 1.069


def test_json_stdout_is_parseable(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    monkeypatch.setattr(find_offers.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(find_offers.api, "VastClient",
                        lambda *a, **k: StubClient([offers()]))
    assert find_offers.main(["--plan", "llama31-8b-fp8", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["offers"][0]["id"] == 111
    assert "Offers written to:" in captured.err
