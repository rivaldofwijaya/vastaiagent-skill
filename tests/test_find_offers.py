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
        "gpu": {"min_vram_gb": 24, "tensor_parallel": 1, "candidates": ["RTX_4090"]},
        "requirements": {"max_context": 32768, "concurrency": 8, "budget_usd_hr": 0.60},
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

    assert "offers-llama31-8b-fp8.json" in capsys.readouterr().out
