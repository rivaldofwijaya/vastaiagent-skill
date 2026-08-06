import pytest

import status
from vastlib import registry


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


NOW = 1754400000 + 7200  # two hours after creation


def row(instance_id=12345678, **overrides):
    base = {
        "instance_id": instance_id, "label": "llama31-8b-fp8",
        "model": "meta-llama/Llama-3.1-8B-Instruct", "stack": "vllm",
        "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 0.34,
        "public_ipaddr": "1.2.3.4", "external_port": 41234, "container_port": 8000,
        "api_key": "sk-vast-secret", "created_at": 1754400000,
        "status": "running", "last_verified_at": 1754400000,
        "plan_ref": "deploy-plan-llama31-8b-fp8.json",
    }
    base.update(overrides)
    return base


class StubClient:
    def __init__(self, instances=None, logs="log line"):
        self.instances = instances or []
        self.logs = logs

    def list_instances(self):
        return self.instances

    def get_instance(self, instance_id):
        for instance in self.instances:
            if int(instance["id"]) == int(instance_id):
                return instance
        return None

    def instance_logs(self, instance_id):
        return self.logs


def live(instance_id=12345678, state="running", port="41234"):
    return {"id": instance_id, "actual_status": state, "dph_total": 0.34,
            "public_ipaddr": "1.2.3.4",
            "ports": {"8000/tcp": [{"HostPort": port}]}}


def test_list_reconciles_and_reports_no_drift_when_in_sync():
    registry.add(row())
    result = status.list_deployments(StubClient([live()]), NOW)
    assert result["drift"] == []
    assert len(result["rows"]) == 1


def test_list_detects_an_instance_destroyed_outside_the_bundle():
    registry.add(row())
    result = status.list_deployments(StubClient([]), NOW)
    assert result["drift"][0]["kind"] == "gone_remotely"
    assert registry.get(12345678)["status"] == "gone"


def test_cost_rollup_sums_hourly_and_accrued():
    registry.add(row())
    registry.add(row(instance_id=999, label="second", dph_total=0.5))
    rollup = status.cost_rollup(registry.load()["deployments"], NOW)
    assert rollup["hourly"] == pytest.approx(0.84)
    assert rollup["accrued"] == pytest.approx(1.68)  # both running two hours
    assert rollup["daily_projection"] == pytest.approx(0.84 * 24)
    assert rollup["monthly_projection"] == pytest.approx(0.84 * 24 * 30)


def test_cost_rollup_excludes_instances_that_are_gone():
    registry.add(row(status="gone"))
    rollup = status.cost_rollup(registry.load()["deployments"], NOW)
    assert rollup["hourly"] == 0.0


def test_budget_warning_when_hourly_rate_exceeds_the_ceiling():
    registry.add(row(dph_total=0.9))
    warnings = status.warnings_for(registry.load()["deployments"], NOW, budget_usd_hr=0.60)
    assert [w["kind"] for w in warnings] == ["over_budget"]
    assert "0.9" in warnings[0]["message"]


def test_idle_warning_after_the_configured_window():
    registry.add(row(last_verified_at=NOW - 7200))
    warnings = status.warnings_for(registry.load()["deployments"], NOW, idle_seconds=3600)
    assert [w["kind"] for w in warnings] == ["idle"]
    assert "2.0 hours" in warnings[0]["message"] or "7200" in warnings[0]["message"]


def test_no_idle_warning_inside_the_window():
    registry.add(row(last_verified_at=NOW - 60))
    assert status.warnings_for(registry.load()["deployments"], NOW, idle_seconds=3600) == []


def test_warnings_never_destroy_anything():
    registry.add(row(dph_total=99.0, last_verified_at=0))
    status.warnings_for(registry.load()["deployments"], NOW,
                        budget_usd_hr=0.1, idle_seconds=1)
    assert registry.get(12345678) is not None
    assert registry.get(12345678)["status"] == "running"


def test_render_shows_accrued_spend_and_the_destroy_command():
    registry.add(row())
    result = status.list_deployments(StubClient([live()]), NOW)
    rollup = status.cost_rollup(result["rows"], NOW)
    text = status.render_list(result, rollup, [], NOW)
    assert "0.68" in text  # two hours at $0.34
    assert "destroy.py" in text
    assert "12345678" in text


def test_render_never_prints_the_api_key():
    registry.add(row())
    result = status.list_deployments(StubClient([live()]), NOW)
    text = status.render_list(result, status.cost_rollup(result["rows"], NOW), [], NOW)
    assert "sk-vast-secret" not in text


def test_format_utc_is_explicit_about_the_zone():
    assert status.format_utc(1754400000).endswith("UTC")


def test_status_one_reports_health_and_uptime():
    registry.add(row())
    result = status.status_one(StubClient([live()]), 12345678, NOW)
    assert result["uptime_seconds"] == 7200
    assert result["accrued_usd"] == pytest.approx(0.68)
    assert result["live_status"] == "running"


def test_status_one_for_unknown_id_is_an_error_not_a_crash():
    result = status.status_one(StubClient([]), 42, NOW)
    assert result["ok"] is False
    assert "42" in result["detail"]


def test_main_list_runs_without_network(monkeypatch, capsys):
    registry.add(row())
    monkeypatch.setattr(status.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient([live()]))
    assert status.main(["list"]) == 0
    assert "llama31-8b-fp8" in capsys.readouterr().out
