import pytest

import destroy
from vastlib import api, registry


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


NOW = 1754400000 + 7200


def row(instance_id=12345678, **overrides):
    base = {
        "instance_id": instance_id, "label": "llama31-8b-fp8",
        "model": "meta-llama/Llama-3.1-8B-Instruct", "stack": "vllm",
        "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 0.34,
        "public_ipaddr": "1.2.3.4", "external_port": 41234, "container_port": 8000,
        "api_key": "sk-vast-secret", "created_at": 1754400000, "status": "running",
        "last_verified_at": 1754400000, "plan_ref": "p.json",
    }
    base.update(overrides)
    return base


class StubClient:
    def __init__(self, error=None):
        self.destroyed = []
        self.error = error

    def destroy_instance(self, instance_id):
        if self.error:
            raise self.error
        self.destroyed.append(instance_id)


def test_summary_names_what_is_destroyed_and_what_it_cost():
    text = destroy.teardown_summary(row(), NOW)
    assert "12345678" in text
    assert "RTX 4090" in text
    assert "meta-llama/Llama-3.1-8B-Instruct" in text
    assert "0.68" in text  # two hours at $0.34


def test_summary_never_prints_the_api_key():
    assert "sk-vast-secret" not in destroy.teardown_summary(row(), NOW)


def test_unconfirmed_destroy_does_nothing():
    registry.add(row())
    client = StubClient()
    result = destroy.destroy(client, 12345678, NOW, confirmed=False)
    assert result["ok"] is False
    assert result["destroyed"] is False
    assert client.destroyed == []
    assert registry.get(12345678)["status"] == "running"


def test_confirmed_destroy_calls_the_api_and_updates_the_registry():
    registry.add(row())
    client = StubClient()
    result = destroy.destroy(client, 12345678, NOW, confirmed=True)
    assert result["ok"] is True
    assert client.destroyed == [12345678]
    assert registry.get(12345678)["status"] == "destroyed"
    assert registry.get(12345678)["destroyed_at"] == NOW


def test_registry_row_is_kept_as_a_cost_record():
    registry.add(row())
    destroy.destroy(StubClient(), 12345678, NOW, confirmed=True)
    assert registry.get(12345678) is not None
    assert registry.get(12345678)["final_cost_usd"] == pytest.approx(0.68)


def test_destroy_unknown_instance_is_an_error_not_a_crash():
    result = destroy.destroy(StubClient(), 999, NOW, confirmed=True)
    assert result["ok"] is False
    assert "999" in result["detail"]


def test_api_failure_leaves_the_row_marked_running():
    registry.add(row())
    client = StubClient(error=api.ApiError("HTTP 500"))
    result = destroy.destroy(client, 12345678, NOW, confirmed=True)
    assert result["ok"] is False
    assert "500" in result["detail"]
    assert registry.get(12345678)["status"] == "running"


def test_main_without_yes_shows_cost_and_exits_two(monkeypatch, capsys):
    registry.add(row())
    client = StubClient()
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(destroy.api, "VastClient", lambda *a, **k: client)
    assert destroy.main(["--instance", "12345678"]) == 2
    assert client.destroyed == []
    output = capsys.readouterr().out
    assert "--yes" in output
    assert "12345678" in output


def test_main_with_yes_destroys(monkeypatch):
    registry.add(row())
    client = StubClient()
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(destroy.api, "VastClient", lambda *a, **k: client)
    assert destroy.main(["--instance", "12345678", "--yes"]) == 0
    assert client.destroyed == [12345678]


def test_all_flag_requires_yes_and_lists_every_target(monkeypatch, capsys):
    registry.add(row())
    registry.add(row(instance_id=999, label="second"))
    client = StubClient()
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(destroy.api, "VastClient", lambda *a, **k: client)
    assert destroy.main(["--all"]) == 2
    output = capsys.readouterr().out
    assert "12345678" in output and "999" in output
    assert client.destroyed == []
