import pytest

import destroy
from vastlib import api, paths, registry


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


def live(state="running", instance_id=12345678):
    return {"id": instance_id, "actual_status": state}


class StubClient:
    def __init__(self, error=None, states=None):
        self.destroyed = []
        self.get_calls = 0
        self.error = error
        self.states = list(states if states is not None else [live(), None])

    def get_instance(self, instance_id):
        self.get_calls += 1
        state = self.states.pop(0) if self.states else None
        if isinstance(state, BaseException):
            raise state
        return state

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


@pytest.mark.parametrize("inferred_status", ["gone", "evicted"])
def test_inferred_terminal_status_still_attempts_remote_teardown(inferred_status):
    registry.add(row(status=inferred_status))
    client = StubClient(states=[live(), None])

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert result["destroyed"] is True
    assert client.destroyed == [12345678]
    assert registry.get(12345678)["destroyed_at"] == NOW


def test_confirmed_destroyed_row_short_circuits_remote_teardown():
    registry.add(row(status="destroyed", destroyed_at=NOW, final_cost_usd=0.68))
    client = StubClient(states=[live()])

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert result["destroyed"] is False
    assert client.get_calls == 0
    assert client.destroyed == []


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


def test_all_includes_inferred_terminal_rows_but_skips_confirmed_rows(
        monkeypatch, capsys):
    registry.add(row(status="gone"))
    registry.add(row(instance_id=999, status="evicted"))
    registry.add(row(instance_id=777, status="destroyed", destroyed_at=NOW))
    client = StubClient()
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(destroy.api, "VastClient", lambda *a, **k: client)

    assert destroy.main(["--all"]) == 2

    output = capsys.readouterr().out
    assert "12345678" in output and "999" in output
    assert "777" not in output
    assert client.destroyed == []


def test_destroy_still_present_is_unconfirmed_and_row_stays_billable(monkeypatch):
    registry.add(row())
    client = StubClient(states=[live()] * 4)
    monkeypatch.setattr(destroy.time, "sleep", lambda _: None)

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is False
    assert result["destroyed"] is False
    assert "still present" in result["detail"]
    assert "may still be billing" in result["detail"]
    assert "status.py" in result["detail"]
    assert registry.get(12345678)["status"] == "running"


@pytest.mark.parametrize("state", ["stopped", "stopping"])
def test_stopped_family_is_unconfirmed_and_main_exits_nonzero(
        state, monkeypatch, capsys):
    registry.add(row())
    client = StubClient(states=[live(), live(state), live(state), live(state)])
    monkeypatch.setattr(destroy.time, "sleep", lambda _: None)
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(destroy.api, "VastClient", lambda *a, **k: client)

    assert destroy.main(["--instance", "12345678", "--yes"]) != 0

    stored = registry.get(12345678)
    assert stored["status"] == "running"
    assert stored["destroyed_at"] is None
    assert stored["final_cost_usd"] is None
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "a stopped instance is not destroyed" in output
    assert "still exists" in output
    assert "may still incur charges" in output


def test_destroying_is_teardown_in_progress_without_completion_fields(monkeypatch):
    registry.add(row())
    client = StubClient(states=[live(), live("destroying")])

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert result["destroyed"] is False
    assert "teardown is underway" in result["detail"]
    assert "status.py" in result["detail"]
    stored = registry.get(12345678)
    assert stored["status"] == "destroying"
    assert stored["destroyed_at"] is None
    assert stored["final_cost_usd"] is None


def test_absent_instance_is_confirmed_gone_and_marked_destroyed():
    registry.add(row())
    client = StubClient(states=[live(), None])

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert result["destroyed"] is True
    stored = registry.get(12345678)
    assert stored["status"] == "destroyed"
    assert stored["destroyed_at"] == NOW


def test_evicted_is_confirmed_gone_and_marked_destroyed():
    registry.add(row())
    client = StubClient(states=[live(), live("evicted")])

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert result["destroyed"] is True
    stored = registry.get(12345678)
    assert stored["status"] == "destroyed"
    assert stored["destroyed_at"] == NOW


def test_confirmation_api_error_is_unconfirmed_not_success(monkeypatch):
    registry.add(row())
    client = StubClient(states=[live()] + [api.ApiError("temporary outage")] * 3)
    monkeypatch.setattr(destroy.time, "sleep", lambda _: None)

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is False
    assert result["destroyed"] is False
    assert "unconfirmed" in result["detail"]
    assert "temporary outage" in result["detail"]
    assert registry.get(12345678)["status"] == "running"


def test_not_found_text_without_status_is_not_reconciled():
    registry.add(row())
    client = StubClient(states=[api.ApiError("proxy says instance not found")])

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is False
    assert result["destroyed"] is False
    assert registry.get(12345678)["status"] == "running"
    assert client.destroyed == []


def test_http_404_confirms_gone_and_marks_destroyed():
    registry.add(row())
    client = StubClient(states=[api.ApiError("gone", status=404)])

    result = destroy.destroy(client, 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert result["destroyed"] is True
    assert registry.get(12345678)["status"] == "destroyed"
    assert registry.get(12345678)["destroyed_at"] == NOW


def test_matching_breadcrumb_is_deleted_after_destroy():
    registry.add(row())
    breadcrumb = paths.state_dir() / "deploy-attempt-matching.json"
    paths.write_json_atomic(breadcrumb, {"instance_id": 12345678}, restrict=False)

    result = destroy.destroy(StubClient(), 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert not breadcrumb.exists()


def test_breadcrumb_without_instance_id_is_left_and_named():
    registry.add(row())
    breadcrumb = paths.state_dir() / "deploy-attempt-unknown.json"
    paths.write_json_atomic(breadcrumb, {"label": row()["label"]}, restrict=False)

    result = destroy.destroy(StubClient(), 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert breadcrumb.exists()
    assert breadcrumb.name in result["detail"]
    assert "left in place" in result["detail"]


def test_breadcrumb_for_another_instance_is_left_and_named():
    registry.add(row())
    breadcrumb = paths.state_dir() / "deploy-attempt-other.json"
    paths.write_json_atomic(breadcrumb, {"instance_id": 999}, restrict=False)

    result = destroy.destroy(StubClient(), 12345678, NOW, confirmed=True)

    assert result["ok"] is True
    assert breadcrumb.exists()
    assert breadcrumb.name in result["detail"]


def test_teardown_summary_shows_the_all_in_cost():
    """The teardown line is the last number an operator sees. Quoting compute alone is
    what made a $0.61 run look like $0.37."""
    now = 1_000_000 + int(0.37 * 3600)
    row = {
        "instance_id": 47040806, "label": "run", "model": "vendor/M", "stack": "llamacpp",
        "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 1.069,
        "created_at": 1_000_000, "status": "running", "public_ipaddr": "1.2.3.4",
        "external_port": 40000, "storage_cost": 0.10, "disk_gb": 60,
        "transfer_usd_once": round(28.6 * 0.0078125, 4),
    }
    text = destroy.teardown_summary(row, now)
    assert "compute" in text and "transfer" in text and "storage" in text
    assert "~$0.22" in text
    assert "total" in text


@pytest.mark.parametrize("form", [["47040806"], ["--instance", "47040806"]])
def test_both_argument_forms_reach_the_same_target(form, monkeypatch):
    calls = []
    monkeypatch.setattr(destroy, "destroy",
                        lambda _c, instance_id, _n, confirmed=False:
                        calls.append(instance_id) or {"ok": True, "detail": "gone"})
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "sk-test")
    destroy.main(form + ["--yes"])
    assert calls == [47040806]


def test_conflicting_positional_and_flag_error_naming_both(capsys):
    assert destroy.main(["47040806", "--instance", "99", "--yes"]) == 1
    text = "".join(capsys.readouterr())
    assert "47040806" in text and "99" in text


def test_the_same_id_in_both_forms_is_accepted(monkeypatch):
    calls = []
    monkeypatch.setattr(destroy, "destroy",
                        lambda _c, instance_id, _n, confirmed=False:
                        calls.append(instance_id) or {"ok": True, "detail": "gone"})
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "sk-test")
    destroy.main(["47040806", "--instance", "47040806", "--yes"])
    assert calls == [47040806]


@pytest.mark.parametrize("selector", [["47040806"], ["--instance", "47040806"]])
def test_all_with_any_instance_selector_is_an_error(selector, capsys):
    assert destroy.main(selector + ["--all", "--yes"]) == 1
    assert "--all" in "".join(capsys.readouterr())


def test_nothing_supplied_is_an_error(capsys):
    assert destroy.main(["--yes"]) == 1
    text = "".join(capsys.readouterr())
    assert "--instance" in text


@pytest.mark.parametrize("form", [["47040806"], ["--instance", "47040806"]])
def test_neither_form_bypasses_the_yes_confirmation(form, monkeypatch):
    monkeypatch.setattr(destroy.api, "load_api_key", lambda: "sk-test")
    monkeypatch.setattr(destroy, "destroy", lambda *a, **k: pytest.fail(
        "destroy must not run without --yes"))
    assert destroy.main(form) == 2


def test_format_cost_marks_a_known_subcent_value_instead_of_showing_free():
    """Same defect closed for the estimated legs, on the measured teardown figure: a
    real, nonzero sub-cent final cost must not render as "$0.00"."""
    rendered = destroy._format_cost(0.0002)
    assert rendered != "$0.00"
    assert rendered == "<$0.01"


def test_format_cost_reads_a_genuine_exact_zero_as_free():
    assert destroy._format_cost(0.0) == "$0.00"


def test_format_cost_reports_unknown_for_none():
    assert destroy._format_cost(None) == "unknown"


def test_format_cost_keeps_its_non_numeric_input_path():
    assert destroy._format_cost("not-a-number") == "unknown"
    assert destroy._format_cost(object()) == "unknown"


def test_format_cost_ordinary_magnitude_is_unchanged():
    assert destroy._format_cost(0.34) == "$0.34"
