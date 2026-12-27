import os

import pytest

import destroy
import status
import verify_endpoint
from vastlib import api, paths, registry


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
    assert registry.get(12345678)["status"] == "running"
    assert status.cost_rollup(result["rows"], NOW)["hourly"] == pytest.approx(0.34)
    assert "llama31-8b-fp8" in status.render_list(
        result, status.cost_rollup(result["rows"], NOW), [], NOW)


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


def test_evicted_instance_is_not_counted_as_currently_billing():
    registry.add(row(status="evicted"))
    rollup = status.cost_rollup(registry.load()["deployments"], NOW)

    assert rollup["hourly"] == 0.0
    assert rollup["daily_projection"] == 0.0
    assert rollup["monthly_projection"] == 0.0


def test_evicted_instance_still_shows_historical_spend():
    evicted = row(status="evicted")
    result = {"rows": [evicted], "drift": []}
    text = status.render_list(result, status.cost_rollup([evicted], NOW), [], NOW)

    assert "12345678" in text
    assert "llama31-8b-fp8" in text
    assert "0.68" in text


def test_evicted_instance_warns_the_endpoint_is_gone():
    warnings = status.warnings_for([row(status="evicted")], NOW)

    assert [warning["kind"] for warning in warnings] == ["evicted"]
    assert "evicted" in warnings[0]["message"]
    assert "endpoint is gone" in warnings[0]["message"]


def test_unrecognised_status_still_counts_toward_cost_and_warnings():
    registry.add(row(status="mystery", dph_total=0.9, last_verified_at=NOW - 7200))
    rows = registry.load()["deployments"]

    rollup = status.cost_rollup(rows, NOW)
    warnings = status.warnings_for(rows, NOW, budget_usd_hr=0.6, idle_seconds=3600)

    assert rollup["hourly"] == pytest.approx(0.9)
    assert rollup["per_deployment"][0]["billing_basis"] == "assumed_billable"
    assert {warning["kind"] for warning in warnings} == {"over_budget", "idle"}


def test_missing_rate_renders_unknown_and_warns_instead_of_zero():
    missing_rate = row(dph_total=None)
    warnings = status.warnings_for([missing_rate], NOW)
    text = status.render_list(
        {"rows": [missing_rate], "drift": []},
        status.cost_rollup([missing_rate], NOW),
        warnings,
        NOW,
    )

    assert "unknown" in text
    assert "$0.00" not in text
    assert any("12345678" in warning["message"] and "dph_total" in warning["message"]
               for warning in warnings)


def test_missing_creation_time_renders_unknown_elapsed_cost_and_warns():
    missing_creation_time = row(created_at=None)
    warnings = status.warnings_for([missing_creation_time], NOW)
    text = status.render_list(
        {"rows": [missing_creation_time], "drift": []},
        status.cost_rollup([missing_creation_time], NOW),
        warnings,
        NOW,
    )

    assert "unknown" in text
    assert any("12345678" in warning["message"] and "created_at" in warning["message"]
               for warning in warnings)


def test_untracked_live_instance_is_in_cost_rollup_and_labelled():
    result = status.list_deployments(StubClient([live(instance_id=777)]), NOW)
    rollup = status.cost_rollup(result["rows"], NOW, drift=result["drift"])

    assert rollup["hourly"] == pytest.approx(0.34)
    assert rollup["per_deployment"][0]["untracked"] is True
    assert rollup["per_deployment"][0]["label"] == "untracked"


def test_untracked_row_with_unknown_cost_warns_per_field():
    untracked = live(instance_id=777)
    del untracked["dph_total"]
    untracked["created_at"] = NOW - 3600
    result = status.list_deployments(StubClient([untracked]), NOW)
    rollup = status.cost_rollup(result["rows"], NOW, drift=result["drift"])
    warnings = status._warnings_for_result(result, NOW)
    text = status.render_list(result, rollup, warnings, NOW)

    assert "unknown" in text
    assert any(warning["kind"] == "unknown_cost" and
               "777" in warning["message"] and
               "dph_total" in warning["message"] for warning in warnings)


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


def test_status_one_prefers_recorded_final_cost_for_a_terminated_row():
    # D16: a terminated instance's `spent` figure must be the authoritative
    # value captured at teardown, not a value recomputed (and still growing)
    # against `now`.
    registry.add(row(status="destroyed", destroyed_at=1754400000 + 3600,
                      final_cost_usd=0.0012))
    result = status.status_one(StubClient([]), 12345678, NOW)
    assert result["accrued_usd"] == pytest.approx(0.0012)


def test_cost_rollup_accrued_to_date_uses_final_cost_and_does_not_grow():
    registry.add(row(status="destroyed", destroyed_at=1754400000 + 3600,
                      final_cost_usd=0.0012))
    soon = status.cost_rollup(registry.load()["deployments"], NOW)
    much_later = status.cost_rollup(
        registry.load()["deployments"], 1754400000 + 3600 * 200)
    assert soon["accrued"] == pytest.approx(0.0012)
    assert much_later["accrued"] == pytest.approx(0.0012)
    assert soon["accrued"] == much_later["accrued"]


def test_main_list_runs_without_network(monkeypatch, capsys):
    registry.add(row())
    monkeypatch.setattr(status.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient([live()]))
    assert status.main(["list"]) == 0
    assert "llama31-8b-fp8" in capsys.readouterr().out


def test_missing_locally_drift_makes_list_exit_nonzero(monkeypatch, capsys):
    monkeypatch.setattr(status.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient([live(777)]))

    assert status.main(["list"]) != 0
    output = capsys.readouterr().out
    assert "missing_locally" in output
    assert "WARNING" in output


def test_leftover_breadcrumb_makes_cost_exit_nonzero(monkeypatch, capsys):
    paths.write_json_atomic(
        paths.state_dir() / "deploy-attempt-leftover.json", {"label": "leftover"},
        restrict=False,
    )
    monkeypatch.setattr(status.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient([]))

    assert status.main(["cost"]) != 0
    output = capsys.readouterr().err
    assert "deploy-attempt-leftover.json" in output


def test_budget_warning_alone_still_exits_zero(monkeypatch, capsys):
    registry.add(row(dph_total=0.9))
    monkeypatch.setattr(status.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient([live()]))

    assert status.main(["list", "--budget-usd-hr", "0.1"]) == 0
    assert "above the $0.1/hr budget" in capsys.readouterr().out


def test_api_failure_still_renders_registry_snapshot_and_exits_nonzero(
        monkeypatch, capsys):
    registry.add(row())

    class FailingClient:
        def list_instances(self):
            raise api.ApiError("network unavailable")

    monkeypatch.setattr(status.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: FailingClient())

    assert status.main(["list"]) != 0
    output = capsys.readouterr()
    text = output.out + output.err
    assert "LIVE STATE UNAVAILABLE" in text
    assert "llama31-8b-fp8" in text
    assert "12345678" in text
    assert "unknown" in text


@pytest.mark.parametrize("command", ["list", "cost"])
def test_registry_lock_timeout_still_renders_snapshot_for_live_commands(
        command, monkeypatch, capsys):
    registry.add(row())
    monkeypatch.setattr(status.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient([live()]))

    def lock_timeout(*args, **kwargs):
        raise registry.RegistryLockTimeoutError("registry lock busy")

    monkeypatch.setattr(status.registry, "reconcile", lock_timeout)

    assert status.main([command]) != 0
    output = capsys.readouterr()
    text = output.out + output.err
    assert "LIVE STATE UNAVAILABLE" in text
    assert "llama31-8b-fp8" in text
    assert "12345678" in text


def test_redaction_leaves_short_strings_alone():
    message = "network error while handling sk-realistic-secret"

    redacted = status._redact(message, "k", "sk-realistic-secret")

    assert redacted == "network error while handling ***redacted***"


@pytest.mark.parametrize("redactor", [destroy._redact, status._redact,
                                       verify_endpoint._redact])
def test_redaction_protects_short_tokens_without_mangling_words(redactor):
    message = "k; network error; token-k."

    redacted = redactor(message, "k")

    assert redacted == "***redacted***; network error; token-***redacted***."


@pytest.mark.parametrize("redactor", [destroy._redact, status._redact,
                                       verify_endpoint._redact])
def test_redaction_replaces_realistic_secrets_everywhere(redactor):
    secret = "sk-realistic-secret"
    message = "prefix {} middle {} suffix".format(secret, secret)

    redacted = redactor(message, secret)

    assert redacted == "prefix ***redacted*** middle ***redacted*** suffix"


def priced_row(**overrides):
    row = {
        "instance_id": 47040806, "label": "run", "model": "vendor/M", "stack": "llamacpp",
        "gpu_name": "RTX 4090", "num_gpus": 1,
        "dph_total": 1.069, "created_at": 1_000_000, "status": "running",
        "inet_down_cost": 0.0078125, "storage_cost": 0.10,
        "transfer_usd_once": round(28.6 * 0.0078125, 4), "disk_gb": 60,
    }
    row.update(overrides)
    return row


def test_cost_breakdown_names_every_component_and_marks_the_estimates():
    now = 1_000_000 + int(0.37 * 3600)
    text = "\n".join(status._cost_breakdown_lines(priced_row(), now))
    assert "compute" in text and "transfer" in text and "storage" in text
    assert "total" in text
    # The measured part carries no tilde; the estimated parts must.
    assert "~$0.22" in text
    assert "28.6 GB" in text or "$0.0078" in text     # the inputs are shown
    assert "estimated" in text


def test_cost_breakdown_reports_unknown_extras_as_unknown():
    row = priced_row()
    del row["transfer_usd_once"]
    del row["storage_cost"]
    text = "\n".join(status._cost_breakdown_lines(row, 1_003_600))
    assert "unknown" in text
    assert "$0.00" not in text
    assert "INCOMPLETE" in text


def test_the_session_reconciles_to_the_real_bill():
    """Reported: compute $0.37-0.40, download $0.22, storage ~$0.00, real total $0.61.

    That reported "$0.61" is the session's own after-the-fact bill, not what these
    inputs compute: compute (1.069 $/hr x 0.37 h = 0.39553) + transfer (0.2234) +
    storage (0.10 $/GB/mo x 60 GB, pro-rated over 0.37 h = 0.00308) = 0.622. Pin the
    real arithmetic rather than the plan's approximate figure.
    """
    now = 1_000_000 + int(0.37 * 3600)
    total = registry.total_cost_usd(priced_row(), now)
    assert total["total"] == pytest.approx(0.622, abs=0.001)


def test_cost_rollup_carries_the_all_in_breakdown_per_deployment():
    now = 1_000_000 + int(0.37 * 3600)
    rollup = status.cost_rollup([priced_row()], now)
    item = rollup["per_deployment"][0]
    assert item["accrued_usd"] == pytest.approx(1.069 * 0.37, abs=0.005)
    # See test_the_session_reconciles_to_the_real_bill for the 0.622 derivation;
    # the plan's "$0.61" was the session's reported bill, not this computation.
    assert item["total_cost"]["total"] == pytest.approx(0.622, abs=0.001)


def test_emit_cost_text_handles_unidentifiable_live_drift_without_crashing(capsys):
    """registry._unidentifiable_live_drift always sets instance_id=None; cost_rollup
    surfaces that as a per_deployment item with instance_id None, and the integrity
    warning system exists precisely to report it - not to crash the cost command."""
    drift = [{
        "instance_id": None,
        "kind": "unidentifiable_live",
        "detail": "live instance was returned that could not be matched to a registry "
                  "row (gpu_name=unknown, rate=unknown/hr, ip=unknown)",
        "live": {"dph_total": 0.5},
    }]
    rollup = status.cost_rollup([], NOW, drift=drift)
    item = rollup["per_deployment"][0]
    assert item["instance_id"] is None

    status._emit_cost_text(rollup, [], NOW)  # must not raise

    output = capsys.readouterr().out
    assert "untracked" in output


def test_cost_breakdown_marks_a_known_subcent_component_instead_of_showing_free():
    """A short run's pro-rated storage charge is routinely sub-cent (a measured session's
    was ~$0.003). Naive "~${:.2f}" formatting would print "~$0.00" - a false claim the
    charge was free - for a real, known, nonzero amount. It must render distinguishably."""
    row = priced_row(storage_cost=0.10, disk_gb=60)
    now = 1_000_000 + int(0.01 * 3600)  # 0.01 h: storage_cost * disk_gb * h / 720 is subcent
    text = "\n".join(status._cost_breakdown_lines(row, now))
    assert "storage  : ~$0.00" not in text
    assert "~<$0.01" in text


def test_cost_breakdown_shows_recorded_final_cost_without_fabricating_zero_inputs():
    """A destroyed row can carry a frozen final_cost_usd even when dph_total and
    created_at are both absent. The equation must not fabricate 0.00 h x $0.000/hr -
    unknown is not zero."""
    row = {
        "instance_id": 9, "label": "gone", "model": "vendor/M", "stack": "llamacpp",
        "gpu_name": "RTX 4090", "num_gpus": 1,
        "status": "destroyed", "destroyed_at": 1_000_100,
        "final_cost_usd": 0.55,
    }
    text = "\n".join(status._cost_breakdown_lines(row, 1_003_600))
    assert "compute" in text
    assert "$0.55" in text
    assert "0.000" not in text
    assert "0.00 h" not in text


def _offline(monkeypatch):
    monkeypatch.setattr(status.api, "load_api_key", lambda: "sk-test")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient())


@pytest.mark.parametrize("command", ["status", "logs", "connect"])
@pytest.mark.parametrize("form", [["47040806"], ["--instance", "47040806"]])
def test_both_argument_forms_resolve_the_same_instance(command, form, monkeypatch):
    seen = {}

    def record(_client, instance_id, *args, **kwargs):
        seen["id"] = instance_id
        return {"ok": False, "detail": "stop here"}

    _offline(monkeypatch)
    monkeypatch.setattr(status, "status_one", record)
    monkeypatch.setattr(status, "connect_one", record)
    # The `logs` branch reads the row itself; make that fail closed the same way.
    monkeypatch.setattr(status.registry, "get",
                        lambda instance_id: record(None, instance_id) and None)
    status.main([command] + form)
    assert seen["id"] == 47040806


def test_neither_form_supplied_is_an_error_naming_both(monkeypatch, capsys):
    _offline(monkeypatch)
    assert status.main(["status"]) == 1
    output = capsys.readouterr()
    assert "--instance" in output.out + output.err


def test_conflicting_forms_error_and_name_both_values(monkeypatch, capsys):
    _offline(monkeypatch)
    assert status.main(["status", "47040806", "--instance", "99"]) == 1
    output = capsys.readouterr()
    text = output.out + output.err
    assert "47040806" in text and "99" in text


def test_the_same_id_in_both_forms_is_accepted(monkeypatch):
    seen = {}
    _offline(monkeypatch)
    monkeypatch.setattr(status, "status_one", lambda _c, instance_id, _n: seen.update(
        id=instance_id) or {"ok": False, "detail": "stop"})
    status.main(["status", "47040806", "--instance", "47040806"])
    assert seen["id"] == 47040806


def test_cost_breakdown_marks_a_known_subcent_compute_charge_without_a_tilde():
    """Same defect test_cost_breakdown_marks_a_known_subcent_component_instead_of_showing_
    free closed for storage, on compute: a real sub-cent compute charge (see
    test_accrued_cost_does_not_collapse_a_real_charge_to_zero for the 0.17 $/hr @ 1s
    derivation) must render as a floor, not "$0.00" - and, because compute is measured
    rather than estimated, with no `~` prefix."""
    row = priced_row(dph_total=0.17)
    now = 1_000_000 + 1
    text = "\n".join(status._cost_breakdown_lines(row, now))
    compute_line = next(line for line in text.splitlines() if "compute" in line)
    assert "= $0.00" not in compute_line
    assert "~" not in compute_line
    assert "<$0.01" in compute_line


def test_format_money_marks_a_known_subcent_value_at_two_decimals():
    assert status._format_money(0.0002, 2) == "<$0.01"


def test_format_money_marks_a_known_subcent_value_at_three_decimals():
    """The hourly-rate display calls _format_money at 3 decimals; the floor must honour
    that precision rather than a hardcoded 2, or a nonzero rate would print "$0.000"."""
    assert status._format_money(0.00004, 3) == "<$0.001"


def test_format_money_reports_unknown_for_none():
    assert status._format_money(None, 2) == "unknown"


def test_format_money_reads_a_genuine_exact_zero_as_free():
    assert status._format_money(0.0, 2) == "$0.00"
    assert status._format_money(0.0, 3) == "$0.000"


def test_format_money_ordinary_magnitude_is_unchanged():
    assert status._format_money(1.069, 2) == "$1.07"
    assert status._format_money(1.069, 3) == "$1.069"


def test_a_stopped_instance_is_reported_as_still_billing_for_storage():
    """An outbid interruptible instance is stopped, not destroyed."""
    warnings = status.warnings_for([row(status="stopped", bid_usd_hr=0.2)], NOW)
    assert [warning["kind"] for warning in warnings] == ["stopped"]
    assert "storage" in warnings[0]["message"]
    assert "outbid" in warnings[0]["message"]
    assert "outbid" not in status.warnings_for([row(status="stopped")], NOW)[0]["message"]


def _connect(monkeypatch, tmp_path, target):
    registry.add(row())
    monkeypatch.setattr(status.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(status.api, "VastClient", lambda *a, **k: StubClient([live()]))
    monkeypatch.setattr(status.verify_endpoint, "check_models",
                        lambda *a, **k: {"ok": True, "models": ["m"], "detail": "serving: m"})
    return status.main(["connect", "12345678", "--write-env", str(target)])


def test_connect_hands_over_the_key_in_a_private_file_and_never_prints_it(
        monkeypatch, tmp_path, capsys):
    target = tmp_path / "endpoint.env"
    assert _connect(monkeypatch, tmp_path, target) == 0
    key = row()["api_key"]
    text = target.read_text(encoding="utf-8")
    assert "VASTAI_ENDPOINT_API_KEY={}\n".format(key) in text
    assert "OPENAI_BASE_URL=http://1.2.3.4:41234/v1\n" in text
    captured = capsys.readouterr()
    assert key not in captured.out + captured.err
    if os.name == "posix":
        assert target.stat().st_mode & 0o777 == 0o600


def test_connect_never_overwrites_an_existing_file(monkeypatch, tmp_path, capsys):
    target = tmp_path / ".env"
    target.write_text("MINE=1\n", encoding="utf-8")
    assert _connect(monkeypatch, tmp_path, target) == 1
    assert target.read_text(encoding="utf-8") == "MINE=1\n"
    assert "already exists" in capsys.readouterr().err
