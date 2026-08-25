import threading
import time

import pytest

from vastlib import registry


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


def row(instance_id=12345678, **overrides):
    base = {
        "instance_id": instance_id, "label": "llama31-8b-fp8",
        "model": "meta-llama/Llama-3.1-8B-Instruct", "stack": "vllm",
        "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 0.34,
        "public_ipaddr": "1.2.3.4", "external_port": 41234, "container_port": 8000,
        "api_key": "sk-vast-secret", "created_at": 1754400000,
        "status": "running", "last_verified_at": 1754400600,
        "plan_ref": "deploy-plan-llama31-8b-fp8.json",
    }
    base.update(overrides)
    return base


def test_load_returns_empty_registry_when_absent():
    assert registry.load() == {"deployments": []}


def test_add_then_get_round_trips():
    registry.add(row())
    stored = registry.get(12345678)
    assert stored["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert stored["api_key"] == "sk-vast-secret"


def test_add_rejects_row_missing_required_fields():
    incomplete = row()
    del incomplete["instance_id"]
    with pytest.raises(ValueError) as excinfo:
        registry.add(incomplete)
    assert "instance_id" in str(excinfo.value)


def test_add_is_idempotent_on_instance_id():
    registry.add(row())
    registry.add(row(label="renamed"))
    assert len(registry.load()["deployments"]) == 1
    assert registry.get(12345678)["label"] == "renamed"


def test_update_changes_only_named_fields():
    registry.add(row())
    registry.update(12345678, status="stopped", last_verified_at=1754500000)
    stored = registry.get(12345678)
    assert stored["status"] == "stopped"
    assert stored["last_verified_at"] == 1754500000
    assert stored["dph_total"] == 0.34


def test_remove_returns_false_for_unknown_id():
    assert registry.remove(999) is False


def test_remove_deletes_the_row():
    registry.add(row())
    assert registry.remove(12345678) is True
    assert registry.get(12345678) is None


def test_concurrent_adds_do_not_lose_rows(monkeypatch):
    """Every writer must merge with the state that the previous writer committed."""
    original_save = registry.save

    def slow_save(data):
        # Without the registry lock, this gives all writers time to read the same
        # snapshot before any of their writes land.
        time.sleep(0.02)
        return original_save(data)

    monkeypatch.setattr(registry, "save", slow_save)
    threads = [
        threading.Thread(target=registry.add, args=(row(instance_id=1000 + index),), daemon=True)
        for index in range(12)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert all(not thread.is_alive() for thread in threads)
    assert {item["instance_id"] for item in registry.load()["deployments"]} == {
        1000 + index for index in range(12)
    }


def test_registry_lock_nesting_does_not_deadlock():
    outcome = []

    def nested_writer():
        try:
            with registry.lock(timeout=0.5):
                with registry.lock(timeout=0.5):
                    registry.add(row())
            outcome.append("ok")
        except BaseException as exc:
            outcome.append(exc)

    thread = threading.Thread(target=nested_writer, daemon=True)
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert outcome == ["ok"]


def test_registry_lock_timeout_is_bounded_and_documented():
    lock_backend = getattr(registry, "_lock_backend", lambda: None)
    if lock_backend() is None:
        pytest.skip("no advisory locking backend on this platform")

    ready = threading.Event()
    release = threading.Event()

    def holder():
        with registry.lock(timeout=1):
            ready.set()
            release.wait(timeout=2)

    thread = threading.Thread(target=holder, daemon=True)
    thread.start()
    assert ready.wait(timeout=2)
    started = time.monotonic()
    with pytest.raises(registry.RegistryLockTimeoutError, match="timed out acquiring registry lock"):
        with registry.lock(timeout=0.05):
            pass
    assert time.monotonic() - started < 1
    release.set()
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_registry_lock_degrades_when_no_backend_is_available(monkeypatch):
    monkeypatch.setattr(registry, "fcntl", None, raising=False)
    monkeypatch.setattr(registry, "msvcrt", None, raising=False)
    with registry.lock(timeout=0):
        registry.add(row())
    assert registry.get(12345678) is not None


def test_registry_file_is_hardened_on_posix(tmp_path):
    import os
    from vastlib import paths

    registry.add(row())
    if os.name != "posix":
        pytest.skip("POSIX mode bits")
    assert (paths.registry_path().stat().st_mode & 0o777) == 0o600


def test_registry_round_trips_non_ascii_model_name():
    registry.add(row(model="tiiuae/falcon-café-中文-7b"))
    assert registry.get(12345678)["model"] == "tiiuae/falcon-café-中文-7b"


def test_reconcile_detects_instance_gone_remotely():
    registry.add(row())
    result = registry.reconcile([], now=1754500000)
    drift = result["drift"]
    assert len(drift) == 1
    assert drift[0]["kind"] == "gone_remotely"
    assert drift[0]["instance_id"] == 12345678
    stored = registry.get(12345678)
    assert stored["status"] == "running"
    assert stored["missing_count"] == 1
    assert registry.is_billable(stored)


@pytest.mark.parametrize("terminal_status", ["destroyed", "gone", "evicted"])
def test_reconcile_produces_no_gone_remotely_drift_for_terminal_rows(terminal_status):
    registry.add(row(status=terminal_status))
    result = registry.reconcile([], now=1754500000)
    assert result["drift"] == []


def test_reconcile_does_not_downgrade_destroyed_status_to_gone():
    registry.add(row(status="destroyed", destroyed_at=1754400500, final_cost_usd=0.12))
    registry.reconcile([], now=1754500000)
    stored = registry.get(12345678)
    assert stored["status"] == "destroyed"
    assert stored["destroyed_at"] == 1754400500
    assert stored["final_cost_usd"] == 0.12


def test_reconcile_requires_two_consecutive_absences_before_terminal_status():
    registry.add(row(status="running"))
    first = registry.reconcile([], now=1754500000)
    second = registry.reconcile([], now=1754500060)
    assert first["drift"][0]["kind"] == "gone_remotely"
    assert second["drift"][0]["kind"] == "gone_remotely"
    stored = registry.get(12345678)
    assert stored["status"] == "gone"
    assert stored["missing_count"] == 2
    assert not registry.is_billable(stored)


def test_reconcile_resets_missing_streak_when_instance_reappears():
    registry.add(row(status="running"))
    registry.reconcile([], now=1754500000)

    present = [{
        "id": 12345678,
        "actual_status": "running",
        "dph_total": 0.34,
        "ports": {"8000/tcp": [{"HostPort": "41234"}]},
    }]
    registry.reconcile(present, now=1754500060)
    assert registry.get(12345678)["missing_count"] is None

    result = registry.reconcile([], now=1754500120)
    stored = registry.get(12345678)
    assert result["drift"][0]["kind"] == "gone_remotely"
    assert stored["missing_count"] == 1
    assert stored["status"] == "running"
    assert registry.is_billable(stored)


def test_reconcile_detects_status_change():
    registry.add(row())
    live = [{"id": 12345678, "actual_status": "exited", "dph_total": 0.34,
             "ports": {"8000/tcp": [{"HostPort": "41234"}]}}]
    result = registry.reconcile(live, now=1754500000)
    assert [d["kind"] for d in result["drift"]] == ["status_changed"]
    assert registry.get(12345678)["status"] == "exited"


def test_reconcile_detects_port_change():
    registry.add(row())
    live = [{"id": 12345678, "actual_status": "running", "dph_total": 0.34,
             "ports": {"8000/tcp": [{"HostPort": "50000"}]}}]
    result = registry.reconcile(live, now=1754500000)
    assert [d["kind"] for d in result["drift"]] == ["port_changed"]
    assert registry.get(12345678)["external_port"] == 50000


def test_reconcile_reports_untracked_live_instance_without_adopting_it():
    live = [{"id": 777, "actual_status": "running", "dph_total": 0.5, "ports": {}}]
    result = registry.reconcile(live, now=1754500000)
    assert [d["kind"] for d in result["drift"]] == ["missing_locally"]
    assert registry.get(777) is None


def test_reconcile_reports_live_instance_without_id():
    live = [{"actual_status": "running", "gpu_name": "RTX 4090", "dph_total": 0.5,
             "public_ipaddr": "1.2.3.4", "ports": {}}]

    result = registry.reconcile(live, now=1754500000)

    assert [d["kind"] for d in result["drift"]] == ["unidentifiable_live"]
    assert "RTX 4090" in result["drift"][0]["detail"]
    assert "0.5" in result["drift"][0]["detail"]
    assert "1.2.3.4" in result["drift"][0]["detail"]


def test_reconcile_reports_live_instance_with_non_numeric_id_without_raising():
    live = [{"id": "not-an-id", "actual_status": "running", "gpu_name": "A100",
             "dph_total": 1.25, "public_ipaddr": "5.6.7.8", "ports": {}}]

    result = registry.reconcile(live, now=1754500000)

    assert [d["kind"] for d in result["drift"]] == ["unidentifiable_live"]
    assert "A100" in result["drift"][0]["detail"]
    assert "1.25" in result["drift"][0]["detail"]
    assert "5.6.7.8" in result["drift"][0]["detail"]


def test_reconcile_is_quiet_when_nothing_changed():
    registry.add(row())
    live = [{"id": 12345678, "actual_status": "running", "dph_total": 0.34,
             "ports": {"8000/tcp": [{"HostPort": "41234"}]}}]
    assert registry.reconcile(live, now=1754500000)["drift"] == []


def test_accrued_cost_is_rate_times_elapsed_hours():
    assert registry.accrued_cost_usd(row(), now=1754400000 + 7200) == pytest.approx(0.68)


def test_accrued_cost_never_negative_on_clock_skew():
    assert registry.accrued_cost_usd(row(), now=1754300000) == 0.0


def test_accrued_cost_stops_growing_at_destroyed_at():
    # D16: a terminated instance's reported spend must not keep climbing after
    # teardown. destroyed_at one hour after creation must clamp the interval
    # regardless of how much later `now` is.
    destroyed = row(status="destroyed", destroyed_at=1754400000 + 3600)
    soon_after = registry.accrued_cost_usd(destroyed, now=1754400000 + 3600 * 2)
    much_later = registry.accrued_cost_usd(destroyed, now=1754400000 + 3600 * 200)
    assert soon_after == pytest.approx(0.34)
    assert much_later == pytest.approx(0.34)
    assert soon_after == much_later


def test_accrued_cost_ignores_non_numeric_destroyed_at():
    destroyed = row(status="destroyed", destroyed_at="not-a-number")
    # a malformed destroyed_at must not break the calculation or raise; it
    # should simply be treated as unknown/absent for clamping purposes.
    result = registry.accrued_cost_usd(destroyed, now=1754400000 + 7200)
    assert result == pytest.approx(0.68)


def test_accrued_cost_still_none_for_missing_dph_total():
    broken = row()
    del broken["dph_total"]
    assert registry.accrued_cost_usd(broken, now=1754400000 + 3600) is None


def test_accrued_cost_still_none_for_missing_created_at():
    broken = row()
    del broken["created_at"]
    assert registry.accrued_cost_usd(broken, now=1754400000 + 3600) is None


def test_final_or_accrued_cost_prefers_recorded_final_cost():
    destroyed = row(status="destroyed", destroyed_at=1754400000 + 3600,
                     final_cost_usd=0.0012)
    result = registry.final_or_accrued_cost_usd(
        destroyed, now=1754400000 + 3600 * 200)
    assert result == pytest.approx(0.0012)


def test_final_or_accrued_cost_falls_back_when_final_cost_missing():
    destroyed = row(status="destroyed", destroyed_at=1754400000 + 3600)
    result = registry.final_or_accrued_cost_usd(
        destroyed, now=1754400000 + 3600 * 200)
    assert result == pytest.approx(0.34)


def test_final_or_accrued_cost_ignores_final_cost_while_still_billable():
    live = row(final_cost_usd=0.0012)
    result = registry.final_or_accrued_cost_usd(live, now=1754400000 + 7200)
    assert result == pytest.approx(0.68)


def priced_row(**overrides):
    row = {
        "instance_id": 47040806, "label": "run", "model": "vendor/M", "stack": "llamacpp",
        "dph_total": 1.069, "created_at": 1_000_000, "status": "running",
        "inet_down_cost": 0.0078125, "inet_up_cost": 0.0078125, "storage_cost": 0.10,
        "transfer_usd_once": 0.2234, "disk_gb": 60,
    }
    row.update(overrides)
    return row


def test_extras_returns_a_named_breakdown():
    now = 1_000_000 + int(0.37 * 3600)
    extras = registry.estimated_extras_usd(priced_row(), now)
    assert extras["transfer"] == pytest.approx(0.2234)
    # 0.10 $/GB/mo x 60 GB, pro-rated over 0.37 hours of a 30-day month.
    assert extras["storage"] == pytest.approx(
        0.10 * 60 * (0.37 / (24 * 30)), abs=0.001)


def test_extras_does_not_round_a_known_tiny_storage_charge_down_to_free():
    """A 1-second-old run's pro-rated storage charge is real, known, and tiny enough that
    round(x, 4) collapses it to exactly 0.0 - a stored claim of "free" for a charge that
    is neither unknown nor actually free. This is reachable in normal use (any very
    short-lived instance), not a corner case.

    Derivation, auditable: $0.10/GB/mo x 60 GB x (1/3600) h / 720 h-per-month
    = 2.3148148148148148e-06, which round(x, 4) turns into exactly 0.0 (confirmed below).
    """
    now = 1_000_000 + 1  # 1 second of billed time
    true_charge = 0.10 * 60 * (1 / 3600.0) / (24 * 30)
    assert round(true_charge, 4) == 0.0  # confirms the collapse this guards against

    extras = registry.estimated_extras_usd(priced_row(), now)
    assert extras["storage"] != 0.0
    assert extras["storage"] == pytest.approx(true_charge)


def test_a_row_written_before_this_change_reports_unknown_not_zero():
    """Old rows lack the fields entirely. Reporting $0.00 would say the transfer was
    free; reporting unknown says what is true."""
    old = {"instance_id": 1, "label": "old", "model": "m", "stack": "vllm",
           "dph_total": 1.0, "created_at": 1_000_000, "status": "running"}
    extras = registry.estimated_extras_usd(old, 1_003_600)
    assert extras["transfer"] is None
    assert extras["storage"] is None


def test_total_cost_reconciles_against_a_hand_computed_figure():
    """The reported session: $1.069/hr for 0.37 h, 28.6 GB at $0.0078125/GB."""
    now = 1_000_000 + int(0.37 * 3600)
    row = priced_row(transfer_usd_once=round(28.6 * 0.0078125, 4))
    total = registry.total_cost_usd(row, now)
    assert total["compute"] == pytest.approx(1.069 * 0.37, abs=0.005)
    assert total["transfer"] == pytest.approx(0.2234, abs=0.001)
    assert total["incomplete"] is False
    # 0.622 = compute (1.069 $/hr x 0.37 h = 0.39553) + transfer (0.2234) +
    # storage (0.10 $/GB/mo x 60 GB, pro-rated over 0.37 h = 0.00308). The plan's
    # "$0.61" was the session's reported bill, not what these inputs compute.
    assert total["total"] == pytest.approx(0.622, abs=0.001)


def test_total_cost_marks_itself_incomplete_when_an_extra_is_unknown():
    row = priced_row()
    del row["transfer_usd_once"]
    total = registry.total_cost_usd(row, 1_003_600)
    assert total["transfer"] is None
    assert total["incomplete"] is True
    # The compute figure is still returned - it is measured and it is true.
    assert total["compute"] == pytest.approx(registry.accrued_cost_usd(row, 1_003_600))


def test_total_cost_of_an_unknown_rate_row_is_unknown():
    row = priced_row()
    del row["dph_total"]
    total = registry.total_cost_usd(row, 1_003_600)
    assert total["compute"] is None
    assert total["total"] is None
    assert total["incomplete"] is True


def test_registry_add_preserves_the_new_cost_fields():
    stored = registry.add(priced_row())
    assert stored["inet_down_cost"] == pytest.approx(0.0078125)
    assert stored["disk_gb"] == 60
    assert registry.get(47040806)["transfer_usd_once"] == pytest.approx(0.2234)


def test_final_cost_docstring_does_not_claim_authority():
    """destroy.py computes final_cost_usd locally from dph_total x uptime. Calling that
    authoritative overstates it, and understates it by omitting the extras."""
    doc = registry.final_or_accrued_cost_usd.__doc__
    assert "authoritatively" not in doc
    assert "compute only" in doc


def test_accrued_cost_does_not_collapse_a_real_charge_to_zero():
    """Live-verification defect, closed for the estimated legs (transfer, storage) in
    three prior rounds; this is the same defect on the measured leg, compute.

    dph_total=0.17 ($/hr, under the ~$0.18/hr reachable-window ceiling) checked 1s after
    creation: 0.17 * 1 / 3600 = 0.00004722..., which round(x, 4) collapses to exactly
    0.0 - a real, nonzero charge reported as free. accrued_cost_usd must not do that.
    """
    cheap = row(dph_total=0.17)
    result = registry.accrued_cost_usd(cheap, now=1754400000 + 1)
    assert result != 0.0
    assert result == pytest.approx(0.17 * 1 / 3600.0)
