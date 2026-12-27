import http.client
import json
import os
import threading
import time
from contextlib import contextmanager

import pytest

import deploy
from fixtures import load
from vastlib import api, console, paths, registry


_MISSING = object()


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


@pytest.fixture(autouse=True)
def local_ssh_key(monkeypatch, tmp_path):
    """Every deploy path now checks for a registered SSH key. Give the suite one by
    default; the tests that care about its absence override this."""
    from vastlib import sshkeys

    key = {"path": tmp_path / ".ssh" / "id_ed25519.pub",
           "key": "ssh-ed25519 AAAAKEY registered@host"}
    monkeypatch.setattr(sshkeys, "local_public_keys", lambda home=None: [key])


def plan():
    return {
        "label": "llama31-8b-fp8", "model": "meta-llama/Llama-3.1-8B-Instruct",
        "quantization": "fp8", "stack": "vllm", "disk_gb": 60,
        "gpu": {"min_vram_gb": 24, "tensor_parallel": 1},
        "requirements": {"max_context": 32768, "concurrency": 8},
        "server_args": ["--gpu-memory-utilization", "0.90"],
        "estimates": {"decode_tok_s_per_stream": 55, "aggregate_tok_s": 380, "basis": "est"},
    }


def offer():
    return load("offers_search.json")["offers"][0]


def write_offers_cache(label="llama31-8b-fp8", offers=None, fetched_at=None,
                       used_relaxation=_MISSING):
    payload = {
        "label": label,
        "fetched_at": int(time.time()) if fetched_at is None else fetched_at,
        "offers": offers if offers is not None else load("offers_search.json")["offers"],
    }
    if used_relaxation is not _MISSING:
        payload["used_relaxation"] = used_relaxation
    paths.write_json_atomic(paths.offers_path(label), payload, restrict=False)
    return payload


class StubClient:
    def __init__(self, instance_states=None, create_error=None, on_create=None):
        self.created = []
        self.create_error = create_error
        self.instance_states = list(instance_states or [])
        self.destroyed = []
        self.on_create = on_create

    def create_instance(self, offer_id, body):
        if self.create_error:
            raise self.create_error
        self.created.append((offer_id, body))
        if self.on_create:
            self.on_create()
        return 12345678

    def list_instances(self):
        return [self.instance_states.pop(0)] if self.instance_states else []

    def get_instance(self, instance_id):
        state = self.instance_states.pop(0) if self.instance_states else None
        if isinstance(state, BaseException):
            raise state
        return state

    def instance_logs(self, instance_id):
        return "CUDA out of memory"

    def destroy_instance(self, instance_id):
        self.destroyed.append(instance_id)

    def list_ssh_keys(self):
        return {"ssh_keys": [{"public_key": "ssh-ed25519 AAAAKEY registered@host"}]}

    def attach_ssh_key(self, public_key):
        self.attached = getattr(self, "attached", [])
        self.attached.append(public_key)
        return {"success": True}


def test_generated_key_is_long_and_unique():
    first, second = deploy.generate_api_key(), deploy.generate_api_key()
    assert first != second
    assert first.startswith("sk-vast-")
    assert len(first) > 40


def test_projection_is_hourly_daily_monthly():
    projection = deploy.plan_projection(plan(), offer())
    assert projection["hourly"] == 0.34
    assert projection["daily"] == pytest.approx(8.16)
    assert projection["monthly"] == pytest.approx(244.8)


def test_dry_run_payload_shows_the_exact_call_with_secrets_redacted():
    payload = deploy.dry_run_payload(plan(), 111, "sk-vast-secret", "hf_secret")
    assert payload["method"] == "PUT"
    assert payload["path"] == "/api/v0/asks/111/"
    assert payload["body"]["image"] == "vllm/vllm-openai:latest"
    assert payload["body"]["disk"] == 60
    assert "sk-vast-secret" not in json.dumps(payload)
    assert "hf_secret" not in json.dumps(payload)
    assert "REDACTED" in json.dumps(payload)


def test_dry_run_body_still_shows_the_port_mapping():
    payload = deploy.dry_run_payload(plan(), 111, "k", None)
    assert "-p 8000:8000" in payload["body"]["env"]


def test_registry_row_is_written_before_any_waiting():
    """A crash during the wait must never leave a billing instance untracked."""
    client = StubClient()
    instance_id = deploy.create(client, plan(), offer(), "sk-vast-k", None, "llama31-8b-fp8")
    row = registry.get(instance_id)
    assert row is not None
    assert row["status"] == "creating"
    assert row["dph_total"] == 0.34
    assert row["api_key"] == "sk-vast-k"
    assert row["plan_ref"] == "deploy-plan-llama31-8b-fp8.json"


def test_create_uses_new_contract_as_the_instance_id():
    client = StubClient()
    assert deploy.create(client, plan(), offer(), "k", None, "l") == 12345678


def test_create_error_is_surfaced_verbatim_and_nothing_registered():
    client = StubClient(create_error=api.ApiError("offer no longer rentable"))
    with pytest.raises(api.ApiError) as excinfo:
        deploy.create(client, plan(), offer(), "k", None, "l")
    assert "no longer rentable" in str(excinfo.value)
    assert registry.load()["deployments"] == []


def test_breadcrumb_exists_during_creation_and_is_removed_after_registration():
    observed = []

    def during_creation():
        breadcrumbs = list(paths.state_dir().glob("deploy-attempt-*.json"))
        assert len(breadcrumbs) == 1
        observed.append((breadcrumbs[0], paths.read_json(breadcrumbs[0])))

    client = StubClient(on_create=during_creation)
    instance_id = deploy.create(client, plan(), offer(), "k", "hf", "attempt")

    assert instance_id == 12345678
    breadcrumb, payload = observed[0]
    assert payload["label"] == "attempt"
    assert payload["offer_id"] == int(offer()["id"])
    assert payload["model"] == plan()["model"]
    assert isinstance(payload["started_at"], int)
    assert payload["dph"] == offer()["dph_total"]
    assert not breadcrumb.exists()


def test_breadcrumb_is_rewritten_with_instance_id_before_registry_write(monkeypatch):
    observed = []

    def record_registration(row):
        breadcrumbs = list(paths.state_dir().glob("deploy-attempt-*.json"))
        assert len(breadcrumbs) == 1
        observed.append(paths.read_json(breadcrumbs[0]))
        return row

    monkeypatch.setattr(deploy.registry, "add", record_registration)

    instance_id = deploy.create(StubClient(), plan(), offer(), "k", None, "identified")

    assert instance_id == 12345678
    assert observed[0]["instance_id"] == instance_id


def test_create_error_retains_breadcrumb_and_names_it_in_warning(capsys):
    client = StubClient(create_error=api.ApiError("response read failed"))

    with pytest.raises(api.ApiError):
        deploy.create(client, plan(), offer(), "k", "hf", "uncertain")

    breadcrumbs = list(paths.state_dir().glob("deploy-attempt-*.json"))
    assert len(breadcrumbs) == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert breadcrumbs[0].name in output
    assert "may have been accepted" in output
    assert "running and billing" in output
    assert "status.py" in output


def test_leftover_breadcrumb_at_startup_warns_without_deleting(monkeypatch, capsys):
    breadcrumb = paths.state_dir() / "deploy-attempt-leftover-123.json"
    paths.write_json_atomic(breadcrumb, {"label": "leftover"}, restrict=False)

    exit_code = deploy.main(["--plan", "missing-plan", "--offer", "111"])

    assert exit_code == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert breadcrumb.name in output
    assert "status.py" in output
    assert breadcrumb.exists()


def test_unexpected_post_creation_exception_warns_instance_is_still_billing(
        monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    running = {"id": 12345678, "actual_status": "running",
               "ports": {"8000/tcp": [{"HostPort": "41234"}]},
               "public_ipaddr": "1.2.3.4"}
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-secret")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "wait_for_running",
                        lambda *a, **k: {"ok": True, "instance": running})

    def fail_endpoint(*args, **kwargs):
        raise RuntimeError("endpoint extraction exploded")

    monkeypatch.setattr(deploy.api, "external_port", fail_endpoint)
    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
    ])

    assert exit_code == 1
    assert client.created
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "still running and still billing" in output
    assert "destroy.py --instance 12345678 --yes" in output


def test_wait_for_running_survives_transient_api_error():
    running = {"id": 12345678, "actual_status": "running", "ports": {}}
    client = StubClient(instance_states=[api.ApiError("temporary outage"), running])
    sleeps = []
    result = deploy.wait_for_running(
        client, 12345678, timeout_s=300, poll_s=5, sleeper=sleeps.append,
        clock=iter([0, 5]).__next__)

    assert result["ok"] is True
    assert result["instance"] == running
    assert sleeps == [5]


def test_wait_for_running_error_only_timeout_reports_last_error():
    client = StubClient(instance_states=[api.ApiError("last outage HF_TOKEN")])
    result = deploy.wait_for_running(
        client, 12345678, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 11]).__next__,
        secrets_to_hide=("vast-key", "endpoint-key", "HF_TOKEN"))

    assert result["ok"] is False
    assert "last API error" in result["detail"]
    assert "last outage" in result["detail"]
    assert "HF_TOKEN" not in result["detail"]


def test_server_supplied_status_text_redacts_all_secrets(capsys):
    state = {"id": 12345678, "actual_status": "loading",
             "status_msg": "download failed with HF_TOKEN", "ports": {}}
    client = StubClient(instance_states=[state, state])
    deploy.wait_for_running(
        client, 12345678, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 0, 11]).__next__,
        secrets_to_hide=("vast-key", "endpoint-key", "HF_TOKEN"))

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "HF_TOKEN" not in output
    assert "***redacted***" in output


def test_existing_label_refuses_before_creating(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    registry.add({"instance_id": 87654321, "label": plan()["label"],
                  "model": plan()["model"], "stack": "vllm", "status": "running",
                  "dph_total": 0.34})
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
    ])

    assert exit_code != 0
    assert client.created == []
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "87654321" in output
    assert "running" in output
    assert "$0.340/hr" in output
    assert "destroy.py --instance 87654321 --yes" in output
    assert "different --label" in output


def test_concurrent_same_label_deploys_only_one_passes_duplicate_guard(monkeypatch):
    """The check and registration must be one serialized decision."""
    if hasattr(registry, "_lock_backend") and registry._lock_backend() is None:
        pytest.skip("no advisory locking backend on this platform")

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    clients = [StubClient(), StubClient()]
    all_clients = list(clients)
    clients_lock = threading.Lock()
    guard_lock = threading.Lock()
    outcomes = []
    errors = []
    early_checks_complete = threading.Barrier(2)
    authoritative_checked = threading.Event()
    release_authoritative = threading.Event()
    both_authoritative_attempted = threading.Event()
    authoritative_attempts = [0]
    call_state = threading.local()

    def make_client(*args, **kwargs):
        with clients_lock:
            return clients.pop()

    original_guard = deploy._active_row_for_label

    def coordinated_guard(label):
        result = original_guard(label)
        guard_call = getattr(call_state, "guard_call", 0) + 1
        call_state.guard_call = guard_call
        if guard_call == 2:
            authoritative_checked.set()
            assert release_authoritative.wait(timeout=2)
        return result

    original_lock = registry.lock

    @contextmanager
    def observed_lock(*args, **kwargs):
        label_lock_call = getattr(call_state, "label_lock_call", 0) + 1
        call_state.label_lock_call = label_lock_call
        if kwargs.get("label") is not None and label_lock_call == 2:
            with guard_lock:
                authoritative_attempts[0] += 1
                if authoritative_attempts[0] == 2:
                    both_authoritative_attempted.set()
        with original_lock(*args, **kwargs):
            yield
        # Synchronize outside the label lock: each deploy completes its fast check
        # before either can reach the authoritative reservation.
        if kwargs.get("label") is not None and label_lock_call == 1:
            early_checks_complete.wait(timeout=2)

    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", make_client)
    monkeypatch.setattr(deploy, "_active_row_for_label", coordinated_guard)
    monkeypatch.setattr(registry, "lock", observed_lock)
    monkeypatch.setattr(deploy, "_post_creation", lambda *args, **kwargs: 0)

    def run_deploy():
        try:
            outcomes.append(deploy.main([
                "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
            ]))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run_deploy, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert authoritative_checked.wait(timeout=2)
    assert both_authoritative_attempted.wait(timeout=2)
    release_authoritative.set()
    for thread in threads:
        thread.join(timeout=5)
    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert sorted(outcomes) == [0, 1]
    assert sum(len(client.created) for client in all_clients) == 1


def test_force_with_existing_label_creates_second_instance(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    registry.add({"instance_id": 87654321, "label": plan()["label"],
                  "model": plan()["model"], "stack": "vllm", "status": "running",
                  "dph_total": 0.34})
    client = StubClient()
    running = {"id": 12345678, "actual_status": "running",
               "ports": {"8000/tcp": [{"HostPort": "41234"}]},
               "public_ipaddr": "1.2.3.4"}
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "wait_for_running",
                        lambda *a, **k: {"ok": True, "instance": running})
    monkeypatch.setattr(deploy, "wait_for_server",
                        lambda *a, **k: {"ok": True, "detail": "serving"})
    monkeypatch.setattr(deploy.verify_endpoint, "verify",
                        lambda *a, **k: {"ok": True, "checks": [], "measured": {},
                                         "estimate_delta": None})

    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes", "--force", "--json"
    ])

    assert exit_code == 0
    assert len(client.created) == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "a second billing instance is being created" in output


def test_wait_for_running_polls_until_status_is_running():
    states = [
        {"id": 12345678, "actual_status": "loading", "ports": {}},
        {"id": 12345678, "actual_status": "loading", "ports": {}},
        {"id": 12345678, "actual_status": "running",
         "ports": {"8000/tcp": [{"HostPort": "41234"}]}, "public_ipaddr": "1.2.3.4"},
    ]
    client = StubClient(instance_states=states)
    sleeps = []
    result = deploy.wait_for_running(
        client, 12345678, timeout_s=300, poll_s=5, sleeper=sleeps.append,
        clock=iter([0, 5, 10, 15]).__next__)
    assert result["ok"] is True
    assert result["instance"]["actual_status"] == "running"
    assert len(sleeps) == 2


def test_wait_for_running_times_out_and_reports_last_state():
    client = StubClient(instance_states=[
        {"id": 12345678, "actual_status": "loading", "ports": {}}] * 3)
    result = deploy.wait_for_running(
        client, 12345678, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 5, 11]).__next__)
    assert result["ok"] is False
    assert "loading" in result["detail"]


def test_wait_for_running_waiting_line_includes_state_detail(capsys):
    state = {"id": 12345678, "actual_status": "loading",
              "status_msg": "8215752c2c23: Verifying Checksum", "ports": {}}
    client = StubClient(instance_states=[state])
    deploy.wait_for_running(
        client, 12345678, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 5, 11]).__next__)

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "Verifying Checksum" in output


def test_wait_for_running_does_not_reprint_unchanged_detail_but_heartbeats():
    state = {"id": 12345678, "actual_status": "loading",
              "status_msg": "8215752c2c23: Verifying Checksum", "ports": {}}
    # Same detail on every poll; clock advances past one heartbeat interval before
    # the timeout. Sequence: started=0, then elapsed at 10 (print), 70 (>=60s
    # since the print at 10 -> heartbeat), 130 (timeout, no further print).
    import vastlib.console as console_module
    original_emit = console_module.emit
    printed = []

    def capture_emit(text, stream=None):
        printed.append(str(text))

    console_module.emit = capture_emit
    try:
        client = StubClient(instance_states=[state] * 3)
        deploy.wait_for_running(
            client, 12345678, timeout_s=100, poll_s=5,
            sleeper=lambda s: None,
            clock=iter([0, 10, 70, 130]).__next__)
    finally:
        console_module.emit = original_emit

    # One immediate print (detail first seen) + one heartbeat (60s later) = 2 lines,
    # not one line per poll (which would be 3).
    assert len(printed) == 2
    assert "still waiting" in printed[1]


def test_wait_for_running_prints_immediately_on_changed_detail(capsys):
    loading = {"id": 12345678, "actual_status": "loading",
               "status_msg": "Downloading", "ports": {}}
    extracting = {"id": 12345678, "actual_status": "loading",
                  "status_msg": "Extracting", "ports": {}}
    client = StubClient(instance_states=[loading, extracting])
    deploy.wait_for_running(
        client, 12345678, timeout_s=200, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 1, 2, 200]).__next__)

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "Downloading" in output
    assert "Extracting" in output


def test_wait_for_running_timeout_while_pulling_names_timeout_flag():
    state = {"id": 12345678, "actual_status": "loading",
              "status_msg": "8215752c2c23: Verifying Checksum", "ports": {}}
    client = StubClient(instance_states=[state] * 2)
    result = deploy.wait_for_running(
        client, 12345678, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 5, 11]).__next__)

    assert result["ok"] is False
    assert "--timeout" in result["detail"]
    assert "downloading" in result["detail"].lower()


def test_wait_for_running_timeout_without_pull_progress_omits_timeout_flag_hint():
    state = {"id": 12345678, "actual_status": "loading", "ports": {}}
    client = StubClient(instance_states=[state] * 2)
    result = deploy.wait_for_running(
        client, 12345678, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 5, 11]).__next__)

    assert result["ok"] is False
    assert "--timeout" not in result["detail"]


def test_wait_for_port_mapping_waiting_line_includes_state_detail(capsys):
    state = {"id": 12345678, "actual_status": "loading",
              "status_msg": "layer123: Downloading", "ports": {},
              "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[state])
    deploy.wait_for_port_mapping(
        client, 12345678, 8000, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 5, 11]).__next__)

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "Downloading" in output


def test_wait_for_port_mapping_timeout_while_pulling_names_timeout_flag():
    state = {"id": 12345678, "actual_status": "loading",
              "status_msg": "layer123: Extracting", "ports": {},
              "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[state] * 2)
    result = deploy.wait_for_port_mapping(
        client, 12345678, 8000, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 5, 11]).__next__)

    assert result["ok"] is False
    assert "--timeout" in result["detail"]


def test_wait_for_port_mapping_secrets_redacted_in_waiting_line(capsys):
    state = {"id": 12345678, "actual_status": "loading",
              "status_msg": "download failed with HF_TOKEN", "ports": {},
              "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[state, state])
    deploy.wait_for_port_mapping(
        client, 12345678, 8000, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 0, 11]).__next__,
        secrets_to_hide=("HF_TOKEN",))

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "HF_TOKEN" not in output
    assert "***redacted***" in output


def test_wait_for_port_mapping_succeeds_on_a_later_poll():
    states = [
        {"id": 12345678, "actual_status": "running", "ports": {},
         "public_ipaddr": "1.2.3.4"},
        {"id": 12345678, "actual_status": "running",
         "ports": {"8000/tcp": [{"HostPort": "41234"}]}, "public_ipaddr": "1.2.3.4"},
    ]
    client = StubClient(instance_states=states)
    sleeps = []
    result = deploy.wait_for_port_mapping(
        client, 12345678, 8000, timeout_s=300, poll_s=5, sleeper=sleeps.append,
        clock=iter([0, 5]).__next__)

    assert result["ok"] is True
    assert result["port"] == 41234
    assert result["public_ipaddr"] == "1.2.3.4"
    assert sleeps == [5]


def test_wait_for_port_mapping_tolerates_transient_api_error():
    port_mapped = {"id": 12345678, "actual_status": "running",
                   "ports": {"8000/tcp": [{"HostPort": "41234"}]}, "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[api.ApiError("temporary outage"), port_mapped])
    sleeps = []
    result = deploy.wait_for_port_mapping(
        client, 12345678, 8000, timeout_s=300, poll_s=5, sleeper=sleeps.append,
        clock=iter([0, 5]).__next__)

    assert result["ok"] is True
    assert result["port"] == 41234
    assert sleeps == [5]


def test_wait_for_port_mapping_times_out_with_diagnostic_detail():
    no_port = {"id": 12345678, "actual_status": "running", "ports": {},
               "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[no_port])
    result = deploy.wait_for_port_mapping(
        client, 12345678, 8000, timeout_s=10, poll_s=5, sleeper=lambda s: None,
        clock=iter([0, 11]).__next__)

    assert result["ok"] is False
    assert "1.2.3.4" in result["detail"]
    assert "ports={}" in result["detail"]
    assert "11" in result["detail"]
    assert "had not published the port" in result["detail"]
    assert "without a usable direct-port mapping" in result["detail"]


def test_main_fails_with_diagnostic_message_when_port_never_appears(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    running = {"id": 12345678, "actual_status": "running", "ports": {},
               "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[running])
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "wait_for_running",
                        lambda *a, **k: {"ok": True, "instance": running})

    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes", "--timeout", "0"
    ])

    assert exit_code == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "1.2.3.4" in output
    assert "ports={}" in output
    assert "still running and still billing" in output
    assert "destroy.py --instance 12345678 --yes" in output


def test_main_succeeds_when_port_mapping_appears_on_a_later_poll(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    running_no_port = {"id": 12345678, "actual_status": "running", "ports": {},
                       "public_ipaddr": "1.2.3.4"}
    running_with_port = {"id": 12345678, "actual_status": "running",
                         "ports": {"8000/tcp": [{"HostPort": "41234"}]},
                         "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[running_no_port, running_with_port])
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "wait_for_running",
                        lambda *a, **k: {"ok": True, "instance": running_no_port})
    monkeypatch.setattr(deploy, "wait_for_port_mapping",
                        lambda client, instance_id, port, **k: {
                            "ok": True, "instance": running_with_port, "port": 41234,
                            "public_ipaddr": "1.2.3.4"})
    monkeypatch.setattr(deploy, "wait_for_server",
                        lambda *a, **k: {"ok": True, "detail": "serving"})
    monkeypatch.setattr(deploy.verify_endpoint, "verify",
                        lambda *a, **k: {"ok": True, "checks": [], "measured": {},
                                         "estimate_delta": None})

    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes", "--json"
    ])

    assert exit_code == 0
    row = registry.get(12345678)
    assert row["external_port"] == 41234
    assert row["public_ipaddr"] == "1.2.3.4"


def test_timed_out_instance_keeps_its_registry_row():
    client = StubClient()
    deploy.create(client, plan(), offer(), "k", None, "l")
    assert registry.get(12345678) is not None


def test_report_always_states_the_plain_http_caveat():
    row = {"instance_id": 1, "public_ipaddr": "1.2.3.4", "external_port": 41234,
           "api_key": "sk-vast-k", "model": "m", "dph_total": 0.34, "gpu_name": "RTX 4090",
           "num_gpus": 1, "stack": "vllm", "label": "l", "created_at": 0}
    verification = {"ok": True, "checks": [], "measured": {"tokens_per_second": 60,
                                                           "ttft_ms": 210, "sample": "ready"},
                    "estimate_delta": None}
    instance = {"ssh_host": "ssh2.vast.ai", "ssh_port": 10806}
    text = deploy.render_report(row, verification, plan(), instance=instance)
    assert "http://1.2.3.4:41234/v1" in text
    assert "plain HTTP" in text
    assert "ssh -N -L 8000:localhost:8000" in text
    assert "$0.34" in text


def test_report_renders_unknown_compute_rate_without_crashing():
    row = {"instance_id": 1, "public_ipaddr": "1.2.3.4", "external_port": 41234,
           "api_key": "k", "model": "m", "dph_total": None, "gpu_name": "RTX 4090",
           "num_gpus": 1, "stack": "vllm", "label": "l", "created_at": 0}
    verification = {"ok": True, "checks": [], "measured": {}, "estimate_delta": None}

    text = deploy.render_report(row, verification, plan())

    assert "unknown/hr" in text
    assert "$0.000" not in text


def test_report_warns_when_requested_context_could_not_be_verified():
    row = {"instance_id": 1, "public_ipaddr": "1.2.3.4", "external_port": 41234,
           "api_key": "k", "model": "m", "dph_total": 0.34, "gpu_name": "RTX 4090",
           "num_gpus": 1, "stack": "vllm", "label": "l", "created_at": 0}
    detail = "requested 32768-token context was never exercised"
    verification = {
        "ok": True,
        "checks": [{"name": "context", "ok": True, "status": "could-not-verify",
                    "detail": detail}],
        "measured": {},
        "estimate_delta": None,
    }

    text = deploy.render_report(row, verification, plan())

    assert "Deployment ready" in text
    assert console.warning("context: {}".format(detail)) in text


def test_report_tunnel_uses_the_proxy_host_not_the_instance_ip():
    """vast.ai reaches instances through a proxy host; root@<public_ipaddr> on the
    mapped port is not a working command."""
    row = {"instance_id": 1, "public_ipaddr": "1.2.3.4", "external_port": 41234,
           "api_key": "k", "model": "m", "dph_total": 0.34, "gpu_name": "RTX 4090",
           "num_gpus": 1, "stack": "vllm", "label": "l", "created_at": 0}
    verification = {"ok": True, "checks": [], "measured": {}, "estimate_delta": None}
    instance = {"ssh_host": "ssh2.vast.ai", "ssh_port": 10806}
    text = deploy.render_report(row, verification, plan(), instance=instance)
    assert "ssh -N -L 8000:localhost:8000 -p 10806 root@ssh2.vast.ai" in text
    assert "root@1.2.3.4" not in text
    assert "<ssh-port>" not in text


def test_report_says_so_plainly_when_the_tunnel_details_are_missing():
    row = {"instance_id": 1, "public_ipaddr": "1.2.3.4", "external_port": 41234,
           "api_key": "k", "model": "m", "dph_total": 0.34, "gpu_name": "RTX 4090",
           "num_gpus": 1, "stack": "vllm", "label": "l", "created_at": 0}
    verification = {"ok": True, "checks": [], "measured": {}, "estimate_delta": None}
    text = deploy.render_report(row, verification, plan(), instance={})
    assert "<ssh-port>" not in text
    assert "ssh -N -L" not in text
    assert "did not report" in text


def test_report_shows_measured_not_estimated_throughput():
    row = {"instance_id": 1, "public_ipaddr": "1.2.3.4", "external_port": 41234,
           "api_key": "k", "model": "m", "dph_total": 0.34, "gpu_name": "RTX 4090",
           "num_gpus": 1, "stack": "vllm", "label": "l", "created_at": 0}
    verification = {"ok": True, "checks": [],
                    "measured": {"tokens_per_second": 60, "ttft_ms": 210, "sample": "ready"},
                    "estimate_delta": {"estimated": 55, "measured": 60,
                                       "summary": "measured 60.0 tok/s vs estimated 55.0 (+9%)"}}
    text = deploy.render_report(row, verification, plan())
    assert "60" in text
    assert "measured" in text.lower()


def test_report_suppresses_sizing_comparison_when_rate_is_unmeasurable():
    """D15: never compare a None decode rate against the sizing estimate, and never
    print a percentage derived from an invalid (too-short) sample. TTFT is a separate,
    still-valid measurement and must still be printed."""
    row = {"instance_id": 1, "public_ipaddr": "1.2.3.4", "external_port": 41234,
           "api_key": "k", "model": "m", "dph_total": 0.34, "gpu_name": "RTX 4090",
           "num_gpus": 1, "stack": "vllm", "label": "l", "created_at": 0}
    verification = {"ok": True, "checks": [],
                    "measured": {"tokens_per_second": None, "ttft_ms": 884.2,
                                 "sample": "ready"},
                    "estimate_delta": {"estimated": 55, "measured": None, "summary": None,
                                       "skipped": True,
                                       "reason": "the smoke completion sample was too "
                                                "short to measure a decode rate"}}
    text = deploy.render_report(row, verification, plan())
    assert "884.2" in text
    assert "skipped" in text.lower()
    assert "%" not in text
    assert "None tok/s" not in text


def test_dry_run_main_creates_nothing(monkeypatch, tmp_path, capsys):
    from vastlib import paths

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--dry-run"])
    assert exit_code == 0
    assert client.created == []
    assert registry.load()["deployments"] == []
    assert "/api/v0/asks/111/" in capsys.readouterr().out


def test_deploy_refuses_a_relaxed_cache_against_the_strict_plan(
        monkeypatch, capsys):
    requested = plan()
    requested["quantization"] = "bf16"
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), requested,
                            restrict=False)
    write_offers_cache(used_relaxation={
        "name": "halve_context",
        "description": "Halve max context to 8192 tokens, shrinking the KV cache",
        "plan": {
            "quantization": "fp8",
            "requirements": {"max_context": 8192},
            "gpu": {"min_vram_gb": 16},
        },
    })
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "_post_creation", lambda *a, **k: 0)

    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
    ])

    assert exit_code == 1
    assert client.created == []
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "these offers were priced for max_context 8192 / fp8" in output
    assert "the plan asks for 32768 / bf16" in output
    assert "size_model.py" in output
    assert "find_offers.py" in output
    assert "About to create" not in output


def test_deploy_refuses_an_interruptible_relaxation_against_a_non_interruptible_plan(
        monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache(used_relaxation={
        "name": "interruptible",
        "description": "Allow interruptible (bid) instances - cheaper, can be evicted",
        "plan": {
            "quantization": "fp8",
            "requirements": {"max_context": 32768, "interruptible": True},
            "gpu": {"min_vram_gb": 24},
        },
    })
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
    ])

    assert exit_code == 1
    assert client.created == []
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "interruptible True" in output
    assert "interruptible False" in output
    assert "size_model.py" in output
    assert "find_offers.py" in output


def test_deploy_proceeds_with_a_new_strict_offers_cache(monkeypatch):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache(used_relaxation=None)
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "_post_creation", lambda *a, **k: 0)

    assert deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
    ]) == 0
    assert len(client.created) == 1


def test_deploy_accepts_an_old_offers_cache_without_relaxation_key(monkeypatch):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "_post_creation", lambda *a, **k: 0)

    assert deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
    ]) == 0
    assert len(client.created) == 1


def test_dry_run_fails_helpfully_without_cached_offers(capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--dry-run"])
    assert exit_code == 1
    assert "find_offers.py" in capsys.readouterr().err


def test_main_requires_approval_without_yes(monkeypatch, capsys):
    from vastlib import paths

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])
    assert exit_code == 2
    assert client.created == []
    output = capsys.readouterr().out
    assert "--yes" in output
    assert "$8.16" in output  # daily cost shown before any approval
    assert "find_offers.py cache" in output


def test_main_errors_helpfully_when_offers_file_missing(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"])
    assert exit_code == 1
    assert client.created == []
    output = capsys.readouterr().err
    assert "find_offers.py" in output
    assert "llama31-8b-fp8" in output


def test_main_errors_helpfully_when_offer_id_not_cached(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "999999", "--yes"])
    assert exit_code == 1
    assert client.created == []
    output = capsys.readouterr().err
    assert "999999" in output
    assert "find_offers.py" in output


def test_main_errors_helpfully_when_offers_file_is_malformed(monkeypatch, capsys):
    # F2: a corrupt/truncated/hand-edited offers-<label>.json must not crash deploy
    # with a raw json.JSONDecodeError traceback.
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    offers_file = paths.offers_path("llama31-8b-fp8")
    offers_file.parent.mkdir(parents=True, exist_ok=True)
    offers_file.write_text("{not valid json", encoding="utf-8")
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"])
    assert exit_code == 1
    assert client.created == []
    output = capsys.readouterr().err
    assert "find_offers.py" in output
    assert "llama31-8b-fp8" in output
    assert "Traceback" not in output
    assert "JSONDecodeError" not in output


def test_main_errors_helpfully_when_offers_file_is_unreadable(monkeypatch, capsys):
    # F2: a permission-denied offers cache must likewise produce an actionable
    # message, not a raw OSError traceback.
    if os.name != "posix":
        # chmod(0o000) only toggles the read-only bit on Windows and cannot revoke
        # the owner's read access, so the premise of this test is unreachable there:
        # the cache stays readable, deploy proceeds, and main() runs the full
        # post-creation wait against a stub that never reports running - 1800s of
        # real time.sleep before the assertion below finally fails.
        pytest.skip("POSIX mode bits")
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    offers_file = paths.offers_path("llama31-8b-fp8")
    offers_file.chmod(0o000)
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    try:
        exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"])
        assert exit_code == 1
        assert client.created == []
        output = capsys.readouterr().err
        assert "find_offers.py" in output
        assert "llama31-8b-fp8" in output
        assert "Traceback" not in output
    finally:
        offers_file.chmod(0o644)


def test_main_treats_under_provisioned_context_as_verification_failure(monkeypatch, capsys):
    # F1: the plan requested more context than the server ends up advertising (e.g.
    # vLLM silently reduced max_model_len for lack of KV-cache memory). This must
    # route through the standard post-creation verification failure: non-zero exit,
    # still-billing warning, and the --yes destroy command — not a silent "ok".
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    running = {"id": 12345678, "actual_status": "running",
               "ports": {"8000/tcp": [{"HostPort": "41234"}]},
               "public_ipaddr": "1.2.3.4"}
    client = StubClient(instance_states=[running])
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "wait_for_running",
                        lambda *a, **k: {"ok": True, "instance": running})
    monkeypatch.setattr(deploy, "wait_for_server",
                        lambda *a, **k: {"ok": True, "detail": "serving"})
    monkeypatch.setattr(deploy.verify_endpoint, "verify",
                        lambda *a, **k: {
                            "ok": False,
                            "checks": [{"name": "context", "ok": False,
                                       "detail": "server advertises a 4096-token context "
                                                 "window; the plan requested 32768 tokens "
                                                 "for this deployment, but the server only "
                                                 "advertises 4096. The deployment cannot "
                                                 "serve the requested context."}],
                            "measured": {}, "estimate_delta": None})

    exit_code = deploy.main([
        "--plan", "llama31-8b-fp8", "--offer", "111", "--yes"
    ])

    assert exit_code == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "DEPLOYMENT VERIFICATION FAILED" in output
    assert "cannot serve the requested context" in output
    assert "still running and still billing" in output
    assert "destroy.py --instance 12345678 --yes" in output


def test_main_warns_but_proceeds_when_cached_offer_is_stale(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    stale_fetched_at = int(time.time()) - (31 * 60)
    write_offers_cache(fetched_at=stale_fetched_at)
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])
    assert exit_code == 2  # still gated on --yes, but got past the offer lookup
    output = capsys.readouterr()
    combined = output.out + output.err
    assert "minutes old" in combined
    assert "$8.16" in output.out


class _RaisingThenOkOpener:
    """Raises the given exception on the first N calls, then serves a real model list.

    Simulates a server that closes the connection while booting and only later starts
    answering: exactly what the fourth live deployment needed wait_for_server to survive.
    """

    def __init__(self, exc, raise_times, model_id):
        self._exc = exc
        self._raise_times = raise_times
        self._model_id = model_id
        self.calls = 0

    def open(self, request, timeout=None):
        self.calls += 1
        if self.calls <= self._raise_times:
            raise self._exc
        import io

        payload = json.dumps(
            {"object": "list", "data": [{"id": self._model_id, "object": "model"}]}
        ).encode("utf-8")

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

        return _Resp(payload)


def test_wait_for_server_keeps_polling_through_remote_disconnected():
    opener = _RaisingThenOkOpener(
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        raise_times=2, model_id="meta-llama/Llama-3.1-8B-Instruct")
    sleeps = []
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=60, poll_s=1,
        sleeper=sleeps.append, opener=opener)
    assert result["ok"] is True
    assert opener.calls == 3
    assert len(sleeps) == 2


class WatchClient:
    """A client whose instance state and log tail the test drives per iteration."""

    def __init__(self, states=(), logs=None):
        self.states = list(states)
        self.logs = logs
        self.log_calls = []
        self.state_calls = 0

    def get_instance(self, instance_id):
        self.state_calls += 1
        state = self.states.pop(0) if self.states else self.last_state
        self.last_state = state
        if isinstance(state, BaseException):
            raise state
        return state

    last_state = {"id": 12345678, "actual_status": "running"}

    def instance_logs(self, instance_id, max_attempts=None):
        self.log_calls.append(max_attempts)
        if isinstance(self.logs, BaseException):
            raise self.logs
        if self.logs is None:
            raise api.ApiError("container log has not been published yet")
        return self.logs


class NeverAnsweringOpener:
    """Every /v1/models probe fails with a connection refusal."""

    def open(self, request, timeout=None):
        import urllib.error

        raise urllib.error.URLError("Connection refused")


def _stepped_time():
    """A clock that only advances when the loop sleeps.

    Deterministic: N iterations at poll_s seconds each land on exactly the times a
    real run would see, with no wall-clock dependence and no drift from how many
    times the code happens to read the clock.
    """
    ticks = {"now": 0.0}

    def clock():
        return ticks["now"]

    def sleeper(seconds):
        ticks["now"] += seconds

    return clock, sleeper


def test_wait_for_server_aborts_when_the_container_has_exited(capsys):
    client = WatchClient(
        states=[{"id": 12345678, "actual_status": "exited",
                 "status_msg": "container exited"}],
        logs="exiting due to model loading error")
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=1800, poll_s=10,
        sleeper=lambda seconds: None, opener=NeverAnsweringOpener(),
        client=client, instance_id=12345678)
    assert result["ok"] is False
    assert "exited" in result["detail"]
    assert client.state_calls == 1          # aborted on the first iteration


def test_wait_for_server_aborts_when_the_instance_is_gone():
    client = WatchClient(states=[None])
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=1800, poll_s=10,
        sleeper=lambda seconds: None, opener=NeverAnsweringOpener(),
        client=client, instance_id=12345678)
    assert result["ok"] is False
    assert "no longer listed" in result["detail"]


@pytest.mark.parametrize("fatal", [
    "exiting due to model loading error",
    "error loading model: unable to load model",
    "failed to load model",
    "CUDA out of memory",
    "torch.OutOfMemoryError: CUDA out of memory",
    "error: unrecognized argument: --gpu-memory-utilization",
])
def test_wait_for_server_aborts_on_a_fatal_log_line(fatal):
    client = WatchClient(logs="starting\n{}\nbye\n".format(fatal))
    clock, sleeper = _stepped_time()
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=1800, poll_s=10,
        sleeper=sleeper, clock=clock,
        opener=NeverAnsweringOpener(), client=client, instance_id=12345678,
        log_probe_interval_s=60)
    assert result["ok"] is False
    assert fatal in result["detail"]
    # The first probe is one interval in, not on the first poll: at t=0 no container
    # has written anything yet.
    assert len(client.log_calls) == 1


def test_wait_for_server_survives_a_transient_api_error_then_succeeds():
    """A flaky get_instance must never abort a deployment on its own."""
    opener = _RaisingThenOkOpener(
        http.client.RemoteDisconnected("closed"), raise_times=2,
        model_id="meta-llama/Llama-3.1-8B-Instruct")
    client = WatchClient(
        states=[api.ApiError("boom"), {"id": 12345678, "actual_status": "running"}],
        logs="loading weights")
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=1800, poll_s=1,
        sleeper=lambda seconds: None, opener=opener,
        client=client, instance_id=12345678)
    assert result["ok"] is True


def test_wait_for_server_probes_logs_at_most_once_per_interval():
    """instance_logs is a PUT plus a retried GET; per-poll calls would hammer the API."""
    client = WatchClient(logs="still loading weights")
    clock, sleeper = _stepped_time()
    deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=600, poll_s=10,
        sleeper=sleeper, clock=clock,
        opener=NeverAnsweringOpener(), client=client, instance_id=12345678,
        log_probe_interval_s=60)
    # 60 polls across 600s of fake time, but a probe only at 60, 120, ... 600:
    # exactly ten, each using the one-shot budget.
    assert len(client.log_calls) == 10
    assert set(client.log_calls) == {1}


def test_wait_for_server_without_a_client_behaves_exactly_as_before(capsys):
    clock, sleeper = _stepped_time()
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=20, poll_s=10,
        sleeper=sleeper, clock=clock,
        opener=NeverAnsweringOpener())
    assert result["ok"] is False
    assert "never answered /v1/models" in result["detail"]
    assert "container state" not in capsys.readouterr().out


def test_wait_for_server_heartbeat_states_only_what_it_verified(capsys):
    client = WatchClient(logs="still loading weights")
    clock, sleeper = _stepped_time()
    deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=30, poll_s=10,
        sleeper=sleeper, clock=clock,
        opener=NeverAnsweringOpener(), client=client, instance_id=12345678)
    output = capsys.readouterr().out
    assert "container state: running" in output
    assert "of 30s" in output
    # The old line asserted a cause the loop never checked.
    assert "downloading weights?" not in output
    assert "probably still starting" not in output


def test_wait_for_server_prints_the_log_tail_before_it_returns(capsys):
    """The incident ended with `No such container` because logs were fetched
    after the loop. Fetch them while the container still exists."""
    client = WatchClient(
        states=[{"id": 12345678, "actual_status": "exited"}],
        logs="SENTINEL-LOG-TAIL")
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=1800, poll_s=10,
        sleeper=lambda seconds: None, opener=NeverAnsweringOpener(),
        client=client, instance_id=12345678)
    assert client.log_calls, "no log fetch happened during the wait"
    assert "SENTINEL-LOG-TAIL" in capsys.readouterr().out
    assert result["logs_reported"] is True


def test_wait_for_server_aborts_without_destroying_anything():
    """AGENTS.md rule 2: an abort makes the billing decision informed, it does not
    make it. wait_for_server has no destroy call at all."""
    client = WatchClient(states=[{"id": 12345678, "actual_status": "exited"}],
                         logs="error loading model")
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=1800, poll_s=10,
        sleeper=lambda seconds: None, opener=NeverAnsweringOpener(),
        client=client, instance_id=12345678)
    assert result["ok"] is False
    assert not hasattr(client, "destroy_instance")


class CountingLogClient:
    def __init__(self):
        self.calls = 0

    def instance_logs(self, instance_id, max_attempts=None):
        self.calls += 1
        return "SECOND-FETCH-TAIL"


def test_failure_report_skips_the_log_fetch_when_the_wait_already_printed_it(capsys):
    client = CountingLogClient()
    deploy._emit_instance_failure(
        client, 12345678, "the container entered state 'exited'", (),
        still_running=True, logs_already_reported=True)
    combined = "".join(capsys.readouterr())
    assert client.calls == 0
    assert "SECOND-FETCH-TAIL" not in combined
    assert "exited" in combined
    assert "destroy.py --instance 12345678 --yes" in combined


def test_failure_report_still_fetches_logs_when_nothing_reported_them(capsys):
    client = CountingLogClient()
    deploy._emit_instance_failure(
        client, 12345678, "waiting for the instance failed", (), still_running=True)
    combined = "".join(capsys.readouterr())
    assert client.calls == 1
    assert "SECOND-FETCH-TAIL" in combined


def llamacpp_plan():
    return {
        "label": "gguf-27b", "model": "vendor/Model-GGUF",
        "geometry_model": "vendor/Base-27B", "hf_file": "Model-Q8_0.gguf",
        "quantization": "int8", "stack": "llamacpp", "disk_gb": 60,
        "gpu": {"min_vram_gb": 96, "tensor_parallel": 1},
        "requirements": {"max_context": 65536, "concurrency": 4},
        "server_args": [],
        "estimates": {"decode_tok_s_per_stream": 20, "aggregate_tok_s": 60, "basis": "est"},
    }


def test_llamacpp_dry_run_end_to_end_emits_a_launchable_command(monkeypatch, capsys):
    """The integration check that would have caught the vLLM flag on llama-server."""
    paths.write_json_atomic(paths.plan_path("gguf-27b"), llamacpp_plan(), restrict=False)
    write_offers_cache(label="gguf-27b")
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: StubClient())

    exit_code = deploy.main(["--plan", "gguf-27b", "--offer", "111", "--dry-run"])
    assert exit_code == 0
    printed = capsys.readouterr().out
    payload = json.loads(printed[printed.index("{"):])
    onstart = payload["body"]["onstart"]

    assert "/app/llama-server" in onstart
    # No other stack's flags may appear: llama-server exits on an unrecognised argument.
    for foreign in ("--gpu-memory-utilization", "--mem-fraction-static", "--max-model-len",
                    "--tensor-parallel-size", "--served-model-name"):
        assert foreign not in onstart
    # -c is the total across slots, so each of the 4 slots gets the requested 65536.
    assert "-c 262144" in onstart
    assert "-np 4" in onstart
    assert "vendor/Model-GGUF" in onstart
    assert "Model-Q8_0.gguf" in onstart
    # The base repository is a sizing source only; it must never be downloaded.
    assert "vendor/Base-27B" not in onstart


def test_deploy_refuses_a_plan_carrying_another_stacks_flag(monkeypatch, capsys):
    broken = llamacpp_plan()
    broken["server_args"] = ["--gpu-memory-utilization", "0.90"]
    paths.write_json_atomic(paths.plan_path("gguf-27b"), broken, restrict=False)
    write_offers_cache(label="gguf-27b")
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "gguf-27b", "--offer", "111", "--yes"])
    assert exit_code == 1
    assert client.created == []
    assert "--gpu-memory-utilization" in capsys.readouterr().err


def test_dry_run_reports_a_foreign_flag_cleanly_instead_of_a_traceback(monkeypatch, capsys):
    """--dry-run is the gate the bug report credits; it must not crash on a bad plan."""
    broken = llamacpp_plan()
    broken["server_args"] = ["--gpu-memory-utilization", "0.90"]
    paths.write_json_atomic(paths.plan_path("gguf-27b"), broken, restrict=False)
    write_offers_cache(label="gguf-27b")
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: StubClient())

    exit_code = deploy.main(["--plan", "gguf-27b", "--offer", "111", "--dry-run"])
    assert exit_code == 1
    assert "--gpu-memory-utilization" in capsys.readouterr().err


def test_an_old_plan_carrying_the_vllm_flag_still_deploys_on_vllm(monkeypatch, capsys):
    """Plans written before the fix have the flag stored; vLLM plans must keep working."""
    old = plan()
    assert old["server_args"] == ["--gpu-memory-utilization", "0.90"]
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), old, restrict=False)
    write_offers_cache()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: StubClient())

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--dry-run"])
    assert exit_code == 0
    printed = capsys.readouterr().out
    onstart = json.loads(printed[printed.index("{"):])["body"]["onstart"]
    assert "--gpu-memory-utilization 0.90" in onstart


def test_llamacpp_dry_run_uses_a_plan_the_sizing_script_actually_wrote(monkeypatch, capsys):
    """End-to-end from build_plan, so it also covers what size_model puts in server_args."""
    import size_model
    from fixtures import load as load_fixture
    from vastlib import hf

    geometry = hf.parse_config(
        "meta-llama/Llama-3.1-8B-Instruct",
        load_fixture("hf_llama31_8b_config.json"),
        load_fixture("hf_safetensors_index.json"),
    )
    built = size_model.build_plan(geometry, {
        "max_context": 16384, "concurrency": 4, "quantization": "int8",
        "stack": "llamacpp", "serving_model": "vendor/Model-GGUF",
        "hf_file": "Model-Q8_0.gguf",
    })
    built["label"] = "built-gguf"
    paths.write_json_atomic(paths.plan_path("built-gguf"), built, restrict=False)
    write_offers_cache(label="built-gguf")
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: StubClient())

    assert deploy.main(["--plan", "built-gguf", "--offer", "111", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    onstart = json.loads(printed[printed.index("{"):])["body"]["onstart"]

    assert "/app/llama-server" in onstart
    assert "--gpu-memory-utilization" not in onstart
    assert "-c 65536" in onstart          # 16384 per sequence x 4 slots
    assert "-hf vendor/Model-GGUF" in onstart
    assert "--hf-file Model-Q8_0.gguf" in onstart


def test_deploy_refuses_to_create_without_a_local_ssh_key(monkeypatch, capsys):
    from vastlib import sshkeys

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(sshkeys, "local_public_keys", lambda home=None: [])

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"])
    assert exit_code == 1
    assert client.created == []
    assert "ssh-keygen -t ed25519" in capsys.readouterr().err


def test_deploy_registers_an_unregistered_key_before_creating(monkeypatch, capsys):
    from vastlib import sshkeys

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    client.list_ssh_keys = lambda: {"ssh_keys": []}
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "_post_creation", lambda *a, **k: 0)

    assert deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"]) == 0
    assert getattr(client, "attached", []) == ["ssh-ed25519 AAAAKEY registered@host"]
    assert len(client.created) == 1


def test_deploy_refuses_to_create_when_the_ssh_api_fails(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()

    def boom():
        raise api.ApiError("HTTP 500")

    client.list_ssh_keys = boom
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    assert deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"]) == 1
    assert client.created == []


def test_deploy_reports_the_tls_remediation_text(monkeypatch, capsys):
    """TlsError is a subclass of ApiError; deploy.py must report the TLS-specific
    remediation, matching preflight.py, not fall through to the generic message."""
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()

    def boom():
        raise api.TlsError("certificate verify failed")

    client.list_ssh_keys = boom
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    assert deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"]) == 1
    err = capsys.readouterr().err
    assert api.tls_remediation() in err


def test_deploy_refuses_to_create_with_a_malformed_local_key(monkeypatch, capsys, tmp_path):
    """A corrupted or unparseable .pub file must be reported with a remediation, not
    crash with a raw ValueError. The local_ssh_key autouse fixture supplies a valid
    key by default, so this test overrides it with an unparseable one."""
    from vastlib import sshkeys

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    bad_key = {"path": tmp_path / ".ssh" / "id_ed25519.pub", "key": "not-a-valid-key-at-all"}
    monkeypatch.setattr(sshkeys, "local_public_keys", lambda home=None: [bad_key])
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"])
    assert exit_code == 1
    assert client.created == []
    err = capsys.readouterr().err
    assert "id_ed25519.pub" in err
    assert "not-a-valid-key-at-all" not in err
    assert "ssh-keygen -t ed25519" in err


def test_create_records_the_transfer_and_storage_fields_in_the_registry():
    """The offers cache already holds these; not copying them is what left every
    registry row unable to report anything but compute."""
    priced = offer()
    priced.update({"inet_down_cost": 0.0078125, "inet_up_cost": 0.0078125,
                   "storage_cost": 0.10, "transfer_usd_once": 0.2234})
    deployment_plan = plan()
    deployment_plan["disk_gb"] = 60

    client = StubClient()
    instance_id = deploy.create(
        client, deployment_plan, priced, "sk-test", None, "run")

    row = registry.get(instance_id)
    assert row["inet_down_cost"] == pytest.approx(0.0078125)
    assert row["inet_up_cost"] == pytest.approx(0.0078125)
    assert row["storage_cost"] == pytest.approx(0.10)
    assert row["transfer_usd_once"] == pytest.approx(0.2234)
    assert row["disk_gb"] == 60


def test_an_offer_without_rate_fields_records_none_not_zero():
    client = StubClient()
    instance_id = deploy.create(
        client, plan(), offer(), "sk-test", None, "run")
    row = registry.get(instance_id)
    assert row["inet_down_cost"] is None
    assert row["transfer_usd_once"] is None


def test_wait_for_server_aborts_on_a_malformed_rope_scaling_config():
    """A wrong key spelling in stacks.context_extension_args's --rope-scaling payload
    (e.g. `rope_type` where the pinned transformers version still expects `type`) makes
    the server raise this validation error and exit, rather than boot. It must abort the
    wait loop immediately instead of idling out the full timeout on a billing GPU."""
    fatal = ("ValueError: `rope_scaling` must be a dictionary with two fields, `type` "
             "and `factor`, got {'rope_type': 'yarn', 'factor': 4.0, "
             "'original_max_position_embeddings': 8192}")
    client = WatchClient(logs="starting\n{}\nbye\n".format(fatal))
    clock, sleeper = _stepped_time()
    result = deploy.wait_for_server(
        "http://127.0.0.1:9", "k", timeout_s=1800, poll_s=10,
        sleeper=sleeper, clock=clock,
        opener=NeverAnsweringOpener(), client=client, instance_id=12345678,
        log_probe_interval_s=60)
    assert result["ok"] is False
    assert fatal in result["detail"]
    assert len(client.log_calls) == 1


def test_plan_projection_carries_transfer_and_first_day_through_unchanged_rates():
    """hourly/daily/monthly stay compute-only; the new keys are a pass-through of what
    find_offers.rank already computed onto the offer, not a recomputation."""
    priced = offer()
    priced.update({"transfer_usd_once": 0.2234, "first_day_usd": 8.3834})

    projection = deploy.plan_projection(plan(), priced)

    assert projection["hourly"] == 0.34
    assert projection["daily"] == pytest.approx(8.16)
    assert projection["monthly"] == pytest.approx(244.8)
    assert projection["transfer_usd_once"] == pytest.approx(0.2234)
    assert projection["first_day_usd"] == pytest.approx(8.3834)


def test_plan_projection_yields_none_for_new_keys_when_offer_has_no_rate_fields():
    projection = deploy.plan_projection(plan(), offer())
    assert projection["transfer_usd_once"] is None
    assert projection["first_day_usd"] is None


@pytest.mark.parametrize("rate", [None, "", "abc", float("nan"), float("inf"),
                                   float("-inf"), -0.01, True, False])
def test_plan_projection_keeps_an_unknown_compute_rate_unknown(rate):
    unpriced = offer()
    unpriced["dph_total"] = rate

    projection = deploy.plan_projection(plan(), unpriced)

    assert projection["hourly"] is None
    assert projection["daily"] is None
    assert projection["monthly"] is None


def test_plan_projection_preserves_a_genuine_zero_compute_rate():
    free = offer()
    free["dph_total"] = 0.0

    projection = deploy.plan_projection(plan(), free)

    assert projection["hourly"] == 0.0
    assert projection["daily"] == 0.0
    assert projection["monthly"] == 0.0


def test_main_refuses_a_cached_offer_without_a_usable_compute_rate(
        monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    unpriced = offer()
    del unpriced["dph_total"]
    write_offers_cache(offers=[unpriced])
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])

    assert exit_code == 1
    assert client.created == []
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "About to create" not in output
    assert "dph_total" in output
    assert "usable" in output.lower()


def test_approval_gate_renders_unknown_projection_without_crashing(
        monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache()
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "plan_projection", lambda *a, **k: {
        "hourly": None, "daily": None, "monthly": None,
        "transfer_usd_once": None, "first_day_usd": None,
    })

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])

    assert exit_code == 2
    assert client.created == []
    output = capsys.readouterr().out
    assert "unknown/hr" in output
    assert "$0.000" not in output


def test_gate_names_the_one_off_transfer_as_estimated_and_paid_even_on_failure(
        monkeypatch, capsys):
    priced = offer()
    priced.update({"transfer_usd_once": 0.2234, "first_day_usd": 8.3834})
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache(offers=[priced])
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])

    assert exit_code == 2
    assert client.created == []
    output = capsys.readouterr().out
    assert "~$0.22" in output
    assert "xfer" in output
    assert "inbound transfer" in output
    assert "estimated" in output
    assert "fails to load" in output
    assert "~$8.38" in output
    assert "day 1" in output


def test_gate_labels_all_share_the_same_colon_column(monkeypatch, capsys):
    """model/gpu/cost/xfer/day 1/quote are the same block; a staggered colon on the two
    new lines would visibly break the convention every other line in it follows."""
    priced = offer()
    priced.update({"transfer_usd_once": 0.2234, "first_day_usd": 8.3834})
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache(offers=[priced])
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])

    output = capsys.readouterr().out
    labeled = [line for line in output.splitlines()
               if line.startswith("  ") and ":" in line
               and line.split(":", 1)[0].strip() in
               {"model", "gpu", "cost", "xfer", "day 1", "quote"}]
    assert len(labeled) == 6
    colon_columns = {line.index(":") for line in labeled}
    assert colon_columns == {8}


def test_gate_prints_unknown_not_dollar_zero_when_rates_are_missing(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache(offers=[offer()])  # no rate fields at all
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])

    assert exit_code == 2
    output = capsys.readouterr().out
    assert "unknown" in output
    assert "$0.00" not in output
    assert "fails to load" in output
    # "estimated" must not attach itself to an unknown value - there is nothing to
    # call an estimate when there is no number at all.
    assert "unknown estimated" not in output
    assert "unknown inbound transfer" in output


def test_gate_renders_a_subcent_transfer_as_a_floor_not_zero(monkeypatch, capsys):
    priced = offer()
    # A realistic live inet_down_cost x a tiny download: not zero, but sub-cent.
    priced.update({"transfer_usd_once": 0.004, "first_day_usd": 8.164})
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache(offers=[priced])
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])

    assert exit_code == 2
    output = capsys.readouterr().out
    assert "~<$0.01" in output
    assert "~$0.00" not in output


def test_gate_still_creates_nothing_and_returns_2_without_yes(monkeypatch, capsys):
    """The gate's refusal path must be untouched by the new lines: no --yes still
    creates nothing and still returns 2."""
    priced = offer()
    priced.update({"transfer_usd_once": 0.2234, "first_day_usd": 8.3834})
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    write_offers_cache(offers=[priced])
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])

    assert exit_code == 2
    assert client.created == []
    assert registry.load()["deployments"] == []


def test_deploy_refuses_gated_weights_when_no_hf_token_is_set(monkeypatch, capsys):
    """The 401 would land inside the container, after the transfer is billed."""
    gated = plan()
    gated["artifact"] = {"weights_are_gated": True}
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), gated, restrict=False)
    write_offers_cache()
    client = StubClient()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--yes"])

    assert exit_code == 1
    assert client.created == []
    assert registry.load()["deployments"] == []
    assert "HF_TOKEN" in capsys.readouterr().err


def test_deploy_proceeds_for_gated_weights_once_the_token_is_set(monkeypatch):
    gated = plan()
    gated["artifact"] = {"weights_are_gated": True}
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    assert deploy._gated_without_token(gated, "hf_x") == ""


def test_an_undetermined_gate_does_not_block_a_deployment():
    """None means "could not be told", and refusing on it would be a guess."""
    unknown = plan()
    unknown["artifact"] = {"weights_are_gated": None}
    assert deploy._gated_without_token(unknown, None) == ""


class VolatileClient(StubClient):
    """Refuses the offers named in `gone`, and tracks the account's instance list.

    Unlike StubClient it does not consume instance_states on list_instances: the whole
    point of the fallback path is that the listing is read repeatedly to prove that a
    failed create left nothing behind.
    """

    def __init__(self, gone=(), created_id=12345678, phantom=False, listing_error=None):
        super().__init__()
        self.gone = set(gone)
        self.created_id = created_id
        self.phantom = phantom
        self.listing_error = listing_error
        self.account = []

    def create_instance(self, offer_id, body):
        if offer_id in self.gone:
            if self.phantom:
                # Accepted, then the answer was lost: the ambiguous case.
                self.account.append({"id": 999})
            raise api.ApiError(
                "PUT /api/v0/asks/{}/ -> HTTP 400: no_such_ask".format(offer_id),
                status=400)
        self.created.append((offer_id, body))
        self.account.append({"id": self.created_id})
        return self.created_id

    def list_instances(self):
        if self.listing_error:
            raise self.listing_error
        return list(self.account)


def _deploy_with_offers(monkeypatch, client, offers):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    cached = load("offers_search.json")["offers"]
    template = cached[0]
    catalog = []
    for offer_id in (111, 222, 333):
        candidate = dict(template)
        candidate["id"] = offer_id
        catalog.append(candidate)
    write_offers_cache(offers=catalog)
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "_post_creation", lambda *a, **k: 0)
    return deploy.main(["--plan", "llama31-8b-fp8", "--offer", offers, "--yes"])


def test_a_taken_offer_falls_through_to_the_next_approved_candidate(monkeypatch, capsys):
    client = VolatileClient(gone={111, 222})
    exit_code = _deploy_with_offers(monkeypatch, client, "111,222,333")
    assert exit_code == 0
    assert [offer_id for offer_id, _body in client.created] == [333]
    assert "no_such_ask" in capsys.readouterr().err


def test_the_fallback_list_is_priced_before_approval(monkeypatch, capsys):
    client = VolatileClient()
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    catalog = []
    for offer_id in (111, 222):
        candidate = dict(load("offers_search.json")["offers"][0])
        candidate["id"] = offer_id
        catalog.append(candidate)
    write_offers_cache(offers=catalog)
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "vast-key")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)

    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111,222"])

    assert exit_code == 2
    output = capsys.readouterr().out
    assert "AT MOST ONE INSTANCE IS CREATED" in output
    assert "222" in output
    assert client.created == []


def test_an_ambiguous_failure_stops_instead_of_trying_the_next_offer(monkeypatch, capsys):
    """The refused request may have been accepted; a second attempt could double-bill."""
    client = VolatileClient(gone={111}, phantom=True)
    exit_code = _deploy_with_offers(monkeypatch, client, "111,222")
    assert exit_code == 1
    assert client.created == []
    assert "could NOT be confirmed" in capsys.readouterr().out


def test_an_unreadable_instance_listing_is_treated_as_ambiguous(monkeypatch, capsys):
    client = VolatileClient(gone={111}, listing_error=api.ApiError("listing down"))
    exit_code = _deploy_with_offers(monkeypatch, client, "111,222")
    assert exit_code == 1
    assert client.created == []


def test_every_candidate_taken_reports_that_nothing_is_billing(monkeypatch, capsys):
    client = VolatileClient(gone={111, 222, 333})
    exit_code = _deploy_with_offers(monkeypatch, client, "111,222,333")
    assert exit_code == 1
    assert client.created == []
    assert registry.load()["deployments"] == []
    output = capsys.readouterr()
    assert "nothing is billing" in (output.out + output.err)
    assert "find_offers.py" in (output.out + output.err)


def test_a_provably_empty_attempt_leaves_no_leftover_breadcrumb(monkeypatch):
    """A retained breadcrumb means 'outcome unknown'. Keeping one for an attempt proven
    to have created nothing trains the operator to ignore breadcrumbs."""
    client = VolatileClient(gone={111})
    exit_code = _deploy_with_offers(monkeypatch, client, "111,222")
    assert exit_code == 0
    assert list(paths.state_dir().glob("deploy-attempt-*.json")) == []


def test_offer_ids_are_parsed_as_a_ranked_unique_list():
    assert deploy._parse_offer_ids("111") == [111]
    assert deploy._parse_offer_ids("111, 222 333") == [111, 222, 333]
    assert deploy._parse_offer_ids("111,111,222") == [111, 222]
    with pytest.raises(ValueError):
        deploy._parse_offer_ids("111,abc")


def _dry_run(monkeypatch, capsys, deploy_plan, offers, *extra):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), deploy_plan, restrict=False)
    write_offers_cache(offers=offers)
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--dry-run",
                        *extra])
    captured = capsys.readouterr()
    if code:
        return code, captured.err
    return code, json.loads(captured.out[captured.out.index("{"):])["body"]


def bid_plan():
    interruptible = plan()
    interruptible["requirements"]["interruptible"] = True
    return interruptible


def test_an_interruptible_plan_sends_its_bid(monkeypatch, capsys):
    """Without `price` vast.ai rents the offer on demand, above the approved rate."""
    code, body = _dry_run(monkeypatch, capsys, bid_plan(),
                          [dict(offer(), dph_total=0.2, bid_usd_hr=0.2)])
    assert code == 0
    assert body["price"] == 0.2


def test_an_explicit_bid_is_sent_and_a_losing_one_is_refused(monkeypatch, capsys):
    offers = [dict(offer(), dph_total=0.2, bid_usd_hr=0.2)]
    assert _dry_run(monkeypatch, capsys, bid_plan(), offers,
                    "--bid-price", "0.3")[1]["price"] == 0.3
    code, error = _dry_run(monkeypatch, capsys, bid_plan(), offers, "--bid-price", "0.1")
    assert code == 1
    assert "minimum bid" in error


def test_an_on_demand_plan_never_sends_a_price(monkeypatch, capsys):
    code, body = _dry_run(monkeypatch, capsys, plan(), [offer()])
    assert code == 0
    assert "price" not in body


@pytest.mark.parametrize("deploy_plan,cached,extra", [
    (bid_plan(), offer(), ()),
    (plan(), dict(offer(), bid_usd_hr=0.2), ()),
    (plan(), offer(), ("--bid-price", "0.3")),
])
def test_a_plan_and_offer_of_different_rental_types_are_refused(
        monkeypatch, capsys, deploy_plan, cached, extra):
    assert _dry_run(monkeypatch, capsys, deploy_plan, [cached], *extra)[0] == 1


def test_the_approval_gate_quotes_the_bid_that_will_be_sent(monkeypatch, capsys):
    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), bid_plan(), restrict=False)
    write_offers_cache(offers=[dict(offer(), dph_total=0.2, bid_usd_hr=0.2,
                                    first_day_usd=5.0)])
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    assert deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111",
                        "--bid-price", "0.3"]) == 2
    output = capsys.readouterr().out
    assert "INTERRUPTIBLE" in output
    assert "$0.300/hr" in output
    assert "7.40" in output      # 5.00 plus 24 hours at the extra $0.10


def test_the_bid_is_what_gets_registered():
    client = StubClient()
    instance_id = deploy.create(client, bid_plan(), dict(offer(), dph_total=0.2,
                                bid_usd_hr=0.2), "sk-vast-k", None, "x")
    assert client.created[0][1]["price"] == 0.2
    assert registry.get(instance_id)["dph_total"] == 0.2
    assert registry.get(instance_id)["bid_usd_hr"] == 0.2


def test_a_label_that_differs_from_the_plans_finds_the_plans_offers(monkeypatch, capsys):
    """The documented duplicate-label command looked for offers nobody had fetched."""
    code, _ = _dry_run(monkeypatch, capsys, plan(), [offer()], "--label", "second")
    assert code == 0
    instance_id = deploy.create(StubClient(), plan(), offer(), "sk-vast-k", None, "second")
    stored = registry.get(instance_id)
    assert stored["label"] == "second"
    assert stored["plan_ref"] == "deploy-plan-llama31-8b-fp8.json"
