import json

import pytest

import deploy
from fixtures import load
from vastlib import registry


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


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


class StubClient:
    def __init__(self, instance_states=None, create_error=None):
        self.created = []
        self.create_error = create_error
        self.instance_states = list(instance_states or [])
        self.destroyed = []

    def create_instance(self, offer_id, body):
        if self.create_error:
            raise self.create_error
        self.created.append((offer_id, body))
        return 12345678

    def list_instances(self):
        return [self.instance_states.pop(0)] if self.instance_states else []

    def get_instance(self, instance_id):
        return self.instance_states.pop(0) if self.instance_states else None

    def instance_logs(self, instance_id):
        return "CUDA out of memory"

    def destroy_instance(self, instance_id):
        self.destroyed.append(instance_id)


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
    from vastlib import api

    client = StubClient(create_error=api.ApiError("offer no longer rentable"))
    with pytest.raises(api.ApiError) as excinfo:
        deploy.create(client, plan(), offer(), "k", None, "l")
    assert "no longer rentable" in str(excinfo.value)
    assert registry.load()["deployments"] == []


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
    text = deploy.render_report(row, verification, plan())
    assert "http://1.2.3.4:41234/v1" in text
    assert "plain HTTP" in text
    assert "ssh -N -L 8000:localhost:8000" in text
    assert "$0.34" in text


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


def test_dry_run_main_creates_nothing(monkeypatch, tmp_path, capsys):
    from vastlib import paths

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111", "--dry-run"])
    assert exit_code == 0
    assert client.created == []
    assert registry.load()["deployments"] == []
    assert "/api/v0/asks/111/" in capsys.readouterr().out


def test_main_requires_approval_without_yes(monkeypatch, capsys):
    from vastlib import paths

    paths.write_json_atomic(paths.plan_path("llama31-8b-fp8"), plan(), restrict=False)
    client = StubClient()
    monkeypatch.setattr(deploy.api, "load_api_key", lambda: "k")
    monkeypatch.setattr(deploy.api, "VastClient", lambda *a, **k: client)
    monkeypatch.setattr(deploy, "_search_offer", lambda *a, **k: offer())
    exit_code = deploy.main(["--plan", "llama31-8b-fp8", "--offer", "111"])
    assert exit_code == 2
    assert client.created == []
    output = capsys.readouterr().out
    assert "--yes" in output
    assert "$8.16" in output  # daily cost shown before any approval
