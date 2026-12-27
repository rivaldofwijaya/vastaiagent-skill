import http.client
import json
import socket
import ssl
import urllib.error

import pytest

import verify_endpoint
from mock_server import API_KEY, MODEL_ID, MockServer
from vastlib import paths, registry


@pytest.fixture
def server():
    with MockServer() as running:
        yield running


@pytest.fixture
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("VASTAI_LLM_HOME", str(tmp_path / "state"))


def _tracked_row(instance_id, host, port, plan_ref="deploy-plan-x.json"):
    return {
        "instance_id": instance_id, "label": "x", "model": MODEL_ID, "stack": "vllm",
        "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 0.34,
        "public_ipaddr": host, "external_port": port, "container_port": 8000,
        "api_key": API_KEY, "created_at": 1754400000,
        "status": "running", "last_verified_at": 1754400000,
        "plan_ref": plan_ref,
    }


class RaisingOpener:
    """A fake opener whose .open() raises a pre-set exception, no sockets involved."""

    def __init__(self, exc):
        self._exc = exc

    def open(self, request, timeout=None):
        raise self._exc


class FakeResponse:
    """A canned HTTP response, no sockets involved."""

    def __init__(self, body):
        self._body = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def read(self):
        return self._body


class ScriptedOpener:
    """Returns one canned response (or raises one canned exception) per call, in
    order — no sockets involved. Records every request body it was given."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.sent_bodies = []

    def open(self, request, timeout=None):
        data = request.data
        if data is not None:
            self.sent_bodies.append(json.loads(data.decode("utf-8")))
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class _StreamResponse:
    """A canned streaming (SSE) HTTP response, no sockets involved."""

    def __init__(self, lines):
        self._lines = list(lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def __iter__(self):
        return iter(self._lines)


def make_http_error(code, body):
    import io
    return urllib.error.HTTPError(
        "http://stub", code, "error",
        {}, io.BytesIO(json.dumps(body).encode("utf-8")))


def test_models_endpoint_reports_the_served_model(server):
    result = verify_endpoint.check_models(server.base_url, API_KEY)
    assert result["ok"] is True
    assert MODEL_ID in result["models"]


def test_models_endpoint_rejects_a_bad_key(server):
    result = verify_endpoint.check_models(server.base_url, "wrong-key")
    assert result["ok"] is False
    assert "401" in result["detail"] or "unauthorized" in result["detail"].lower()


def test_models_error_detail_redacts_the_api_key():
    with MockServer(mode="echo_key_error") as running:
        result = verify_endpoint.check_models(running.base_url, API_KEY)
    assert result["ok"] is False
    assert API_KEY not in result["detail"]
    assert "***redacted***" in result["detail"]


def test_models_endpoint_rejects_a_non_json_success_response():
    with MockServer(mode="malformed_models") as running:
        result = verify_endpoint.check_models(running.base_url, API_KEY)
    assert result["ok"] is False
    assert "non-json" in result["detail"].lower()
    assert "not-json" in result["detail"]


def test_models_endpoint_reports_unreachable_host_clearly():
    result = verify_endpoint.check_models("http://127.0.0.1:1", "k")
    assert result["ok"] is False
    assert "refused" in result["detail"].lower() or "could not" in result["detail"].lower()


def test_smoke_completion_returns_text_and_measurements(server):
    result = verify_endpoint.smoke_completion(server.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is True
    assert "mock server" in result["text"].lower()
    assert result["ttft_ms"] >= 0
    assert result["completion_tokens"] == 46
    assert result["tokens_exact"] is True
    assert result["tokens_per_second"] > 0


def test_smoke_completion_marks_chunk_count_as_approximate():
    with MockServer(mode="no_usage") as running:
        result = verify_endpoint.smoke_completion(running.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is True
    assert result["tokens_exact"] is False
    assert result["completion_tokens"] == 46
    assert "counted as streamed chunks" in result["detail"]


def test_smoke_completion_reports_none_when_sample_too_short():
    """D15: a decode rate computed from a handful of tokens is noise, not a
    measurement. Below MIN_DECODE_SAMPLE_TOKENS, refuse to report a rate."""
    lines = [
        b'data: {"choices":[{"delta":{"content":"Hi"},"index":0}]}\n\n',
        b'data: {"choices":[],"usage":{"completion_tokens":5,"total_tokens":10}}\n\n',
        b'data: [DONE]\n\n',
    ]
    opener = ScriptedOpener([_StreamResponse(lines)])
    result = verify_endpoint.smoke_completion(
        "http://stub", API_KEY, MODEL_ID, opener=opener)
    assert result["tokens_per_second"] is None
    assert result["completion_tokens"] == 5
    assert "too short" in result["detail"].lower()


def test_smoke_completion_reports_a_real_rate_when_enough_tokens_are_returned():
    completion_tokens = 64
    lines = [b'data: {"choices":[{"delta":{"content":"word "},"index":0}]}\n\n'] * 3
    lines.append(
        'data: {{"choices":[],"usage":{{"completion_tokens":{},"total_tokens":80}}}}\n\n'
        .format(completion_tokens).encode("utf-8"))
    lines.append(b'data: [DONE]\n\n')
    opener = ScriptedOpener([_StreamResponse(lines)])
    result = verify_endpoint.smoke_completion(
        "http://stub", API_KEY, MODEL_ID, opener=opener)
    assert result["tokens_per_second"] is not None
    assert result["tokens_per_second"] > 0
    assert result["completion_tokens"] == completion_tokens


def test_ttft_still_reported_when_sample_too_short_for_rate():
    lines = [
        b'data: {"choices":[{"delta":{"content":"Hi"},"index":0}]}\n\n',
        b'data: {"choices":[],"usage":{"completion_tokens":3,"total_tokens":8}}\n\n',
        b'data: [DONE]\n\n',
    ]
    ticks = iter([100.0, 100.25, 100.4])  # start, first chunk, end

    def clock():
        return next(ticks)

    opener = ScriptedOpener([_StreamResponse(lines)])
    result = verify_endpoint.smoke_completion(
        "http://stub", API_KEY, MODEL_ID, opener=opener, clock=clock)
    assert result["ttft_ms"] == pytest.approx(250.0, abs=1.0)
    assert result["tokens_per_second"] is None


def test_ttft_is_measured_from_the_first_streamed_chunk(server):
    ticks = iter([100.0, 100.25, 100.9])  # start, first chunk, end

    def clock():
        return next(ticks)

    result = verify_endpoint.smoke_completion(
        server.base_url, API_KEY, MODEL_ID, clock=clock)
    assert result["ttft_ms"] == pytest.approx(250.0, abs=1.0)
    assert result["total_ms"] == pytest.approx(900.0, abs=1.0)


def test_ttft_at_zero_is_still_reported(server):
    ticks = iter([0.0, 0.0, 1.0])  # start, first chunk, end

    def clock():
        return next(ticks)

    result = verify_endpoint.smoke_completion(
        server.base_url, API_KEY, MODEL_ID, clock=clock)
    assert result["ttft_ms"] == 0.0


def test_verify_rejects_a_truncated_stream():
    with MockServer(mode="truncated_stream") as running:
        result = verify_endpoint.verify(running.base_url, API_KEY, MODEL_ID)
    completion = result["checks"][1]
    assert result["ok"] is False
    assert completion["ok"] is False
    assert "stream ended without a completion marker" in completion["detail"]


def test_probe_context_limit_reads_advertised_window_from_models_payload():
    """D14: prefer the authoritative source — /v1/models' advertised max_model_len —
    rather than asking the server to emit its entire context window as output."""
    models_body = {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "max_model_len": 32768},
    ]}
    opener = ScriptedOpener([FakeResponse(models_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=32768, opener=opener)
    assert result["ok"] is True
    assert result["status"] == "verified"
    assert result["accepted_tokens"] == 32768
    assert "32768" in result["detail"]


def test_probe_context_limit_falls_back_to_small_probe_without_advertised_window():
    models_body = {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}
    completion_body = {
        "choices": [{"message": {"role": "assistant", "content": "ready"},
                     "finish_reason": "stop"}],
    }
    opener = ScriptedOpener([FakeResponse(models_body), FakeResponse(completion_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192, opener=opener)
    assert result["ok"] is True
    assert result["status"] == "could-not-verify"
    assert result["accepted_tokens"] is None
    assert "requested 8192-token context was never exercised" in result["detail"]
    assert len(opener.sent_bodies) == 1
    assert opener.sent_bodies[0]["max_tokens"] == verify_endpoint.CONTEXT_PROBE_TOKENS

    rendered = verify_endpoint.render({
        "ok": True,
        "checks": [{"name": "context", "ok": result["ok"],
                    "status": result["status"], "detail": result["detail"]}],
        "measured": {},
        "estimate_delta": None,
    })
    context_line = next(line for line in rendered.splitlines() if "context:" in line)
    assert context_line.startswith("⚠ WARNING:")
    assert not context_line.startswith("✓")


def test_verified_context_renders_as_a_checkmark():
    rendered = verify_endpoint.render({
        "ok": True,
        "checks": [{"name": "context", "ok": True,
                    "status": "verified", "detail": "32768 tokens advertised"}],
        "measured": {},
        "estimate_delta": None,
    })
    context_line = next(line for line in rendered.splitlines() if "context:" in line)
    assert context_line.startswith("✓")


def test_unverified_context_does_not_fail_endpoint_verification(monkeypatch):
    monkeypatch.setattr(
        verify_endpoint, "check_models",
        lambda *args, **kwargs: {"ok": True, "models": [MODEL_ID], "detail": "ready"})
    monkeypatch.setattr(
        verify_endpoint, "smoke_completion",
        lambda *args, **kwargs: {
            "ok": True, "detail": "ready", "ttft_ms": 1.0,
            "tokens_per_second": 2.0, "completion_tokens": 3,
            "tokens_exact": True, "text": "ready",
        })
    monkeypatch.setattr(
        verify_endpoint, "probe_context_limit",
        lambda *args, **kwargs: {
            "ok": True, "status": "could-not-verify", "accepted_tokens": None,
            "detail": "requested context was never exercised",
        })

    result = verify_endpoint.verify(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192)

    assert result["ok"] is True
    assert result["checks"][-1]["status"] == "could-not-verify"


def test_verify_tolerates_a_context_probe_without_status(monkeypatch):
    monkeypatch.setattr(
        verify_endpoint, "check_models",
        lambda *args, **kwargs: {"ok": True, "models": [MODEL_ID], "detail": "ready"})
    monkeypatch.setattr(
        verify_endpoint, "smoke_completion",
        lambda *args, **kwargs: {
            "ok": True, "detail": "ready", "ttft_ms": 1.0,
            "tokens_per_second": 2.0, "completion_tokens": 3,
            "tokens_exact": True, "text": "ready",
        })
    monkeypatch.setattr(
        verify_endpoint, "probe_context_limit",
        lambda *args, **kwargs: {"ok": True, "detail": "context probe completed"})

    result = verify_endpoint.verify(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192)

    assert result["ok"] is True
    assert result["checks"][-1].get("status") is None


def test_probe_context_limit_never_sends_max_tokens_equal_to_the_requested_context():
    models_body = {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}
    completion_body = {"choices": [{"message": {"content": "ready"}}]}
    opener = ScriptedOpener([FakeResponse(models_body), FakeResponse(completion_body)])
    verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192, opener=opener)
    assert all(body.get("max_tokens") != 8192 for body in opener.sent_bodies)


def test_probe_context_limit_reports_a_mismatch_with_the_plans_requested_context():
    models_body = {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "max_model_len": 32768},
    ]}
    opener = ScriptedOpener([FakeResponse(models_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192, opener=opener)
    assert result["ok"] is True
    assert "8192" in result["detail"]
    assert "32768" in result["detail"]
    assert "mismatch" in result["detail"].lower()


def test_probe_context_limit_reports_no_mismatch_when_windows_agree():
    models_body = {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "max_model_len": 32768},
    ]}
    opener = ScriptedOpener([FakeResponse(models_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=32768, opener=opener)
    assert "mismatch" not in result["detail"].lower()


def test_probe_context_limit_fails_when_advertised_window_is_smaller_than_requested():
    # F1: vLLM silently reduces max_model_len when there is not enough KV-cache memory
    # for the requested window. Verification must catch this, not just narrate it.
    models_body = {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "max_model_len": 4096},
    ]}
    opener = ScriptedOpener([FakeResponse(models_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192, opener=opener)
    assert result["ok"] is False
    assert result["status"] == "failed"
    assert result["accepted_tokens"] == 4096
    assert "8192" in result["detail"]
    assert "4096" in result["detail"]
    assert "cannot serve the requested context" in result["detail"].lower()
    assert "kv-cache" in result["detail"].lower()


def test_probe_context_limit_ok_when_advertised_window_is_larger_than_requested():
    models_body = {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "max_model_len": 32768},
    ]}
    opener = ScriptedOpener([FakeResponse(models_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192, opener=opener)
    assert result["ok"] is True
    assert result["accepted_tokens"] == 32768


def test_probe_context_limit_ok_when_advertised_window_equals_requested():
    models_body = {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "max_model_len": 8192},
    ]}
    opener = ScriptedOpener([FakeResponse(models_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192, opener=opener)
    assert result["ok"] is True
    assert result["accepted_tokens"] == 8192


def test_probe_context_limit_never_echoes_requested_context_as_accepted_tokens():
    # C3 invariant: accepted_tokens must be the server's advertised number or None,
    # never an echo of requested_context — checked across all three comparison cases
    # plus the unknown-window fallback.
    for advertised, requested in ((4096, 8192), (32768, 8192), (8192, 8192)):
        models_body = {"object": "list", "data": [
            {"id": MODEL_ID, "object": "model", "max_model_len": advertised},
        ]}
        opener = ScriptedOpener([FakeResponse(models_body)])
        result = verify_endpoint.probe_context_limit(
            "http://stub", API_KEY, MODEL_ID, requested_context=requested, opener=opener)
        assert result["accepted_tokens"] == advertised
        assert result["accepted_tokens"] != requested or advertised == requested

    # unknown window: falls back to the small probe, accepted_tokens stays None
    models_body = {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}
    completion_body = {"choices": [{"message": {"content": "ready"}}]}
    opener = ScriptedOpener([FakeResponse(models_body), FakeResponse(completion_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=8192, opener=opener)
    assert result["accepted_tokens"] is None
    assert "mismatch" not in result["detail"].lower()


def test_context_probe_passes_within_the_limit(server):
    result = verify_endpoint.probe_context_limit(
        server.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is True
    assert result["accepted_tokens"] == 32768


def test_context_probe_accepts_the_advertised_boundary(server):
    result = verify_endpoint.probe_context_limit(
        server.base_url, API_KEY, MODEL_ID, requested_context=32768)
    assert result["ok"] is True
    assert result["accepted_tokens"] == 32768


def test_context_probe_rejects_a_200_error_body():
    with MockServer(mode="context_error", context_length=None) as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is False
    assert "context probe failed" in result["detail"]
    assert API_KEY not in result["detail"]


def test_context_probe_rejects_a_structurally_valid_but_empty_completion():
    with MockServer(mode="empty_context_choice", context_length=None) as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is False
    assert "no content" in result["detail"]


def test_context_probe_rejects_a_completion_with_empty_content():
    with MockServer(mode="empty_context_content", context_length=None) as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is False
    assert "no content" in result["detail"]


def test_context_probe_fallback_never_sends_the_full_requested_context():
    with MockServer(context_length=None) as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=8192)
    assert result["ok"] is True
    assert result["accepted_tokens"] is None
    post_requests = [r for r in running.httpd.received_requests if "max_tokens" in r]
    assert post_requests
    assert all(r["max_tokens"] != 8192 for r in post_requests)
    assert post_requests[-1]["max_tokens"] == verify_endpoint.CONTEXT_PROBE_TOKENS


def test_served_model_ids_are_redacted():
    with MockServer(model_ids=["served-{}".format(API_KEY)]) as running:
        result = verify_endpoint.check_models(running.base_url, API_KEY)
    assert API_KEY not in result["detail"]
    assert "***redacted***" in result["detail"]


def test_completion_text_is_redacted():
    with MockServer(mode="echo_key_stream") as running:
        result = verify_endpoint.smoke_completion(running.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is True
    assert API_KEY not in result["text"]
    assert "***redacted***" in result["text"]
    assert API_KEY not in result["detail"]


def test_verify_rejects_a_models_list_with_only_blank_ids():
    with MockServer(mode="blank_models") as running:
        result = verify_endpoint.verify(running.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is False
    assert result["checks"][0]["ok"] is False


def test_verify_rejects_a_requested_model_not_served():
    served_model = "different-model"
    with MockServer(model_ids=[served_model]) as running:
        result = verify_endpoint.verify(running.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is False
    detail = result["checks"][0]["detail"]
    assert MODEL_ID in detail
    assert served_model in detail


def test_verify_runs_all_checks_and_reports_measured_values(server):
    result = verify_endpoint.verify(server.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is True
    assert [check["name"] for check in result["checks"]] == [
        "models", "completion", "auth", "context",
    ]
    assert result["measured"]["tokens_per_second"] > 0


def test_verify_compares_measured_against_the_estimate(server):
    result = verify_endpoint.verify(
        server.base_url, API_KEY, MODEL_ID, expected={"decode_tok_s_per_stream": 55})
    delta = result["estimate_delta"]
    assert delta["estimated"] == 55
    assert delta["measured"] == result["measured"]["tokens_per_second"]
    assert "%" in delta["summary"]


def test_render_states_measured_numbers_as_fact_not_estimate(server):
    text = verify_endpoint.render(verify_endpoint.verify(server.base_url, API_KEY, MODEL_ID))
    assert "measured" in text.lower()
    assert "estimate" not in text.split("Measured")[0].lower()


def test_main_exits_nonzero_when_the_endpoint_is_dead(capsys):
    exit_code = verify_endpoint.main(
        ["--base-url", "http://127.0.0.1:1", "--api-key", "k", "--model", "m"])
    assert exit_code == 1


def test_check_models_treats_remote_disconnected_as_not_ok():
    opener = RaisingOpener(http.client.RemoteDisconnected("Remote end closed connection"
                                                            " without response"))
    result = verify_endpoint.check_models("http://127.0.0.1:9", API_KEY, opener=opener)
    assert result["ok"] is False
    assert "starting" in result["detail"].lower() or "closed" in result["detail"].lower()


def test_check_models_treats_connection_refused_as_not_ok():
    opener = RaisingOpener(ConnectionRefusedError("Connection refused"))
    result = verify_endpoint.check_models("http://127.0.0.1:9", API_KEY, opener=opener)
    assert result["ok"] is False


def test_check_models_treats_socket_timeout_as_not_ok():
    opener = RaisingOpener(socket.timeout("timed out"))
    result = verify_endpoint.check_models("http://127.0.0.1:9", API_KEY, opener=opener)
    assert result["ok"] is False


def test_smoke_completion_treats_remote_disconnected_as_not_ok():
    opener = RaisingOpener(http.client.RemoteDisconnected("Remote end closed connection"
                                                            " without response"))
    result = verify_endpoint.smoke_completion(
        "http://127.0.0.1:9", API_KEY, MODEL_ID, opener=opener)
    assert result["ok"] is False
    assert result["text"] == ""


def test_probe_context_limit_treats_remote_disconnected_as_not_ok():
    opener = RaisingOpener(http.client.RemoteDisconnected("Remote end closed connection"
                                                            " without response"))
    result = verify_endpoint.probe_context_limit(
        "http://127.0.0.1:9", API_KEY, MODEL_ID, requested_context=1024, opener=opener)
    assert result["ok"] is False
    assert result["accepted_tokens"] is None


def test_check_models_still_raises_on_tls_certificate_failure():
    opener = RaisingOpener(ssl.SSLCertVerificationError("certificate verify failed"))
    with pytest.raises(ssl.SSLCertVerificationError):
        verify_endpoint.check_models("https://127.0.0.1:9", API_KEY, opener=opener)


def test_check_models_still_reports_http_500_with_body_as_http_error():
    with MockServer(mode="echo_key_error") as running:
        result = verify_endpoint.check_models(running.base_url, API_KEY)
    assert result["ok"] is False
    assert "500" in result["detail"]


# --- D17: standalone verify must not compare against its own placeholder ---

def test_probe_context_limit_reports_no_mismatch_when_requested_context_is_none():
    models_body = {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "max_model_len": 8192},
    ]}
    opener = ScriptedOpener([FakeResponse(models_body)])
    result = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, requested_context=None, opener=opener)
    assert result["ok"] is True
    assert "mismatch" not in result["detail"].lower()
    assert "unavailable for comparison" in result["detail"].lower()


def test_requested_context_from_plan_reads_max_context(isolated_state):
    paths.write_json_atomic(
        paths.state_dir() / "deploy-plan-x.json",
        {"requirements": {"max_context": 8192}})
    row = _tracked_row(12345678, "127.0.0.1", 41234)
    assert verify_endpoint._requested_context_from_plan(row) == 8192


def test_requested_context_from_plan_returns_none_when_plan_missing(isolated_state):
    row = _tracked_row(12345678, "127.0.0.1", 41234, plan_ref="deploy-plan-missing.json")
    assert verify_endpoint._requested_context_from_plan(row) is None


def test_requested_context_from_plan_returns_none_when_field_missing(isolated_state):
    paths.write_json_atomic(
        paths.state_dir() / "deploy-plan-x.json", {"requirements": {}})
    row = _tracked_row(12345678, "127.0.0.1", 41234)
    assert verify_endpoint._requested_context_from_plan(row) is None


def test_main_instance_mode_reports_no_mismatch_when_plan_is_missing(isolated_state, capsys):
    # D17: the standalone --instance flow used to default requested_context to
    # 1024 and always report a "mismatch" against that placeholder. With no
    # plan on disk there is nothing to compare against, so it must say the
    # comparison was unavailable instead of fabricating a mismatch.
    with MockServer(context_length=8192) as running:
        host, port = running.httpd.server_address[:2]
        registry.add(_tracked_row(12345678, host, port,
                                   plan_ref="deploy-plan-does-not-exist.json"))
        exit_code = verify_endpoint.main(["--instance", "12345678"])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "mismatch" not in out.lower()
    assert "unavailable for comparison" in out.lower()


def test_main_instance_mode_reports_a_real_mismatch_against_the_plan(isolated_state, capsys):
    # F1: the server advertises a SMALLER window than the plan requested (a real
    # under-provisioned deployment, e.g. vLLM silently reduced max_model_len for
    # lack of KV-cache memory). This must fail verification, not just narrate it.
    with MockServer(context_length=4096) as running:
        host, port = running.httpd.server_address[:2]
        registry.add(_tracked_row(12345678, host, port))
        paths.write_json_atomic(
            paths.state_dir() / "deploy-plan-x.json",
            {"requirements": {"max_context": 8192}})
        exit_code = verify_endpoint.main(["--instance", "12345678"])
    out = capsys.readouterr().out
    assert exit_code == 1
    assert "8192" in out
    assert "4096" in out
    assert "cannot serve the requested context" in out.lower()
    assert "kv-cache" in out.lower()


def test_an_endpoint_that_ignores_its_key_fails_verification():
    """Sending only the right key let an open SGLang server pass every check."""
    with MockServer(mode="open") as running:
        result = verify_endpoint.verify(running.base_url, API_KEY, MODEL_ID)
    auth = result["checks"][2]
    assert result["ok"] is False
    assert [check["ok"] for check in result["checks"]] == [True, True, False, True]
    assert "OPEN" in auth["detail"]


def test_an_unclear_answer_to_the_wrong_key_is_not_reported_as_a_pass():
    for response in (make_http_error(500, {}), http.client.RemoteDisconnected("x"),
                     urllib.error.URLError("refused")):
        result = verify_endpoint.check_auth(
            "http://stub", MODEL_ID, opener=ScriptedOpener([response]))
        assert result["status"] == "could-not-verify"


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_a_reply_that_is_all_reasoning_is_a_working_endpoint(field):
    """200 tokens can all go to thinking; that was reported as a failed deployment."""
    chunk = {"choices": [{"delta": {field: "hm"}, "index": 0}]}
    lines = [("data: " + json.dumps(chunk) + "\n\n").encode("utf-8")] * 40 + [
        b'data: {"choices":[{"delta":{},"finish_reason":"length"}],'
        b'"usage":{"completion_tokens":200}}\n\n',
        b"data: [DONE]\n\n"]
    result = verify_endpoint.smoke_completion(
        "http://stub", API_KEY, MODEL_ID, opener=ScriptedOpener([_StreamResponse(lines)]))
    assert result["ok"] is True
    assert result["ttft_ms"] is not None
    assert "reasoning" in result["detail"]

    probe = {"choices": [{"message": {"content": "\n\n", field: "hm"}}]}
    context = verify_endpoint.probe_context_limit(
        "http://stub", API_KEY, MODEL_ID, 1024,
        opener=ScriptedOpener([FakeResponse({"data": [{"id": MODEL_ID}]}),
                               FakeResponse(probe)]))
    assert context["ok"] is True
