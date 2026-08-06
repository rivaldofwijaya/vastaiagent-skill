import http.client
import socket
import ssl

import pytest

import verify_endpoint
from mock_server import API_KEY, MODEL_ID, MockServer


@pytest.fixture
def server():
    with MockServer() as running:
        yield running


class RaisingOpener:
    """A fake opener whose .open() raises a pre-set exception, no sockets involved."""

    def __init__(self, exc):
        self._exc = exc

    def open(self, request, timeout=None):
        raise self._exc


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
    assert result["completion_tokens"] == 6
    assert result["tokens_exact"] is True
    assert result["tokens_per_second"] > 0


def test_smoke_completion_marks_chunk_count_as_approximate():
    with MockServer(mode="no_usage") as running:
        result = verify_endpoint.smoke_completion(running.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is True
    assert result["tokens_exact"] is False
    assert result["completion_tokens"] == 6
    assert "counted as streamed chunks" in result["detail"]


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


def test_context_probe_reports_the_servers_own_limit(server):
    result = verify_endpoint.probe_context_limit(
        server.base_url, API_KEY, MODEL_ID, requested_context=200000)
    assert result["ok"] is False
    assert "32768" in result["detail"]


def test_context_probe_passes_within_the_limit(server):
    result = verify_endpoint.probe_context_limit(
        server.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is True


def test_context_probe_accepts_the_advertised_boundary(server):
    result = verify_endpoint.probe_context_limit(
        server.base_url, API_KEY, MODEL_ID, requested_context=32768)
    assert result["ok"] is True


def test_context_probe_rejects_a_200_error_body():
    with MockServer(mode="context_error") as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is False
    assert "context probe failed" in result["detail"]
    assert API_KEY not in result["detail"]


def test_context_probe_rejects_a_structurally_valid_but_empty_completion():
    with MockServer(mode="empty_context_choice") as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is False
    assert "no content" in result["detail"]


def test_context_probe_rejects_a_completion_with_empty_content():
    with MockServer(mode="empty_context_content") as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is False
    assert "no content" in result["detail"]


def test_context_probe_reports_server_usage_when_present():
    with MockServer(mode="context_usage") as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is True
    assert result["accepted_tokens"] == 7
    assert "server reported" in result["detail"]


def test_context_probe_does_not_claim_a_limit_without_usage():
    with MockServer(mode="context_no_usage") as running:
        result = verify_endpoint.probe_context_limit(
            running.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is True
    assert result["accepted_tokens"] is None
    assert "did not reject" in result["detail"]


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
        "models", "completion", "context",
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
