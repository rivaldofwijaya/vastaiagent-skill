import pytest

import verify_endpoint
from mock_server import API_KEY, MODEL_ID, MockServer


@pytest.fixture
def server():
    with MockServer() as running:
        yield running


def test_models_endpoint_reports_the_served_model(server):
    result = verify_endpoint.check_models(server.base_url, API_KEY)
    assert result["ok"] is True
    assert MODEL_ID in result["models"]


def test_models_endpoint_rejects_a_bad_key(server):
    result = verify_endpoint.check_models(server.base_url, "wrong-key")
    assert result["ok"] is False
    assert "401" in result["detail"] or "unauthorized" in result["detail"].lower()


def test_models_endpoint_reports_unreachable_host_clearly():
    result = verify_endpoint.check_models("http://127.0.0.1:1", "k")
    assert result["ok"] is False
    assert "refused" in result["detail"].lower() or "could not" in result["detail"].lower()


def test_smoke_completion_returns_text_and_measurements(server):
    result = verify_endpoint.smoke_completion(server.base_url, API_KEY, MODEL_ID)
    assert result["ok"] is True
    assert "mock server" in result["text"].lower()
    assert result["ttft_ms"] >= 0
    assert result["completion_tokens"] >= 5
    assert result["tokens_per_second"] > 0


def test_ttft_is_measured_from_the_first_streamed_chunk(server):
    ticks = iter([100.0, 100.25, 100.9])  # start, first chunk, end

    def clock():
        return next(ticks)

    result = verify_endpoint.smoke_completion(
        server.base_url, API_KEY, MODEL_ID, clock=clock)
    assert result["ttft_ms"] == pytest.approx(250.0, abs=1.0)
    assert result["total_ms"] == pytest.approx(900.0, abs=1.0)


def test_context_probe_reports_the_servers_own_limit(server):
    result = verify_endpoint.probe_context_limit(
        server.base_url, API_KEY, MODEL_ID, requested_context=200000)
    assert result["ok"] is False
    assert "32768" in result["detail"]


def test_context_probe_passes_within_the_limit(server):
    result = verify_endpoint.probe_context_limit(
        server.base_url, API_KEY, MODEL_ID, requested_context=1024)
    assert result["ok"] is True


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
