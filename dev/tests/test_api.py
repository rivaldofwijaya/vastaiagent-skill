import io
import json
import ssl
import urllib.error

import pytest

from fixtures import load
from vastlib import api


class FakeOpener:
    """Stands in for urllib's opener. Records requests, replays canned responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        payload = json.dumps(item).encode("utf-8")
        return io.BytesIO(payload)


def client(responses):
    return api.VastClient("KEY", opener=FakeOpener(responses))


def test_current_user_sends_bearer_token():
    opener = FakeOpener([{"id": 7, "balance": 25.0, "email": "a@b.c"}])
    result = api.VastClient("KEY", opener=opener).current_user()
    assert result["balance"] == 25.0
    request = opener.requests[0]
    assert request.get_full_url().endswith("/api/v0/users/current")
    assert request.get_header("Authorization") == "Bearer KEY"


def test_create_instance_returns_new_contract_not_id():
    opener = FakeOpener([load("instance_create.json")])
    instance_id = api.VastClient("KEY", opener=opener).create_instance(111, {"image": "x"})
    assert instance_id == 12345678
    assert opener.requests[0].get_method() == "PUT"


def test_create_instance_rejects_response_without_new_contract():
    opener = FakeOpener([{"success": True, "id": 999}])
    with pytest.raises(api.ApiError) as excinfo:
        api.VastClient("KEY", opener=opener).create_instance(111, {"image": "x"})
    assert "new_contract" in str(excinfo.value)


def test_external_port_reads_host_port_mapping():
    instance = load("instances_list.json")["instances"][0]
    assert api.external_port(instance, 8000) == 41234


def test_external_port_returns_none_when_unmapped():
    assert api.external_port({"ports": {}}, 8000) is None
    assert api.external_port({}, 8000) is None


@pytest.mark.parametrize("payload", [{}, {"instances": {}}])
def test_list_instances_rejects_unusable_listing_shapes(payload):
    with pytest.raises(api.ApiError):
        api.VastClient("KEY", opener=FakeOpener([payload])).list_instances()


def test_list_instances_accepts_an_explicit_empty_list():
    assert api.VastClient("KEY", opener=FakeOpener([{"instances": []}])).list_instances() == []


def test_search_offers_unwraps_offers_key():
    opener = FakeOpener([load("offers_search.json")])
    offers = api.VastClient("KEY", opener=opener).search_offers({"gpu_ram": {"gte": 24000}})
    assert [offer["id"] for offer in offers] == [111, 222]


def test_search_offers_uses_the_search_asks_endpoint():
    opener = FakeOpener([load("offers_search.json")])
    api.VastClient("KEY", opener=opener).search_offers({"gpu_ram": {"gte": 24000}})
    request = opener.requests[0]
    assert request.get_full_url().endswith("/api/v0/search/asks/")
    assert request.get_method() == "PUT"


def test_auth_error_raised_on_401():
    error = urllib.error.HTTPError(
        "https://console.vast.ai/api/v0/users/current", 401, "Unauthorized", {},
        io.BytesIO(b'{"error": "invalid api key"}'),
    )
    with pytest.raises(api.AuthError):
        client([error]).current_user()


def test_api_error_redacts_api_key_in_response_body():
    secret = "SECRET-API-KEY-123456"
    error = urllib.error.HTTPError(
        "https://console.vast.ai/api/v0/asks/111/", 422, "Unprocessable", {},
        io.BytesIO(
            ('{"error": "offer no longer rentable", "key": "' + secret + '"}').encode("utf-8")
        ),
    )
    with pytest.raises(api.ApiError) as excinfo:
        api.VastClient(secret, opener=FakeOpener([error])).create_instance(111, {"image": "x"})
    assert "offer no longer rentable" in str(excinfo.value)
    assert secret not in str(excinfo.value)


def test_tls_failure_reports_remediation_and_never_downgrades():
    error = urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer"))
    with pytest.raises(api.TlsError) as excinfo:
        client([error]).current_user()
    message = str(excinfo.value)
    assert "certificate" in message.lower()
    assert "Install Certificates.command" in message or "certifi" in message


def test_build_offer_query_from_plan():
    plan = {"gpu": {"min_vram_gb": 24, "tensor_parallel": 1}, "disk_gb": 40}
    query = api.build_offer_query(plan)
    assert query["gpu_ram"] == {"gte": 24 * 1024}
    assert query["num_gpus"] == {"eq": 1}
    assert query["disk_space"] == {"gte": 40}
    assert query["direct_port_count"] == {"gte": 2}
    assert query["reliability2"] == {"gt": 0.98}
    assert query["rentable"] == {"eq": True}
    assert query["verified"] == {"eq": True}
    assert query["inet_down"] == {"gte": 200}
    assert query["type"] == "on-demand"


def test_build_offer_query_honors_interruptible():
    plan = {"gpu": {"min_vram_gb": 24, "tensor_parallel": 1}, "disk_gb": 40,
            "requirements": {"interruptible": True}}
    assert api.build_offer_query(plan)["type"] == "bid"


def test_offer_query_sends_type_as_a_bare_string():
    # The real vast.ai search API rejects `type` wrapped in an operator dict
    # (HTTP 400: "q.type: Input should be ..."), unlike every other field here.
    plan = {"gpu": {"min_vram_gb": 24, "tensor_parallel": 1}, "disk_gb": 40}
    assert isinstance(api.build_offer_query(plan)["type"], str)


def test_relaxations_are_ordered_and_change_the_plan():
    plan = {"model": "m", "quantization": "bf16", "disk_gb": 40,
            "memory": {"weights_gb": 16.0, "kv_cache_gb": 16.0,
                        "overhead_gb": 4.0, "total_required_gb": 36.0},
            "gpu": {"min_vram_gb": 48, "tensor_parallel": 1},
            "requirements": {"max_context": 32768, "concurrency": 8}}
    options = api.relaxations(plan)
    names = [option["name"] for option in options]
    assert names[:3] == ["halve_context", "quantize_fp8", "interruptible"]
    assert options[0]["plan"]["requirements"]["max_context"] == 16384
    assert options[1]["plan"]["quantization"] == "fp8"
    assert options[2]["plan"]["requirements"]["interruptible"] is True
    assert plan["requirements"]["max_context"] == 32768  # original untouched


def test_relaxations_tolerate_a_partial_memory_block():
    plan = {"model": "m", "quantization": "bf16", "disk_gb": 40,
            "memory": {"weights_gb": 16.06},
            "gpu": {"min_vram_gb": 48, "tensor_parallel": 1},
            "requirements": {"max_context": 32768, "concurrency": 8}}
    original_min_vram = plan["gpu"]["min_vram_gb"]

    options = api.relaxations(plan)

    assert options
    assert all(option["plan"]["gpu"]["min_vram_gb"] == original_min_vram
               for option in options)


def test_relaxations_tolerate_a_non_numeric_memory_value():
    plan = {"model": "m", "quantization": "bf16", "disk_gb": 40,
            "memory": {"weights_gb": 16.06, "kv_cache_gb": "16.0",
                        "overhead_gb": 4.0},
            "gpu": {"min_vram_gb": 48, "tensor_parallel": 1},
            "requirements": {"max_context": 32768, "concurrency": 8}}
    original_min_vram = plan["gpu"]["min_vram_gb"]

    options = api.relaxations(plan)

    assert options
    assert all(option["plan"]["gpu"]["min_vram_gb"] == original_min_vram
               for option in options)


def test_halve_context_relaxation_actually_lowers_the_vram_requirement():
    plan = {"model": "m", "quantization": "bf16", "disk_gb": 40,
            "memory": {"weights_gb": 16.0, "kv_cache_gb": 16.0,
                        "overhead_gb": 4.0, "total_required_gb": 36.0},
            "gpu": {"min_vram_gb": 48, "tensor_parallel": 1},
            "requirements": {"max_context": 32768, "concurrency": 8}}
    strict_query = api.build_offer_query(plan)
    relaxed = next(option for option in api.relaxations(plan)
                    if option["name"] == "halve_context")["plan"]

    assert relaxed["gpu"]["min_vram_gb"] < plan["gpu"]["min_vram_gb"]
    assert api.build_offer_query(relaxed)["gpu_ram"]["gte"] < strict_query["gpu_ram"]["gte"]


def test_quantize_relaxation_actually_lowers_the_vram_requirement():
    plan = {"model": "m", "quantization": "bf16", "disk_gb": 40,
            "memory": {"weights_gb": 16.0, "kv_cache_gb": 16.0,
                        "overhead_gb": 4.0, "total_required_gb": 36.0},
            "gpu": {"min_vram_gb": 48, "tensor_parallel": 1},
            "requirements": {"max_context": 32768, "concurrency": 8}}
    strict_query = api.build_offer_query(plan)
    relaxed = next(option for option in api.relaxations(plan)
                    if option["name"] == "quantize_fp8")["plan"]

    assert relaxed["gpu"]["min_vram_gb"] < plan["gpu"]["min_vram_gb"]
    assert api.build_offer_query(relaxed)["gpu_ram"]["gte"] < strict_query["gpu_ram"]["gte"]


def test_relaxations_omit_quantize_when_already_fp8():
    plan = {"model": "m", "quantization": "fp8", "disk_gb": 40,
            "memory": {"weights_gb": 8.0, "kv_cache_gb": 16.0,
                        "overhead_gb": 4.0, "total_required_gb": 28.0},
            "gpu": {"min_vram_gb": 48, "tensor_parallel": 1},
            "requirements": {"max_context": 32768, "concurrency": 8}}

    assert "quantize_fp8" not in [option["name"] for option in api.relaxations(plan)]


def test_load_api_key_prefers_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("VASTAI_API_KEY", "from-env")
    assert api.load_api_key() == "from-env"


def test_load_api_key_falls_back_to_vast_api_key_file(monkeypatch, tmp_path):
    monkeypatch.delenv("VASTAI_API_KEY", raising=False)
    (tmp_path / ".vast_api_key").write_text("from-file\n", encoding="utf-8")
    monkeypatch.setattr(api.Path, "home", classmethod(lambda cls: tmp_path))
    assert api.load_api_key() == "from-file"


def test_load_api_key_returns_none_when_absent(monkeypatch, tmp_path):
    monkeypatch.delenv("VASTAI_API_KEY", raising=False)
    monkeypatch.setattr(api.Path, "home", classmethod(lambda cls: tmp_path))
    assert api.load_api_key() is None


def _log_url_error(status, reason="Not ready"):
    return urllib.error.HTTPError(
        "https://bucket.example/logs/xyz", status, reason, {}, io.BytesIO(b""))


def test_instance_logs_retries_on_403_then_succeeds(monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)
    opener = FakeOpener([
        {"result_url": "https://bucket.example/logs/xyz"},
        _log_url_error(403),
        "container started and listening on 8000",
    ])
    result = api.VastClient("KEY", opener=opener).instance_logs(999)
    assert "container started" in result
    # one PUT to request_logs, then two GET attempts against result_url
    assert len(opener.requests) == 3


def test_instance_logs_retries_on_404_then_succeeds(monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)
    opener = FakeOpener([
        {"result_url": "https://bucket.example/logs/xyz"},
        _log_url_error(404),
        "container started and listening on 8000",
    ])
    result = api.VastClient("KEY", opener=opener).instance_logs(999)
    assert "container started" in result
    assert len(opener.requests) == 3


def test_instance_logs_raises_after_bound_with_honest_not_yet_published_message(monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)
    responses = [{"result_url": "https://bucket.example/logs/xyz"}]
    responses += [_log_url_error(403) for _ in range(api.LOG_FETCH_MAX_ATTEMPTS)]
    opener = FakeOpener(responses)
    with pytest.raises(api.ApiError) as excinfo:
        api.VastClient("KEY", opener=opener).instance_logs(999)
    message = str(excinfo.value).lower()
    assert "not been published yet" in message or "had not been published" in message
    assert "forbidden" not in message
    assert "status.py logs" in str(excinfo.value)
    # exactly the bounded number of GET attempts were made, not unbounded retries
    assert len(opener.requests) == 1 + api.LOG_FETCH_MAX_ATTEMPTS


def test_instance_logs_does_not_retry_a_genuine_http_error(monkeypatch):
    slept = []
    monkeypatch.setattr(api.time, "sleep", lambda seconds: slept.append(seconds))
    opener = FakeOpener([
        {"result_url": "https://bucket.example/logs/xyz"},
        _log_url_error(500, "Internal Server Error"),
    ])
    with pytest.raises(api.ApiError) as excinfo:
        api.VastClient("KEY", opener=opener).instance_logs(999)
    assert "500" in str(excinfo.value)
    assert slept == []
    # exactly one GET attempt: 500 is a real failure, not "not ready yet"
    assert len(opener.requests) == 2


def test_instance_logs_accepts_a_one_shot_attempt_budget(monkeypatch):
    """The deploy poll loop cannot afford the default ~30s of backoff every probe."""
    slept = []
    monkeypatch.setattr(api.time, "sleep", lambda seconds: slept.append(seconds))
    opener = FakeOpener([
        {"result_url": "https://bucket.example/logs/xyz"},
        _log_url_error(403),
    ])
    with pytest.raises(api.ApiError):
        api.VastClient("KEY", opener=opener).instance_logs(999, max_attempts=1)
    assert slept == []
    # one PUT, exactly one GET: no retry, no backoff
    assert len(opener.requests) == 2


def test_instance_logs_default_budget_is_unchanged(monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)
    responses = [{"result_url": "https://bucket.example/logs/xyz"}]
    responses += [_log_url_error(403) for _ in range(api.LOG_FETCH_MAX_ATTEMPTS)]
    opener = FakeOpener(responses)
    with pytest.raises(api.ApiError):
        api.VastClient("KEY", opener=opener).instance_logs(999)
    assert len(opener.requests) == 1 + api.LOG_FETCH_MAX_ATTEMPTS


def test_list_ssh_keys_gets_the_ssh_endpoint():
    opener = FakeOpener([{"ssh_keys": [{"id": 1, "public_key": "ssh-ed25519 AAAA x@y"}]}])
    result = api.VastClient("KEY", opener=opener).list_ssh_keys()
    assert result["ssh_keys"][0]["id"] == 1
    request = opener.requests[0]
    assert request.get_method() == "GET"
    assert request.get_full_url().endswith("/api/v0/ssh/")


def test_attach_ssh_key_posts_the_key():
    opener = FakeOpener([{"success": True}])
    api.VastClient("KEY", opener=opener).attach_ssh_key("ssh-ed25519 AAAA x@y")
    request = opener.requests[0]
    assert request.get_method() == "POST"
    assert request.get_full_url().endswith("/api/v0/ssh/")
    assert json.loads(request.data.decode("utf-8")) == {"ssh_key": "ssh-ed25519 AAAA x@y"}


def _http_error(status, path="/api/v0/users/current", headers=None):
    return urllib.error.HTTPError(
        "https://console.vast.ai" + path, status, "Error", headers or {},
        io.BytesIO(b'{"error": "rate limited"}'),
    )


def test_rate_limited_get_is_retried_until_it_succeeds():
    opener = FakeOpener([_http_error(429), {"id": 7}])
    slept = []
    result = api.VastClient("KEY", opener=opener, sleeper=slept.append).current_user()
    assert result == {"id": 7}
    assert len(opener.requests) == 2
    assert slept == [api.RETRY_BACKOFF_SECONDS]


def test_rate_limit_retry_honors_a_retry_after_header():
    opener = FakeOpener([_http_error(429, headers={"Retry-After": "5"}), {"id": 7}])
    slept = []
    api.VastClient("KEY", opener=opener, sleeper=slept.append).current_user()
    assert slept == [5.0]


def test_rate_limit_retry_caps_an_absurd_retry_after():
    opener = FakeOpener([_http_error(429, headers={"Retry-After": "9000"}), {"id": 7}])
    slept = []
    api.VastClient("KEY", opener=opener, sleeper=slept.append).current_user()
    assert slept == [api.RETRY_AFTER_CAP_SECONDS]


def test_rate_limit_retry_is_bounded_and_surfaces_the_original_error():
    opener = FakeOpener([_http_error(429) for _ in range(api.RETRY_MAX_ATTEMPTS)])
    with pytest.raises(api.ApiError) as excinfo:
        api.VastClient("KEY", opener=opener, sleeper=lambda _s: None).current_user()
    assert excinfo.value.status == 429
    assert len(opener.requests) == api.RETRY_MAX_ATTEMPTS


def test_rate_limited_create_is_retried_because_a_429_was_never_served():
    opener = FakeOpener([_http_error(429, path="/api/v0/asks/111/"),
                         load("instance_create.json")])
    instance_id = api.VastClient(
        "KEY", opener=opener, sleeper=lambda _s: None).create_instance(111, {"image": "x"})
    assert instance_id
    assert len(opener.requests) == 2


def test_server_error_on_create_is_never_retried():
    """A 5xx may have been accepted server-side; retrying could double-bill."""
    opener = FakeOpener([_http_error(503, path="/api/v0/asks/111/"),
                         load("instance_create.json")])
    with pytest.raises(api.ApiError) as excinfo:
        api.VastClient(
            "KEY", opener=opener, sleeper=lambda _s: None).create_instance(111, {"image": "x"})
    assert excinfo.value.status == 503
    assert len(opener.requests) == 1


def test_server_error_on_a_read_is_retried():
    opener = FakeOpener([_http_error(502), {"id": 7}])
    result = api.VastClient("KEY", opener=opener, sleeper=lambda _s: None).current_user()
    assert result == {"id": 7}


def test_a_relaxed_floor_does_not_exclude_a_real_24_gib_card():
    """23 GB over 0.90 of a card is 23.8 GiB. Reading GB as GiB and rounding up to a whole
    one made it 26, which no 24 GiB card can offer."""
    plan = {"model": "m", "quantization": "bf16", "stack": "vllm", "disk_gb": 40,
            "memory": {"weights_gb": 32.0, "kv_cache_gb": 3.0, "overhead_gb": 3.0,
                       "recurrent_state_gb": 1.0},
            "gpu": {"min_vram_gb": 47.988, "tensor_parallel": 1},
            "requirements": {"max_context": 32768, "concurrency": 8}}
    relaxed = next(option for option in api.relaxations(plan)
                   if option["name"] == "quantize_fp8")["plan"]
    assert relaxed["memory"]["total_required_gb"] == pytest.approx(23.0)
    assert api.build_offer_query(relaxed)["gpu_ram"]["gte"] <= 24564


@pytest.mark.parametrize("extra", [{"stack": "llamacpp"},
                                   {"checkpoint_quant_method": "mxfp4"}])
def test_fp8_is_not_offered_where_the_server_cannot_apply_it(extra):
    plan = dict({"model": "m", "quantization": "bf16", "gpu": {}, "requirements": {}},
                **extra)
    assert "quantize_fp8" not in [option["name"] for option in api.relaxations(plan)]
