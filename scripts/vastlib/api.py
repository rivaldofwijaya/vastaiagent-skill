"""vast.ai REST client built on urllib only.

The official CLI is deliberately not used: it is a pip-installed binary that must
be on PATH (fragile on Windows) and its output format drifts between versions.
Every operation the bundle needs has a REST equivalent here.

urllib honors HTTP_PROXY / HTTPS_PROXY automatically, which matters on corporate
networks. TLS verification is never disabled (spec section 4 rule 10).
"""

import json
import math
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from vastlib import sizing, stacks
from vastlib.redaction import redact

DEFAULT_BASE_URL = "https://console.vast.ai"
API_KEY_ENV = "VASTAI_API_KEY"
API_KEY_FILE = ".vast_api_key"
DEFAULT_TIMEOUT = 60

# vast.ai's request_logs endpoint triggers an ASYNCHRONOUS upload of the container
# log to a presigned result_url; fetching it immediately races the upload. The
# object store returns 403 (not 404 - listing is denied) for an object that has
# not been written yet, so 403 and 404 both mean "not ready", not "forbidden".
# Bounded to keep an interactive CLI responsive: ~6 attempts with 1s growing to
# 6s backoff sums to a little under 30s total wait.
LOG_FETCH_MAX_ATTEMPTS = 6
LOG_FETCH_BACKOFF_SECONDS = 1.0

# vast.ai rate-limits bursts of API calls with HTTP 429. A 429 was never served,
# so retrying it cannot duplicate work - that holds for the instance-create PUT
# too. A 5xx is different: the request may have been accepted before the server
# failed to answer, so only GET (idempotent, never billing) is retried on 5xx.
# ~4 attempts with 1s growing to 3s backoff keeps an interactive CLI responsive.
RETRY_MAX_ATTEMPTS = 4
RETRY_BACKOFF_SECONDS = 1.0
RETRY_AFTER_CAP_SECONDS = 30.0


class ApiError(Exception):
    def __init__(self, message, status=None, body=""):
        super().__init__(message)
        self.status = status
        self.body = body


class AuthError(ApiError):
    pass


class TlsError(ApiError):
    pass


def tls_remediation():
    if sys.platform == "darwin":
        return (
            "TLS certificate verification failed and this interpreter has no usable CA "
            "bundle. Run the certificate installer that ships with your Python: "
            '"/Applications/Python 3.x/Install Certificates.command" '
            "(replace 3.x with your version). The connection was NOT downgraded."
        )
    return (
        "TLS certificate verification failed and this interpreter has no usable CA "
        "bundle. Install or repair your system CA certificates (Debian/Ubuntu: "
        "`sudo apt-get install --reinstall ca-certificates`; Windows: run Windows Update, "
        "or set SSL_CERT_FILE to a valid bundle). The connection was NOT downgraded."
    )


def load_api_key():
    """Return the vast.ai API key from the environment or the official CLI's key file."""
    import os

    from_env = os.environ.get(API_KEY_ENV)
    if from_env and from_env.strip():
        return from_env.strip()
    key_file = Path.home() / API_KEY_FILE
    if key_file.is_file():
        content = key_file.read_text(encoding="utf-8").strip()
        if content:
            return content
    return None


def external_port(instance, container_port=8000):
    """Read the host port vast.ai mapped to `container_port`, or None."""
    ports = (instance or {}).get("ports") or {}
    mappings = ports.get("{}/tcp".format(container_port)) or []
    if not mappings:
        return None
    host_port = mappings[0].get("HostPort")
    return int(host_port) if host_port else None


def build_offer_query(plan):
    """Translate a deploy plan into a vast.ai search-offers query."""
    gpu = plan.get("gpu", {})
    requirements = plan.get("requirements", {})
    # Fractional GiB: a real 24 GiB card reports 24564 MiB and a real 80 GiB one 81559.
    min_vram_mb = int(float(gpu.get("min_vram_gb", 24)) * 1024)
    offer_type = "bid" if requirements.get("interruptible") else "on-demand"
    return {
        "gpu_ram": {"gte": min_vram_mb},
        "num_gpus": {"eq": int(gpu.get("tensor_parallel", 1))},
        "disk_space": {"gte": int(plan.get("disk_gb", 40))},
        "direct_port_count": {"gte": 2},
        "reliability2": {"gt": 0.98},
        "inet_down": {"gte": 200},
        "rentable": {"eq": True},
        "verified": {"eq": True},
        # `type` is the one field the vast.ai search API takes as a bare string,
        # not an operator dict ({"eq": ...} is rejected with HTTP 400). Do not
        # "normalise" this back into a dict form to match the other fields.
        "type": offer_type,
    }


def _has_complete_numeric_memory(memory):
    return isinstance(memory, dict) and all(
        field in memory
        and isinstance(memory[field], (int, float))
        and not isinstance(memory[field], bool)
        for field in ("weights_gb", "kv_cache_gb", "overhead_gb")
    )


# This value is a requirement floor for a search, deliberately not the selected-card
# size that size_model records; the two must not be reconciled.
def _recompute_memory_requirement(plan):
    """Recompute display memory and the per-GPU VRAM floor for a relaxed plan."""
    memory = plan.get("memory")
    if not _has_complete_numeric_memory(memory):
        return
    memory["total_required_gb"] = round(sum(
        memory[field] for field in ("weights_gb", "kv_cache_gb", "overhead_gb")
    ) + (memory.get("recurrent_state_gb") or 0), 2)
    tensor_parallel = int(plan.get("gpu", {}).get("tensor_parallel", 1))
    # GB (10^9) to GiB, and not rounded up to a whole one: a floor of 24 would exclude
    # every card sold as 24 GiB that reports slightly less.
    required_gib = sizing.gib(memory["total_required_gb"] * sizing.BYTES_PER_GB)
    usable = stacks.memory_fraction(plan.get("stack", "vllm")) * tensor_parallel
    plan.setdefault("gpu", {})["min_vram_gb"] = math.ceil(
        required_gib / usable * 1000) / 1000


def relaxations(plan):
    """Ordered fallbacks to offer when no offer matches, cheapest change first."""
    import copy

    options = []

    halved = copy.deepcopy(plan)
    current_context = int(halved.get("requirements", {}).get("max_context", 8192))
    new_context = max(2048, current_context // 2)
    halved.setdefault("requirements", {})["max_context"] = new_context
    halved_memory = halved.get("memory")
    if _has_complete_numeric_memory(halved_memory) and current_context:
        halved_memory["kv_cache_gb"] = round(
            halved_memory["kv_cache_gb"] * new_context / current_context, 2
        )
        _recompute_memory_requirement(halved)
    options.append({
        "name": "halve_context",
        "description": "Halve max context to {} tokens, shrinking the KV cache".format(
            halved["requirements"]["max_context"]
        ),
        "plan": halved,
    })

    old_quant = plan.get("quantization", "bf16")
    fp8_bytes_per_param = sizing.BYTES_PER_PARAM["fp8"]
    old_bytes_per_param = sizing.BYTES_PER_PARAM.get(old_quant)
    # llama.cpp has no fp8, and a pre-quantized checkpoint is served as published.
    can_quantize = (plan.get("stack", "vllm") != "llamacpp"
                    and not plan.get("checkpoint_quant_method"))
    if (can_quantize and old_bytes_per_param is not None
            and old_bytes_per_param > fp8_bytes_per_param):
        quantized = copy.deepcopy(plan)
        quantized["quantization"] = "fp8"
        quantized_memory = quantized.get("memory")
        if _has_complete_numeric_memory(quantized_memory):
            quantized_memory["weights_gb"] = round(
                quantized_memory["weights_gb"]
                * fp8_bytes_per_param / old_bytes_per_param,
                2,
            )
            _recompute_memory_requirement(quantized)
        options.append({
            "name": "quantize_fp8",
            "description": "Serve at fp8 instead of {}, roughly halving weight memory".format(
                old_quant
            ),
            "plan": quantized,
        })

    interruptible = copy.deepcopy(plan)
    interruptible.setdefault("requirements", {})["interruptible"] = True
    options.append({
        "name": "interruptible",
        "description": "Allow interruptible (bid) instances - cheaper, can be stopped "
                       "at any time by a higher bid",
        "plan": interruptible,
    })

    return options


class _Retryable(Exception):
    """Internal signal: this HTTP failure is safe to send again."""

    def __init__(self, error, retry_after):
        super().__init__(str(error))
        self.error = error
        self.retry_after = retry_after


def _retry_after_seconds(exc):
    """Read a Retry-After header, in seconds, when the server sent a usable one."""
    headers = getattr(exc, "headers", None)
    raw = headers.get("Retry-After") if headers else None
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, RETRY_AFTER_CAP_SECONDS)


class VastClient:
    def __init__(self, api_key, base_url=DEFAULT_BASE_URL, opener=None, timeout=DEFAULT_TIMEOUT,
                 sleeper=None):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._sleeper = sleeper or time.sleep
        self._opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler(),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )

    def _request(self, method, path, params=None, body=None):
        url = self.base_url + path
        if params:
            url = url + "?" + urllib.parse.urlencode(params)
        data = None
        headers = {
            "Authorization": "Bearer {}".format(self.api_key),
            "Accept": "application/json",
        }
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._attempt(request, method, path)
            except _Retryable as exc:
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise exc.error
                delay = exc.retry_after
                if delay is None:
                    delay = RETRY_BACKOFF_SECONDS * attempt
                self._sleeper(delay)

    def _attempt(self, request, method, path):
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            safe_detail = redact(detail, self.api_key)
            message = "{} {} -> HTTP {}: {}".format(
                method, path, exc.code, safe_detail.strip())
            if exc.code in (401, 403):
                raise AuthError(message, status=exc.code, body=safe_detail)
            error = ApiError(message, status=exc.code, body=safe_detail)
            if exc.code == 429:
                raise _Retryable(error, _retry_after_seconds(exc))
            if exc.code >= 500 and method == "GET":
                raise _Retryable(error, None)
            raise error
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, ssl.SSLError):
                raise TlsError(
                    tls_remediation(), body=redact(str(reason), self.api_key))
            raise ApiError("{} {} -> connection failed: {}".format(
                method, path, redact(reason, self.api_key)))
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except ValueError:
            raise ApiError("{} {} -> response was not JSON: {}".format(
                method, path, redact(raw, self.api_key)[:400]))

    def current_user(self):
        return self._request("GET", "/api/v0/users/current")

    def search_offers(self, query, order="dph_total", limit=20):
        body = dict(query)
        body["order"] = [[order, "asc"]]
        body["limit"] = limit
        payload = self._request("PUT", "/api/v0/search/asks/", body={"q": body})
        return payload.get("offers", [])

    def create_instance(self, offer_id, body):
        payload = self._request("PUT", "/api/v0/asks/{}/".format(offer_id), body=body)
        instance_id = payload.get("new_contract")
        if instance_id is None:
            raise ApiError(
                "instance creation response had no `new_contract` field (the instance id "
                "is returned as `new_contract`, not `id`): {}".format(
                    redact(json.dumps(payload), self.api_key)[:400])
            )
        return int(instance_id)

    def list_instances(self):
        payload = self._request("GET", "/api/v0/instances", params={"owner": "me"})
        if not isinstance(payload, dict) or "instances" not in payload:
            raise ApiError(
                "instances listing response had no `instances` field: {}".format(
                    redact(json.dumps(payload), self.api_key)[:400])
            )
        instances = payload["instances"]
        if not isinstance(instances, list):
            raise ApiError(
                "instances listing response had a non-list `instances` field: {}".format(
                    redact(json.dumps(payload), self.api_key)[:400])
            )
        return instances

    def get_instance(self, instance_id):
        for instance in self.list_instances():
            if int(instance.get("id", -1)) == int(instance_id):
                return instance
        return None

    def list_ssh_keys(self):
        return self._request("GET", "/api/v0/ssh/")

    def attach_ssh_key(self, public_key):
        return self._request("POST", "/api/v0/ssh/", body={"ssh_key": public_key})

    def instance_logs(self, instance_id, max_attempts=LOG_FETCH_MAX_ATTEMPTS):
        """Fetch the container log tail.

        `max_attempts` bounds the retries against the asynchronously published
        result_url. A polling caller passes 1: for it, "not published yet" is the
        normal early case and burning ~30s of backoff would stall the loop.
        """
        payload = self._request(
            "PUT", "/api/v0/instances/request_logs/{}/".format(instance_id), body={"tail": "200"}
        )
        url = payload.get("result_url")
        if not url:
            return json.dumps(payload)

        limit = max(1, int(max_attempts))
        attempts = 0
        while True:
            attempts += 1
            request = urllib.request.Request(url, method="GET")
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    return response.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                # NOTE: a genuine 403 permissions error on this GET is indistinguishable
                # from "log not yet published" (vast.ai also returns 403, not 404, for a
                # not-yet-present object). We deliberately treat both the same and retry:
                # a real permissions failure will burn the whole retry budget before
                # being reported as the async-publish message below. This is a known
                # trade-off, not an oversight — a permissions failure is rare and the
                # message it produces (below) is still actionable, just misleadingly
                # worded in that case.
                if exc.code in (403, 404) and attempts < limit:
                    time.sleep(LOG_FETCH_BACKOFF_SECONDS * attempts)
                    continue
                if exc.code in (403, 404):
                    raise ApiError(
                        "container log was requested but had not been published yet after "
                        "{} attempts (~{:.0f}s waited). This is not a permissions problem - "
                        "vast.ai uploads the log asynchronously after it is requested. Retry "
                        "shortly with: status.py logs {}".format(
                            attempts,
                            sum(
                                LOG_FETCH_BACKOFF_SECONDS * n
                                for n in range(1, attempts)
                            ),
                            instance_id,
                        )
                    )
                raise ApiError("could not fetch container logs: HTTP {}: {}".format(
                    exc.code, exc.reason))
            except urllib.error.URLError as exc:
                raise ApiError("could not fetch container logs: {}".format(exc.reason))

    def destroy_instance(self, instance_id):
        self._request("DELETE", "/api/v0/instances/{}/".format(instance_id), body={})
