"""Prove the deployed endpoint actually serves traffic, and measure it.

Everything this script reports is measured in this process against the live
endpoint. That is what makes it the only source in the bundle allowed to state
throughput as fact rather than as an estimate.
"""

import argparse
import http.client
import json
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request

# A booting server (or an intermediate proxy in front of one) commonly accepts a TCP
# connection and then closes it without a response, refuses the connection outright, or
# never answers within the timeout. None of that is fatal — it is exactly what "still
# starting" looks like — so these must be handled the same way as urllib.error.URLError.
# ssl.SSLError (and its subclass SSLCertVerificationError, which is ALSO a ValueError) is
# deliberately excluded: a TLS failure is a real problem, not a "still starting" signal.
TRANSIENT_CONNECTION_ERRORS = (http.client.HTTPException, socket.timeout, TimeoutError,
                               ConnectionError)


def _transient_connection_detail(exc):
    if isinstance(exc, http.client.RemoteDisconnected):
        return "connection closed without a response — the server is probably still starting"
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "timed out waiting for a response — the server is probably still starting"
    if isinstance(exc, ConnectionError):
        return "connection refused — the server is probably still starting"
    return "{} — the server is probably still starting".format(
        exc.__class__.__name__)

from vastlib import console
from vastlib.redaction import redact

DEFAULT_TIMEOUT = 60
PROMPT = "Reply with exactly: ready"

# The smoke completion needs enough output to measure a steady-state decode rate, not
# just prove the endpoint answers. 128-256 tokens is enough to smooth out first-chunk
# jitter without being a gratuitously long (and billable) request.
SMOKE_MAX_TOKENS = 200
SMOKE_PROMPT = (
    "In two or three short paragraphs, explain in plain language how a large language "
    "model turns a prompt into a reply, one token at a time."
)

# Below this many completion tokens, a decode-rate figure is noise rather than a
# measurement: a fixed per-request overhead (connection setup, first-token latency)
# dominates the timing and swamps any real steady-state rate.
MIN_DECODE_SAMPLE_TOKENS = 32

# The context probe never asks the server to emit its entire context window as output —
# that can never succeed (output tokens plus prompt must fit inside the window). This is
# only used as a fallback proof-of-acceptance when the server does not advertise its
# context window via /v1/models.
CONTEXT_PROBE_TOKENS = 16

# Deliberately not a key any deployment could have generated.
WRONG_KEY = "wrong-key-sent-on-purpose"


class VerificationError(Exception):
    pass


def _redact(text, api_key):
    """Never echo a bearer token back to the user, even if the server does."""
    return redact(text, api_key)


def _request(url, api_key, body=None, method="GET", opener=None, timeout=DEFAULT_TIMEOUT):
    headers = {"Authorization": "Bearer {}".format(api_key), "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = opener or urllib.request.build_opener()
    return opener.open(request, timeout=timeout)


def check_models(base_url, api_key, opener=None):
    url = base_url.rstrip("/") + "/v1/models"
    raw_body = ""
    try:
        with _request(url, api_key, opener=opener, timeout=15) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        detail = _redact(exc.read().decode("utf-8", errors="replace"), api_key)
        return {"ok": False, "models": [],
                "detail": "HTTP {} from /v1/models: {}".format(
                    exc.code, detail[:200])}
    except urllib.error.URLError as exc:
        return {"ok": False, "models": [],
                "detail": "could not reach {}: {}".format(
                    url, _redact(str(exc.reason), api_key))}
    except ssl.SSLError:
        raise
    except TRANSIENT_CONNECTION_ERRORS as exc:
        return {"ok": False, "models": [],
                "detail": _transient_connection_detail(exc)}
    except ValueError:
        excerpt = _redact(raw_body, api_key)[:200]
        return {"ok": False, "models": [],
                "detail": "endpoint returned a non-JSON response: {}".format(excerpt)}
    entries = payload.get("data", []) if isinstance(payload, dict) else []
    entries = entries or []
    models = [entry.get("id") for entry in entries
              if isinstance(entry, dict) and entry.get("id")]
    served = ", ".join(str(model_id) for model_id in models) or "nothing"
    return {"ok": bool(models), "models": models,
            "detail": "serving: {}".format(_redact(served, api_key))}


def check_auth(base_url, model, opener=None):
    """Prove the endpoint refuses a wrong key, on a public port.

    Every other check sends the right key, and a server that ignores keys passes them all.
    A completion is asked for rather than /v1/models, which some llama.cpp builds serve
    without a key on purpose.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 1}
    try:
        with _request(url, WRONG_KEY, body=body, method="POST", opener=opener):
            pass
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {"ok": True, "status": "verified",
                    "detail": "a wrong key is refused (HTTP {})".format(exc.code)}
        return {"ok": True, "status": "could-not-verify",
                "detail": "a request with a wrong key got HTTP {}, which neither proves nor "
                          "disproves that the key is enforced".format(exc.code)}
    except ssl.SSLError:
        raise
    except (urllib.error.URLError,) + TRANSIENT_CONNECTION_ERRORS as exc:
        return {"ok": True, "status": "could-not-verify",
                "detail": "the wrong-key request got no answer: {}".format(
                    exc.__class__.__name__)}
    return {"ok": False, "status": "failed",
            "detail": "THE ENDPOINT IS OPEN: it answered a request carrying a wrong key, so "
                      "anyone who finds the port can use it"}


def _generated_text(message):
    """(text, is_reasoning) from a message or a stream delta.

    A reasoning model can spend a whole short reply thinking, and servers put that in
    `reasoning_content` or `reasoning` with `content` left empty. It is still output.
    """
    if not isinstance(message, dict):
        return "", False
    for field, is_reasoning in (("content", False), ("reasoning_content", True),
                                ("reasoning", True)):
        value = message.get(field)
        if isinstance(value, str) and value.strip():
            return value, is_reasoning
    content = message.get("content")
    return (content if isinstance(content, str) else ""), False


def smoke_completion(base_url, api_key, model, opener=None, clock=None,
                     max_tokens=SMOKE_MAX_TOKENS):
    """Streaming completion, so time-to-first-token is a real measurement.

    Requests enough output (SMOKE_MAX_TOKENS) to measure a steady-state decode rate;
    a two- or three-token reply is not a rate, it's noise.
    """
    clock = clock or time.monotonic
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": SMOKE_PROMPT}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
    }
    started = clock()
    first_token_at = None
    pieces = []
    answered = False
    reported_tokens = None
    terminated = False
    try:
        with _request(url, api_key, body=body, method="POST", opener=opener) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    terminated = True
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    reported_tokens = usage["completion_tokens"]
                choices = chunk.get("choices") or []
                choice = choices[0] if choices and isinstance(choices[0], dict) else {}
                if choice.get("finish_reason") is not None:
                    terminated = True
                content, is_reasoning = _generated_text(choice.get("delta"))
                if content:
                    answered = answered or not is_reasoning
                    if first_token_at is None:
                        first_token_at = clock()
                    pieces.append(content)
    except urllib.error.HTTPError as exc:
        detail = _redact(exc.read().decode("utf-8", errors="replace"), api_key)
        return {"ok": False, "text": "", "ttft_ms": None, "total_ms": None,
                "completion_tokens": 0, "tokens_per_second": 0.0,
                "tokens_exact": False,
                "detail": "HTTP {}: {}".format(
                    exc.code, detail[:300])}
    except urllib.error.URLError as exc:
        return {"ok": False, "text": "", "ttft_ms": None, "total_ms": None,
                "completion_tokens": 0, "tokens_per_second": 0.0,
                "tokens_exact": False,
                "detail": "could not reach {}: {}".format(
                    url, _redact(str(exc.reason), api_key))}
    except ssl.SSLError:
        raise
    except TRANSIENT_CONNECTION_ERRORS as exc:
        return {"ok": False, "text": "", "ttft_ms": None, "total_ms": None,
                "completion_tokens": 0, "tokens_per_second": 0.0,
                "tokens_exact": False,
                "detail": _transient_connection_detail(exc)}

    ended = clock()
    text = _redact("".join(pieces), api_key)
    ttft_ms = ((first_token_at - started) * 1000
               if first_token_at is not None else None)
    total_ms = (ended - started) * 1000
    tokens_exact = reported_tokens is not None
    tokens = reported_tokens if tokens_exact else len(pieces)
    decode_start = first_token_at if first_token_at is not None else started
    decode_seconds = max(ended - decode_start, 1e-6)
    if tokens_exact:
        detail = "streamed {} tokens (reported by server)".format(tokens)
    else:
        detail = "approximately {} tokens (counted as streamed chunks)".format(tokens)
    if pieces and not answered:
        detail += "; all of it reasoning, the reply itself had not started"
    if not terminated:
        detail += "; stream ended without a completion marker"
    if tokens < MIN_DECODE_SAMPLE_TOKENS:
        tokens_per_second = None
        detail += ("; sample too short to measure a decode rate ({} < {} tokens)"
                  .format(tokens, MIN_DECODE_SAMPLE_TOKENS))
    else:
        tokens_per_second = round(tokens / decode_seconds, 1)
    return {
        "ok": bool(text) and terminated,
        "text": text,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "completion_tokens": tokens,
        "tokens_per_second": tokens_per_second,
        "tokens_exact": tokens_exact,
        "detail": _redact(detail, api_key),
    }


def _advertised_context_length(payload, model):
    """Best-effort read of a served model's advertised context window from /v1/models.

    vLLM (and other OpenAI-compatible servers) expose this under different keys
    depending on build. Check the obvious ones defensively; return None — never raise —
    if nothing usable is found, so the caller can fall back to a probe.
    """
    if not isinstance(payload, dict):
        return None
    entries = payload.get("data")
    if not isinstance(entries, list):
        return None

    def _positive_int(value):
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

    for entry in entries:
        if not isinstance(entry, dict) or entry.get("id") != model:
            continue
        for key in ("max_model_len", "context_length", "context_window"):
            found = _positive_int(entry.get(key))
            if found is not None:
                return found
        meta = entry.get("meta")
        if isinstance(meta, dict):
            found = _positive_int(meta.get("max_model_len"))
            if found is not None:
                return found
        permission = entry.get("permission")
        if isinstance(permission, list):
            for perm in permission:
                if isinstance(perm, dict):
                    found = _positive_int(perm.get("max_model_len"))
                    if found is not None:
                        return found
    return None


def _context_probe_completion(base_url, api_key, model, requested_context=None,
                              opener=None):
    """Send a SMALL max_tokens request, confirming the completion endpoint responds.

    This does not exercise the configured window. It is used only when the server does
    not advertise its context length via /v1/models, and therefore returns an explicit
    could-not-verify result when the small request succeeds.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": CONTEXT_PROBE_TOKENS,
    }
    raw_body = ""
    try:
        with _request(url, api_key, body=body, method="POST", opener=opener) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        detail = _redact(exc.read().decode("utf-8", errors="replace"), api_key)
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "server rejected a {}-token context probe: {}".format(
                    CONTEXT_PROBE_TOKENS, detail[:300])}
    except urllib.error.URLError as exc:
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "could not reach {}: {}".format(
                    url, _redact(str(exc.reason), api_key))}
    except ssl.SSLError:
        raise
    except TRANSIENT_CONNECTION_ERRORS as exc:
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": _transient_connection_detail(exc)}
    except ValueError:
        detail = _redact(raw_body, api_key)[:300]
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "server returned a non-JSON response for a {}-token context "
                         "probe: {}".format(CONTEXT_PROBE_TOKENS, detail)}

    if not isinstance(payload, dict):
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "server returned no completion for a {}-token context "
                         "probe".format(CONTEXT_PROBE_TOKENS)}
    if "error" in payload:
        error = payload["error"]
        if isinstance(error, dict):
            error_message = error.get("message")
            if error_message is None:
                error_message = json.dumps(error, ensure_ascii=False)
        else:
            error_message = str(error)
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "server returned an error for a {}-token context probe: {}".format(
                    CONTEXT_PROBE_TOKENS, _redact(str(error_message), api_key)[:300])}
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "server returned no completion for a {}-token context "
                         "probe".format(CONTEXT_PROBE_TOKENS)}
    choice = choices[0]
    content = None
    if isinstance(choice, dict):
        content = (_generated_text(choice.get("message"))[0].strip()
                   or _generated_text(choice.get("delta"))[0].strip())
    if not content:
        detail = "server returned a completion with no content for a {}-token context " \
            "probe".format(CONTEXT_PROBE_TOKENS)
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": _redact(detail, api_key)}

    requested = ("the requested {}-token context".format(requested_context)
                 if requested_context is not None else "the requested context")
    detail = ("server accepted a {}-token completion probe, but {} was never "
              "exercised; no advertised context window was found in /v1/models, "
              "so the true window could not be verified").format(
                  CONTEXT_PROBE_TOKENS, requested)
    return {"ok": True, "status": "could-not-verify", "accepted_tokens": None,
            "detail": _redact(detail, api_key)}


def probe_context_limit(base_url, api_key, model, requested_context, opener=None):
    """Verify the served context window without requesting the whole window as output.

    Output tokens plus prompt must fit inside the window, so requesting the entire
    window as OUTPUT can never succeed against a correctly-configured server. Instead:
    prefer the authoritative source (GET /v1/models' advertised max_model_len), and only
    fall back to a small-max_tokens probe when the server does not advertise it.
    """
    models_url = base_url.rstrip("/") + "/v1/models"
    raw_body = ""
    try:
        with _request(models_url, api_key, opener=opener, timeout=15) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        detail = _redact(exc.read().decode("utf-8", errors="replace"), api_key)
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "HTTP {} from /v1/models while probing context: {}".format(
                    exc.code, detail[:200])}
    except urllib.error.URLError as exc:
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": "could not reach {}: {}".format(
                    models_url, _redact(str(exc.reason), api_key))}
    except ssl.SSLError:
        raise
    except TRANSIENT_CONNECTION_ERRORS as exc:
        return {"ok": False, "status": "failed", "accepted_tokens": None,
                "detail": _transient_connection_detail(exc)}
    except ValueError:
        payload = None

    advertised = _advertised_context_length(payload, model)
    if advertised is not None:
        detail = "server advertises a {}-token context window (from /v1/models)".format(
            advertised)
        if requested_context is None:
            detail += ("; the plan's requested context was unavailable for comparison")
            return {"ok": True, "status": "verified", "accepted_tokens": advertised,
                    "detail": _redact(detail, api_key)}
        requested_context = int(requested_context)
        if requested_context > advertised:
            detail += (
                "; the plan requested {} tokens for this deployment, but the server "
                "only advertises {}. The deployment cannot serve the requested context. "
                "This usually means vLLM silently reduced max_model_len because there "
                "was not enough KV-cache memory for the requested window — re-run with "
                "a smaller context or a larger/more-VRAM card."
            ).format(requested_context, advertised)
            return {"ok": False, "status": "failed", "accepted_tokens": advertised,
                    "detail": _redact(detail, api_key)}
        if requested_context < advertised:
            detail += (
                "; the plan requested {} tokens for this deployment — mismatch, but the "
                "server is configured more generously than requested, which is not a "
                "failure".format(requested_context)
            )
        return {"ok": True, "status": "verified", "accepted_tokens": advertised,
                "detail": _redact(detail, api_key)}

    return _context_probe_completion(
        base_url, api_key, model, requested_context=requested_context, opener=opener)


def verify(base_url, api_key, model, expected=None, opener=None, clock=None,
           requested_context=None):
    checks = []

    models = check_models(base_url, api_key, opener=opener)
    models_check = {"name": "models", "ok": models["ok"], "detail": models["detail"]}
    checks.append(models_check)
    if not models["ok"]:
        return {"ok": False, "checks": checks, "measured": {}, "estimate_delta": None}
    if model not in models["models"]:
        served = _redact(
            ", ".join(str(model_id) for model_id in models["models"]) or "nothing",
            api_key)
        models_check["ok"] = False
        models_check["detail"] = (
            "requested model {!r} is not served; endpoint serves: {}".format(model, served)
        )
        return {"ok": False, "checks": checks, "measured": {}, "estimate_delta": None}

    completion = smoke_completion(base_url, api_key, model, opener=opener, clock=clock)
    checks.append({"name": "completion", "ok": completion["ok"],
                   "detail": completion.get("detail", "")})

    auth = check_auth(base_url, model, opener=opener)
    checks.append({"name": "auth", "ok": auth["ok"], "status": auth["status"],
                   "detail": auth["detail"]})

    context = probe_context_limit(
        base_url, api_key, model, requested_context, opener=opener)
    checks.append({"name": "context", "ok": context["ok"],
                   "status": context.get("status"), "detail": context["detail"]})

    measured = {
        "ttft_ms": completion["ttft_ms"],
        "tokens_per_second": completion["tokens_per_second"],
        "completion_tokens": completion["completion_tokens"],
        "tokens_exact": completion["tokens_exact"],
        "sample": completion["text"][:120],
    }

    delta = None
    if expected and expected.get("decode_tok_s_per_stream"):
        measured_rate = measured["tokens_per_second"]
        if measured_rate is None:
            # D15: a rate computed from too short a sample is noise, not a measurement.
            # Comparing it against the sizing estimate would wrongly implicate sizing.py,
            # so the comparison is skipped rather than printed with a fabricated number.
            delta = {
                "estimated": expected["decode_tok_s_per_stream"],
                "measured": None,
                "summary": None,
                "skipped": True,
                "reason": "the smoke completion sample was too short to measure a "
                         "decode rate",
            }
        else:
            estimated = float(expected["decode_tok_s_per_stream"])
            actual = float(measured_rate)
            difference = ((actual - estimated) / estimated * 100) if estimated else 0.0
            delta = {
                "estimated": expected["decode_tok_s_per_stream"],
                "measured": measured_rate,
                "summary": "measured {:.1f} tok/s vs estimated {:.1f} tok/s ({:+.0f}%)".format(
                    actual, estimated, difference),
                "skipped": False,
            }

    return {
        "ok": all(check["ok"] for check in checks),
        "checks": checks,
        "measured": measured,
        "estimate_delta": delta,
    }


def render(result):
    lines = [console.heading("Endpoint verification")]
    for check in result["checks"]:
        if check.get("status") == "could-not-verify":
            lines.append(console.warning("{}: {}".format(check["name"], check["detail"])))
        else:
            marker = "✓" if check["ok"] else "✗"
            lines.append("{} {}: {}".format(marker, check["name"], check["detail"]))
    measured = result.get("measured") or {}
    if measured:
        rate = measured.get("tokens_per_second")
        rate_text = "{} tok/s".format(rate) if rate is not None else \
            "unmeasurable (sample too short)"
        lines.append("\nMeasured against the live endpoint just now:")
        lines.append("  time to first token: {} ms".format(measured.get("ttft_ms")))
        lines.append("  decode rate:         {}".format(rate_text))
        lines.append("  sample reply:        {!r}".format(measured.get("sample")))
    delta = result.get("estimate_delta")
    if delta:
        if delta.get("skipped"):
            lines.append("\nSizing model check: skipped — {}".format(
                delta.get("reason", "measurement unavailable")))
        else:
            lines.append("\nSizing model check: {}".format(delta["summary"]))
    return "\n".join(lines)


def _requested_context_from_plan(row):
    """Resolve the real requested context for a tracked deployment, or None.

    The registry row carries plan_ref (e.g. deploy-plan-<label>.json) pointing at
    the plan written at deploy time. When that plan can be found and carries
    requirements.max_context, that is the true number the user asked for. When it
    cannot be found or lacks the field, this returns None rather than inventing a
    comparison — reporting a mismatch against a placeholder is worse than reporting
    no comparison at all.
    """
    plan_ref = row.get("plan_ref") if isinstance(row, dict) else None
    if not plan_ref:
        return None
    from vastlib import paths

    plan = paths.read_json(paths.state_dir() / plan_ref, default=None)
    if not isinstance(plan, dict):
        return None
    requirements = plan.get("requirements")
    if not isinstance(requirements, dict):
        return None
    max_context = requirements.get("max_context")
    if isinstance(max_context, bool):
        return None
    try:
        return int(max_context)
    except (TypeError, ValueError, OverflowError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify a deployed OpenAI-compatible endpoint.")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key")
    parser.add_argument("--model")
    parser.add_argument("--instance", type=int, help="read connection details from the registry")
    parser.add_argument("--expected-tok-s", type=float, default=None)
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args(argv)

    base_url, api_key, model = options.base_url, options.api_key, options.model
    requested_context = None
    if options.instance:
        from vastlib import registry

        row = registry.get(options.instance)
        if not row:
            console.error("instance {} is not in the registry".format(options.instance))
            return 1
        base_url = "http://{}:{}".format(row["public_ipaddr"], row["external_port"])
        api_key, model = row["api_key"], row["model"]
        requested_context = _requested_context_from_plan(row)

    if not (base_url and api_key and model):
        console.error("need --base-url, --api-key and --model, or --instance <id>")
        return 1

    expected = {"decode_tok_s_per_stream": options.expected_tok_s} if options.expected_tok_s else None
    result = verify(base_url, api_key, model, expected=expected,
                     requested_context=requested_context)
    if options.json:
        console.emit(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        console.emit(render(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
