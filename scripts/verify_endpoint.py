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


def smoke_completion(base_url, api_key, model, opener=None, clock=None, max_tokens=32):
    """Streaming completion, so time-to-first-token is a real measurement."""
    clock = clock or time.monotonic
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
    }
    started = clock()
    first_token_at = None
    pieces = []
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
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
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
    if not terminated:
        detail += "; stream ended without a completion marker"
    return {
        "ok": bool(text) and terminated,
        "text": text,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "total_ms": round(total_ms, 1),
        "completion_tokens": tokens,
        "tokens_per_second": round(tokens / decode_seconds, 1),
        "tokens_exact": tokens_exact,
        "detail": _redact(detail, api_key),
    }


def probe_context_limit(base_url, api_key, model, requested_context, opener=None):
    """Confirm a real completion for requested_context, not the true context ceiling."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": int(requested_context),
    }
    raw_body = ""
    try:
        with _request(url, api_key, body=body, method="POST", opener=opener) as response:
            raw_body = response.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        detail = _redact(exc.read().decode("utf-8", errors="replace"), api_key)
        return {"ok": False, "accepted_tokens": None,
                "detail": "server rejected {} tokens: {}".format(requested_context, detail[:300])}
    except urllib.error.URLError as exc:
        return {"ok": False, "accepted_tokens": None,
                "detail": "could not reach {}: {}".format(
                    url, _redact(str(exc.reason), api_key))}
    except ssl.SSLError:
        raise
    except TRANSIENT_CONNECTION_ERRORS as exc:
        return {"ok": False, "accepted_tokens": None,
                "detail": _transient_connection_detail(exc)}
    except ValueError:
        detail = _redact(raw_body, api_key)[:300]
        return {"ok": False, "accepted_tokens": None,
                "detail": "server returned a non-JSON response for a {}-token request: {}".format(
                    requested_context, detail)}

    if not isinstance(payload, dict):
        return {"ok": False, "accepted_tokens": None,
                "detail": "server returned no completion for a {}-token request".format(
                    requested_context)}
    if "error" in payload:
        error = payload["error"]
        if isinstance(error, dict):
            error_message = error.get("message")
            if error_message is None:
                error_message = json.dumps(error, ensure_ascii=False)
        else:
            error_message = str(error)
        return {"ok": False, "accepted_tokens": None,
                "detail": "server returned an error for a {}-token request: {}".format(
                    requested_context, _redact(str(error_message), api_key)[:300])}
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return {"ok": False, "accepted_tokens": None,
                "detail": "server returned no completion for a {}-token request".format(
                    requested_context)}
    choice = choices[0]
    content = None
    if isinstance(choice, dict):
        message = choice.get("message")
        if isinstance(message, dict):
            content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
    if not isinstance(content, str) or not content.strip():
        detail = "server returned a completion with no content for a {}-token request".format(
            requested_context)
        return {"ok": False, "accepted_tokens": None,
                "detail": _redact(detail, api_key)}

    accepted_tokens = None
    reported_field = None
    usage = payload.get("usage")
    if isinstance(usage, dict):
        for field in ("completion_tokens", "total_tokens"):
            value = usage.get(field)
            if isinstance(value, int) and not isinstance(value, bool):
                accepted_tokens = value
                reported_field = field
                break
    if reported_field:
        detail = "server reported {} {} for a {}-token request".format(
            accepted_tokens, reported_field, requested_context)
    else:
        detail = "server did not reject a {}-token request".format(requested_context)
    return {"ok": True, "accepted_tokens": accepted_tokens,
            "detail": _redact(detail, api_key)}


def verify(base_url, api_key, model, expected=None, opener=None, clock=None,
           requested_context=1024):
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

    context = probe_context_limit(
        base_url, api_key, model, requested_context, opener=opener)
    checks.append({"name": "context", "ok": context["ok"], "detail": context["detail"]})

    measured = {
        "ttft_ms": completion["ttft_ms"],
        "tokens_per_second": completion["tokens_per_second"],
        "completion_tokens": completion["completion_tokens"],
        "tokens_exact": completion["tokens_exact"],
        "sample": completion["text"][:120],
    }

    delta = None
    if expected and expected.get("decode_tok_s_per_stream"):
        estimated = float(expected["decode_tok_s_per_stream"])
        actual = float(measured["tokens_per_second"] or 0.0)
        difference = ((actual - estimated) / estimated * 100) if estimated else 0.0
        delta = {
            "estimated": expected["decode_tok_s_per_stream"],
            "measured": measured["tokens_per_second"],
            "summary": "measured {:.1f} tok/s vs estimated {:.1f} tok/s ({:+.0f}%)".format(
                actual, estimated, difference),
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
        marker = "✓" if check["ok"] else "✗"
        lines.append("{} {}: {}".format(marker, check["name"], check["detail"]))
    measured = result.get("measured") or {}
    if measured:
        lines.append("\nMeasured against the live endpoint just now:")
        lines.append("  time to first token: {} ms".format(measured.get("ttft_ms")))
        lines.append("  decode rate:         {} tok/s".format(measured.get("tokens_per_second")))
        lines.append("  sample reply:        {!r}".format(measured.get("sample")))
    if result.get("estimate_delta"):
        lines.append("\nSizing model check: {}".format(result["estimate_delta"]["summary"]))
    return "\n".join(lines)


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
    if options.instance:
        from vastlib import registry

        row = registry.get(options.instance)
        if not row:
            console.error("instance {} is not in the registry".format(options.instance))
            return 1
        base_url = "http://{}:{}".format(row["public_ipaddr"], row["external_port"])
        api_key, model = row["api_key"], row["model"]

    if not (base_url and api_key and model):
        console.error("need --base-url, --api-key and --model, or --instance <id>")
        return 1

    expected = {"decode_tok_s_per_stream": options.expected_tok_s} if options.expected_tok_s else None
    result = verify(base_url, api_key, model, expected=expected)
    if options.json:
        console.emit(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        console.emit(render(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
