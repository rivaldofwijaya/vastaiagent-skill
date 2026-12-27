"""A minimal OpenAI-compatible server on loopback, for verification tests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
API_KEY = "sk-test-key"

# Enough words to clear verify_endpoint.MIN_DECODE_SAMPLE_TOKENS, so the default smoke
# completion produces a measurable decode rate rather than a too-short sample.
DEFAULT_STREAM_WORDS = ["Hello", " from", " the", " mock", " server", "."] + [" more"] * 40


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _authorized(self):
        if self.server.mode == "open":
            return True
        return self.headers.get("Authorization") == "Bearer {}".format(self.server.api_key)

    def _send(self, status, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        if self.path.endswith("/v1/models"):
            if self.server.mode == "malformed_models":
                self._send(200, b"not-json", content_type="text/plain")
                return
            if self.server.mode == "echo_key_error":
                self._send(500, {"error": "Authorization: Bearer {}".format(self.server.api_key)})
                return
            entries = []
            for model_id in self.server.model_ids:
                entry = {"id": model_id, "object": "model"}
                if self.server.context_length is not None:
                    entry["max_model_len"] = self.server.context_length
                entries.append(entry)
            self._send(200, {"object": "list", "data": entries})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.received_requests.append(request)

        if request.get("max_tokens", 16) > 32768:
            self._send(400, {"error": {"message": "maximum context length is 32768 tokens"}})
            return

        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            words = DEFAULT_STREAM_WORDS
            if self.server.mode == "echo_key_stream":
                words = ["Hello ", self.server.api_key]
            elif self.server.mode == "short_stream":
                words = ["Hello", " from", " the", " mock", " server", "."]
            for word in words:
                chunk = {"choices": [{"delta": {"content": word}, "index": 0}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            if self.server.mode != "no_usage":
                usage_chunk = {
                    "choices": [],
                    "usage": {"prompt_tokens": 12, "completion_tokens": len(words),
                             "total_tokens": 12 + len(words)},
                }
                self.wfile.write(("data: " + json.dumps(usage_chunk) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            if self.server.mode == "truncated_stream":
                return
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        if self.server.mode == "context_error":
            self._send(200, {"error": {"message": "context probe failed for {}".format(
                self.server.api_key)}})
            return

        if self.server.mode == "empty_context_choice":
            self._send(200, {"choices": [{}]})
            return

        if self.server.mode == "empty_context_content":
            self._send(200, {"choices": [{"message": {"content": ""}}]})
            return

        if self.server.mode == "context_no_usage":
            self._send(200, {
                "choices": [{"message": {"role": "assistant", "content": "ready"}}],
            })
            return

        if self.server.mode == "context_usage":
            self._send(200, {
                "choices": [{"message": {"role": "assistant", "content": "ready"}}],
                "usage": {"completion_tokens": 7, "total_tokens": 19},
            })
            return

        self._send(200, {
            "id": "chatcmpl-1", "object": "chat.completion", "model": self.server.model_ids[0],
            "choices": [{"index": 0, "message": {"role": "assistant",
                                                 "content": "Hello from the mock server."},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
        })


class MockServer:
    def __init__(self, mode=None, model_ids=None, api_key=API_KEY, context_length=32768):
        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.mode = mode
        if model_ids is None and mode == "blank_models":
            model_ids = [""]
        self.httpd.model_ids = [MODEL_ID] if model_ids is None else model_ids
        self.httpd.api_key = api_key
        # None means "server does not advertise its context window" — forces callers
        # of probe_context_limit down the small-max_tokens fallback path.
        self.httpd.context_length = context_length
        self.httpd.received_requests = []
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self):
        host, port = self.httpd.server_address[:2]
        return "http://{}:{}".format(host, port)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc_info):
        self.httpd.shutdown()
        self.httpd.server_close()
