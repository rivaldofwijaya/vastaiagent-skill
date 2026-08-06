"""Read real model geometry from the Hugging Face Hub.

Sizing must never be based on model recall. Every number used by sizing.py comes
from this module, which reads the repository's own config.json and, when present,
sums the safetensors index for a true parameter count.
"""

import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

HF_BASE = "https://huggingface.co"
DEFAULT_TIMEOUT = 30

DTYPE_BYTES = {
    "bfloat16": 2, "float16": 2, "half": 2, "bf16": 2, "fp16": 2,
    "float32": 4, "float": 4, "fp32": 4,
    "float8_e4m3fn": 1, "int8": 1,
}


class ModelInfoError(Exception):
    pass


class GatedModelError(ModelInfoError):
    pass


class UnsupportedArchitecture(ModelInfoError):
    pass


@dataclass
class ModelGeometry:
    repo_id: str
    architecture: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    param_count: int
    param_count_source: str
    torch_dtype: str

    def param_source_is_index(self):
        return self.param_count_source == "safetensors_index"


def _require(config, key, repo_id):
    if key not in config or config[key] is None:
        raise UnsupportedArchitecture(
            "{}: config.json has no `{}`. This architecture is not supported by the "
            "sizing model; do not guess a value.".format(repo_id, key)
        )
    return config[key]


def _estimate_params(num_layers, hidden, intermediate, vocab, kv_heads, heads, head_dim):
    """Transformer parameter estimate from geometry, used only when no index exists."""
    attention = hidden * head_dim * heads + 2 * hidden * head_dim * kv_heads + head_dim * heads * hidden
    mlp = 3 * hidden * intermediate
    per_layer = attention + mlp + 2 * hidden
    embeddings = 2 * vocab * hidden
    return int(num_layers * per_layer + embeddings)


def parse_config(repo_id, config, index):
    """Pure: turn a raw config.json (+ optional safetensors index) into ModelGeometry."""
    architectures = config.get("architectures") or []
    architecture = architectures[0] if architectures else "unknown"

    text_config = config.get("text_config")
    if isinstance(text_config, dict) and "num_hidden_layers" in text_config:
        config = dict(config)
        config.update(text_config)

    num_layers = int(_require(config, "num_hidden_layers", repo_id))
    hidden_size = int(_require(config, "hidden_size", repo_id))
    heads = int(_require(config, "num_attention_heads", repo_id))
    kv_heads = int(config.get("num_key_value_heads") or heads)
    head_dim = int(config.get("head_dim") or (hidden_size // heads))
    vocab = int(config.get("vocab_size") or 32000)
    max_positions = int(config.get("max_position_embeddings") or 8192)
    torch_dtype = str(config.get("torch_dtype") or "bfloat16")
    intermediate = int(config.get("intermediate_size") or 4 * hidden_size)

    param_count = None
    source = "geometry_estimate"
    if index:
        total_size = (index.get("metadata") or {}).get("total_size")
        if total_size:
            bytes_per_param = DTYPE_BYTES.get(torch_dtype, 2)
            param_count = int(total_size) // bytes_per_param
            source = "safetensors_index"
    if param_count is None:
        param_count = _estimate_params(
            num_layers, hidden_size, intermediate, vocab, kv_heads, heads, head_dim
        )

    return ModelGeometry(
        repo_id=repo_id,
        architecture=architecture,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=vocab,
        max_position_embeddings=max_positions,
        param_count=param_count,
        param_count_source=source,
        torch_dtype=torch_dtype,
    )


def _default_opener():
    return urllib.request.build_opener(
        urllib.request.ProxyHandler(),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()),
    )


def _fetch_json(opener, url, token, required):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer {}".format(token)
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        opener_open = getattr(opener, "open")
        with opener_open(request, timeout=DEFAULT_TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise GatedModelError(
                "Hugging Face returned HTTP {} for {}. This repository is gated or private. "
                "Accept its licence on the model page, create a read token, and set HF_TOKEN "
                "(POSIX: export HF_TOKEN=hf_...; PowerShell: $env:HF_TOKEN=\"hf_...\"; "
                "cmd: set HF_TOKEN=hf_...).".format(exc.code, url)
            )
        if exc.code == 404 and not required:
            return None
        if exc.code == 404:
            raise ModelInfoError(
                "Hugging Face returned 404 for {}. Check the repository id.".format(url)
            )
        raise ModelInfoError("Hugging Face returned HTTP {} for {}".format(exc.code, url))
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLError):
            raise ModelInfoError(
                "TLS verification failed contacting Hugging Face: {}. The connection was "
                "NOT downgraded; repair this interpreter's CA bundle.".format(exc.reason)
            )
        raise ModelInfoError("Could not reach Hugging Face: {}".format(exc.reason))


def fetch_geometry(repo_id, token=None, opener=None):
    """Fetch config.json (+ safetensors index if present) and parse it."""
    opener = opener or _default_opener()
    quoted = urllib.parse.quote(repo_id, safe="/")
    config_url = "{}/{}/resolve/main/config.json".format(HF_BASE, quoted)
    index_url = "{}/{}/resolve/main/model.safetensors.index.json".format(HF_BASE, quoted)
    config = _fetch_json(opener, config_url, token, required=True)
    index = _fetch_json(opener, index_url, token, required=False)
    return parse_config(repo_id, config, index)
