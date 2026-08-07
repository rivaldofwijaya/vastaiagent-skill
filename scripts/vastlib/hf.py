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
from dataclasses import dataclass, replace

from vastlib.api import TlsError, tls_remediation

HF_BASE = "https://huggingface.co"
DEFAULT_TIMEOUT = 30

DTYPE_BYTES = {
    "bfloat16": 2, "float16": 2, "half": 2, "bf16": 2, "fp16": 2,
    "float32": 4, "float": 4, "fp32": 4,
    "float8_e4m3fn": 1, "int8": 1,
}

# Hybrid architectures declare a per-layer `layer_types` list in config.json. Layers of
# these types keep a fixed-size recurrent state instead of a KV cache that grows with
# context, so they must not be counted in the KV formula. Matching is exact (plus the two
# versioned prefixes below) rather than by substring: anything unrecognised is assumed to
# cache, because over-counting a layer only costs VRAM headroom while under-counting it
# produces an OOM on a billing GPU. Note `sliding_attention` is deliberately absent - a
# windowed cache is still a cache, and charging it in full is the safe direction.
NON_CACHING_LAYER_TYPES = frozenset({
    "linear_attention", "linear", "recurrent", "ssm", "conv", "convolution",
    "gated_deltanet", "gdn",
})
NON_CACHING_LAYER_PREFIXES = ("mamba", "rwkv")


class ModelInfoError(Exception):
    pass


class GatedModelError(ModelInfoError):
    pass


class UnsupportedArchitecture(ModelInfoError):
    pass


class RepoNotFoundError(ModelInfoError):
    """A 404. Distinct so that a transport failure is never reported as a bad repo id."""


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
    # Layers that hold a KV cache. Equal to num_layers for a plain transformer; smaller for
    # a hybrid model that interleaves linear-attention or SSM layers, and legitimately 0 for
    # a fully recurrent one. None means "not determined" - it is not the same as 0.
    num_cache_layers: object = None
    cache_layers_source: str = "all_layers"
    # The repository the config.json was actually read from. Differs from repo_id when
    # repo_id is a GGUF-only distribution repo that carries no config.json of its own.
    geometry_repo_id: str = ""
    gguf_files: tuple = ()
    mmproj_files: tuple = ()
    # (filename, size_bytes) pairs from the repository's blob listing, sorted by name.
    # A tuple rather than a dict because a dataclass cannot take a mutable default, and
    # because it matches gguf_files/mmproj_files above. Empty means "not looked up" -
    # a repository with a config.json never needs a blob listing.
    file_sizes: tuple = ()

    def file_size(self, name):
        """Size in bytes of one file in the repository, or None when unknown.

        None and 0 are different answers. A file the API reported no size for must not
        be charged as free transfer.
        """
        for filename, size in self.file_sizes:
            if filename == name:
                return size
        return None

    def param_source_is_index(self):
        return self.param_count_source == "safetensors_index"

    def geometry_is_borrowed(self):
        return bool(self.geometry_repo_id) and self.geometry_repo_id != self.repo_id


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


def _layer_caches_kv(layer_type):
    text = str(layer_type).strip().lower()
    if text in NON_CACHING_LAYER_TYPES:
        return False
    return not text.startswith(NON_CACHING_LAYER_PREFIXES)


def count_cache_layers(config, num_layers):
    """How many layers hold a growing KV cache, and where that count came from.

    Three sources in descending order of authority: the explicit per-layer `layer_types`
    list, the `full_attention_interval` stride some hybrid configs ship instead, and
    finally the assumption that every layer caches. The source is returned so the sizing
    report can state the assumption rather than hide it.
    """
    layer_types = config.get("layer_types")
    if isinstance(layer_types, (list, tuple)) and layer_types:
        # The list must describe every layer. A truncated list, or one that describes a
        # single repeating block, would otherwise UNDER-count the caching layers, and an
        # under-count is the direction that OOMs on a billing GPU. Length disagreement
        # means the list cannot be interpreted, so fall through and assume all layers.
        if len(layer_types) == num_layers:
            caching = sum(1 for layer_type in layer_types if _layer_caches_kv(layer_type))
            # A fully recurrent model caches nowhere. That is a read fact, not the
            # unread fallback, so it keeps the "layer_types" source: the report must not
            # claim the config declared nothing when it declared everything.
            return caching, "layer_types"
    interval = config.get("full_attention_interval")
    if isinstance(interval, int) and interval > 1:
        # Round up: a stride that does not divide the layer count evenly leaves a partial
        # final block, and charging one extra layer beats under-charging one.
        return max(-(-num_layers // interval), 1), "full_attention_interval"
    return num_layers, "all_layers"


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

    cache_layers, cache_layers_source = count_cache_layers(config, num_layers)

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
        num_cache_layers=cache_layers,
        cache_layers_source=cache_layers_source,
        geometry_repo_id=repo_id,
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
        with opener.open(request, timeout=DEFAULT_TIMEOUT) as response:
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
            raise RepoNotFoundError(
                "Hugging Face returned 404 for {}. Check the repository id.".format(url)
            )
        raise ModelInfoError("Hugging Face returned HTTP {} for {}".format(exc.code, url))
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ssl.SSLError):
            raise TlsError(tls_remediation())
        raise ModelInfoError("Could not reach Hugging Face: {}".format(exc.reason))


def _blob_size(sibling):
    """Bytes for one `siblings` entry, or None when the API did not report a size.

    LFS-tracked files carry the real size under `lfs.size`; the top-level `size` is the
    same number for them but is not guaranteed present on every response shape. A
    non-integer or negative value is discarded rather than trusted.
    """
    for candidate in (sibling.get("size"), (sibling.get("lfs") or {}).get("size")):
        if isinstance(candidate, bool) or candidate is None:
            continue
        try:
            size = int(candidate)
        except (TypeError, ValueError, OverflowError):
            continue
        if size >= 0:
            return size
    return None


def fetch_repo_info(repo_id, token=None, opener=None):
    """Repository metadata: the file list, split into GGUF weights and mmproj projectors.

    Used only for repositories that carry no config.json. `base_model` comes from the
    model card, which is how a GGUF conversion names the repository it was built from.
    """
    opener = opener or _default_opener()
    quoted = urllib.parse.quote(repo_id, safe="/")
    info = _fetch_json(
        # ?blobs=true adds a `size` field to each `siblings` entry, unauthenticated.
        # The plain /api/models/{id} response carries rfilename only, which is why the
        # download estimate had nothing to work from.
        opener, "{}/api/models/{}?blobs=true".format(HF_BASE, quoted), token,
        required=True,
    )
    names = []
    file_sizes = {}
    for sibling in info.get("siblings") or []:
        name = (sibling or {}).get("rfilename")
        if not name:
            continue
        name = str(name)
        names.append(name)
        size = _blob_size(sibling)
        if size is not None:
            file_sizes[name] = size
    gguf = [name for name in names if name.lower().endswith(".gguf")]
    mmproj = [name for name in gguf if "mmproj" in name.rsplit("/", 1)[-1].lower()]
    projectors = set(mmproj)
    weights = [name for name in gguf if name not in projectors]
    # Model cards spell base_model as a string, a list, or a mapping depending on who
    # wrote them. Anything else is discarded rather than str()'d into a bogus repo id.
    base_model = (info.get("cardData") or {}).get("base_model")
    if isinstance(base_model, dict):
        base_model = base_model.get("repo") or base_model.get("name") or None
    if isinstance(base_model, (list, tuple)):
        base_model = base_model[0] if base_model else None
    if not isinstance(base_model, str):
        base_model = None
    return {
        "repo_id": repo_id,
        "files": tuple(names),
        "gguf_files": tuple(sorted(weights)),
        "mmproj_files": tuple(sorted(mmproj)),
        "base_model": base_model.strip() if base_model and base_model.strip() else None,
        "file_sizes": file_sizes,
    }


def probe_serving_repo(repo_id, token=None, opener=None):
    """Check a repository that will be served but was not sized against.

    --serve-model points somewhere the sizing never read, so nothing about it is known.
    Serving a GGUF repository on vLLM, or a repository that does not exist at all, both
    fail only after an instance is running and billing. One metadata request settles both.
    """
    opener = opener or _default_opener()
    quoted = urllib.parse.quote(repo_id, safe="/")
    config = _fetch_json(
        opener, "{}/{}/resolve/main/config.json".format(HF_BASE, quoted),
        token, required=False,
    )
    info = fetch_repo_info(repo_id, token=token, opener=opener)
    return {
        "repo_id": repo_id,
        "has_config": config is not None,
        "gguf_files": info["gguf_files"],
        "mmproj_files": info["mmproj_files"],
        # A GGUF distribution: .gguf files and no config.json for a framework to read.
        "is_gguf": bool(info["gguf_files"]) and config is None,
    }


def _geometry_from_gguf_repo(repo_id, config_url, token, opener):
    """Size a GGUF-only repository against the base repository its card names.

    A GGUF conversion ships no config.json, so its geometry cannot be read directly. The
    base repository has the geometry but none of the files that will actually be served,
    so the two are recorded separately rather than conflated.
    """
    try:
        info = fetch_repo_info(repo_id, token=token, opener=opener)
    except RepoNotFoundError:
        # The repository itself does not exist. Report the original missing config.json
        # rather than the metadata URL, which the operator never typed. A transport
        # failure or an HTTP 5xx is NOT caught here: it must not be reported as a typo.
        raise RepoNotFoundError(
            "Hugging Face returned 404 for {}. Check the repository id.".format(config_url)
        )
    if not info["gguf_files"]:
        raise ModelInfoError(
            "{} has no config.json and no .gguf files, so its geometry cannot be read. "
            "Check the repository id.".format(repo_id)
        )
    base_model = info["base_model"]
    if not base_model:
        raise UnsupportedArchitecture(
            "{} is a GGUF-only repository: it has no config.json, and its model card names "
            "no `base_model` to read geometry from. Size against the base repository "
            "explicitly: --model <base-repo> --serve-model {}. Do not guess a "
            "geometry.".format(repo_id, repo_id)
        )
    if base_model == repo_id:
        raise UnsupportedArchitecture(
            "{} names itself as its own base_model and has no config.json.".format(repo_id)
        )
    try:
        # follow_gguf_base=False stops the recursion at one hop: a base that is itself
        # GGUF-only is a dead end, not something to keep chasing.
        base_geometry = fetch_geometry(
            base_model, token=token, opener=opener, follow_gguf_base=False
        )
    except RepoNotFoundError:
        raise UnsupportedArchitecture(
            "{} names {} as its base_model, but that repository has no config.json either, "
            "so there is no geometry to read. Size against a repository that has one: "
            "--model <base-repo> --serve-model {}.".format(repo_id, base_model, repo_id)
        )
    return replace(
        base_geometry,
        repo_id=repo_id,
        geometry_repo_id=base_model,
        gguf_files=info["gguf_files"],
        mmproj_files=info["mmproj_files"],
        file_sizes=tuple(sorted(info["file_sizes"].items())),
    )


def fetch_geometry(repo_id, token=None, opener=None, follow_gguf_base=True):
    """Fetch config.json (+ safetensors index if present) and parse it."""
    opener = opener or _default_opener()
    quoted = urllib.parse.quote(repo_id, safe="/")
    config_url = "{}/{}/resolve/main/config.json".format(HF_BASE, quoted)
    index_url = "{}/{}/resolve/main/model.safetensors.index.json".format(HF_BASE, quoted)
    config = _fetch_json(opener, config_url, token, required=not follow_gguf_base)
    if config is None:
        # No config.json. The one repository shape where that is recoverable rather than a
        # typo is a GGUF conversion, whose card names the repository to size against.
        return _geometry_from_gguf_repo(repo_id, config_url, token, opener)
    index = _fetch_json(opener, index_url, token, required=False)
    return parse_config(repo_id, config, index)
