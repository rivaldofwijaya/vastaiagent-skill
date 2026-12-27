"""Read real model geometry from the Hugging Face Hub.

Sizing must never be based on model recall. Every number used by sizing.py comes
from this module, which reads the repository's own config.json and takes the parameter
count from the Hub's metadata, falling back to the safetensors index.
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

# A pre-quantized checkpoint stores its weights in the quantization format, but
# config.json keeps reporting `torch_dtype` as the COMPUTE dtype - an fp8 checkpoint
# still says bfloat16. Dividing the safetensors index total_size by the compute width
# therefore halves (fp8) or quarters (int4) the parameter count, and every VRAM number
# downstream is derived from it: the error direction is UNDER-provisioning on a billing
# GPU. The real storage width lives in `quantization_config`, which is what these read.
# AWQ/GPTQ checkpoints keep embeddings and scales at full width, so the count comes out
# slightly high - the safe direction, and the one this module already prefers elsewhere.
QUANT_METHOD_BYTES = {
    "fp8": 1.0, "fbgemm_fp8": 1.0, "modelopt": 1.0, "quark": 1.0,
    "torchao": None, "awq": None, "gptq": None, "compressed-tensors": None,
    "bitsandbytes": None,
}
_QUANT_BITS_KEYS = ("bits", "w_bit", "weight_bits", "num_bits")


def _quant_bits(quantization_config):
    """Weight bit-width declared directly on a quantization_config, or None."""
    for key in _QUANT_BITS_KEYS:
        value = quantization_config.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def _compressed_tensors_bits(quantization_config):
    """Smallest weight bit-width across a compressed-tensors config's groups, or None.

    Smallest rather than largest: a lower bit-width yields a HIGHER parameter count for
    the same file size, and over-counting only costs headroom while under-counting OOMs.
    """
    groups = quantization_config.get("config_groups")
    if not isinstance(groups, dict):
        return None
    widths = []
    for group in groups.values():
        weights = group.get("weights") if isinstance(group, dict) else None
        if isinstance(weights, dict):
            bits = _quant_bits(weights)
            if bits:
                widths.append(bits)
    return min(widths) if widths else None


def storage_bytes_per_param(quantization_config):
    """Bytes per stored weight for a pre-quantized checkpoint.

    None means "this checkpoint is quantized but the format could not be read", which is
    deliberately different from an unquantized checkpoint: the caller must not fall back
    to the compute dtype, because that is the miscount this function exists to prevent.
    """
    if not isinstance(quantization_config, dict):
        return None
    method = str(quantization_config.get("quant_method") or "").strip().lower()
    known = QUANT_METHOD_BYTES.get(method)
    if known:
        return known
    if method == "compressed-tensors":
        bits = _compressed_tensors_bits(quantization_config)
        return bits / 8.0 if bits else None
    if method == "bitsandbytes":
        if quantization_config.get("load_in_4bit"):
            return 0.5
        if quantization_config.get("load_in_8bit"):
            return 1.0
        return None
    bits = _quant_bits(quantization_config)
    if bits:
        return bits / 8.0
    return None


def native_quant(quantization_config):
    """The plan quantization a pre-quantized checkpoint already is, or None.

    None covers both "not quantized" and "quantized in a format this bundle has no name
    for" (gpt-oss ships mxfp4); ModelGeometry.quant_method tells those two apart.
    """
    if not isinstance(quantization_config, dict):
        return None
    method = str(quantization_config.get("quant_method") or "").strip().lower()
    if method in ("fp8", "fbgemm_fp8"):
        return "fp8"
    if method in ("awq", "gptq"):
        return "{}-int4".format(method) if _quant_bits(quantization_config) == 4 else None
    if method == "compressed-tensors":
        groups = quantization_config.get("config_groups")
        weights = [group.get("weights") for group in groups.values()
                   if isinstance(group, dict)] if isinstance(groups, dict) else []
        weights = [entry for entry in weights if isinstance(entry, dict)]
        if weights and all(_quant_bits(entry) == 8 for entry in weights):
            kinds = {str(entry.get("type") or "").lower() for entry in weights}
            return {"float": "fp8", "int": "int8"}.get(kinds.pop()) if len(kinds) == 1 else None
    return None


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

# Any of these above 1 means mixture-of-experts. The geometry estimate counts one dense MLP
# per layer, so it reported gpt-oss-120b as 3B parameters and planned it onto one 24 GiB card.
MOE_CONFIG_KEYS = ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")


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
    # Total weight bytes on disk, from the Hub's file sizes or else the safetensors index.
    # This is a MEASURED size, unlike params x bytes-per-param, so it is what the download
    # estimate should use. None means neither was available.
    checkpoint_bytes: object = None
    checkpoint_bytes_source: str = "hf index total_size"
    # quantization_config's quant_method, and the plan quantization it corresponds to. A
    # pre-quantized checkpoint is served as published, whatever --quant says.
    quant_method: str = ""
    native_quant: object = None
    # "gguf", "safetensors", "mixed", or "" when the file list was never read.
    weight_format: str = ""
    # Whether an anonymous reader is refused the files. None means it was not determined.
    gated: object = None
    # Base RoPE frequency, needed to emit a YaRN override. None means the config has no
    # single flat value (nested text_config, per-layer-type RoPE), so none can be written.
    rope_theta: object = None
    # Measured bytes of the exact weights the server will load, when they are known;
    # sizing falls back to params x bytes-per-param otherwise. Set by size_model.
    weight_bytes: object = None
    weight_bytes_source: str = ""
    # (filename, size_bytes) pairs from the repository's blob listing, sorted by name.
    # A tuple rather than a dict because a dataclass cannot take a mutable default, and
    # because it matches gguf_files/mmproj_files above. Empty means "not a GGUF
    # repository, or not looked up".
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
        return self.param_count_source.startswith("safetensors_index")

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


def _flat_rope_theta(config):
    """rope_theta when the config has one flat value for the whole model, else None."""
    if isinstance(config.get("text_config"), dict):
        return None
    parameters = config.get("rope_parameters")
    if isinstance(parameters, dict) and any(
            isinstance(value, dict) for value in parameters.values()):
        return None
    theta = (parameters or {}).get("rope_theta") or config.get("rope_theta")
    # 10000 is what transformers itself assumes when a config names no value.
    return float(theta) if theta else 10000.0


def parse_config(repo_id, config, index, info=None):
    """Pure: turn a raw config.json into ModelGeometry.

    `index` is the optional safetensors index and `info` the optional fetch_repo_info
    result. The Hub's own parameter count and file sizes win over the index: DeepSeek-V3's
    index declares twice the size of the files it describes.
    """
    info = info or {}
    rope_theta = _flat_rope_theta(config)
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

    quantization_config = config.get("quantization_config")
    checkpoint_bytes = None
    checkpoint_bytes_source = "hf index total_size"
    param_count = None
    source = "geometry_estimate"
    if index:
        total_size = (index.get("metadata") or {}).get("total_size")
        if total_size:
            checkpoint_bytes = int(total_size)
            quant_bytes = storage_bytes_per_param(quantization_config)
            if quant_bytes:
                param_count = int(checkpoint_bytes / quant_bytes)
                source = "safetensors_index ({} storage, {} bytes/param)".format(
                    quantization_config.get("quant_method"), quant_bytes)
            elif quantization_config:
                # Quantized, but in a format this module cannot measure. Reading the
                # index anyway would report the compute-dtype miscount as a measured
                # fact; the architecture estimate below is at least honest about what
                # it is.
                source = "geometry_estimate (unreadable quantization_config)"
            else:
                bytes_per_param = DTYPE_BYTES.get(torch_dtype, 2)
                param_count = checkpoint_bytes // bytes_per_param
                source = "safetensors_index"
    if info.get("safetensors_bytes"):
        checkpoint_bytes = info["safetensors_bytes"]
        checkpoint_bytes_source = "hf safetensors file sizes"
    if info.get("safetensors_params"):
        param_count = info["safetensors_params"]
        source = "safetensors metadata (Hugging Face API)"
    elif info.get("gguf_params"):
        param_count = info["gguf_params"]
        source = "gguf metadata (Hugging Face API)"
    if param_count is None:
        experts = [key for key in MOE_CONFIG_KEYS
                   if isinstance(config.get(key), int) and config[key] > 1]
        if experts:
            raise UnsupportedArchitecture(
                "{}: this is a mixture-of-experts model ({}={}) and its parameter count "
                "could not be read from the repository. The geometry estimate only "
                "describes dense models and would under-size it many times over; do not "
                "guess a value.".format(repo_id, experts[0], config[experts[0]])
            )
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
        checkpoint_bytes=checkpoint_bytes,
        checkpoint_bytes_source=checkpoint_bytes_source,
        quant_method=str((quantization_config or {}).get("quant_method") or "unnamed")
        if isinstance(quantization_config, dict) and quantization_config else "",
        native_quant=native_quant(quantization_config),
        weight_format=info.get("weight_format", ""),
        gated=info.get("gated"),
        rope_theta=rope_theta,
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


def _positive_int(value):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _refuses_anonymous(info):
    """What a container with no HF_TOKEN would meet. `gated` is False, "auto" or "manual";
    the metadata itself answers 200 to anyone, so the status code says nothing."""
    return bool(info.get("gated") or info.get("private"))


def _weight_format(names, gguf_weights):
    """Which kind of weights the repository holds: "gguf", "safetensors", "mixed" or "".

    Decided from the files, never from whether config.json exists: many GGUF conversions
    ship one, and serving those with vLLM is a boot failure on a billing GPU.
    """
    framework = any(
        name.lower().endswith(".safetensors")
        or (name.rsplit("/", 1)[-1].startswith("pytorch_model") and name.endswith(".bin"))
        for name in names)
    if gguf_weights:
        return "mixed" if framework else "gguf"
    return "safetensors" if framework else ""


def fetch_repo_info(repo_id, token=None, opener=None):
    """Repository metadata: files and sizes, parameter count, gating, and base model.

    `base_model` comes from the model card, which is how a GGUF conversion names the
    repository it was built from.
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
    safetensors = info.get("safetensors")
    safetensors = safetensors if isinstance(safetensors, dict) else {}
    gguf_metadata = info.get("gguf")
    gguf_metadata = gguf_metadata if isinstance(gguf_metadata, dict) else {}
    return {
        "repo_id": repo_id,
        "files": tuple(names),
        "weight_format": _weight_format(names, weights),
        "safetensors_params": _positive_int(safetensors.get("total")),
        "safetensors_bytes": _positive_int(safetensors.get("totalFileSize")),
        "gguf_params": _positive_int(gguf_metadata.get("total")),
        "gated": _refuses_anonymous(info),
        "gguf_files": tuple(sorted(weights)),
        "mmproj_files": tuple(sorted(mmproj)),
        "base_model": base_model.strip() if base_model and base_model.strip() else None,
        "file_sizes": file_sizes,
    }


def whoami(token, opener=None):
    """Validate an HF token. Returns the account name, or None when the token is bad.

    A token that has been revoked or mistyped is indistinguishable from no token at all
    until a gated download 401s inside the container - which happens after the inbound
    transfer has been billed in full.
    """
    opener = opener or _default_opener()
    try:
        info = _fetch_json(
            opener, "{}/api/whoami-v2".format(HF_BASE), token, required=True)
    except GatedModelError:
        return None
    return (info or {}).get("name") or (info or {}).get("email") or "(unnamed account)"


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
        "file_sizes": info["file_sizes"],
        "gated": info["gated"],
        "is_gguf": info["weight_format"] == "gguf",
    }


def _geometry_from_gguf_repo(repo_id, config_url, token, opener):
    """Size a GGUF-only repository against the base repository its card names.

    Used when a GGUF conversion ships no config.json, or a stub without the geometry. The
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
            "{} is a GGUF-only repository: it has no usable config.json, and its model card names "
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
        **_gguf_fields(info)
    )


def _gguf_fields(info):
    """What a GGUF repository serves. The base checkpoint's size and quantization are
    cleared: they describe files this deployment never downloads."""
    return {
        "weight_format": "gguf",
        "gated": info["gated"],
        "gguf_files": info["gguf_files"],
        "mmproj_files": info["mmproj_files"],
        "file_sizes": tuple(sorted(info["file_sizes"].items())),
        "checkpoint_bytes": None,
        "quant_method": "",
        "native_quant": None,
    }


def fetch_geometry(repo_id, token=None, opener=None, follow_gguf_base=True):
    """Fetch config.json, the repository metadata, and the safetensors index if present."""
    opener = opener or _default_opener()
    quoted = urllib.parse.quote(repo_id, safe="/")
    config_url = "{}/{}/resolve/main/config.json".format(HF_BASE, quoted)
    index_url = "{}/{}/resolve/main/model.safetensors.index.json".format(HF_BASE, quoted)
    config = _fetch_json(opener, config_url, token, required=not follow_gguf_base)
    if config is None:
        # No config.json. The one repository shape where that is recoverable rather than a
        # typo is a GGUF conversion, whose card names the repository to size against.
        return _geometry_from_gguf_repo(repo_id, config_url, token, opener)
    try:
        info = fetch_repo_info(repo_id, token=token, opener=opener)
    except RepoNotFoundError:
        info = None
    if info and info["weight_format"] == "gguf":
        try:
            return replace(parse_config(repo_id, config, None, info), **_gguf_fields(info))
        except UnsupportedArchitecture:
            if not follow_gguf_base:
                raise
            return _geometry_from_gguf_repo(repo_id, config_url, token, opener)
    index = _fetch_json(opener, index_url, token, required=False)
    geometry = parse_config(repo_id, config, index, info)
    if info and info["weight_format"] == "mixed":
        # Safetensors are what gets served by default, but --hf-file may name a .gguf.
        geometry = replace(
            geometry, gguf_files=info["gguf_files"], mmproj_files=info["mmproj_files"],
            file_sizes=tuple(sorted(info["file_sizes"].items())))
    return geometry
