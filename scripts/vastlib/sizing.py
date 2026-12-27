"""Pure VRAM and throughput math.

All quantities are bytes. Conversion to GB (10^9) or GiB (2^30) happens only at
display time and the unit is always named, because "16 GB" and "16 GiB" differ by
7% and that is the width of a fit/no-fit decision.

The GPU catalog holds slow-moving hardware facts only. Prices never appear here;
they come from a live offer search.
"""

import re
from dataclasses import dataclass

from vastlib import stacks

BYTES_PER_GB = 1_000_000_000
BYTES_PER_GIB = 1024 ** 3
BYTES_PER_MIB = 1024 ** 2

BYTES_PER_PARAM = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "awq-int4": 0.5,
    "gptq-int4": 0.5,
    "gguf-q4_k_m": 0.62,  # published files measure 0.60-0.62, not a flat half byte
}

# Extra bytes vLLM/SGLang reserve beyond weights and KV: CUDA graphs, NCCL buffers,
# the framework's own allocations. Deliberately generous - underestimating here is
# what produces a startup OOM ten minutes into a weight download.
FRAMEWORK_FIXED_BYTES = {
    "vllm": 2 * BYTES_PER_GIB,
    "sglang": 2 * BYTES_PER_GIB,
    "llamacpp": 1 * BYTES_PER_GIB,
}
CUDA_GRAPH_RESERVE_BYTES = 1 * BYTES_PER_GIB

# Every server keeps the KV cache at the model's own 16-bit dtype unless told otherwise, and
# no launch command here tells it otherwise. Quantizing the weights does not shrink it.
KV_DTYPE_BYTES = 2.0


@dataclass(frozen=True)
class Gpu:
    name: str
    vram_bytes: int
    bandwidth_bytes_s: int
    supports_fp8: bool
    arch: str
    # What vast.ai reports as gpu_ram for this card, in MiB: usually a little under the
    # nominal size, and the lower of the two figures where ECC makes it vary (L40S). Fit and
    # the offer search both use it; a search at the nominal size excludes the card itself.
    reported_mib: int
    supports_bf16: bool = True

    @property
    def reported_bytes(self):
        return self.reported_mib * BYTES_PER_MIB


def _gib(count):
    return int(count * BYTES_PER_GIB)


def _gb_s(count):
    return int(count * BYTES_PER_GB)


GPU_CATALOG = {
    "RTX_3090": Gpu("RTX 3090", _gib(24), _gb_s(936), False, "Ampere", 24576),
    "RTX_4090": Gpu("RTX 4090", _gib(24), _gb_s(1008), True, "Ada", 24564),
    "RTX_5090": Gpu("RTX 5090", _gib(32), _gb_s(1792), True, "Blackwell", 32607),
    "RTX_A6000": Gpu("RTX A6000", _gib(48), _gb_s(768), False, "Ampere", 49140),
    "L40S": Gpu("L40S", _gib(48), _gb_s(864), True, "Ada", 46068),
    "A100_40GB": Gpu("A100 PCIE", _gib(40), _gb_s(1555), False, "Ampere", 40960),
    "A100_80GB": Gpu("A100 SXM4", _gib(80), _gb_s(2039), False, "Ampere", 81920),
    "H100_80GB": Gpu("H100 SXM", _gib(80), _gb_s(3350), True, "Hopper", 81559),
    "H200": Gpu("H200", _gib(141), _gb_s(4800), True, "Hopper", 143771),
}

MAX_TENSOR_PARALLEL = 8

# Architecture generations older than Ampere/Turing's tensor-core successors do
# not execute bf16 or fp8 matmuls on tensor cores at all. These commodity cards
# show up as vast.ai offers but are deliberately not carried as GPU_CATALOG
# entries (we do not recommend renting them), so a plain catalog lookup would
# never see them. Recognise them by name substring so the offer filter can still
# rule them out, rather than only ruling in what happens to be in the catalog.
LEGACY_ARCH_PATTERNS = (
    "V100", "P100", "P40", "P4", "K80", "K40", "M60", "M40",
    "TITAN V", "TITAN XP", "TITAN X", "GTX", "T4", "RTX 20",
    "TITAN RTX",
)

# Turing-era professional cards (Quadro RTX 6000 / Quadro RTX 8000) use the
# bare "RTX 6000" / "RTX 8000" naming vast.ai reports (after _normalize_gpu_name
# strips "QUADRO" and any leading "Q"). That bare form collides textually with
# two newer cards that ARE bf16/fp8 capable: Ampere's "RTX A6000" (no space
# before the digits - "RTX 6000" is never a substring of "RTX A6000") and Ada's
# "RTX 6000 Ada"/"RTX 6000 Ada Generation". The negative lookahead excludes the
# Ada name explicitly so only the bare Turing card is caught.
LEGACY_ARCH_REGEXES = (
    re.compile(r"\bRTX 6000\b(?! ADA)"),
    re.compile(r"\bRTX 8000\b(?! ADA)"),
)


def _normalize_gpu_name(name):
    """Fold vendor-prefix and punctuation noise out of a vast.ai gpu_name string."""
    text = re.sub(r"[^A-Z0-9]+", " ", (name or "").upper())
    text = re.sub(r"\bTESLA\b", "", text)
    text = re.sub(r"\bQUADRO\b", "", text)
    return " ".join(text.split())


def _match_catalog_entry(gpu_name):
    """Fuzzy-match a vast.ai gpu_name against GPU_CATALOG; None if unrecognised."""
    normalized = _normalize_gpu_name(gpu_name)
    if not normalized:
        return None
    for gpu in GPU_CATALOG.values():
        catalog_norm = _normalize_gpu_name(gpu.name)
        if catalog_norm == normalized or catalog_norm in normalized or normalized in catalog_norm:
            return gpu
    return None


def gpu_supports_quant(gpu_name, quant):
    """Whether a vast.ai `gpu_name` string is hardware-capable of `quant`.

    Matches fuzzily against GPU_CATALOG first, since that carries the truthful,
    per-card facts. A name not in the catalog but recognisable as a known legacy
    architecture (Volta/Pascal/Kepler/Turing) is still correctly ruled incapable
    of bf16/fp8 via LEGACY_ARCH_PATTERNS, even though we do not catalog it. Any
    other UNRECOGNISED name is treated as capable: silently hiding an offer we
    cannot classify would make the tool look like it found nothing, which is
    worse than showing a card we are unsure about.
    """
    if quant not in ("bf16", "fp8"):
        return True
    entry = _match_catalog_entry(gpu_name)
    if entry is not None:
        return entry.supports_bf16 if quant == "bf16" else entry.supports_fp8
    normalized = _normalize_gpu_name(gpu_name)
    for pattern in LEGACY_ARCH_PATTERNS:
        if pattern in normalized:
            return False
    for regex in LEGACY_ARCH_REGEXES:
        if regex.search(normalized):
            return False
    return True


def is_legacy_arch(gpu_name):
    """Whether a vast.ai gpu_name is a pre-Ampere card, for advisory annotation only.

    Recognition reuses LEGACY_ARCH_PATTERNS / LEGACY_ARCH_REGEXES rather than deriving a
    second generational boundary: those are the cards this bundle already classifies, and
    inventing a different cut-off would be a hardware claim the catalog cannot support.

    This does NOT hide an offer. A V100 runs int8 - slowly, and its long-context prefill
    is where the generational gap bites hardest. gpu_supports_quant already returns True
    for every quantization outside bf16 and fp8, which is why an int8 plan can rank a
    V100 first; the answer is to make the gap visible, not to decide for the operator.

    An unrecognised name is NOT annotated, the same posture gpu_supports_quant takes.
    """
    entry = _match_catalog_entry(gpu_name)
    if entry is not None:
        # The catalog holds no pre-Ampere card, so any match is current-generation.
        return False
    normalized = _normalize_gpu_name(gpu_name)
    if not normalized:
        return False
    for pattern in LEGACY_ARCH_PATTERNS:
        if pattern in normalized:
            return True
    for regex in LEGACY_ARCH_REGEXES:
        if regex.search(normalized):
            return True
    return False


def gb(byte_count):
    """Bytes -> decimal gigabytes (10^9), the unit vendors quote model sizes in."""
    return byte_count / BYTES_PER_GB


def gib(byte_count):
    """Bytes -> binary gibibytes (2^30), the unit VRAM is quoted in."""
    return byte_count / BYTES_PER_GIB


def weights_bytes(param_count, quant):
    if quant not in BYTES_PER_PARAM:
        raise ValueError(
            "unknown quantization {!r}; known: {}".format(
                quant, ", ".join(sorted(BYTES_PER_PARAM))
            )
        )
    return int(param_count * BYTES_PER_PARAM[quant])


def serving_weight_bytes(geometry, quant):
    """Measured bytes of the weights that get loaded when known, else params x width."""
    measured = getattr(geometry, "weight_bytes", None)
    return int(measured) if measured else weights_bytes(geometry.param_count, quant)


def cache_layers(geometry):
    """Layers that hold a growing KV cache; num_layers when the config does not say.

    None means undetermined and falls back to every layer. Zero is a real answer - a fully
    recurrent model caches nowhere - so it must not be confused with the fallback.
    """
    count = getattr(geometry, "num_cache_layers", None)
    if count is None:
        return geometry.num_layers
    return max(0, min(int(count), geometry.num_layers))


def kv_cache_bytes(geometry, context, concurrency, kv_dtype_bytes=2.0):
    """2 (K and V) * caching_layers * kv_heads * head_dim * dtype * context * concurrency.

    Reads num_key_value_heads, so GQA and MLA models are not overestimated as MHA.

    Multiplies by the number of layers that actually hold a KV cache, not by every layer.
    Hybrid architectures interleave linear-attention or SSM layers whose state is a fixed
    size per sequence; counting those as full attention overestimates a long-context plan
    several-fold and steers the recommendation into a more expensive GPU class. The count
    comes from the model's own `layer_types`, and geometry.cache_layers_source records
    whether that was read or assumed. See recurrent_state_bytes for the other half.
    """
    return int(
        2
        * cache_layers(geometry)
        * geometry.num_key_value_heads
        * geometry.head_dim
        * kv_dtype_bytes
        * context
        * concurrency
    )


def recurrent_state_bytes(geometry, concurrency, state_dtype_bytes=2.0):
    """Fixed per-sequence state held by the layers that do not keep a KV cache.

    A linear-attention or SSM layer carries a head_dim x head_dim matrix per KV head that
    does not grow with context. Approximated, and small either way: it is included so a
    hybrid model's non-attention layers are charged something rather than nothing.
    """
    linear_layers = max(geometry.num_layers - cache_layers(geometry), 0)
    return int(
        linear_layers
        * geometry.num_key_value_heads
        * geometry.head_dim
        * geometry.head_dim
        * state_dtype_bytes
        * concurrency
    )


def overhead_bytes(geometry, concurrency, stack):
    """Activations + CUDA graph reserve + framework fixed allocation."""
    activations = int(2 * concurrency * geometry.hidden_size * geometry.num_layers * 2)
    fixed = FRAMEWORK_FIXED_BYTES.get(stack, FRAMEWORK_FIXED_BYTES["vllm"])
    return activations + CUDA_GRAPH_RESERVE_BYTES + fixed


def total_required_bytes(geometry, quant, context, concurrency, stack, num_gpus=1):
    """Return total model memory, charging each TP rank its own overhead.

    Weights and KV cache are sharded across tensor-parallel ranks, so their
    contribution to the total remains unchanged. CUDA-graph and framework
    allocations are per rank and therefore scale with ``num_gpus``.
    """
    weights = serving_weight_bytes(geometry, quant)
    cache = kv_cache_bytes(geometry, context, concurrency, KV_DTYPE_BYTES)
    recurrent = recurrent_state_bytes(geometry, concurrency, KV_DTYPE_BYTES)
    overhead = overhead_bytes(geometry, concurrency, stack)
    return {
        "weights": weights,
        "kv_cache": cache,
        "recurrent_state": recurrent,
        "overhead": overhead,
        "total": weights + cache + recurrent + overhead * num_gpus,
        "kv_dtype_bytes": KV_DTYPE_BYTES,
        "cache_layers": cache_layers(geometry),
        "cache_layers_source": getattr(geometry, "cache_layers_source", "all_layers"),
    }


def tp_is_valid(geometry, tp):
    """Tensor parallelism requires both head counts to divide evenly."""
    if tp < 1 or tp > MAX_TENSOR_PARALLEL:
        return False
    if tp & (tp - 1) != 0:
        return False
    return geometry.num_attention_heads % tp == 0 and geometry.num_key_value_heads % tp == 0


def viable_configs(geometry, quant, context, concurrency, stack, max_gpus=None):
    """Every (gpu, count) pair that fits, cheapest-to-satisfy first by total VRAM.

    "Fits" means inside the share of the card the server is launched with (see
    stacks.memory_fraction), not inside the whole card: vLLM never touches the rest.

    max_gpus is a CEILING, not a pin: sizing's job is to find what fits, so `max_gpus=1`
    expresses "price this on one card" exactly while `max_gpus=2` still lets a single-card
    answer win when one exists. It matters most for llama.cpp, where multi-GPU tensor
    split is materially less efficient than vLLM's tensor parallelism.
    """
    results = []
    if max_gpus is None:
        ceiling = MAX_TENSOR_PARALLEL
    else:
        ceiling = int(max_gpus)
        if ceiling < 1:
            raise ValueError(
                "--max-gpus must be at least 1; got {}. A ceiling below 1 GPU cannot "
                "fit any configuration.".format(ceiling)
            )
    for key, gpu in GPU_CATALOG.items():
        if quant == "fp8" and not gpu.supports_fp8:
            continue
        for count in (1, 2, 4, 8):
            if count > ceiling:
                break
            if not tp_is_valid(geometry, count):
                continue
            breakdown = total_required_bytes(
                geometry, quant, context, concurrency, stack, num_gpus=count
            )
            required = breakdown["total"]
            usable = int(gpu.reported_bytes * count * stacks.memory_fraction(stack))
            if required > usable:
                continue
            results.append({
                "gpu_key": key,
                "gpu_name": gpu.name,
                "num_gpus": count,
                "vram_bytes_total": gpu.vram_bytes * count,
                "usable_bytes": usable,
                "required_bytes": required,
                "headroom_bytes": usable - required,
                "utilization": required / usable,
                "breakdown": breakdown,
            })
            break  # smallest count that fits for this card
    results.sort(key=lambda item: (item["vram_bytes_total"], item["num_gpus"]))
    return results


def min_vram_gib(configs, chosen):
    """Per-GPU VRAM floor for the offer search, in GiB as vast.ai reports it.

    The smallest reported size among cards of the chosen nominal size and count. Each of
    them passed the fit test, so an offer at or above this floor fits too.
    """
    return round(min(
        GPU_CATALOG[config["gpu_key"]].reported_mib for config in configs
        if config["num_gpus"] == chosen["num_gpus"]
        and config["vram_bytes_total"] == chosen["vram_bytes_total"]
    ) / 1024.0, 3)


def decode_tokens_per_second(geometry, quant, gpu, num_gpus, concurrency):
    """Decode-throughput estimate from memory bandwidth.

    Decoding one token reads the whole weight set once, so tokens/s is roughly
    bandwidth / weight bytes. Real systems land below this; batching amortises the
    read across concurrent streams. Always returned with its error band - this is
    an estimate and must be labelled as one wherever it is shown.
    """
    weights = serving_weight_bytes(geometry, quant)
    total_bandwidth = gpu.bandwidth_bytes_s * num_gpus
    efficiency = 0.75 if num_gpus == 1 else 0.65  # TP adds cross-GPU synchronisation
    per_stream = (total_bandwidth / max(weights, 1)) * efficiency
    batch_gain = min(concurrency, 32) ** 0.6
    aggregate = per_stream * batch_gain
    per_stream_batched = aggregate / max(concurrency, 1)
    return {
        "per_stream": round(max(per_stream_batched, per_stream / max(concurrency, 1)), 1),
        "aggregate": round(aggregate, 1),
        "basis": "bandwidth-bound: {:.0f} GB/s / {:.1f} GB weights, {:.0f}% efficiency".format(
            gb(total_bandwidth), gb(weights), efficiency * 100
        ),
        "error_band": "+/-30%",
    }


# Unpacked-image disk allowances, per serving stack. These are approximate and
# derived from the actual images pinned in stacks.IMAGES (vLLM and SGLang ship
# a full CUDA/cuDNN/PyTorch userspace and are large; llama.cpp's CUDA image is
# far smaller). Revisit these numbers if the pinned images in stacks.py change.
IMAGE_DISK_ALLOWANCE_GB = {
    "vllm": 25,
    "sglang": 25,
    "llamacpp": 5,
}
DEFAULT_IMAGE_DISK_ALLOWANCE_GB = IMAGE_DISK_ALLOWANCE_GB["vllm"]


def recommended_disk_gb(param_count, quant, stack="vllm", checkpoint_bytes=None):
    """Weights plus room for the download, the serving image, and the HF cache copy.

    `checkpoint_bytes` is the measured on-disk size of the published files. When it
    is known it wins over the params x bytes-per-param arithmetic, because what lands on
    the volume is the checkpoint as published, not the checkpoint as this plan intends to
    serve it: a bf16 repository served with --quant fp8 is still downloaded at bf16.
    """
    weights_gb = gb(weights_bytes(param_count, quant))
    if checkpoint_bytes:
        weights_gb = max(weights_gb, gb(checkpoint_bytes))
    image_gb = IMAGE_DISK_ALLOWANCE_GB.get(stack, DEFAULT_IMAGE_DISK_ALLOWANCE_GB)
    return int(max(30, weights_gb * 2 + 20 + image_gb))


# Billed transfer volume for a container image pull, per serving stack. Deliberately
# SEPARATE from IMAGE_DISK_ALLOWANCE_GB above: that one is a disk allowance, padded so a
# pull cannot run the volume out of space. Reusing a padded figure as a billed transfer
# volume would overstate the bill. These are compressed-layer approximations for the
# images pinned in stacks.IMAGES; revisit them if those pins change.
IMAGE_DOWNLOAD_GB = {
    "vllm": 8,
    "sglang": 8,
    "llamacpp": 2,
}
DEFAULT_IMAGE_DOWNLOAD_GB = IMAGE_DOWNLOAD_GB["vllm"]


_SHARD_RE = re.compile(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", re.IGNORECASE)


def file_size_with_shards(geometry, name):
    """Bytes of one GGUF model, summing a split file's shards; None when unknown.

    A split model is named by its first shard and llama.cpp fetches the rest, so the size of
    the named file alone would understate both the VRAM and the download.
    """
    match = _SHARD_RE.match(name)
    if not match:
        return geometry.file_size(name)
    shards = ["{}-{:05d}-of-{}.gguf".format(match.group(1), number, match.group(2))
              for number in range(1, int(match.group(2)) + 1)]
    sizes = [geometry.file_size(shard) for shard in shards]
    return None if any(size is None for size in sizes) else sum(sizes)


def download_gb(geometry, quant, stack, hf_file=None, mmproj_file=None, no_mmproj=False):
    """Estimated one-off inbound transfer for a deployment: (gb, source_string).

    This is an ESTIMATE and its source string is what makes that auditable, in the same
    style as geometry.param_count_source. Two bases exist:

      "hf file sizes"  - the real byte sizes of the exact .gguf files this plan will load,
                         read from the repository's blob listing. Only reachable when the
                         file is named, because -hf alone resolves server-side and we do
                         not know which file it would pick.
      "weights_bytes"  - params x bytes-per-param, the same arithmetic sizing already
                         does for VRAM. Used for safetensors stacks, and as the fallback
                         whenever a size lookup was gated, failed, or returned nothing.

    Never raises: a failed size lookup must not fail sizing. Egress is deliberately not
    estimated - inference response volume is unknowable at plan time.
    """
    image_gb = IMAGE_DOWNLOAD_GB.get(stack, DEFAULT_IMAGE_DOWNLOAD_GB)
    image_note = "{} GB {} image allowance".format(image_gb, stack)

    weights_source = "weights_bytes({})".format(quant)
    if stack == "llamacpp" and not hf_file:
        weights_gb = gb(weights_bytes(geometry.param_count, quant))
        source = "{} + {} (no --hf-file named)".format(weights_source, image_note)
        return round(weights_gb + image_gb, 2), source

    if stack == "llamacpp":
        wanted = [hf_file]
        if mmproj_file and not no_mmproj:
            wanted.append(mmproj_file)
        sizes = [file_size_with_shards(geometry, name) for name in wanted]
        if all(size is not None for size in sizes):
            files_gb = gb(sum(sizes))
            return (round(files_gb + image_gb, 2),
                    "hf file sizes + {}".format(image_note))

    checkpoint_bytes = getattr(geometry, "checkpoint_bytes", None)
    if checkpoint_bytes:
        # The measured size of the published safetensors. What gets pulled over the
        # wire is the checkpoint as it exists in the repository - a bf16 repository served
        # with --quant fp8 is still transferred at bf16 - so this beats the arithmetic.
        return (round(gb(checkpoint_bytes) + image_gb, 2),
                "{} + {}".format(getattr(geometry, "checkpoint_bytes_source",
                                         "hf index total_size"), image_note))
    weights_gb = gb(weights_bytes(geometry.param_count, quant))
    return round(weights_gb + image_gb, 2), "{} + {}".format(weights_source, image_note)
