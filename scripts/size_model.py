"""Turn a model id plus requirements into a sizing report and a deploy plan.

Every number here is derived from the model's own config.json or from arithmetic
performed in this process. Nothing is recalled. Prices never appear: they come from
a live offer search (find_offers.py).
"""

import argparse
import json
import sys
from dataclasses import replace

from vastlib import console, hf, paths, sizing, stacks

DEFAULT_CONTEXT_CAP = 32768


def serving_is_gguf(geometry, requirements):
    """Whether the artifact to be served is a GGUF repository rather than safetensors.

    `serving_repo_is_gguf` is the authoritative answer when present: main() reads it live
    from the served repository, which is the only way to know for a --serve-model target
    that the sizing never touched. Next comes the sized repository's own file list. The
    rest are inferences from what the operator asked for - a borrowed geometry (only a
    GGUF conversion gets there), a named .gguf file, or a GGUF quantization.
    """
    if requirements.get("serving_repo_is_gguf") is not None:
        return bool(requirements["serving_repo_is_gguf"])
    return bool(
        geometry.weight_format == "gguf"
        or geometry.geometry_is_borrowed()
        or requirements.get("hf_file")
        or str(requirements.get("quantization", "")).startswith("gguf")
    )


def resolve_stack(geometry, requirements):
    """The serving stack, with GGUF forced onto the only stack that can load it.

    select_stack routes on the quantization name alone, so a Q8_0 conversion sized as
    --quant int8 would otherwise be planned onto vLLM, which needs a config.json the GGUF
    repository does not have - a boot failure on a paid instance, with the report
    cheerfully listing the .gguf files one screen above it.
    """
    stack = requirements.get("stack") or stacks.select_stack(requirements)["stack"]
    if stack == "sglang" and resolve_context(geometry, requirements)[1]:
        if requirements.get("stack"):
            raise ValueError(
                "--stack sglang cannot extend a context: SGLang has no --rope-scaling "
                "argument and would exit at boot. Re-run with --stack vllm.")
        stack = "vllm"
    if serving_is_gguf(geometry, requirements) and stack != "llamacpp":
        if requirements.get("stack"):
            served = requirements.get("serving_model") or geometry.repo_id
            if requirements.get("serving_repo_is_gguf"):
                reason = "{} is a GGUF repository".format(served)
            elif requirements.get("hf_file"):
                reason = "--hf-file names a GGUF file to load"
            else:
                reason = "{} is a GGUF repository".format(served)
            raise ValueError(
                "{} and --stack {} cannot load GGUF weights. Only llama.cpp can. Re-run "
                "with --stack llamacpp, or size a safetensors repository for {}.".format(
                    reason, stack, stack)
            )
        stack = "llamacpp"
    return stack


def _served_elsewhere(geometry, requirements):
    """--serve-model named a repository whose weights this sizing never read."""
    served = requirements.get("serving_model")
    return bool(served) and served != geometry.repo_id


def _gguf_file(geometry, requirements):
    """The .gguf file llama.cpp will load, or None when the choice is not certain."""
    named = requirements.get("hf_file")
    if named:
        if geometry.gguf_files and named not in geometry.gguf_files:
            raise ValueError(
                "--hf-file {} is not in the repository, so llama.cpp would fail to load it. "
                "Its GGUF files are: {}.".format(named, ", ".join(geometry.gguf_files)))
        return named
    candidates = geometry.gguf_files
    if len(candidates) > 1 and (requirements.get("quantization") or "").lower() in (
            "", "gguf-q4_k_m"):
        # -hf with no file named resolves to Q4_K_M.
        candidates = [name for name in candidates if "q4_k_m" in name.lower()]
    return candidates[0] if len(candidates) == 1 else None


def resolve_weights(geometry, requirements, stack):
    """What the server will hold in memory: (geometry, quantization).

    --quant describes a checkpoint only when the server is the one applying it. A GGUF
    file and a pre-quantized checkpoint are already whatever size they are, and that size
    is published, so it is recorded on the returned geometry and used instead of
    params x bytes-per-param.
    """
    quant = requirements.get("quantization")
    if stack == "llamacpp":
        if not quant:
            # Q4_K_M is what -hf resolves to when no file is named.
            quant = "gguf-q4_k_m" if serving_is_gguf(geometry, requirements) else "bf16"
        name = _gguf_file(geometry, requirements)
        size = sizing.file_size_with_shards(geometry, name) if name else None
        if size:
            source = "size of {}".format(name)
            projectors = [] if requirements.get("no_mmproj") else (
                [requirements["mmproj_file"]] if requirements.get("mmproj_file")
                else geometry.mmproj_files)
            # -hf pulls one projector by itself; with several, charge for the largest.
            projector_size = max(
                [geometry.file_size(item) or 0 for item in projectors], default=0)
            if projector_size:
                size += projector_size
                source += " + its multimodal projector"
            geometry = replace(geometry, weight_bytes=size, weight_bytes_source=source)
        return geometry, quant
    if geometry.quant_method and not _served_elsewhere(geometry, requirements):
        quant = geometry.native_quant or quant
        if geometry.checkpoint_bytes:
            geometry = replace(
                geometry, weight_bytes=geometry.checkpoint_bytes,
                weight_bytes_source="on-disk size; already quantized ({}), so --quant does "
                                    "not apply".format(geometry.quant_method))
    return geometry, quant or "bf16"


def launch_blocker(geometry, requirements, stack, quant):
    """Why this plan could not boot, or None. Sizing still answers; deploy.py refuses.

    None for a --serve-model target: its weights were never read, so nothing is known.
    """
    if _served_elsewhere(geometry, requirements):
        return None
    if stack == "llamacpp":
        if geometry.weight_format == "safetensors":
            return ("{} holds no .gguf file and llama.cpp loads nothing else. Name a GGUF "
                    "conversion with --serve-model.".format(geometry.repo_id))
        return None
    if not geometry.quant_method and quant in ("int8", "awq-int4", "gptq-int4"):
        return ("{} is not published as {}, and {} cannot convert it while loading. Use "
                "--quant fp8, or name a repository already in that format with "
                "--serve-model.".format(geometry.repo_id, quant, stack))
    return None


def resolve_context(geometry, requirements):
    """The context to plan for, and the extension block that records going past native.

    Returns (context, context_extension_or_None). max_position_embeddings was previously
    read only as a DEFAULT and never compared against a context the operator asked for,
    so a 500k request against a 262k model produced no warning, no rope-scaling arguments
    in the launch command, and a ~2.1x price consequence.

    Refusing rather than warning follows the bundle's established posture - resolve_stack
    refuses a GGUF repo on a safetensors stack, preflight refuses a deployment with no
    registered SSH key, stacks.server_args refuses a foreign flag. A silent over-request
    is expensive exactly when the operator is trying to learn what a context costs, and
    the flag keeps YaRN available to anyone who wants it while making the choice appear
    in the shell history.
    """
    native = int(geometry.max_position_embeddings)
    context = int(requirements.get("max_context") or min(native, DEFAULT_CONTEXT_CAP))
    if context <= native:
        return context, None
    if not requirements.get("allow_context_extension"):
        raise ValueError(
            "{} was trained with a maximum context of {} tokens, but {} was requested. "
            "Serving beyond the trained maximum needs RoPE/YaRN extension, which "
            "degrades quality and prices hardware you may not need. Either re-run with "
            "--context {} to use the native maximum, or pass "
            "--allow-context-extension to accept the extension and have the launch "
            "command emit the rope-scaling arguments for it.".format(
                geometry.repo_id, native, context, native)
        )
    if geometry.rope_theta is None:
        raise ValueError(
            "{} keeps its RoPE settings per layer type or in a nested text_config, so the "
            "extension arguments this bundle writes would not reach them. Re-run with "
            "--context {} to use the native maximum.".format(geometry.repo_id, native))
    return context, {
        "native": native,
        "requested": context,
        "factor": context / float(native),
        "rope_theta": geometry.rope_theta,
    }


def build_plan(geometry, requirements):
    stack = resolve_stack(geometry, requirements)
    geometry, quant = resolve_weights(geometry, requirements, stack)
    context, context_extension = resolve_context(geometry, requirements)
    concurrency = int(requirements.get("concurrency", 4))

    max_gpus = requirements.get("max_gpus")
    configs = sizing.viable_configs(
        geometry, quant, context, concurrency, stack, max_gpus=max_gpus)
    if not configs:
        breakdown = sizing.total_required_bytes(
            geometry, quant, context, concurrency, stack, num_gpus=1
        )
        ceiling_note = ""
        if max_gpus is not None:
            ceiling_note = (" The search was also capped at {} GPU(s) by --max-gpus; "
                            "raising or dropping that flag is another relaxation."
                            .format(int(max_gpus)))
        raise ValueError(
            "no GPU configuration in the catalog fits {} at {} with {} tokens of context "
            "and concurrency {}: it needs {:.1f} GB. The binding constraint is context x "
            "concurrency (KV cache = {:.1f} GB). Try a shorter context, lower concurrency, "
            "or a smaller quantization.{}".format(
                geometry.repo_id, quant, context, concurrency,
                sizing.gb(breakdown["total"]), sizing.gb(breakdown["kv_cache"]),
                ceiling_note,
            )
        )

    chosen = configs[0]
    breakdown = sizing.total_required_bytes(
        geometry, quant, context, concurrency, stack,
        num_gpus=chosen["num_gpus"],
    )
    gpu = sizing.GPU_CATALOG[chosen["gpu_key"]]
    throughput = sizing.decode_tokens_per_second(
        geometry, quant, gpu, chosen["num_gpus"], concurrency
    )

    # Two distinct roles, kept in two fields. "model" is the artifact the server is told to
    # load; "geometry_model" is the repository the sizing arithmetic was read from. They are
    # the same repository for a safetensors deployment, which is what made conflating them
    # invisible - but a GGUF conversion carries no config.json, so its geometry comes from
    # the base repository while the thing served is the GGUF repository.
    serving_model = requirements.get("serving_model") or geometry.repo_id
    plan = {
        "model": serving_model,
        "geometry_model": geometry.geometry_repo_id or geometry.repo_id,
        "quantization": quant,
        "stack": stack,
        "requirements": {
            "max_context": context,
            "concurrency": concurrency,
            "ttft_ms_target": requirements.get("ttft_ms_target"),
            "budget_usd_hr": requirements.get("budget_usd_hr"),
            "prompt_completion_ratio": requirements.get("prompt_completion_ratio", 10),
            "interruptible": bool(requirements.get("interruptible", False)),
        },
        "memory": {
            "weights_gb": round(sizing.gb(breakdown["weights"]), 2),
            "kv_cache_gb": round(sizing.gb(breakdown["kv_cache"]), 2),
            "recurrent_state_gb": round(sizing.gb(breakdown["recurrent_state"]), 2),
            "overhead_gb": round(
                sizing.gb(breakdown["overhead"] * chosen["num_gpus"]), 2
            ),
            "total_required_gb": round(sizing.gb(breakdown["total"]), 2),
        },
        "gpu": {
            "min_vram_gb": sizing.min_vram_gib(configs, chosen),
            "tensor_parallel": chosen["num_gpus"],
            # What sizing considered, for the record. NOT sent to the offer search: only
            # min_vram_gb and tensor_parallel reach the API, and the returned offers
            # routinely contain GPUs absent from this list. It was named `candidates`,
            # which read as an enforced filter.
            "reference_gpus": [config["gpu_key"] for config in configs[:4]],
        },
        "disk_gb": sizing.recommended_disk_gb(
            # A measured size replaces the arithmetic rather than competing with it: an
            # int4 checkpoint must not reserve room for its bf16 equivalent.
            0 if geometry.weight_bytes else geometry.param_count, quant, stack,
            checkpoint_bytes=geometry.weight_bytes or geometry.checkpoint_bytes),
        "server_args": [],
        "estimates": {
            "decode_tok_s_per_stream": throughput["per_stream"],
            "aggregate_tok_s": throughput["aggregate"],
            "basis": "{}; {}".format(throughput["basis"], throughput["error_band"]),
        },
        "geometry": {
            "param_count": geometry.param_count,
            "param_count_source": geometry.param_count_source,
            "num_hidden_layers": geometry.num_layers,
            "num_cache_layers": sizing.cache_layers(geometry),
            "cache_layers_source": geometry.cache_layers_source,
            "hidden_size": geometry.hidden_size,
            "num_attention_heads": geometry.num_attention_heads,
            "num_key_value_heads": geometry.num_key_value_heads,
            "head_dim": geometry.head_dim,
            "max_position_embeddings": geometry.max_position_embeddings,
        },
    }
    # server_args is for operator extras only, and stacks.server_args appends it verbatim to
    # whichever server the plan names. Memory-headroom tuning is NOT stored here: it is
    # spelled differently by each stack and is derived in stacks.TUNING_ARGS instead.
    plan["server_args"] = []
    if geometry.quant_method and not _served_elsewhere(geometry, requirements):
        # Tells stacks to pass no --quantization: the checkpoint declares its own.
        plan["checkpoint_quant_method"] = geometry.quant_method
    blocker = launch_blocker(geometry, requirements, stack, quant)
    if blocker:
        plan["launch_blocker"] = blocker
    if requirements.get("hf_file"):
        plan["hf_file"] = requirements["hf_file"]
    if requirements.get("mmproj_file"):
        plan["mmproj_file"] = requirements["mmproj_file"]
    if requirements.get("no_mmproj"):
        plan["no_mmproj"] = True

    # The one-off inbound transfer this deployment will be billed for. Recorded here
    # because find_offers is the only place that has the per-GB rate, and it has no
    # geometry to derive a volume from. Estimated, and its basis travels with it.
    download, download_source = sizing.download_gb(
        geometry, quant, stack,
        hf_file=requirements.get("hf_file"),
        mmproj_file=requirements.get("mmproj_file"),
        no_mmproj=bool(requirements.get("no_mmproj")),
    )
    plan["artifact"] = {
        "download_gb": download,
        "download_gb_source": download_source,
        # Whether an anonymous reader is refused. Recorded here because deploy.py has to
        # know it offline: a gated repository with no HF_TOKEN in the container 401s only
        # after the whole checkpoint transfer has been billed and the GPU is renting.
        # None means it could not be determined, which is not the same as False.
        "weights_are_gated": requirements.get("weights_are_gated"),
    }
    if context_extension is not None:
        # Recorded here, NOT in server_args: stacks.server_args appends server_args
        # verbatim to whichever server the plan names, so a vLLM-only flag placed there
        # reaches llama-server and crash-loops a billing GPU. stacks derives the per-stack
        # spelling from this block instead - the same fix that produced TUNING_ARGS.
        plan["context_extension"] = context_extension
    return plan


def three_options(geometry, requirements):
    """Cheapest that fits, best value, and one with headroom."""
    stack = resolve_stack(geometry, requirements)
    geometry, quant = resolve_weights(geometry, requirements, stack)
    context, _ = resolve_context(geometry, requirements)
    concurrency = int(requirements.get("concurrency", 4))
    configs = sizing.viable_configs(
        geometry, quant, context, concurrency, stack, max_gpus=requirements.get("max_gpus"))
    if not configs:
        return []

    def identity(config):
        return config["gpu_name"], config["num_gpus"]

    cheapest = configs[0]
    selected = {identity(cheapest)}
    picks = [("cheapest", cheapest)]

    remaining = [config for config in configs if identity(config) not in selected]
    if remaining:
        best_value = min(
            remaining,
            key=lambda config: abs(config["utilization"] - 0.80),
        )
        selected.add(identity(best_value))
        picks.append(("best-value", best_value))

    remaining = [config for config in configs if identity(config) not in selected]
    if remaining:
        headroom = max(remaining, key=lambda config: config["headroom_bytes"])
        picks.append(("headroom", headroom))
    options = []
    for kind, config in picks:
        gpu = sizing.GPU_CATALOG[config["gpu_key"]]
        throughput = sizing.decode_tokens_per_second(
            geometry, quant, gpu, config["num_gpus"], concurrency
        )
        tradeoff = {
            "cheapest": "smallest card that fits - {:.0f}% of usable VRAM, little room to raise "
                        "context or concurrency later".format(config["utilization"] * 100),
            "best-value": "closest to 80% VRAM utilisation - good throughput per rented GB",
            "headroom": "{:.1f} GiB spare - room to raise context or batch size without "
                         "redeploying".format(sizing.gib(config["headroom_bytes"])),
        }[kind]
        options.append({
            "kind": kind, "config": config, "throughput": throughput, "tradeoff": tradeoff,
            "gpu": gpu, "quantization": quant,
            "weights_source": geometry.weight_bytes_source,
        })
    return options


def render_report(geometry, options, plan=None):
    lines = [console.heading("Sizing report: {}".format(geometry.repo_id))]
    if (plan or {}).get("launch_blocker"):
        lines.append("THIS PLAN CANNOT BE DEPLOYED: {} The memory figures below still "
                     "describe that format.".format(plan["launch_blocker"]))
    served = (plan or {}).get("model")
    if served and served != geometry.repo_id:
        # --serve-model was used. The whole report below describes a different repository
        # from the one that will be launched, and that must not be discoverable only by
        # reading the plan JSON.
        lines.append(
            "SERVING A DIFFERENT REPOSITORY: the architecture below is measured from {}, but "
            "the plan launches {}. That repository was checked to exist and to match the "
            "chosen stack; its weights were NOT verified against this geometry, so confirm "
            "it is a conversion of the same model.".format(geometry.repo_id, served))
    if geometry.geometry_is_borrowed():
        lines.append(
            "{} ships no config.json that describes it. Geometry read from its base "
            "repository {}; the GGUF repository above is what gets served.".format(
                geometry.repo_id, geometry.geometry_repo_id))
    on_llamacpp = (plan or {}).get("stack", "llamacpp") == "llamacpp"
    if geometry.gguf_files and on_llamacpp:
        lines.append("  servable GGUF files    = {}".format(
            ", ".join(geometry.gguf_files)))
        if len(geometry.gguf_files) > 1:
            lines.append(
                "  more than one file: name the one to load with --hf-file, or "
                "llama.cpp picks Q4_K_M and otherwise the first file in the repository.")
    if geometry.mmproj_files and on_llamacpp:
        lines.append("  mmproj projectors      = {}  (pulled automatically by -hf; "
                     "--no-mmproj opts out)".format(", ".join(geometry.mmproj_files)))
    lines.append("Geometry read from the repository's config.json (not recalled):")
    lines.append("  architecture           = {}".format(geometry.architecture))
    lines.append("  num_hidden_layers      = {}".format(geometry.num_layers))
    cache_layer_count = sizing.cache_layers(geometry)
    if geometry.cache_layers_source == "all_layers":
        lines.append("  layers holding KV      = {}  (config.json declares no layer_types; "
                     "every layer assumed to cache)".format(cache_layer_count))
    else:
        lines.append("  layers holding KV      = {} of {}  (source: {}; the other {} keep a "
                     "fixed-size recurrent state)".format(
                         cache_layer_count, geometry.num_layers,
                         geometry.cache_layers_source,
                         geometry.num_layers - cache_layer_count))
    lines.append("  hidden_size            = {}".format(geometry.hidden_size))
    lines.append("  num_attention_heads    = {}".format(geometry.num_attention_heads))
    lines.append("  num_key_value_heads    = {}  (GQA ratio {}:1)".format(
        geometry.num_key_value_heads,
        geometry.num_attention_heads // max(geometry.num_key_value_heads, 1)))
    lines.append("  head_dim               = {}".format(geometry.head_dim))
    lines.append("  max_position_embeddings= {}".format(geometry.max_position_embeddings))
    extension = (plan or {}).get("context_extension")
    if extension:
        lines.append(
            "  *** CONTEXT EXTENDED BEYOND THE TRAINED MAXIMUM ***\n"
            "  native {} tokens -> requested {} tokens (factor {:.2f}x). This requires "
            "RoPE/YaRN extension, which the launch command below emits. Quality degrades "
            "beyond the trained length, and the longer context is what prices the "
            "hardware in the table below - re-run with --context {} to see the native "
            "cost.".format(extension["native"], extension["requested"],
                            extension["factor"], extension["native"]))
    lines.append("  parameters             = {:.2f}B  (source: {})".format(
        geometry.param_count / 1e9, geometry.param_count_source))

    if not options:
        lines.append("\nNo GPU configuration in the catalog fits these requirements.")
        return "\n".join(lines)

    breakdown = options[0]["config"]["breakdown"]
    lines.append("\nMemory (bytes -> GB, 10^9):")
    weights_source = options[0].get("weights_source")
    if weights_source:
        lines.append("  weights   = {:.2f} GB  ({})".format(
            sizing.gb(breakdown["weights"]), weights_source))
    else:
        lines.append("  weights   = params x bytes_per_param ({})  = {:.2f} GB".format(
            options[0].get("quantization"), sizing.gb(breakdown["weights"])))
    lines.append("  kv_cache  = 2 x {} caching layers x kv_heads x head_dim x {:.0f}B x ctx "
                 "x conc = {:.2f} GB".format(breakdown["cache_layers"],
                                             breakdown["kv_dtype_bytes"],
                                             sizing.gb(breakdown["kv_cache"])))
    if breakdown["recurrent_state"]:
        lines.append("  recurrent = {} non-caching layers x kv_heads x head_dim^2 x conc "
                     "= {:.2f} GB".format(
                         geometry.num_layers - breakdown["cache_layers"],
                         sizing.gb(breakdown["recurrent_state"])))
    num_gpus = options[0]["config"]["num_gpus"]
    gpu_noun = "GPU" if num_gpus == 1 else "GPUs"
    lines.append("  overhead  = per-GPU allowance x {} {}          = {:.2f} GB".format(
        num_gpus, gpu_noun,
        sizing.gb(breakdown["overhead"] * options[0]["config"]["num_gpus"])))
    lines.append("  total required                              = {:.2f} GB".format(
        sizing.gb(breakdown["total"])))

    artifact = (plan or {}).get("artifact") or {}
    if artifact.get("download_gb") is not None:
        lines.append("\n  one-off download (est.) = ~{:.1f} GB  (basis: {})".format(
            artifact["download_gb"], artifact["download_gb_source"]))
        lines.append("  This is transfer volume, billed once at startup at the offer's "
                     "$/GB rate. find_offers.py turns it into dollars.")

    rows = []
    for option in options:
        config = option["config"]
        rows.append([
            option["kind"],
            "{} x{}".format(config["gpu_name"], config["num_gpus"]),
            "{:.0f} GiB".format(sizing.gib(config["vram_bytes_total"])),
            "{:.0f}%".format(config["utilization"] * 100),
            "~{} tok/s/stream".format(option["throughput"]["per_stream"]),
            "~{} tok/s aggregate".format(option["throughput"]["aggregate"]),
        ])
    lines.append("\n" + console.table(
        ["option", "gpu", "vram", "used", "decode (est.)", "aggregate (est.)"], rows))

    lines.append("'used' is the share of usable VRAM: what the card really reports, times "
                 "the fraction the server may fill ({:.2f} for this stack).".format(
                     stacks.memory_fraction((plan or {}).get("stack", "vllm"))))

    lines.append("\nTradeoffs:")
    for option in options:
        lines.append("  {}: {}".format(option["kind"], option["tradeoff"]))

    lines.append(
        "\nAll throughput figures above are ESTIMATES, {} ({}). Measured numbers come "
        "only from verify_endpoint.py after deployment.".format(
            options[0]["throughput"]["error_band"], options[0]["throughput"]["basis"]))
    lines.append(
        "No prices appear in this report. Run find_offers to get live hourly prices for these "
        "configurations - prices move weekly and are never recalled.")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Size an LLM deployment and write a deploy plan.")
    parser.add_argument("--model", required=True, help="Hugging Face repo id")
    parser.add_argument("--quant", default=None, choices=sorted(sizing.BYTES_PER_PARAM),
                        help="default bf16, or gguf-q4_k_m for a GGUF repository. Ignored "
                             "for a checkpoint that is already quantized")
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-gpus", type=int, default=None,
                        help="ceiling on GPUs per instance; --max-gpus 1 prices the "
                             "model on a single card. A ceiling, not a pin: a smaller "
                             "configuration still wins if one fits")
    parser.add_argument("--workload-ratio", type=float, default=10.0,
                        help="prompt:completion token ratio; 10 suits coding agents")
    parser.add_argument("--budget-usd-hr", type=float, default=None)
    parser.add_argument("--ttft-ms", type=int, default=None)
    parser.add_argument("--interruptible", action="store_true")
    parser.add_argument("--stack", default=None, choices=list(stacks.STACKS))
    parser.add_argument("--serve-model", default=None,
                        help="repo to serve when it differs from the repo sized against, "
                             "e.g. a GGUF conversion of --model")
    parser.add_argument("--hf-file", default=None,
                        help="llama.cpp only: the .gguf file to load from a multi-quant repo")
    parser.add_argument("--mmproj-file", default=None,
                        help="llama.cpp only: the mmproj projector to load when the repo "
                             "ships more than one")
    parser.add_argument("--no-mmproj", action="store_true",
                        help="llama.cpp only: do not pull the repo's multimodal projector")
    parser.add_argument("--allow-context-extension", action="store_true",
                        help="accept a --context beyond the model's trained "
                             "max_position_embeddings; the plan records the extension "
                             "and the launch command emits RoPE/YaRN arguments")
    parser.add_argument("--label", default=None, help="name for the plan file")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--json", action="store_true")
    options_ns = parser.parse_args(argv)

    import os

    if options_ns.mmproj_file and options_ns.no_mmproj:
        console.error(
            "--mmproj-file and --no-mmproj contradict each other: one names a projector to "
            "load, the other disables projectors. Pass at most one.")
        return 1

    token = options_ns.hf_token or os.environ.get("HF_TOKEN")
    try:
        geometry = hf.fetch_geometry(options_ns.model, token=token)
    except hf.ModelInfoError as exc:
        console.error(str(exc))
        return 1

    # --serve-model points at a repository the sizing never read. Check it now: a typo, or
    # a GGUF repository heading for vLLM, otherwise surfaces only once an instance is
    # running and billing.
    serving_repo_is_gguf = None
    if options_ns.serve_model and options_ns.serve_model != options_ns.model:
        try:
            probe = hf.probe_serving_repo(options_ns.serve_model, token=token)
        except hf.ModelInfoError as exc:
            console.error("--serve-model {}: {}".format(options_ns.serve_model, exc))
            return 1
        serving_repo_is_gguf = probe["is_gguf"]
        if serving_repo_is_gguf:
            # The files that will be loaded and billed for are this repository's.
            geometry = replace(
                geometry, gguf_files=tuple(probe["gguf_files"]),
                mmproj_files=tuple(probe["mmproj_files"]), checkpoint_bytes=None,
                file_sizes=tuple(sorted((probe.get("file_sizes") or {}).items())))
        weights_are_gated = probe.get("gated")
    else:
        weights_are_gated = geometry.gated

    requirements = {
        "max_context": options_ns.context,
        "concurrency": options_ns.concurrency,
        "max_gpus": options_ns.max_gpus,
        "quantization": options_ns.quant,
        "stack": options_ns.stack,
        "prompt_completion_ratio": options_ns.workload_ratio,
        "budget_usd_hr": options_ns.budget_usd_hr,
        "ttft_ms_target": options_ns.ttft_ms,
        "interruptible": options_ns.interruptible,
        "serving_model": options_ns.serve_model,
        "serving_repo_is_gguf": serving_repo_is_gguf,
        "hf_file": options_ns.hf_file,
        "mmproj_file": options_ns.mmproj_file,
        "no_mmproj": options_ns.no_mmproj,
        "allow_context_extension": options_ns.allow_context_extension,
        "weights_are_gated": weights_are_gated,
    }

    try:
        plan = build_plan(geometry, requirements)
    except ValueError as exc:
        console.error(str(exc))
        return 1

    options = three_options(geometry, requirements)
    label = options_ns.label or "{}-{}".format(
        options_ns.model.split("/")[-1].lower(), plan["quantization"])
    target = paths.plan_path(label)
    plan["label"] = label
    paths.write_json_atomic(target, plan, restrict=False)

    if options_ns.json:
        console.emit(json.dumps(plan, indent=2, ensure_ascii=False))
    else:
        console.emit(render_report(geometry, options, plan))
    # stdout stays parseable under --json.
    console.emit("\nDeploy plan written to: {}".format(target),
                 stream=sys.stderr if options_ns.json else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
