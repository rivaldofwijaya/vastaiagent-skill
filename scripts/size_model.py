"""Turn a model id plus requirements into a sizing report and a deploy plan.

Every number here is derived from the model's own config.json or from arithmetic
performed in this process. Nothing is recalled. Prices never appear: they come from
a live offer search (find_offers.py).
"""

import argparse
import json
import sys

from vastlib import console, hf, paths, sizing, stacks

DEFAULT_CONTEXT_CAP = 32768


def build_plan(geometry, requirements):
    quant = requirements.get("quantization", "bf16")
    stack = requirements.get("stack") or stacks.select_stack(requirements)["stack"]
    context = int(requirements.get("max_context") or min(
        geometry.max_position_embeddings, DEFAULT_CONTEXT_CAP))
    concurrency = int(requirements.get("concurrency", 4))

    configs = sizing.viable_configs(geometry, quant, context, concurrency, stack)
    if not configs:
        kv_dtype_bytes = 1.0 if quant in ("fp8", "int8") else 2.0
        weights = sizing.weights_bytes(geometry.param_count, quant)
        cache = sizing.kv_cache_bytes(
            geometry, context, concurrency, kv_dtype_bytes
        )
        overhead = sizing.overhead_bytes(geometry, concurrency, stack)
        breakdown = {
            "weights": weights,
            "kv_cache": cache,
            "overhead": overhead,
            "total": weights + cache + overhead,
        }
        raise ValueError(
            "no GPU configuration in the catalog fits {} at {} with {} tokens of context "
            "and concurrency {}: it needs {:.1f} GB. The binding constraint is context x "
            "concurrency (KV cache = {:.1f} GB). Try a shorter context, lower concurrency, "
            "or a smaller quantization.".format(
                geometry.repo_id, quant, context, concurrency,
                sizing.gb(breakdown["total"]), sizing.gb(breakdown["kv_cache"]),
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

    plan = {
        "model": geometry.repo_id,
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
            "overhead_gb": round(
                sizing.gb(breakdown["overhead"] * chosen["num_gpus"]), 2
            ),
            "total_required_gb": round(sizing.gb(breakdown["total"]), 2),
        },
        "gpu": {
            "min_vram_gb": int(sizing.gib(gpu.vram_bytes)),
            "tensor_parallel": chosen["num_gpus"],
            "candidates": [config["gpu_key"] for config in configs[:4]],
        },
        "disk_gb": sizing.recommended_disk_gb(geometry.param_count, quant, stack),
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
            "hidden_size": geometry.hidden_size,
            "num_attention_heads": geometry.num_attention_heads,
            "num_key_value_heads": geometry.num_key_value_heads,
            "head_dim": geometry.head_dim,
            "max_position_embeddings": geometry.max_position_embeddings,
        },
    }
    # Plan-level tuning args only. The full launch command line is assembled later by
    # stacks.server_args(plan), which appends these verbatim.
    plan["server_args"] = [
        "--gpu-memory-utilization", "0.90",
    ]
    return plan


def three_options(geometry, requirements):
    """Cheapest that fits, best value, and one with headroom."""
    quant = requirements.get("quantization", "bf16")
    stack = requirements.get("stack") or stacks.select_stack(requirements)["stack"]
    context = int(requirements.get("max_context") or min(
        geometry.max_position_embeddings, DEFAULT_CONTEXT_CAP))
    concurrency = int(requirements.get("concurrency", 4))
    configs = sizing.viable_configs(geometry, quant, context, concurrency, stack)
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
            "cheapest": "smallest card that fits - {:.0f}% VRAM used, little room to raise "
                        "context or concurrency later".format(config["utilization"] * 100),
            "best-value": "closest to 80% VRAM utilisation - good throughput per rented GB",
            "headroom": "{:.1f} GiB spare - room to raise context or batch size without "
                         "redeploying".format(sizing.gib(config["headroom_bytes"])),
        }[kind]
        options.append({
            "kind": kind, "config": config, "throughput": throughput, "tradeoff": tradeoff,
            "gpu": gpu,
        })
    return options


def render_report(geometry, options):
    lines = [console.heading("Sizing report: {}".format(geometry.repo_id))]
    lines.append("Geometry read from the repository's config.json (not recalled):")
    lines.append("  architecture           = {}".format(geometry.architecture))
    lines.append("  num_hidden_layers      = {}".format(geometry.num_layers))
    lines.append("  hidden_size            = {}".format(geometry.hidden_size))
    lines.append("  num_attention_heads    = {}".format(geometry.num_attention_heads))
    lines.append("  num_key_value_heads    = {}  (GQA ratio {}:1)".format(
        geometry.num_key_value_heads,
        geometry.num_attention_heads // max(geometry.num_key_value_heads, 1)))
    lines.append("  head_dim               = {}".format(geometry.head_dim))
    lines.append("  max_position_embeddings= {}".format(geometry.max_position_embeddings))
    lines.append("  parameters             = {:.2f}B  (source: {})".format(
        geometry.param_count / 1e9, geometry.param_count_source))

    if not options:
        lines.append("\nNo GPU configuration in the catalog fits these requirements.")
        return "\n".join(lines)

    breakdown = options[0]["config"]["breakdown"]
    lines.append("\nMemory (bytes -> GB, 10^9):")
    lines.append("  weights   = params x bytes_per_param      = {:.2f} GB".format(
        sizing.gb(breakdown["weights"])))
    lines.append("  kv_cache  = 2 x layers x kv_heads x head_dim x {:.0f}B x ctx x conc "
                 "= {:.2f} GB".format(breakdown["kv_dtype_bytes"],
                                      sizing.gb(breakdown["kv_cache"])))
    num_gpus = options[0]["config"]["num_gpus"]
    gpu_noun = "GPU" if num_gpus == 1 else "GPUs"
    lines.append("  overhead  = per-GPU allowance x {} {}          = {:.2f} GB".format(
        num_gpus, gpu_noun,
        sizing.gb(breakdown["overhead"] * options[0]["config"]["num_gpus"])))
    lines.append("  total required                              = {:.2f} GB".format(
        sizing.gb(breakdown["total"])))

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
    parser.add_argument("--quant", default="bf16", choices=sorted(sizing.BYTES_PER_PARAM))
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--workload-ratio", type=float, default=10.0,
                        help="prompt:completion token ratio; 10 suits coding agents")
    parser.add_argument("--budget-usd-hr", type=float, default=None)
    parser.add_argument("--ttft-ms", type=int, default=None)
    parser.add_argument("--interruptible", action="store_true")
    parser.add_argument("--stack", default=None, choices=list(stacks.STACKS))
    parser.add_argument("--label", default=None, help="name for the plan file")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--json", action="store_true")
    options_ns = parser.parse_args(argv)

    import os

    token = options_ns.hf_token or os.environ.get("HF_TOKEN")
    try:
        geometry = hf.fetch_geometry(options_ns.model, token=token)
    except hf.ModelInfoError as exc:
        console.error(str(exc))
        return 1

    requirements = {
        "max_context": options_ns.context,
        "concurrency": options_ns.concurrency,
        "quantization": options_ns.quant,
        "stack": options_ns.stack,
        "prompt_completion_ratio": options_ns.workload_ratio,
        "budget_usd_hr": options_ns.budget_usd_hr,
        "ttft_ms_target": options_ns.ttft_ms,
        "interruptible": options_ns.interruptible,
    }

    try:
        plan = build_plan(geometry, requirements)
    except ValueError as exc:
        console.error(str(exc))
        return 1

    options = three_options(geometry, requirements)
    label = options_ns.label or "{}-{}".format(
        options_ns.model.split("/")[-1].lower(), options_ns.quant)
    target = paths.plan_path(label)
    plan["label"] = label
    paths.write_json_atomic(target, plan, restrict=False)

    if options_ns.json:
        console.emit(json.dumps(plan, indent=2, ensure_ascii=False))
    else:
        console.emit(render_report(geometry, options))
    console.emit("\nDeploy plan written to: {}".format(target))
    return 0


if __name__ == "__main__":
    sys.exit(main())
