# Memory math

All quantities are bytes internally. Displayed values name their unit: GB is 10^9 (how model
weights are quoted), GiB is 2^30 (how VRAM is quoted). The two differ by 7%, which is exactly
the width of a fit/no-fit decision.

## Weights

```
weights_bytes = param_count * bytes_per_param(quant)
```

| Quantization | Bytes/param | Notes |
|---|---|---|
| fp32 | 4.0 | rarely used for serving |
| bf16 / fp16 | 2.0 | default; the dtype most checkpoints ship in |
| fp8 | 1.0 | needs Ada/Hopper/Blackwell; near-bf16 quality; the one format vLLM and SGLang apply while loading |
| int8 | 1.0 | only as an already-int8 checkpoint |
| awq-int4 / gptq-int4 | 0.5 | only as an already-quantized checkpoint; measurable quality loss, big savings |
| gguf-q4_k_m | ~0.62 | llama.cpp format; includes per-block scales |

When the exact weights are known, their published size replaces this formula: the named GGUF
file (all shards), or the files of a checkpoint that is already quantized.

`param_count` comes from the Hugging Face metadata, then from `model.safetensors.index.json`
(`metadata.total_size` divided by the stored dtype width), then from a geometry estimate. The
script reports which source it used. The estimate is within roughly 10% for a dense model and
meaningless for a mixture of experts, which is refused instead.

## KV cache

```
kv_cache_bytes = 2 * n_caching_layers * n_kv_heads * head_dim * dtype_bytes * context * concurrency
```

The leading 2 is K and V. **`n_kv_heads` is `num_key_value_heads`, not
`num_attention_heads`.** Grouped-query attention (GQA) shares KV heads across query heads:
Llama-3.1-8B has 32 query heads and 8 KV heads, so the cache is 4x smaller than the naive
formula; Llama-3.1-70B is 64:8, so 8x smaller. Using the wrong head count routinely turns
"fits on one 24 GiB card" into "needs four".

`dtype_bytes` is 2 at every weight quantization: servers keep the cache at the model's 16-bit
dtype unless told otherwise, and this bundle does not tell them otherwise. fp8 halves the
weights and leaves the cache alone.

KV cache scales linearly in both context and concurrency. Doubling either doubles it. This is
almost always the binding constraint, not the weights.

### `n_caching_layers` is not always `num_hidden_layers`

Hybrid architectures interleave full-attention layers with linear-attention or SSM layers.
Only the full-attention layers hold a cache that grows with context; the rest carry a
fixed-size recurrent state. The script counts caching layers from the model's own
`layer_types` list, or from `full_attention_interval` when only that is present, and falls
back to charging every layer when the config says neither. The report names which of the three
it used — the fallback is an assumption and is shown as one.

This is the most expensive thing to get wrong. A 64-layer model with a 4-layer full-attention
stride caches in 16 layers, so counting all 64 overstates the KV cache 4x. At long context that
is the difference between one card and a multi-GPU rental, and the recommendation moves with it.

```
recurrent_state_bytes = n_linear_layers * n_kv_heads * head_dim^2 * dtype_bytes * concurrency
```

The non-caching layers are charged this fixed term instead. It does not scale with context,
and it is small — usually a fraction of a GB — but it is charged rather than ignored.

Multi-head latent attention (MLA, e.g. DeepSeek-V2/V3) compresses KV further and the formula
still overestimates it. The script reports the architecture; if it is an MLA model, say the
estimate is conservative rather than presenting it as exact.

## Overhead

```
overhead_bytes = activations(batch, hidden, layers) + cuda_graph_reserve + framework_fixed
```

The bundle reserves 1 GiB for CUDA graphs and 2 GiB for vLLM/SGLang fixed allocations
(1 GiB for llama.cpp). This is deliberately generous: underestimating it produces a startup
OOM ten minutes into a weight download, which is the most expensive failure mode there is.

## What counts as fitting

```
weights + kv_cache + recurrent_state + overhead <= reported_vram * memory_fraction
```

`memory_fraction` is 0.90 for vLLM and SGLang, read from the flag they are launched with, and 1
for llama.cpp. A plan that needs 95% of the card would leave vLLM short of the promised
context x concurrency.

## Tensor parallelism

A tensor-parallel size `tp` is valid only when:

```
num_attention_heads % tp == 0  AND  num_key_value_heads % tp == 0
```

The second condition is the one people forget. A model with 8 KV heads cannot run at tp=16.
The sizing catalog also limits tensor parallelism to power-of-two sizes from 1 through 8.
vLLM will refuse to start, after the weights have downloaded.

## Decode throughput

Decoding one token reads the entire weight set from memory once, so:

```
tokens_per_second ~= (memory_bandwidth * efficiency) / weights_bytes
```

with efficiency ~0.75 on a single GPU and ~0.65 across tensor-parallel GPUs. Batching
amortises the weight read across concurrent streams, so aggregate throughput rises sub-linearly
with concurrency. **This is an estimate with a +/-30% band.** Prefill is compute
bound, not bandwidth bound, and is not modelled here — for prompt-heavy workloads, measure.
