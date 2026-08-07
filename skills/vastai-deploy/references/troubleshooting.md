# Troubleshooting

Match the container logs against these before proposing anything. Do not guess a cause.

## `CUDA out of memory` at startup

The KV cache did not fit. Use the flag for the selected serving stack:

1. **vLLM:** lower `--max-model-len`. KV cache is linear in context. Halving context halves it.
   If needed, lower the vLLM-only `--gpu-memory-utilization` from 0.90 to 0.85.
2. **SGLang:** lower `--context-length`, or lower `--mem-fraction-static` from 0.90 to 0.85.
   `--gpu-memory-utilization` is vLLM's spelling and SGLang rejects it.
3. **llama.cpp:** lower `-c`. It has no memory-fraction knob, and it rejects both
   `--gpu-memory-utilization` and `--mem-fraction-static`. Remember `-c` is the total across
   `-np` slots, so the per-slot context is `-c / -np`.
4. **Change quantization** where the stack supports it: vLLM and SGLang use
   `--quantization` for fp8 or int4-compatible weights. llama.cpp receives its quantized GGUF
   model through `-hf` and has no emitted `--quantization` flag.
5. **Step up the GPU.**

Re-run the sizing script with the new numbers rather than estimating the new fit by hand.

## `401 Unauthorized` fetching the model

The repository is gated. The user must accept its licence on the model page, create a read
token, and set `HF_TOKEN` before redeploying:

```
POSIX shell:  export HF_TOKEN=hf_xxx
PowerShell:   $env:HF_TOKEN="hf_xxx"
cmd.exe:      set HF_TOKEN=hf_xxx
```

The token is passed into the container through the `env` field at creation, so it must be set
before deploy, not after.

## Instance runs but the port is unreachable

The offer had no free direct ports. `instance["ports"]` will be empty or missing the
`8000/tcp` key. There is no fix for this instance: destroy it and pick an offer with
`direct_port_count >= 2`. The bundle's offer query already requires this — reaching this state
means the offer was chosen some other way.

## `ValueError: Total number of attention heads must be divisible by tensor parallel size`

The tensor-parallel size does not divide the head counts. Both `num_attention_heads` and
`num_key_value_heads` must divide evenly. A model with 8 KV heads cannot run at tp=16. Pick a
valid tp (the sizing script only ever proposes valid ones) or fewer, larger GPUs.

## `No space left on device`

Disk exhausted during the weight download. Weights need roughly `params x bytes_per_param`,
and Hugging Face keeps a cache copy alongside, so budget at least 2x the weight size plus 20
GB for the image. Destroy and redeploy with a larger `disk` — it cannot be resized in place.

## Image pull timeout / instance stuck in `loading`

A slow or overloaded host. Check `inet_down` on the offer. If the instance sits in `loading`
for more than about 20 minutes with no log progress, destroy it and choose a different host —
you are being billed the entire time.

## Server answers `/v1/models` but completions hang

Usually CUDA graph capture still finishing on a large model, or a context request larger than
`--max-model-len`. Check the logs for `Capturing CUDA graph`; wait it out. If completions
fail with a context error, the client is asking for more tokens than the server was launched
with.

## Instance evicted (interruptible only)

Bid instances are destroyed when outbid. The lifecycle reconcile path detects this as
`gone_remotely` on the next reconcile. Nothing on the instance survives; redeploy, and
consider on-demand if the workload cannot tolerate it.

## Leftover deployment breadcrumb

If `deploy.py` warns about a leftover `deploy-attempt-*.json`, an earlier create request may
have succeeded without a registry row. Do not retry immediately. Check the attempt with
`status.py` or in the vast.ai console, find the instance id and destroy it if it exists, then
remove or otherwise resolve the stale attempt before starting a new deployment.
