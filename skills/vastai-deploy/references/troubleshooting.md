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

This failure costs real money: it happens after the whole checkpoint transfer has been billed
and while the GPU is renting. Two guards exist ahead of it. `preflight.py --model <repo-id>`
answers the question before anything is rented, and `size_model.py` records whether the
weights are gated so `deploy.py` can refuse offline when `HF_TOKEN` is unset. Reaching this
section means both were skipped, or the token was set but is revoked or truncated —
`preflight.py` with no `--model` validates the token itself.

## SSH works but `HF_TOKEN` and the API key are missing from the shell

The instance is created with `runtype: "ssh"` precisely so a failed deployment can be opened
and looked at. But the model repository and the endpoint key are passed to the container as
Docker `-e` environment variables, and those belong to the container's entrypoint process,
not to a later SSH session: `echo $HF_TOKEN` in that shell prints nothing. Restarting the
server by hand from inside the instance without them starts an unauthenticated server, or one
that cannot fetch gated weights. SGLang reads its key only from `/root/sglang-auth.yaml`, so
keep `--config /root/sglang-auth.yaml` in the command.

Read them from the process that does have them, or from the local registry:

```
tr '\0' '\n' < /proc/1/environ | grep -E 'HF_TOKEN|_API_KEY'
```

The endpoint key is also saved locally: `status.py connect <instance-id> --write-env <file>`
writes it to a private file without printing it. The `HF_TOKEN` is whatever was exported locally at
deploy time.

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

## Instance stopped (interruptible only)

An outbid instance is **stopped, not destroyed**. The endpoint is down, the disk is kept, and
storage keeps billing. `status.py list` shows it as `stopped` and warns. Raise the bid in the
vast.ai console to resume it, or destroy it to end the charge; consider on-demand if the
workload cannot tolerate interruptions.

## Verification says `THE ENDPOINT IS OPEN`

The server answered a request that carried a wrong key, so anyone who finds the port can use
it. Destroy the instance or stop the server first and diagnose second. On SGLang, check that
the launch line in `/var/log/onstart.log` still has `--config /root/sglang-auth.yaml`.

## Leftover deployment breadcrumb

If `deploy.py` warns about a leftover `deploy-attempt-*.json`, an earlier create request may
have succeeded without a registry row. Do not retry immediately. Check the attempt with
`status.py` or in the vast.ai console, find the instance id and destroy it if it exists, then
remove or otherwise resolve the stale attempt before starting a new deployment.

## `deploy.py` aborted the wait on a fatal log line

The wait loop reads the container log tail about once a minute and stops as soon as it sees
a line that means the server is not coming up. The instance is still running and still
billing; the abort printed the log tail, the matched line, and the destroy command. What
each match means:

| Matched line | What it means | What to do |
|---|---|---|
| `CUDA out of memory`, `torch.OutOfMemoryError` | The weights plus KV cache do not fit the card. | See `CUDA out of memory at startup` above: halve `--context`, lower concurrency, quantize, or re-size onto a bigger card. Destroy this instance first. |
| `error loading model`, `failed to load model` | The weights were fetched but the server could not read them — wrong format for the stack, a corrupt or partial download, or a GGUF file the image's llama.cpp build does not support. | Confirm the stack matches the format (GGUF needs `llamacpp`), and that `hf_file` names a file that exists in the repository. |
| `exiting due to model loading error` | llama.cpp's own summary of the line above; the specific cause is a few lines earlier in the tail. | Read the lines above the match in the printed tail. |
| `unrecognized argument` | A flag in the plan's `server_args` is not one this server accepts. | The named flag is in the message. Remove it from the plan JSON, or re-run `size_model.py` to regenerate the plan. `deploy.py --dry-run` shows the exact command before anything is created. |
| `` `rope_scaling` must be a dictionary `` | The plan's `context_extension` block emitted a rope-scaling JSON payload whose key spelling (`rope_type`) does not match what the pinned image's `transformers` version validates against; older versions require `type` instead. | Remove `context_extension` from the plan, then hand-write the scaling arguments the pinned stack actually accepts directly in `server_args`. `stacks.validate_plan` rejects a hand-written rope flag only when a `context_extension` block is also present, so this combination passes validation. Re-run `deploy.py --dry-run` to confirm the launch command before redeploying. |
| `` unrecognized arguments: --rope-scaling `` (vLLM) | A vLLM release removed the thin `--rope-scaling` wrapper in favour of `--hf-overrides`. The bundle emits `--hf-overrides` for vLLM for exactly this reason, so this can only come from a hand-written `server_args` entry. | Move the payload into `--hf-overrides '{"rope_parameters": {...}}'` with `rope_theta` included, or remove it and let `context_extension` generate it. More generally: `IMAGES` pins vLLM and SGLang to floating `:latest` tags, so any hand-written flag in `server_args` can stop existing under you. `deploy.py --dry-run` prints the exact launch command; read it before approving a deployment that carries hand-written flags. |

If the log tail is empty or has not been published yet, retry with `status.py logs <id>`. If
it stays empty, the container may have died before writing anything: SSH in with the tunnel
host and port from the deployment report and look at `/var/log/onstart.log`.
