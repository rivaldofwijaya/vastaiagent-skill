# vast.ai REST surface — the parts that bite

Base URL `https://console.vast.ai`. Every console API request carries
`Authorization: Bearer <key>`.

| Operation | Call |
|---|---|
| Account + balance | `GET /api/v0/users/current` |
| Search offers | `PUT /api/v0/search/asks/` with `{"q": {...}}` |
| Create instance | `PUT /api/v0/asks/{offer_id}/` |
| List instances | `GET /api/v0/instances?owner=me` (upstream calls this legacy; the current list is the paged `GET /api/v1/instances/`) |
| Container logs | `PUT /api/v0/instances/request_logs/{id}/` then fetch `result_url` |
| Destroy | `DELETE /api/v0/instances/{id}/` |

## Five things that are not obvious

**1. Creation returns `new_contract`, not `id`.** The instance id in the create response is
the `new_contract` field. Reading `id` gives you the offer id, and every later call then
targets the wrong thing. The client raises rather than falling back.

**2. `env` is sent as a Docker flag string.** Port and variable mappings go in one string
in Docker CLI syntax:

```
-p 8000:8000 -e VLLM_API_KEY=sk-vast-... -e HF_TOKEN=hf_...
```

The generated key variable is stack-specific: `VLLM_API_KEY`, `SGLANG_API_KEY`, or
`LLAMA_API_KEY`.

**3. `direct_port_count` decides whether you can reach it.** An offer with no free direct
ports will start fine and be completely unreachable. The offer query requires
`direct_port_count >= 2`. The mapped host port appears afterwards at:

```
instance["ports"]["8000/tcp"][0]["HostPort"]   # a string, e.g. "41234"
```

It is absent until the instance reaches `running`, and it is not stable across restarts —
reconcile it rather than caching it forever. The bundle converts the raw host-port string to
an integer for the registry and endpoint URL.

**4. `actual_status` is the truth.** `cur_state` reports the contract state;
`actual_status` reports the container. Poll `actual_status` until it is `"running"`.
`"loading"` covers image pull and weight download and can last well over ten minutes on a
large model.

**5. `price` is what makes a rental interruptible.** Searching with `type: bid` does not: a
create request without `price` rents the same offer on demand at the on-demand rate. The bundle
sends the offer's `min_bid`, or `--bid-price`, for an interruptible plan and never otherwise.

## Offer query fields worth setting

| Field | Why |
|---|---|
| `gpu_ram` (MiB) | the VRAM floor from the sizing model, at the size cards really report (24564, not 24576); the text report displays the equivalent in GiB |
| `num_gpus` | must equal the tensor-parallel size |
| `disk_space` (GB) | weights plus image plus cache; the plan computes it |
| `direct_port_count >= 2` | see above |
| `reliability2 > 0.98` | consumer-card hosts vary a lot |
| `inet_down >= 200` Mbps | a 16 GB weight download on a slow link is a long wait |
| `rentable = true`, `verified = true` | otherwise creation fails at PUT time |
| `type` | `on-demand` or `bid` (interruptible) |
