# GPU catalog

Slow-moving hardware facts. **No prices appear in this file by design**: prices come from a
live offer search, because they change weekly and a stale number in a reference file is worse
than no number.

VRAM is the nominal GiB (2^30). vast.ai reports a little less for most cards (24564 MiB for an
RTX 4090, 81559 for an H100 SXM), and the script sizes and searches against the reported figure.
Bandwidth is the vendor's theoretical peak; real sustained bandwidth is
roughly 80-90% of it, which is already folded into the throughput efficiency factor.

| Key | Card | VRAM (GiB) | Bandwidth (GB/s) | fp8 | Arch | Notes |
|---|---|---|---|---|---|---|
| RTX_3090 | RTX 3090 | 24 | 936 | no | Ampere | cheapest 24 GiB; no fp8 |
| RTX_4090 | RTX 4090 | 24 | 1008 | yes | Ada | best value for 7-13B models |
| RTX_5090 | RTX 5090 | 32 | 1792 | yes | Blackwell | newest; check image CUDA support |
| RTX_A6000 | RTX A6000 | 48 | 768 | no | Ampere | large VRAM, modest bandwidth |
| L40S | L40S | 48 | 864 | yes | Ada | 48 GiB with fp8; strong all-rounder |
| A100_40GB | A100 PCIE | 40 | 1555 | no | Ampere | high bandwidth, no fp8 |
| A100_80GB | A100 SXM4 | 80 | 2039 | no | Ampere | 70B bf16 needs 2x |
| H100_80GB | H100 SXM | 80 | 3350 | yes | Hopper | fastest widely available |
| H200 | H200 | 141 | 4800 | yes | Hopper | 70B bf16 on a single card |

## Constraints worth knowing

- **fp8 requires Ada, Hopper, or Blackwell.** Requesting fp8 on an Ampere card fails at load,
  not at request time. The sizing script filters these out.
- **Multi-GPU offers on vast.ai are one physical machine.** Cross-machine tensor parallelism is
  out of scope for this bundle.
- **PCIe vs SXM matters at tp>=2.** SXM (NVLink) is substantially faster for tensor parallel;
  PCIe cards at tp=4 are often slower than a single larger card.
- **Consumer cards (RTX) are frequently on unreliable hosts.** The offer query enforces
  `reliability > 0.98` for this reason.
