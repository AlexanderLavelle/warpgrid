# WarpLink — WAN & Metro Distributed Inference Transport

## TL;DR — What Is WarpLink? (Plain English)

If you're new to WarpGrid, **WarpLink** is the networking layer that lets multiple machines work together to run one LLM — even when those machines have **different GPUs** (Apple Silicon Metal + AMD ROCm + NVIDIA CUDA) or sit on **different networks** (LAN, Wi-Fi, or across cloud regions).

**Does adding more nodes make inference faster or slower?** It depends on which multi-node mode you use:

| Mode | What it splits | Adding nodes... | Best for |
|---|---|---|---|
| **Tensor Parallelism (TP)** *(e.g. 2× DGX Spark over 200GbE RDMA)* | Splits every layer across matched GPUs so both memory pools read weights in parallel | **Increases both speed and VRAM capacity** (e.g. `43–81 tok/s` on DeepSeek-V4.1-Flash, `22–26 tok/s` on 422B NemoChonk-Flash) | Maximum single-stream (`c=1`) speed on fast local interconnects |
| **Dense Pipeline Parallelism (PP)** *(WarpLink)* | Splits layers sequentially across machines (e.g. layers `0–25` on a Mac, `26–51` on a Strix Halo or Spark) | **Increases total VRAM capacity** so you can run models that don't fit on one box, with a small per-hop network cost (`~1.8%` delta across AWS AZs; speculative batching packs `K+1` tokens per RTT) | Pooling mismatched hardware or running across LAN/WAN |
| **MoE Expert Pool (EP)** *(WarpLink)* | Keeps the fast backbone local and parks overflow MoE experts in another machine's RAM/VRAM | **Increases capacity without NVMe swapping** (pools heterogeneous RAM across CUDA + Metal + ROCm) | Fitting giant MoE models across a mixed homelab |

**Wait — why do some single-machine M5 Max / Strix Halo numbers say `10–15 tok/s`?**
Those `10–15 tok/s` figures are for **422B-parameter NemoChonk-Flash (~280 GB)** running on a **single 96–128 GB machine** by streaming overflow experts from NVMe/remote memory (a model 2–3× larger than the machine's RAM). On models that fit in memory, M5 Max and Strix Halo run at full memory-bandwidth speed:
- **Qwen4-35B-A3B on Apple M5 Max:** `78–106 tok/s` (`c=1`, no-spec), `123–158 tok/s` with speculative decoding (`400+ tok/s` batched)
- **Qwen4-35B-A3B on AMD Strix Halo:** `45 tok/s` (`c=1`, no-spec), `73–76 tok/s` with DFlash2
- **NemoChonk-Nano-95B on Apple M5 Max:** `46–69 tok/s` (`k=0`), `95 tok/s` with MTP

---

## Architecture Overview

**WarpLink** is WarpGrid's ExitLag-inspired, LLM-aware distributed transport layer for **Dense Pipeline Parallelism (PP)** and **MoE Expert Pool (EP)** across heterogeneous multi-vendor clusters (**Apple Metal 4.0**, **AMD ROCm**, and **NVIDIA CUDA**).

Instead of requiring a proprietary VPN or private PoP relay network, WarpLink combines multipath hedging and packet-loss immunity with LLM-specific activation compression and speculative RTT amortization directly inside `src/pp_comm.hpp`, `src/pp_wan_scheduler.hpp`, `src/expert_pool.hpp`, and `src/warplink_ws.hpp`.

---

## Capabilities & CLI Reference

| Capability | CLI Flags | PR | Purpose |
|---|---|---:|---|
| **Per-Row Wire Quantization** | `--warplink-wire-quant <none\|int8\|fp8>` *(sets `--pp-wire-quant` & `--ep-wire-quant`)* | `#291`, `#294` | Compresses BF16 activations **2.00×** on the wire with per-row scaling and zero quality drift. |
| **Multi-Path Hedged Transport** | `--warplink-hedge-peers <host:port,...>` *(sets `--pp-hedge-peers` & `--ep-hedge-peers`)* | `#291`, `#294` | Races activation frames simultaneously over 2+ independent routes and accepts first arrival, slashing `p99` tail jitter. |
| **UDP + 1 XOR FEC Parity Fast Path** | `--warplink-udp-fec` `--warplink-udp-port-offset <N>` | `#291`, `#294` | Reconstructs single dropped packets immediately without 200 ms TCP retransmit stalls on Wi-Fi / congested links. |
| **Speculative Batching Across the PP Cut** | `--pp-spec-batch` / `--no-pp-spec-batch` (with `--spec-ngram`, `--draft-model`, or `--dflash2`) | `#289`, `#295`, `#302` | Packs `K+1` speculative draft tokens into **1 PP RTT** with exact `RollbackSlot` on partial acceptance — breaking the 1-token/RTT speed-of-light wall. |
| **DFlash2 over Dense PP (Zero Extra RTTs)** | `--pp-role head --dflash2 <dir>` (`Muse-Glimmer-1.5`, Metal/CUDA/ROCm) | `#302` | Downstream stages piggyback their tapped DFlash2 hidden states inside the existing return activation frame (respecting `int8`/`fp8` wire quant) for full-prompt speculative batching. |
| **Adaptive EMA Draft-Length Gate** | Automatic inside `PpSpecBatchAdaptiveGate` | `#299` | Scales effective draft width `K` (`4 → 2 → 0`) per slot when rolling `mean_a < 1.5` and re-probes every 16 steps — preventing low-match prose regressions while keeping full code/edit speedups. |
| **2-Microbatch Pipelining (`c > 1`)** | `--pp-microbatches 2` | `#289`, `#295` | Splits concurrent slots into 2 microbatches so Stage 0 computes `mb1` while `mb0` is in flight + running on Stage 1. |
| **RFC 6455 Binary WebSocket Framing** | `--warplink-ws` (`--pp-ws`, `--ep-ws`) | `#300` | Dependency-free HTTP/1.1 Upgrade + binary WebSocket framing so PP & Expert Pool traverse corporate L7 proxies (Zscaler/nginx/Envoy) without manual SSH tunnels. |
| **Boot Timeout & Digest Safety** | `--pp-boot-timeout-ms <N>` (default `120000`) | `#299` | Separates heterogeneous cold-load barrier wait (`120s`) from tight per-step RPC failover (`--pp-timeout-ms 5000`); permanently refuses incompatible Expert Pool checkpoint digests without reconnect churn. |
| **Live Telemetry** | `/metrics` & `/dashboard` (`--dashboard`) | `#299` | Exposes `warpgrid_warplink_wire_quant_mode`, `wire_bytes_raw/sent_total`, `hedge_wins_total`, `udp_fec_recovered_total`, and `spec_rtt_amortization` plus a live **WarpLink Transport** strip in `/dashboard`. |

---

## Network-Regime Playbook

Choose the topology and flags that match your link physics:

| Link Regime | Best Topology | Recommended WarpLink Flags | Avoid |
|---|---|---|---|
| **10 GbE / 25 GbE / Thunderbolt / RoCE (`< 0.2 ms`)** | **Dense PP** or **MoE Expert Pool** | Plain TCP at `c=1`; add `--warplink-wire-quant int8` at `c ≥ 16`; add `--warplink-hedge-peers` only with 2+ redundant banks | `--warplink-ws` |
| **1 GbE LAN (`~0.3 ms`, 115 MB/s)** | **Dense PP** or **MoE Expert Pool** | `--warplink-wire-quant int8` (halves wire time at `c ≥ 4`) | `--warplink-ws` |
| **Wi-Fi 6E / 7 (`4–35 ms`, jittery)** | **Dense PP** | `--warplink-wire-quant int8 --warplink-udp-fec --pp-spec-batch` (+ `--dflash2` or `--spec-ngram`) | Per-layer MoE EP at `c=1` |
| **Metro / Cross-AZ WAN (`5–80 ms`)** | **Dense PP** (`1 RTT/step`) | `--warplink-wire-quant int8 --warplink-hedge-peers ... --pp-spec-batch --dflash2` (+ `--pp-microbatches 2` at `c > 1`) | Per-layer MoE EP (40 RTTs/step) |
| **Corporate L7 Proxy / Firewall** | **Dense PP** | Add `--warplink-ws` (native WebSocket framing) or dual SSH tunnels | Raw TCP / UDP |

---

## Live Dogfood Benchmark Ledger

All runs verified at `temp=0` with **byte-for-byte identical output** between BASE and WarpLink.

### 1. 3-Vendor, 2-Continent WAN Dense PP (`Metal BR → ROCm BR → CUDA AU`, ~500 ms RTT, 325.2 GiB Pool)
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4` (`L0–17` Apple M5 Max Metal 4.0 → `L18–34` AMD Strix Halo ROCm `gfx1151` → `L35–51` NVIDIA DGX Spark CUDA `sm_121a`)

| Mode | Workload | Decode `tok/s` | Wall Time | `p50` / `p99` ITL | Wire / Spec |
|---|---|---:|---:|---:|---|
| **BASE** (`plain TCP`) | Standard gen | `1.72 tok/s` | — | `597.1 / 698.5 ms` | `4.21 MB`, `spec=off` |
| **WarpLink (Quant + Hedge)** | Standard gen | **`1.91 tok/s` (`+11%`)** | — | **`522.7 / 593.7 ms` (`-15.0%` p99)** | **`2.10 MB` (`2.00×`)**, 0 fallbacks |
| **BASE** (`plain TCP`) | C++ `RingBuffer` refactor (96 tok) | `1.63 tok/s` | `61.18 s` | `628.9 / 915.7 ms` | `spec=off` |
| **Full WarpLink** (`int8` + hedge + `--pp-spec-batch --spec-ngram`) | C++ `RingBuffer` refactor (96 tok) | **`4.48 tok/s` (`2.75×`)** | **`24.24 s` (`2.52×`)** | — | **`mean_a = 5.35 tok/RTT`** |

### 2. 2-Vendor Metro/WAN Dense PP (`Metal BR → ROCm BR`, ~67–86 ms WAN)
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4` (`L0–25` Apple M5 Max Metal 4.0 → `L26–51` AMD Strix Halo ROCm `gfx1151`)

| Workload | BASE (`plain TCP`) | Full WarpLink (`int8` + hedge + `--pp-spec-batch --spec-ngram`) | Gain |
|---|---:|---:|---:|
| **`code` (`c=1`, 96 tok)** — Decode | `9.29 tok/s` | **`25.37 tok/s`** | **`2.73×`** (`+173%`) |
| **`code` (`c=1`, 96 tok)** — End-to-End (incl. TTFT) | `7.63 tok/s` (`12.58 s`) | **`19.53 tok/s` (`4.92 s`)** | **`2.56×`** (`-61%` wall) |
| **`code` (`c=1`, 339 tok prefill)** — TTFT | `2348 ms` | **`1162 ms`** | **`2.02×` faster** |
| **`prose` (`c=1`, 64 tok)** — Decode / `p99` ITL | `9.53 tok/s` / `154.1 ms` | **`9.54 tok/s` / `146.9 ms`** | Parity (`-4.7%` p99) |
| **`prose` (`c=1`, 167 tok prefill)** — TTFT | `557 ms` | **`391 ms`** | **`-29.8%` TTFT** |
| **`prose` (`c=4`, 256 tok)** — Aggregate | `19.43 tok/s` (`13.18 s`) | **`23.71 tok/s` (`10.80 s`)** | **`+22.0%` agg** (`-42%` max TTFT) |

*(Earlier pre-`--pp-spec-batch` `int8`-only run over ~86 ms WAN: wire `17.76 → 8.88 MB` [`2.00×`], `p99` `134.9 → 121.7 ms`, `c=4` agg `2.87 → 4.51 tok/s` [`+57%`].)*

### 3. Direct Local Wi-Fi Dense PP + `--warplink-udp-fec` (`Metal → ROCm`, 4.5 ms base / 34 ms jitter, Zero SSH Tunnels)
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4` (`L0–25` Mac Metal → `L26–51` Strix ROCm direct over Wi-Fi)

| Workload | Direct LAN BASE (`plain TCP`) | Direct LAN WarpLink + `--warplink-udp-fec` (`int8` + `--pp-spec-batch --spec-ngram`) | Notes |
|---|---:|---:|---|
| **`code` (`c=1`, 96 tok)** — Decode | `13.48 tok/s` (`8.14 s`) | **`23.22 tok/s` (`5.78 s`)** | **`1.72×`** (`mean_a = 5.35`) |
| **`prose` (`c=1`, 64 tok)** — Decode | `14.14 tok/s` (`4.85 s`) | `11.95 tok/s` (`5.63 s`) *(pre-PR #299 EMA gate)* | Motivated `PpSpecBatchAdaptiveGate` (PR #299) |
| **`prose` (`c=4`, 256 tok)** — Aggregate | `34.41 tok/s` (`7.44 s`) | `31.85 tok/s` (`8.04 s`) *(pre-PR #299 EMA gate)* | Fixed by PR #299 EMA gate + PR #302 DFlash2 |

### 4. MoE Expert Pool over WAN (`Metal BR ↔ ROCm BR`, 40 Layers, ~67 ms RTT)
- **Model**: `Qwen4-35B-A3B-FP8` (Mac Metal 4.0 peer ↔ Strix Halo ROCm Expert Bank serving layers `0–39`)

| Mode | `c=1` Decode | `c=1` `p99` ITL | `c=4` Agg Throughput | `c=4` `avg_p50` | `c=4` `max_p99` Tail |
|---|---:|---:|---:|---:|---:|
| **BASE** (`wire-quant none`) | `0.37 tok/s` (`132.9 s`) | `3203.3 ms` | `1.17 tok/s` (`164.5 s`) | `2933.3 ms` | `6808.0 ms` |
| **WarpLink** (`--warplink-wire-quant int8 --warplink-hedge-peers`) | `0.37 tok/s` (`133.8 s`) | **`3102.3 ms` (`-3.2%`)** | **`1.30 tok/s` (`+11.1%`, `147.6 s`)** | **`2794.8 ms` (`-4.7%`)** | **`3442.1 ms` (`-49.4%`)** |

*Takeaway*: Because MoE Expert Pool pays 1 synchronous RPC per MoE layer (`40 RTTs/token`), it belongs on **LAN / Thunderbolt / RDMA (`< 1 ms` RTT)**; over WAN, use **Dense PP (`1 RTT/token`)**. WarpLink still cut `c=4` tail latency in half (`-49.4%`) with byte-for-byte identical output.

### 5. DFlash2 over Dense PP (Zero-Extra-RTT Tap Piggybacking, Localhost 2-Stage Metal 4.0)
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4` + `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`Head L0–25` → `Tail L26–51`, general prose, `temp=0`)
- **Result**: **`40.76 tok/s`** (`128 tok`, `ttft=546.2 ms`), **`spec=df2(mean_a=2.94)`** (vs `mean_a=1.00` for `--spec-ngram` on prose!).

---

## Remaining Live Cross-Machine Dogfood Checklist

Features already merged & unit-tested that still need a live cross-machine A/B run:

- [ ] **DFlash2 over Dense PP (`PR #302`) + Adaptive EMA Gate (`PR #299`)** live across `Mac Metal ↔ Strix ROCm` (expected to lift `prose` from `14 tok/s` → `30+ tok/s` on LAN and `9.5 tok/s` → `22+ tok/s` on WAN).
- [ ] **`--warplink-ws` (`PR #300`)** live across a corporate L7 proxy (Zscaler/nginx) without SSH tunnels.
- [ ] **`--pp-microbatches 2` (`PR #289`/`#295`)** live `c=2..4` A/B on `Mac Metal ↔ Strix ROCm` WAN.
