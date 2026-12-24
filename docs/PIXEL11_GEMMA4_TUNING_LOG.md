# Pixel 11 Pro XL (Tensor G6): Gemma-4-E4B-It Q4_K_M tuning log

- **Device:** 7 cores. cpu0-1 at 2.65 GHz, cpu2-5 at 3.38 GHz, cpu6 at 4.11 GHz. dotprod, i8mm, SVE2, SME2 (512-bit streaming vectors, one unit shared by the cluster).
- **Build:** `-march=armv8.2-a+dotprod+fp16+i8mm` (the APK's flags), CPU backend, 5 threads, 2026-12-24.
- **Work per token:** 3.02 GB of weights read and 4.70 GMAC for decode; 4.03 GMAC for prefill (no LM head).
- **Baseline:** the tree of PR #337, rebuilt with the same harness.

## Results

Engine benchmark, FP16 KV, 4096 context, phone idle for 60 s before every run, base and new interleaved. Each cell is a run median. Token hashes were identical between base and new in every phase.

| Metric | Baseline | New | Gain | Ceiling | New vs ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decode T=1 (tok/s) | 1.27 / 1.22 | **11.15 / 11.23** | ~9x | 14.7 | 76% |
| Verify T=7 (ms) | 2279 / 2186 | **196 / 198** | ~11x | 88 | 45% |
| Prefill 64 (tok/s) | 13.1 | **64.3 / 47.0** | 3.6-4.9x | 124 | 38-52% |
| Prefill 128 (tok/s) | 8.5 | **64.6 / 53.6** | 6.3-7.6x | 124 | 43-52% |
| Prefill 256 (tok/s) | 6.5 | **62.3 / 51.5** | 7.9-9.6x | 124 | 42-50% |
| Prefill 512 (tok/s) | 8.8 | **51.1 / 54.7** | 5.8-6.2x | 124 | 41-44% |

PR #337 reported 680 ms for the T=7 verify. This harness never reproduced that on the old code (its fastest single verify was 963 ms); against the reported figure the gain is about 3.5x.

App end to end: LAN server, 16K context, Q8 KV, E2B LiteRT-LM TPU drafter in Auto, 80 greedy tokens. The old app has one run; the new one has three (first the build without pin restoring, then two with it, each after switching to the home screen and back).

| Prompt | TTFT before | TTFT now | Decode before | Decode now |
| :--- | :---: | :---: | :---: | :---: |
| Code, 35 tokens | 5.91 s | **1.56 / 2.68 / 3.07 s** | 5.37 tok/s | **10.92 / 11.97 / 10.08 tok/s** |
| List, 31 tokens | 4.59 s | **1.38 / 1.30 / 1.29 s** | 3.05 tok/s | **7.28 / 7.79 / 7.24 tok/s** |
| Notes, 350 tokens | 45.98 s | **8.12 / 8.32 / 8.48 s** | 2.22 tok/s | **5.87 / 5.08 / 4.70 tok/s** |

Treat the app gains as approximate: the old app started with its clocks already capped (2.9 / 3.9 GHz against 3.4 / 4.1 GHz), which favours the new build.

Heat decides sustained speed. After a few back-to-back runs the big cluster is capped near 1.0-1.4 GHz and decode falls to about 5 tok/s.

## Ceilings

- **DRAM read bandwidth, measured:** prime 24.6, big cores 37.5, big + prime **44.4**, all seven 44.3 GB/s. One T=1 token cannot take less than 68 ms, so decode tops out at 14.7 tok/s.
- **Kernel throughput, measured in MAC per cycle from L2:** SMMLA tile 17.8 (big) and 44.8 (prime); SDOT tile 7.0 and 19.0.
- **T=7 verify:** those rates at maximum clocks give 425 GMAC/s, or 372 with 7 of 8 lanes used. 32.9 GMAC then takes 88 ms, above the 68 ms DRAM floor.
- **Prefill:** SME2 lane 259 GMAC/s plus 240 GMAC/s from four big cores gives 124 tok/s.
- The T=7 and prefill ceilings assume maximum clocks on every core, which the phone does not sustain.

## Wins

| Change | Evidence |
| :--- | :--- |
| 5 ms barrier spin on Android | T=1 8.78 / 1.23 (control) / 9.03 tok/s. Workers used to sleep between matmuls, so the governor held the big cores near 1 GHz. |
| SDOT and SMMLA tiles reading the GGUF layout directly, vectorised float rows, serial work moved to the pool | Prefill 128: 41.1 / 12.5 (spin only) / 40.3 tok/s. No repacked copy of the weights. |
| Streaming SME2 lane beside SMMLA tiles, T >= 16 | Prefill 128: 52.5 / 17.4 (tiles only) / 29.0 tok/s, clocks falling throughout. |
| One core per pool thread, and yielding after 200 us of spinning | Removes a mode where two workers shared a core and a token took 1900 ms. Pinned runs saw 414-599 preemptions, unpinned ones 1345-51690. |
| Restoring thread pins every 50 ms if the mask changed | Switching away from the app left the workers free to run on any core, and two sat on the little cores: 7.97 / 2.71 / 2.46 tok/s on the three app prompts. With the fix, after the same switch: 11.97 / 7.79 / 5.08. |
| Cost gate for the external drafter | Notes prompt: 3.12 tok/s with drafting, 4.12 without; 5.87 gated after a cool-down. Same text in all three. |

WFE in the barrier wait is kept to save power while spinning, but no speed gain was shown: it was ahead in the first of three pairs and behind in the next two, as the phone heated up.

## Rejected

| Idea | Why |
| :--- | :--- |
| `uclamp` minimum clock | `sched_setattr` returns EPERM without privileges. |
| SME2 lane at T=7 | 452 / 416 / 415 ms against 347 / 319 / 414 ms without it. Decoding weights for the lane costs more than 7 tokens repay. |
| 7 threads | T=1 3.26 against 5.9-6.2 tok/s, T=7 719 against 300-335 ms. The little cores hold up every barrier. |
| 4 threads | T=1 within noise of 5; T=7 1-13% slower. |
| 2 or 3 threads for prefill | 25.0 and 31.1 against 39.5 tok/s on the hot phone. |
| `kQ8PackMinT = 4` | Known T=7 regression from PR #337; stays at 8. The tiles do not use it. |

## Numerics

- Every quantised kernel is bit-identical to `q8_dot_scalar`, checked on the phone and on Apple silicon.
- The vectorised GELU, softcap and BF16/F32 dot products are not bit-identical to the old scalar loops, so long greedy outputs can diverge: two of the three app prompts did.
- On a 247-token text, new against old gives RMS logit difference 0.124, KL 1.28e-3 and 6 changed top-1 choices. Moving the old code's RMS-norm scale by one unit in the last place gives 0.136, 1.24e-3 and 5. Mean NLL is 1.0813 new and 1.0843 old.

## Not tried

- Vulkan for prefill or T=7.
- An SME2 kernel for T=1.
- Prefill or decode at a full 16K context. The longest prompt measured was 512 tokens.
