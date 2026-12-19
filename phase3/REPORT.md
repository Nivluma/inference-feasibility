# Warpgrid Phase 3 feasibility · AtomicChat DeepSeek V4.1 Flash 1214

**Decision — retire the two-mini 50–70 TPS effort on this candidate. Keep the original.** I would decline a full download, port and 12-hour campaign. The format reduces useful arithmetic input traffic as well as disk footprint. It preserves the sequential dependency on 40 layers, 240 routed expert evaluations and the bulk of dense work. My planning estimate is **0.40 sustained ordinary tokens/s**, with scenarios from **0.31 to 0.50** and a routing or storage stress case around **0.28**. No AtomicChat inference was performed. There is no measured Apple throughput for this file in this study.

The strongest case for this work would be a separate objective of building a reusable GGUF execution path. For the speed objective, even an idealized 2× improvement over 0.30933 would still be about 81× short of 50. A speculative edit of supplied text is a different workload.

## Evidence boundaries

The [overnight record](../../reports/DEEPSEEK_WARPGRID_OVERNIGHT_REPORT.txt), [Phase 2 study](../../phase2/REPORT.md), [run ledger](../../phase2/results/runs.csv), [failure history](../../phase2/docs/KNOWN_FAILURES.md) and original route logs are the baseline. The two M6 Mac minis have 16 GiB each. Phase 1 reached 0.249440 TPS with 520.893 MB of remaining source requests per gap. Phase 2 reached 0.309327 and repeated at 0.307368, with 0.210749 all-in on the best run. The hardware window is closed. This review used Ubuntu, HTTPS metadata and the existing receipts. No Mac access, model run, live storage test, production edit or weight conversion occurred.

* Pinned [edited repository](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3), [parent](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/b2a70d8f89091a067b597504f0c937904c83813a) and [merge record](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/blob/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3/cards/merge.json). The current repository and file records supersede older blog text describing unpublished edits.
* The [directory inventory](headers.json) used 12,634,592 bytes of GGUF ranges, including the entire 5,779,232-byte Q2_K-Fast metadata-only shard, a short DSpark prefix and deduplicated prefixes of all distinct data shards. The other builds' metadata-only shard sizes come from the API. Each build's six data directories contain 1,043 tensors. Block sizes, contiguous spans, alignment, dimensions and final lengths reconcile. The seven Q2_K-Fast root entries and mirrored folder have matching publisher hashes. Downloading both would waste a copy.
* [Row checks](samples.json) compare 19,774 bytes of selected rows per build across eight pairs, with matching tensor directories for all four affected shards. Three routed rows, one each in Q2_K, Q3_K and Q4_K, and the IQ4_NL lookup row matched. Changed bytes numbered 791/5,632 on layer 0 attention output B, 294/1,584 on layer 39 shared down, and 389/4,224 on layer 14 Engram KV row 23,040. A middle row in the same Engram tensor matched. This is consistent with selective editing. Full-shard hashes are publisher identities, independently checked in full only for the small metadata file. No weight files are stored here.
* The local comparison uses Warpgrid source e7822c0 and measured ready-series binary source 3faf568. The two historical controls and a held-out geothermal prompt give 202 distinct visible intervals, excluding prefill, EOS and duplicate runs. Native pooled throughput is 0.297669. A comparison with 0.309327 should use the corresponding seed forecast of 0.421706. Earlier model numbers based on synthetic hit rates are superseded.

## Architecture and what “Fast” means

[AtomicChat's base card](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) explicitly disclaims inference speed measurements. “Fast” substitutes common K-quants for the October IQ allocation. Simpler code extraction and available kernels are a plausible advantage. The name supplies no evidence for Metal, disk speed, sparse activation reduction or a new inference architecture.

The metadata declares GGUF v3, deepseek41, 40 blocks, 5,120 hidden width, 64 query heads, one KV head, 512 head width, 64 rotary channels, rank 1,280 Q, eight rank-1,024 output groups, window 128, four hyper-connection streams and 20 Sinkhorn iterations. Each layer selects six of 384 experts, plus a shared expert, all with intermediate width 2,304. Normalized routing scale is 1.5. The indexer has 32 heads of width 128 and top-512 selection. Compression ratios are 0 for two layers, 2 for 18 and 1 for 20. KV sources are 2, 8, 14 and 20. Index sources additionally include 24, 28, 32 and 36. Layer 20 selects 2,048 candidate blocks of eight. YaRN metadata advertises 1,048,576 positions from a 65,536 base. Verified local retrieval coverage still reaches only selected 2,048-token cases. The 512-token strict-format failures remain relevant.

[Riemannian Constrained Optimization](https://arxiv.org/abs/2605.00649) allocates a compression budget. [Gumbel-Softmax Quantization](https://arxiv.org/abs/2604.18556) optimizes discrete scalar assignments. AtomicChat borrowed an earlier 1017 allocation and **did not run a new RCO search for 1214**. It used llama-quantize on native MXFP4 expert data with an importance matrix from 456 windows of 4,096 tokens. Embeddings use ordinary rounding. The Q5_K vocabulary projection used 16,384 normalized calibration states, fixed scales and per-row choice among ordinary rounding, GPTQ and 300 GSQ steps. GPTQ won 65,826 rows and GSQ 63,454. The shipped codes need no GSQ optimizer during inference. The GSQ head alone changed published text agreement by +0.004 percentage points and code by +0.037 versus its matched quantized control.

The [edited release](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) adds a separate behavioral intervention. Of 122 rank-one adapter pairs, 82 were merged at scale 2, alpha 1. The builder decoded selected rows to FP32, added twice the outer product and requantized to Q5_K. All 40 attention output B projections, 40 shared down projections and the two Engram KV projections changed according to the recorded digests. The 40 routed adapter sites were omitted. The quantized experts already differ from native. Do not apply the standalone adapter again. The first three shards match the parent by reported SHA-256. Shards 4–7 differ. Model behavior, refusals, language adherence and repetition need their own controls.

## File contents and per-token cost

| Q2_K-Fast tensor type | Count | Layout and principal use |
|---|---:|---|
| Q2_K | 103 | 84 B/256 weights, 2.625 bpw. 37 gate, 37 up, 29 down routed tensors |
| Q3_K | 16 | 110 B/256, 3.4375 bpw. Three gate, three up, ten down |
| Q4_K | 1 | 144 B/256, 4.5 bpw. Layer 23 down |
| Q5_K | 244 | 176 B/256, 5.5 bpw. Input and output tables, Q-B, O-A/B, shared experts, Engram projections |
| Q8_0 | 80 | 34 B/32. Q-A and KV |
| IQ4_NL | 1 | 18 B/32, nonlinear codebook. Engram lookup |
| BF16 | 27 | Compressor and indexer projections |
| F32 | 571 | Router weights, biases, gates, hyper-connections, norms and sinks |

Each routed tensor stacks 384 experts. Gate/up shape is [5120,2304,384] in GGUF order, down [2304,5120,384]. Exact row strides matter. The K formats contain block scales, subscales and for Q2/4/5 offsets. Q3 uses a high-bit mask and signed subscales. See [GGML block definitions](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/ggml/src/ggml-common.h) and [reference decoding](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/ggml/src/ggml-quants.c).

For one ordinary text step, six equal-size slices in each layer cost exactly 6/384 of all routed payload regardless of IDs. The three matrices per expert range from 11.612 to 15.206 MB by layer, averaging 12.161 MB. Native costs 18.801 MB. These are actual stored shapes, with logical reads calculated from the execution schedule.

| Per-step component | Decimal GB |
|---|---:|
| 240 selected experts | 2.918523 |
| Remote Q-B and O-B | 2.306867 |
| Other attention, norms and hyper-connections | 1.471916 |
| Shared experts | 0.973210 |
| Output head and norm | 0.455086 |
| Router and text biases | 0.314634 |
| Engram projection and gate | 0.216433 |
| Compressor and indexer, parity average | 0.123542 |
| Token embedding and 48 Engram rows | 0.000010 |
| **Total** | **8.780221** |

This assumes one pass, all weights used directly packed, text-only routing, one embedding row, no reuse across tokens, warm short-context decode and an even mix of compressor updates. It excludes KV activations, alignment padding, the vision router bias, copies, rejected rows and cache effects. The three ratio-2 key and norm updates move the total by about ±0.20 MB. Native logical demand was 13.035 GB. File size falls 40.5%, expert traffic 35.3%, total logical traffic 32.6%. The full file comparison includes optional components in the native checkpoint that AtomicChat separates. A solely byte-proportional implementation would gain about 1.48×. This is neither a timing prediction nor a universal cap.

### Engram

The combined table has 768,022,850 rows × 256 entries. The 129,280-element token map hashes identically to the local little-endian int32 map. The original primes, multipliers and layer IDs match. Warpgrid's second set of per-layer offsets must gain **384,006,168** to use the global table. The converter also combines q and k normalization weights into one F32 gate. See [conversion](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/conversion/deepseek41.py#L225-L293) and [Warpgrid's separate lookup](../../warpgrid/src/models/deepseek1214/model.hpp#L46).

Keep layers 1 and 14, eight heads for each of 2-, 3- and 4-grams, three previous IDs and the exact special-token rules. The table shrinks from about 202.8 to 110.595 GB. Per step lookup shrinks only from 12,672 to 6,912 bytes. File-system page granularity may dominate. Keep it sparse and cache pages or rows under a byte limit, with cold-versus-reused history tests. A Q2_K Engram at 64.514 GB saves another 46.08 GB of storage but just 2,880 logical bytes per step. The projection costs much more than the row data.

## What the disks would have to do

**Physical media traffic on AtomicChat is unmeasured.** Phase 2 measured application requests per gap and whole-run, node-wide device counters. The [seed receipt](../../phase2/logs/ready-seed.log) includes 330.82 GB of device reads on Node 01, including 53.34 GB on the checkpoint device, and 57.12 GB on Node 02. That includes prefill, startup, EOS and other OS activity. Dividing it by 78 would mislabel it as decode-only traffic. The following are useful payload estimates for uncached transfers. A cold unplaced Q2_K-Fast step needs 2.919 GB of routed reads versus 4.512 GB native. Streaming even just the new experts at the old 359.115 MB/s would take 8.13 seconds with no cache.

I replayed the [seed](../../phase2/logs/ready-seed.log), [lunar](../../phase2/logs/ready-lunar.log) and [geothermal](../../phase2/logs/ready-geo.log) traces after verifying their recorded SHA-256, scratch counters and base hits against the Phase 2 algorithm. Every prefill layer visits each selected expert once. Each decode layer looks up the six actual IDs before admitting new entries. No future decision drives a cache choice. The issued routes are frozen from native, the biggest limitation of this exercise.

The primary scenario leaves all previous stores intact. Node 01 uses a fresh 40 GiB variable-length first-touch LRU scratch area. Node 02 gets the first 884 entries that fit 10 GiB of the frozen [training profile](../../phase2/offline/bank56.txt). That profile originally excluded the Paris bank, so it is a conservative starting policy for a new placement. Both caches hold packed slices. The peer holds both large attention families and the small Q5_K head in RAM. Node 01 pins 2,560 MiB, leaving roughly 415 MB of local dense file requests per step. Unpinned dense reads and cold writes are charged. No preinstalled draft or warm answer is assumed.

| Prompt | Original source MB | New source MB | New first-time expert MB | Node 01 internal read MB | Node 02 internal read MB | Scratch write MB |
|---|---:|---:|---:|---:|---:|---:|
| Seed | 377.7 | 290.0 | 282.6 | 2,934.6 | 109.4 | 290.0 |
| Lunar | 585.7 | 501.2 | 501.2 | 2,700.2 | 132.6 | 501.2 |
| Geothermal | 360.7 | 272.7 | 253.6 | 2,960.2 | 101.1 | 272.7 |

All columns are per visible gap. Source includes sparse and embedding rows. New source reductions are only 14–24% under these space constraints. Most misses are compulsory on these traces. More LRU capacity has little room to help without effective pre-placement. Seed's comparable native internal totals were 5,124 MB local, 963 MB peer, 377 MB written. The new seed spends approximately 3.33 GB in aggregate read requests plus 0.29 GB written. Readahead, page cache, device queueing, checksums, three separate tensor reads per expert and SSD write amplification can change actual media bytes and elapsed time. At 359.115 MB/s the **prompt alone** would require at least about 72, 40 and 99 seconds of source service respectively for the 26.0, 14.5 and 35.5 GB of expert misses, before considering prompt compute.

The secondary `same_ids` replay gives the three partial base entries full coverage, keeps the 920 local and 3,196 remote identities, and uses 32 GiB variable scratch. It yields 217, 374 and 191 MB externally. The peer would need 38.72 GB for that profile, versus 12.81 GB spare above reserve. This is a capacity sensitivity only. The [full replay](traffic.csv) includes both cases.

### Throughput scenarios

| Ordinary prompt | Native measured | Conservative | Central | Optimistic | Conditional storage ceiling |
|---|---:|---:|---:|---:|---:|
| Seed | 0.3093 | 0.323 | 0.422 | 0.520 | 0.789 |
| Lunar | 0.2748 | 0.276 | 0.360 | 0.441 | 0.591 |
| Geothermal | 0.3039 | 0.320 | 0.417 | 0.514 | 0.811 |
| Pooled | 0.2977 | 0.308 | **0.402** | 0.495 | 0.732 |

All but the native column are scenarios in accepted tokens/s. For each measured gap time T, define I as recorded I/O time, W as exposed cold wait included in I, M as matrix time and F = T − I − M. Set H to the candidate/native ratio of combined internal requests and scratch writes, C to the source ratio. The timing sensitivity is

    seconds = f × F + u × ((I − W) × H + W × C) + m × M

Central (f,u,m) = (1,1,1.10), conservative (1.15,1.30,1.65), optimistic (0.80,0.85,0.80). These are judgment calls. They allow for kernel, queueing and fixed-cost changes. The slow case plus 50% more exposed cold service gives 0.280 pooled. Perfectly hiding remaining cold waits at central assumptions gives 0.506. Calibration uses real timers, but changed overlap, cache reuse and request placement make them imperfect predictors. The bands are not statistical intervals. No prefill or end-to-end speedup is promised.

The storage ceiling charges the slowest of the three concurrent read paths in each serial layer and sums those times. It also enforces each device's aggregate read budget including unpinned dense traffic. It ignores writes, compute and network, assumes no cross-layer lookahead or unmodeled OS hits, uses the [Phase 1 uncached rate](../../reports/program.txt) of 359.115 MB/s and [historical internal probes](../../phase2/grok/REPORT.md) of 3.404/3.411 GB/s. Substituting the other USB SSD's earlier 986 MB/s throughout gives a conditional 1.15 TPS, before work and contention. This is a sensitivity test, since that device cannot hold the whole model. The SMB share exposes that same SSD. It does not add another drive.

**Best-case physics.** With everything resident and perfect balance, two independent 140.1 GB/s read probes divided by 8.780 GB give 31.9 TPS for a single no-sharing step. That requires an impossible resident store on these two nodes. At 50/70 TPS the same schedule would require 439/615 GB/s of useful weight delivery. Even ignoring all routing, 5.862 GB dense per step alone exceeds the 5.604 GB allowance at 50. The slow source could deliver just 7.18/5.13 MB per token, less than one ordinary expert. Cross-position reuse can change the equation, but no measured free-form proposer supplies the needed acceptance. These limits apply to the stated schedules.

## Variant comparison and quality risk

| Release | File GB | Routed GB | Active GB/step | Central TPS if kernel costs tied | Parent top-1 text / code |
|---|---:|---:|---:|---:|---:|
| Q2_K-Fast | 303.70 | 186.79 | 8.780 | 0.402 | 89.61 / 93.34% |
| IQ2_XS | 292.17 | 175.25 | 8.600 | 0.417 | 88.98 / 93.37% |
| IQ2_XS with Q2_K Engram | 246.09 | 175.25 | 8.600 | 0.417 | 88.54 / 91.30% |
| IQ2_XXS | 248.99 | 132.07 | 7.925 | 0.476 | 85.20 / 90.26% |
| IQ2_XXS with Q3_K Engram | 222.88 | 132.07 | 7.925 | 0.476 | 85.15 / 90.06% |
| IQ1_M | 231.47 | 114.56 | 7.652 | 0.504 | 81.96 / 88.66% |

File and layer budgets derive from directories. Equal runtime assumptions deliberately isolate the bytes. The last column summarizes [publisher measurements](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) on **unedited** parents, with a mixed MXFP4/BF16/F32 reference and 24,564 evaluated positions per corpus. This is next-token agreement, not accuracy on tasks. Q2_K-Fast mean KL was 0.1014 text and 0.0690 code. Text perplexity was 2.5878 against 2.5149 and code 1.9828 against 1.8964. The edited card reports an A100 smoke test only for IQ2_XXS, including a language error and repetition. There is no corresponding Q2_K-Fast generation or routing result. The [merge manifest](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/blob/main/cards/rungs.json) has no completed paired scores for the edited builds.

* Q2_K-Fast is the simplest technical pilot. The IQ2_XS versions gain just 0.180 GB/step. All 40 routed down matrices use Q3_K and gate/up mix IQ types. Their modeled benefit vanishes with about 87 ms of added work per token. The code difference of 0.028 percentage points is too small to rank quality confidently.
* IQ2_XXS with IQ4_NL is the meaningful bandwidth challenger if lower agreement is acceptable. It also contains 60 IQ1_M tensors. Its apparent speed advantage can absorb about 386 ms/step in extra decoding work. The [old six-projection Metal probe](../../phase2/results/projection.csv) was encouraging for IQ2_XXS and IQ1_S but never measured these mixed files, IQ1_M serving or full accuracy. IQ1_M has the weakest parent agreement. Smaller Engram versions are capacity choices.
* F32 routing weights do not freeze the hidden state. Quantizing all experts and dense projections and modifying residual writes can change the next top six. In [Phase 2](../../phase2/results/fixed_prefix.csv), replacing just 16 experts changed 22.6% of 4,000 route sets on 100 fixed prefixes. Operation ordering alone changed 34.375%. Neither percentage predicts this file's divergence. Compare native, unedited parent and edited child under identical tokenization, then compare Warpgrid against a same-file reference. Include output quality, repetition, language, instruction following, refusal behavior, code correctness, retrieval, EOS, next-token KL, top-k, perplexity and router margins. The previous 20/22 suite and missing CUDA parity do not establish retention.

## Runtime and reuse

**Use upstream llama.cpp as the GGUF reference.** [DeepSeek 4.1 support](https://github.com/ggml-org/llama.cpp/pull/31086) was merged. AtomicChat names commit [a1029209](https://github.com/ggml-org/llama.cpp/tree/a10292098171621ff1daae85e880f6db0c0aeea4) for the unedited measurements on eight A100s. That tree includes the [model](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/src/models/deepseek41.cpp), [DSpark](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/src/models/dspark.cpp) and conversion support. A compatible build needs all seven pieces, the first shard as entry point, and the matching chat template. No special GSQ runtime, conversion pass, second LoRA or mandatory AtomicChat fork is evident. Older installations require the actual architecture, compressed attention, Engram and DSpark support. The graph source cites 1017, so match 1214 metadata and outputs before treating it as a control. Keep sparse settings, KV types, prompt template, token IDs, stop and numerical precision fixed. The published all-GPU command is inappropriate for 16 GiB hosts. The alternative Maya DS4 r7 only advertises IQ4_NL tables. A loader succeeding does not establish usable out-of-core Metal execution.

**Metal has building blocks.** At that commit, [matrix-vector kernels](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/ggml/src/ggml-metal/kernels/mul_mv.metal#L3653-L3664) include expert-indexed Q2_K/Q3_K/Q4_K and the relevant IQ families. Q5_K and Q8_0 dense kernels, [batched expert multiplication](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/ggml/src/ggml-metal/kernels/mul_mm.metal#L852) and [row gathers](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/ggml/src/ggml-metal/kernels/quantize.metal#L550-L562) are present. [Backend checks](https://github.com/ggml-org/llama.cpp/blob/a10292098171621ff1daae85e880f6db0c0aeea4/ggml/src/ggml-metal/ggml-metal-device.m#L1954-L2077) constrain layouts, precision and fused operations. A 110 GB lookup table should be requested row-wise from the host. Test actual graph placement, capacity, CPU fallbacks and kernel output. No Apple device run verified this combination. Preserve upstream licenses and notices for any future reuse.

**Warpgrid can be adapted.** Its [1214 execution path](../../warpgrid/src/models/deepseek1214/model.hpp) shares the architecture. Existing [Metal projections](../../warpgrid/src/models/deepseek1214/metal/matrix_kernels.metal) and the [packed pilot](../../warpgrid/src/models/deepseek1214/packed_peer_metal.hpp) do not implement this combination of GGML layouts as a drop-in backend.

1. Add a read-only GGUF tensor source alongside the [pinned native reader](../../warpgrid/src/models/deepseek1214/checkpoint.hpp). Validate file hashes, split counts, tensor types, bounds, strides and shape invariants. The data for one expert occupy three separate ranges in stacked tensors. Compute offsets from each matrix's actual format. A shard boundary can even divide a layer. Avoid tensor-wide mapping onto Metal. Keep bounded requests and verify slices.
2. Reuse the existing routing and causal graph orchestration, KV state, compressed history and prefill scheduling. Add the folded Engram gate, IQ4_NL row decoder, F32 norms, Q8_0 and Q5_K dense paths and three K expert decoders. Keep output accumulation and activation quantization under explicit numerical controls. Warpgrid's original MXFP8 activation round-trip and BF16 boundaries are not automatically equivalent to GGML. Validate CPU block, dot, layer and logits against the same GGUF before fusion.
3. Replace fixed 18,800,640-byte cache assumptions with per-layer byte descriptors, alignment-aware allocation and slot integrity checks. Reuse first-touch admission, [ready scheduling](../../warpgrid/src/models/deepseek1214/ready_experts.hpp), [peer workers](../../warpgrid/src/models/deepseek1214/peer_metal_expert.hpp), [tiled projections](../../warpgrid/src/models/deepseek1214/tiled_peer.hpp) and asynchronous queues. Decode packed blocks inside the accumulation loop. Full reconstruction or fetching native weights on a packed hit invalidates the traffic case. A tile must stay within the existing 64 MiB pool.
4. Continue asymmetric dense and expert parallelism. Node 01 owns the prompt, routes, scratch and local matrices. Node 02 computes Q-B, O-B, its assigned experts and preferably the full 455 MB head. This moves about 2.762 GB of persistent packed matrices to Node 02, below the earlier 3.886 GB of matrix setup. Retain registered RDMA buffers and send activations with a bounded logit return. Use full logits in validation. Measure startup separately and avoid moving cold expert payloads over the 37.39 Gbit/s link. Even at the raw 4.67 GB/s line rate, transporting all routed bytes would take 0.62 seconds per gap. The secondary node has little fresh SSD capacity. Rebalance dense work before adding synchronization.
5. The optional **8,506,279,680-byte** draft is a separate DFlash-family GGUF. Its 78 tensors comprise nine native MXFP4 expert stacks, 27 BF16 and 42 F32 tensors. It has three stages, 128 experts, top three, block size five, target layers 37–39, confidence and anchor sampling. [Warpgrid DSpark](../../warpgrid/src/models/deepseek1214/dspark.hpp) can share the target verification design, with a new reader, checked mask/embedding/head sharing, Markov state and arithmetic. Do not equate the two codebases' block and proposal indexing without tracing it. Reuse [rollback](../../warpgrid/src/models/deepseek1214/verify_window.hpp) only after testing partial acceptance, stop, Engram history and page wrap. A native draft can also propose against a different target, provided the full target decides every committed token. This preserves greedy execution of the **edited** target only. Previous tiled width two produced 0.23547 versus 0.25764 matched serial on prose, with 21 seconds of drafting. Width five rejected 81 of 112 proposals. Cross-token reuse is valuable only after charging discarded routes. Leave drafting off for the first comparison.

## Storage and retention

Use decimal GB for published file sizes and binary GiB for reserves. [Historical preflight](../../logs/preflight-198.51.100.10.txt) showed 456 GiB free on the checkpoint volume **after** the original was present. The [last two-node release](../../phase2/logs/release-final.log) showed 68.97 and 31.93 GiB free internally. These figures are historical. No new inspection of live storage was authorized or needed.

| Additional storage | Estimate |
|---|---:|
| Single seven-shard set | 303.704 GB / 282.85 GiB |
| With optional DSpark | 312.210 GB / 290.77 GiB |
| Original plus candidate plus draft, occupied | 822.507 GB / 766.02 GiB |
| Candidate and draft plus one temporary copy of largest shard | 393.77 GiB |
| Candidate and draft plus complete routed repack | 464.73 GiB before reserve |
| Direct packed execution, required conversion | 0 GB |
| New internal dense copy plus 40 GiB scratch on Node 01 | About 45.89 GiB |
| New internal peer bank on Node 02 | 10 GiB |

If historical space persists, even a one-shard staging overhead plus 20 GiB headroom fits on the external drive. A full duplicate download cache, root plus mirror, whole-model conversion or additional complete expert repack does not. A second full Q2_K-Fast parent can instead share the first three identical shards through a read-only manifest, but even another 192.65 GB of different shards would exceed the old external budget with reserves. A future acquisition needs a fresh disk check, one physical copy, bounded staging and an approved transfer path. The 512 MiB experiment output limit cannot create these multi-GB artifacts. Keep that guard and separate acquisition from experimental outputs. Never delete cache evidence or change the production share to force a fit. The internal plan leaves about 23.1 and 21.9 GiB before overhead with only 3.1 and 1.9 GiB above the minimum. Check filesystem allocation, temporary writes and fragmentation first.

**Keep the 510.3 GB original.** Quantization is irreversible, the partial edit changes behavior, and the original is the validation and recovery reference. Retiring the project would justify archiving a verified copy if separately authorized. It would not establish that this checkpoint is an equivalent replacement.

## Conditional work plan and stop rule

I recommend **zero additional hardware hours for the stated throughput goal**. If broader GGUF compatibility becomes a separate priority, the following estimates are engineering judgment. Each stage depends on its predecessor. No work window or acquisition is implied.

| Stage | Suggested owner | Cost and decision |
|---|---|---|
| 0. Freeze fixtures | Astra and Opus 5.5 | 2–4 engineer-hours offline. Pin unedited parent as the performance control and edited build as a distinct test. Set task and refusal criteria before inspection. |
| 1. Small-row prototype | Sol and Carbon | 8–16 engineer-hours in parallel. Implement block decoders, bounded slice reads and direct packed W1/W3/W2 plus Q5_K dots. Compare GGML scalar outputs on held-out rows, including higher-precision layers. No model-scale storage. |
| 2. Short falsification | Astra schedules, Grok models, Neon audits | Only with new permission, at most 30–45 minutes on the pair, including safety checks. Use small approved fixtures, measure cold reads at actual slice sizes, scratch writes, both-node Metal and RDMA overlap. Reject on any guard fault, layout failure, unbounded allocation or hidden reconstruction. |
| 3. Full target integration | Sol, Carbon and Astra | Only after a positive cost gate and separate acquisition approval. Estimate 30–60 engineer-hours for target, paging, typed caches, Engram, distributed head and telemetry. Test serial first. |
| 4. Independent quality and timing | Opus, Neon and Grok | 12–24 engineer-hours plus separately scheduled hardware. Require original-versus-parent, parent-versus-edit and same-file reference checks, 22 diagnostics expanded with reasoning and code, retrieval at multiple depths and repeated fresh trials. A full quality campaign could exceed 12 device-hours per variant. |
| 5. Draft only if justified | Carbon and independent Neon review | Additional 12–24 engineer-hours plus approved timing. Start with widths 1–2 and a no-draft target. Reject if end-to-end and visible latency fail to improve on unrelated prompts. |

Roughly **52–104 engineer-hours** through a validated ordinary path, excluding draft, reference hardware availability, transfer and extended evaluation. These are prospective assignments. No Phase 3 agents or hardware sessions were launched.

My proposed **minimum investment gate** is at least 0.62 TPS on both seed and unrelated prose after pricing all stages, and a credible way through 1 TPS. This is a screening threshold of roughly twice the ordinary baseline, far below the real goal. Do not treat one short copy answer or isolated GEMV speedup as a pass. The present replay already misses this gate. A new placement or representation would have to change the cost structure before funding Stage 1. For the original target, require a strategy that also addresses hundreds of GB/s of dense and routed delivery or proves enough accepted cross-token reuse on natural text.

## Reproduction

Run the following from the inference-feasibility release root with Python 3.11+ and assertions enabled. The offline calculation uses the preserved Phase 1 and 2 files. It performs no inference or network access.

```sh
python3 -B phase3/study.py
```

The [size ledger](sizes.csv), [trace ledger](traffic.csv), [pooled scenarios](scenarios.csv) and [interactive comparison](comparison.html) separate observations and projections. [Inventory code](inventory.py) and [row checks](samples.py) are optional network readers pinned to the two repositories. They require curl, enforce 206 byte ranges for GGUF reads, cap individual responses and keep no checkpoint payload. The first shard is pure metadata. The publisher's MIT attribution and upstream GGML source links are retained here. No external source code was copied into the engine.
