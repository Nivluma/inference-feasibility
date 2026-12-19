#!/usr/bin/env python3
"""Necessary-condition calculator for DeepSeek-V4.1-Flash-1214 on two 16 GiB M6 nodes.

This module does not predict throughput and does not report a measurement.
Every rate it prints is an upper bound or a threshold that must hold for a
stated target. Bounds use official architecture counts, the prior verified
byte table, and hardware figures measured on 2026-12-14. Hypothetical IQ2
and requantized dense weights stay labeled as hypothetical.

Activity is bytes that move on each verify step. Residency is bytes that
occupy RAM so they are not read from a drive. A resident weight still moves
across DRAM when it is used. Expert ids do not alias across layers: layer-local
weights never reuse another layer's bytes.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass

# Official config.json (references/official1214/config.json).
LAYERS = 40
ROUTED_EXPERTS = 384
TOP_K = 6
HIDDEN = 5120
SLIDING_WINDOW = 128
INDEX_TOPK = 512
DSPARK_STAGES = 3
DSPARK_EXPERTS = 128
DSPARK_TOP_K = 3
DSPARK_BLOCK = 5
EXPERT_PARAMS = 35_389_440

# Verified stored bytes (DEEPSEEK_WARPGRID_COMPLETE_REPORT.txt, compute_arch.txt).
ATTENTION_BYTES = 5_151_556_608
SHARED_EXPERT_BYTES = 1_416_960_000
LM_HEAD_BYTES = 1_323_827_200
ROUTER_BYTES = 157_409_280
ENGRAM_PROJ_BYTES = 315_043_840
NORMS_BYTES = 158_124_480
DENSE_AS_STORED = (
    ATTENTION_BYTES
    + SHARED_EXPERT_BYTES
    + LM_HEAD_BYTES
    + ROUTER_BYTES
    + ENGRAM_PROJ_BYTES
    + NORMS_BYTES
)
DENSE_Q6 = 6_483_226_200
DENSE_Q4_ATTN_Q6_HEAD = 4_715_458_176
ENGRAM_TABLE_BYTES = 202_758_032_400
NATIVE_EXPERT_BYTES = EXPERT_PARAMS * 17 // 32  # MXFP4 + E8M0 per 32
IQ2_XXS_EXPERT_BYTES = EXPERT_PARAMS * 33 // 128  # llama.cpp IQ2_XXS, 2.0625 bpw
ACTIVE_PARAMS = 16_130_606_192
ROUTED_ACTIVE_PARAMS = TOP_K * LAYERS * EXPERT_PARAMS
DRAFT_ACTIVE_PARAMS = 954_322_530
DRAFT_DENSE_BYTES = 246_161_880 + 167_431_640 + 299_835_352 + 106_272_000
KV_COMPRESSED_PRIOR = 1162  # prior theoretical estimate, not re-derived here
KV_BF16_BUFFER_PRIOR = 4224

# Measured on the two M6 nodes, 2026-12-14 report. Not a peak-spec claim.
GEMV_BPS = 140.1 * 10**9
GEMV_UNDER_SSD_BPS = 134.2 * 10**9
GEMM_FLOPS = 18.13 * 10**12
RDMA_BPS = 37.38 * 10**9 / 8
RDMA_RTT_S = 5.72e-6
SSD_INTERNAL_SWEEP_BPS = 3.38 * 10**9  # favorable end of the 3.34–3.38 GB/s sweep
SSD_INTERNAL_TRACE_BPS = 3.24 * 10**9  # IQ2-sized 6-expert burst, 16.9 ms
SSD_USB_BPS = 0.986 * 10**9
SSD_USB_SHARED_PAIR_BPS = 1.033 * 10**9  # N1 local + N2 SMB after cache eviction
USABLE_N1 = 10_371 * 1024**2
USABLE_N2 = 11_154 * 1024**2
FREE_N1_INTERNAL = 98 * 1024**3
FREE_N2_INTERNAL = 90 * 1024**3
FREE_USB = 160 * 1024**3
DISK_MARGIN = 5 * 1024**3
PLANNING_RESERVE = int(1.75 * 1024**3)  # prior 1.0 GiB headroom + 0.75 GiB runtime
LAYER_EXPERTS = ROUTED_EXPERTS * LAYERS

TARGETS = (10, 20, 30, 40, 50, 60, 70)

IMPOSSIBLE = "impossible_under_physical_bounds"
OPEN = "open_not_sufficient"
OPEN_REUSE = "open_only_with_tighter_than_uniform_reuse"
MEMORY = "blocked_by_memory"


def expected_unique(n_experts: int, k: int, positions: int) -> float:
    """Expected union if each position draws k experts independently and uniformly.

    This is a reference distribution, not a routing measurement. Real routers
    are skewed, so a measured union can be smaller. It cannot be smaller than k.
    """
    if positions <= 0:
        return 0.0
    if k >= n_experts:
        return float(n_experts)
    missed = ((n_experts - k) / n_experts) ** positions
    return n_experts * (1.0 - missed)


def legacy_full_hit_seconds() -> float:
    """Prior realistic model at 100% hit, IQ2, Q6 dense, 8K context.

    Reconstructs the 17.45 accepted/s software-loaded ceiling. The 0.70 factor
    derates a bandwidth figure that was already a measured kernel rate.
    """
    gpu = 134e9 * 0.70
    nodes = 2
    resident = DENSE_Q6
    routed = LAYERS * TOP_K * IQ2_XXS_EXPERT_BYTES
    seconds = resident / (nodes * gpu)
    seconds += routed / (nodes * gpu)
    seconds += LAYERS * (0.12e-3 + 0.12e-3)
    seconds += 0.8e-3 + 0.05e-3 * 8 + 0.3e-3
    return seconds


def legacy_software_seconds() -> float:
    """Per-step software tax in the prior realistic case. Not a measurement."""
    return LAYERS * (0.12e-3 + 0.12e-3) + 0.8e-3 + 0.05e-3 * 8 + 0.3e-3


@dataclass(frozen=True)
class Preset:
    name: str
    expert_bytes: int
    dense_bytes: int
    expert_kind: str
    dense_kind: str
    verify_positions: int
    draft_positions: int
    dense_sharded: bool
    expert_sharded: bool
    placement: str  # independent_internals | usb | usb_shared | checkpoint_unmeasured
    hypothetical: bool


def _preset(**kwargs) -> Preset:
    return Preset(**kwargs)


PRESETS = (
    _preset(
        name="native_plain_sharded",
        expert_bytes=NATIVE_EXPERT_BYTES,
        dense_bytes=DENSE_AS_STORED,
        expert_kind="native_mxfp4",
        dense_kind="as_stored",
        verify_positions=1,
        draft_positions=0,
        dense_sharded=True,
        expert_sharded=True,
        placement="checkpoint_unmeasured",
        hypothetical=False,
    ),
    _preset(
        name="native_plain_dense_replicated",
        expert_bytes=NATIVE_EXPERT_BYTES,
        dense_bytes=DENSE_AS_STORED,
        expert_kind="native_mxfp4",
        dense_kind="as_stored",
        verify_positions=1,
        draft_positions=0,
        dense_sharded=False,
        expert_sharded=True,
        placement="checkpoint_unmeasured",
        hypothetical=False,
    ),
    _preset(
        name="iq2_plain_sharded",
        expert_bytes=IQ2_XXS_EXPERT_BYTES,
        dense_bytes=DENSE_AS_STORED,
        expert_kind="hypothetical_iq2_xxs",
        dense_kind="as_stored",
        verify_positions=1,
        draft_positions=0,
        dense_sharded=True,
        expert_sharded=True,
        placement="independent_internals",
        hypothetical=True,
    ),
    _preset(
        name="iq2_q4dense_plain_sharded",
        expert_bytes=IQ2_XXS_EXPERT_BYTES,
        dense_bytes=DENSE_Q4_ATTN_Q6_HEAD,
        expert_kind="hypothetical_iq2_xxs",
        dense_kind="hypothetical_q4_attn_q6_head",
        verify_positions=1,
        draft_positions=0,
        dense_sharded=True,
        expert_sharded=True,
        placement="independent_internals",
        hypothetical=True,
    ),
    _preset(
        name="native_dspark_w6_sharded",
        expert_bytes=NATIVE_EXPERT_BYTES,
        dense_bytes=DENSE_AS_STORED,
        expert_kind="native_mxfp4",
        dense_kind="as_stored",
        verify_positions=DSPARK_BLOCK + 1,
        draft_positions=DSPARK_BLOCK,
        dense_sharded=True,
        expert_sharded=True,
        placement="checkpoint_unmeasured",
        hypothetical=False,
    ),
    _preset(
        name="native_dspark_w5_sharded",
        expert_bytes=NATIVE_EXPERT_BYTES,
        dense_bytes=DENSE_AS_STORED,
        expert_kind="native_mxfp4",
        dense_kind="as_stored",
        verify_positions=DSPARK_BLOCK,
        draft_positions=DSPARK_BLOCK,
        dense_sharded=True,
        expert_sharded=True,
        placement="checkpoint_unmeasured",
        hypothetical=False,
    ),
    _preset(
        name="iq2_q4dense_dspark_w6_sharded",
        expert_bytes=IQ2_XXS_EXPERT_BYTES,
        dense_bytes=DENSE_Q4_ATTN_Q6_HEAD,
        expert_kind="hypothetical_iq2_xxs",
        dense_kind="hypothetical_q4_attn_q6_head",
        verify_positions=DSPARK_BLOCK + 1,
        draft_positions=DSPARK_BLOCK,
        dense_sharded=True,
        expert_sharded=True,
        placement="independent_internals",
        hypothetical=True,
    ),
    _preset(
        name="iq2_plain_usb",
        expert_bytes=IQ2_XXS_EXPERT_BYTES,
        dense_bytes=DENSE_AS_STORED,
        expert_kind="hypothetical_iq2_xxs",
        dense_kind="as_stored",
        verify_positions=1,
        draft_positions=0,
        dense_sharded=True,
        expert_sharded=True,
        placement="usb",
        hypothetical=True,
    ),
)


def expert_store_bytes(expert_bytes: int, include_draft: bool) -> int:
    """Bytes of routed expert weights on disk. Engram tables are not included."""
    main = LAYER_EXPERTS * expert_bytes
    if not include_draft:
        return main
    return main + DSPARK_STAGES * DSPARK_EXPERTS * expert_bytes


def placement_fits(expert_bytes: int, placement: str, include_draft: bool) -> bool:
    total = expert_store_bytes(expert_bytes, include_draft)
    if placement == "independent_internals":
        half = math.ceil(total / 2)
        return half <= FREE_N1_INTERNAL - DISK_MARGIN and half <= FREE_N2_INTERNAL - DISK_MARGIN
    if placement == "usb":
        return total <= FREE_USB - DISK_MARGIN
    if placement == "usb_shared":
        return total <= FREE_USB - DISK_MARGIN
    if placement == "checkpoint_unmeasured":
        # The 1214 checkpoint is already on Node-01's DeepSeek volume.
        # That volume's read bandwidth was not measured, so misses are unpriced.
        return True
    raise ValueError(placement)


def ssd_seconds(miss_bytes: float, placement: str, bw_per_internal: float) -> float | None:
    """Wall time to read miss_bytes. None if the drive bandwidth is unmeasured.

    Independent drives add bandwidth. A shared USB/SMB device does not.
    """
    if miss_bytes <= 0:
        return 0.0
    if placement == "independent_internals":
        return (miss_bytes / 2) / bw_per_internal
    if placement == "usb":
        return miss_bytes / SSD_USB_BPS
    if placement == "usb_shared":
        return miss_bytes / SSD_USB_SHARED_PAIR_BPS
    if placement == "checkpoint_unmeasured":
        return None
    raise ValueError(placement)


def dram_seconds(
    dense_bytes: float,
    expert_touch_bytes: float,
    draft_bytes: float,
    kv_bytes: float,
    *,
    dense_sharded: bool,
    expert_sharded: bool,
    draft_sharded: bool,
    nodes: int = 2,
    dram_Bps: float = GEMV_BPS,
) -> float:
    """Wall time on the unified-memory bus. Dense and expert bytes share one bus.

    Sharded bytes are split across nodes. Replicated bytes are read in full
    on every node, so the second node does not raise that component's bandwidth.
    """

    def share(nbytes: float, sharded: bool) -> float:
        return nbytes / nodes if sharded else nbytes

    per_node = (
        share(dense_bytes, dense_sharded)
        + share(expert_touch_bytes, expert_sharded)
        + share(draft_bytes, draft_sharded)
        + share(kv_bytes, dense_sharded)
    )
    return per_node / dram_Bps


def rdma_seconds(layers: int = LAYERS) -> float:
    """Activation exchanges at the measured 128 B RTT plus large-message bandwidth.

    Two 5120-d BF16 vectors per layer. This is link time, not a software barrier.
    """
    exchanges = layers * 2
    payload = HIDDEN * 2
    return exchanges * (RDMA_RTT_S + payload / RDMA_BPS)


def gemm_probe_seconds(verify_positions: int, draft_positions: int) -> float:
    """Time if decode ran at the measured large-GEMM rate. Decode does not.

    Arithmetic intensity of a weight sweep is about 2 FLOP/byte, far below the
    ridge of this GEMM probe, so the probe time is slack, not a decode rate.
    """
    flops = 2 * ACTIVE_PARAMS * verify_positions
    flops += 2 * DRAFT_ACTIVE_PARAMS * draft_positions
    return flops / (2 * GEMM_FLOPS)


def draft_bytes(expert_bytes: int, unique_per_stage: float, draft_positions: int) -> float:
    if draft_positions <= 0:
        return 0.0
    experts = DSPARK_STAGES * unique_per_stage * expert_bytes
    return DRAFT_DENSE_BYTES + experts


def max_resident_unique(preset: Preset, draft_unique: float, *, context_tokens: int, kv_per_token: int, reserve: int) -> float:
    """Largest per-layer union that fits in the tighter node's measured usable RAM.

    This is a capacity limit on a hit rate of 1. It is not a routing statistic.
    Experts beyond the limit are misses, and misses still cross DRAM after the read.
    """
    nodes = 2
    cap = min(USABLE_N1, USABLE_N2) - reserve
    dense = preset.dense_bytes / nodes if preset.dense_sharded else preset.dense_bytes
    draft = draft_bytes(preset.expert_bytes, draft_unique, preset.draft_positions)
    draft_share = draft / nodes if preset.dense_sharded else draft
    kv = context_tokens * kv_per_token / (nodes if preset.dense_sharded else 1)
    per = (LAYERS * preset.expert_bytes) / (nodes if preset.expert_sharded else 1)
    left = cap - dense - draft_share - kv
    if per <= 0 or left <= 0:
        return 0.0
    return left / per


def working_set_per_node(
    preset: Preset,
    unique_per_layer: float,
    draft_unique: float,
    *,
    context_tokens: int,
    kv_per_token: int,
) -> int:
    """Bytes one node must hold for a sustained hit on this union. Not a hit rate."""
    nodes = 2
    dense = preset.dense_bytes / nodes if preset.dense_sharded else preset.dense_bytes
    touched = unique_per_layer * LAYERS * preset.expert_bytes
    experts = touched / nodes if preset.expert_sharded else touched
    draft = draft_bytes(preset.expert_bytes, draft_unique, preset.draft_positions)
    draft_share = draft / nodes if preset.dense_sharded else draft
    kv = context_tokens * kv_per_token
    kv_share = kv / nodes if preset.dense_sharded else kv
    return math.ceil(dense + experts + draft_share + kv_share)


def _hit_floor(miss_at_h0: float, allowed_seconds: float, placement: str, bw: float) -> float | None:
    if allowed_seconds <= 0:
        return 1.0
    seconds_per_full = ssd_seconds(miss_at_h0, placement, bw)
    if seconds_per_full is None:
        return None
    if seconds_per_full <= allowed_seconds:
        return 0.0
    # time scales with (1-h): (1-h) * seconds_per_full <= allowed
    return 1.0 - allowed_seconds / seconds_per_full


def analyze(target: float, preset: Preset, *, context_tokens: int = 8192) -> dict:
    """Necessary conditions for `target` accepted tokens per second under `preset`.

    The favorable corner is the cheapest traffic still required by the algebra:
    union = top-k (perfect within-layer reuse), hit rate 1, every verify
    position accepted, draft union = draft top-k, zero software tax, the
    measured gemv bandwidth, and perfect overlap across SSD, DRAM, RDMA, and
    the GEMM probe. If that corner misses the budget, no worse point can hit it.
    """
    w = preset.verify_positions
    budget = w / target
    min_unique = float(TOP_K)
    max_union = float(min(ROUTED_EXPERTS, TOP_K * w))
    uniform_u = expected_unique(ROUTED_EXPERTS, TOP_K, w)
    draft_min = float(DSPARK_TOP_K) if preset.draft_positions else 0.0
    draft_uniform = (
        expected_unique(DSPARK_EXPERTS, DSPARK_TOP_K, preset.draft_positions)
        if preset.draft_positions
        else 0.0
    )
    kv_indexed = KV_COMPRESSED_PRIOR * min(context_tokens, INDEX_TOPK)

    def step_dram(unique: float, draft_u: float, kv: float = 0.0) -> float:
        touch = unique * LAYERS * preset.expert_bytes
        return dram_seconds(
            preset.dense_bytes,
            touch,
            draft_bytes(preset.expert_bytes, draft_u, preset.draft_positions),
            kv,
            dense_sharded=preset.dense_sharded,
            expert_sharded=preset.expert_sharded,
            draft_sharded=preset.dense_sharded,
        )

    corner = step_dram(min_unique, draft_min, kv_indexed)
    link = rdma_seconds()
    gemm = gemm_probe_seconds(w, preset.draft_positions)
    corner_overlap = max(corner, link, gemm)
    serial = corner + link + gemm

    fits_disk = placement_fits(preset.expert_bytes, preset.placement, preset.draft_positions > 0)
    ws = working_set_per_node(
        preset, min_unique, draft_min, context_tokens=context_tokens, kv_per_token=KV_COMPRESSED_PRIOR
    )
    ws_bf16 = working_set_per_node(
        preset, min_unique, draft_min, context_tokens=context_tokens, kv_per_token=KV_BF16_BUFFER_PRIOR
    )
    fits_ram = ws <= USABLE_N1 and ws <= USABLE_N2
    fits_reserve = ws + PLANNING_RESERVE <= USABLE_N1 and ws + PLANNING_RESERVE <= USABLE_N2
    ram_unique = max_resident_unique(
        preset, draft_min, context_tokens=context_tokens, kv_per_token=KV_COMPRESSED_PRIOR, reserve=0
    )
    ram_unique_reserve = max_resident_unique(
        preset,
        draft_min,
        context_tokens=context_tokens,
        kv_per_token=KV_COMPRESSED_PRIOR,
        reserve=PLANNING_RESERVE,
    )

    cold_touch = min_unique * LAYERS * preset.expert_bytes
    min_hit_overlap = _hit_floor(cold_touch, budget, preset.placement, SSD_INTERNAL_SWEEP_BPS)
    slack = budget - corner
    min_hit_serial = _hit_floor(
        cold_touch, max(0.0, slack), preset.placement, SSD_INTERNAL_SWEEP_BPS
    )
    min_hit_trace = _hit_floor(cold_touch, budget, preset.placement, SSD_INTERNAL_TRACE_BPS)

    # Uniform reference applies the same draw model to the target and the draft.
    # The favorable corner keeps the draft at top-k. Mixing those would hide draft traffic.
    uniform_dram = step_dram(uniform_u, draft_uniform, kv_indexed)
    uniform_ok = uniform_dram <= budget
    uniform_touch = uniform_u * LAYERS * preset.expert_bytes
    if preset.draft_positions:
        uniform_touch += DSPARK_STAGES * draft_uniform * preset.expert_bytes

    # Largest union that still meets the DRAM budget at full acceptance, min draft.
    per_unique = step_dram(min_unique + 1.0, draft_min) - step_dram(min_unique, draft_min)
    fixed = step_dram(0.0, draft_min)
    if per_unique <= 0 or budget <= fixed:
        max_unique = None
    else:
        max_unique = min(max_union, (budget - fixed) / per_unique)
        if max_unique < min_unique:
            max_unique = None

    min_accepted = target * corner  # at min union; above W means the window is too short
    priced = preset.placement != "checkpoint_unmeasured" and fits_disk
    # Hit rate cannot buy back DRAM traffic: a cache hit is still a DRAM read.
    if corner > budget:
        min_hit_overlap = None
        min_hit_serial = None
        min_hit_trace = None
    uniform_hit = None
    if uniform_ok and priced:
        uniform_hit = _hit_floor(
            uniform_touch, budget, preset.placement, SSD_INTERNAL_SWEEP_BPS
        )

    if corner_overlap > budget:
        verdict = IMPOSSIBLE
    elif not fits_ram:
        verdict = MEMORY
    elif not uniform_ok:
        verdict = OPEN_REUSE
    else:
        verdict = OPEN

    conditions = _conditions(
        target=target,
        preset=preset,
        budget=budget,
        corner=corner,
        min_accepted=min_accepted,
        max_unique=max_unique,
        uniform_u=uniform_u,
        uniform_ok=uniform_ok,
        min_hit_overlap=min_hit_overlap,
        min_hit_serial=min_hit_serial,
        priced=priced,
        fits_disk=fits_disk,
        fits_ram=fits_ram,
        fits_reserve=fits_reserve,
        ram_unique=ram_unique,
        verdict=verdict,
    )
    rejected = w - min_accepted
    return {
        "preset": preset.name,
        "target_accepted_per_s": target,
        "verdict": verdict,
        "hypothetical_weights": preset.hypothetical,
        "expert_kind": preset.expert_kind,
        "dense_kind": preset.dense_kind,
        "verify_positions": w,
        "draft_positions": preset.draft_positions,
        "dense_sharded": preset.dense_sharded,
        "placement": preset.placement,
        "budget_s_per_step": budget,
        "dram_s_at_min_union": corner,
        "rdma_s_per_step": link,
        "gemm_probe_s_per_step": gemm,
        "overlap_s_at_corner": corner_overlap,
        "serial_s_at_corner": serial,
        "residual_s_if_dram_only": budget - corner,
        "upper_bound_accepted_per_s_at_min_union": w / corner,
        "upper_bound_accepted_per_s_at_uniform_union": w / uniform_dram,
        "min_accepted_per_step_at_min_union": min_accepted,
        "rejected_positions_at_that_acceptance": rejected,
        "max_unique_experts_per_layer_at_full_accept": max_unique,
        "uniform_expected_unique_per_layer": uniform_u,
        "uniform_reference_meets_dram_budget": uniform_ok,
        "reference_hit_rate_if_uniform_union": uniform_hit,
        "min_hit_rate_even_with_perfect_ssd_overlap": min_hit_overlap,
        "min_hit_rate_if_ssd_is_serial_after_dram": min_hit_serial,
        "min_hit_rate_at_trace_bw_3_24GBps": min_hit_trace,
        "ssd_misses_priced": priced,
        "expert_bytes_fit_assigned_drives": fits_disk,
        "min_working_set_bytes_per_node": ws,
        "fits_measured_usable_ram": fits_ram,
        "fits_with_1_75GiB_reserve": fits_reserve,
        "max_unique_resident_without_reserve": ram_unique,
        "max_unique_resident_with_reserve": ram_unique_reserve,
        "bf16_kv_working_set_bytes_per_node": ws_bf16,
        "bf16_kv_fits_measured_usable": ws_bf16 <= USABLE_N1 and ws_bf16 <= USABLE_N2,
        "overlap_required": serial > budget and corner_overlap <= budget,
        "bound_assumptions": [
            "union equals top-k on every layer (perfect cross-token reuse, no cross-layer reuse)",
            "hit rate 1 for the DRAM upper bound; misses still move DRAM after they land",
            "every resident dense byte is read once per verify step",
            "DRAM bandwidth is the measured gemv4 probe, 140.1 GB/s per node, not a derated peak",
            "software launch, Engram row time, and the prior 0.70 kernel factor are zero in this bound",
            "accepted tokens per second, not draft tokens and not verified-but-rejected tokens",
        ],
        "necessary_conditions": conditions,
    }


def _conditions(
    *,
    target,
    preset,
    budget,
    corner,
    min_accepted,
    max_unique,
    uniform_u,
    uniform_ok,
    min_hit_overlap,
        min_hit_serial,
        priced,
        fits_disk,
        fits_ram,
        fits_reserve,
        ram_unique,
        verdict,
    ) -> list[str]:
    w = preset.verify_positions
    out = []
    if verdict == IMPOSSIBLE:
        out.append(
            f"At union {TOP_K}/layer, accept-all {w}, hit rate 1, and zero software tax, "
            f"DRAM time {corner:.6f}s exceeds the {budget:.6f}s step budget for "
            f"{target:g} accepted/s."
        )
        return out
    if verdict == MEMORY:
        out.append(
            "The minimum one-step working set does not fit in the measured usable RAM "
            "on both nodes (10,371 MiB and 11,154 MiB after the idle baseline)."
        )
        return out
    out.append(
        f"Long-run accepted tokens per verify step must be at least {min_accepted:.3f} "
        f"while the routed union stays at {TOP_K} experts per layer "
        f"({w - min_accepted:.3f} of {w} positions may be rejected only if they add no experts)."
    )
    out.append(
        f"If all {w} positions are accepted, unique routed experts per layer must be "
        f"at most {max_unique:.2f}. The uniform-draw reference is {uniform_u:.2f}."
    )
    if not uniform_ok:
        out.append(
            "The uniform-draw union misses the DRAM budget, so the target requires "
            "tighter cross-token reuse than independent uniform routing. That reuse "
            "is not a measured property of this checkpoint."
        )
    if ram_unique < uniform_u:
        out.append(
            f"A hit rate of 1 on the uniform union does not fit: measured usable RAM "
            f"holds about {ram_unique:.1f} unique experts per layer, and the uniform "
            f"reference is {uniform_u:.1f}. Experts beyond that are misses."
        )
    if preset.draft_positions:
        out.append(
            f"DSpark still pays {preset.draft_positions} draft positions and "
            f"{DSPARK_STAGES} stages of draft experts on every step, including positions "
            "that the verifier rejects. Draft bytes are amortized only by accepted tokens."
        )
    if not preset.dense_sharded:
        out.append(
            "Dense weights are replicated, so the second node does not add DRAM bandwidth "
            "for attention, shared experts, or the LM head."
        )
    if priced and min_hit_overlap is not None:
        out.append(
            f"Even with SSD fully overlapped and the faster measured internal sweep "
            f"({SSD_INTERNAL_SWEEP_BPS/1e9:.2f} GB/s per drive), hit rate must be at least "
            f"{min_hit_overlap:.4f} when the union stays at {TOP_K} experts per layer. "
            "A larger union needs a higher hit rate. The 3.24 GB/s token-step trace is slower. "
            "This floor is not a measured routing statistic."
        )
    elif preset.placement == "checkpoint_unmeasured":
        out.append(
            "Miss bandwidth is unmeasured: native experts already sit on the DeepSeek volume, "
            "and that volume was not timed. A hit rate below 1 has no priced SSD budget. "
            "The two internal drives do not have free space for a second native copy."
        )
    elif not fits_disk:
        out.append(
            "The assigned drives do not have free space for this expert store, so their "
            "measured bandwidth cannot be claimed for misses."
        )
    if min_hit_serial is not None and priced and min_hit_serial > (min_hit_overlap or 0):
        if min_hit_serial > 1:
            out.append(
                "If the SSD read is serial after DRAM, the residual DRAM slack cannot "
                "absorb the misses. Overlap of storage and DRAM is then required."
            )
        else:
            out.append(
                f"If the SSD read is serial after DRAM, hit rate must be at least "
                f"{min_hit_serial:.4f} at the minimum union."
            )
    if not fits_reserve and fits_ram:
        out.append(
            "The working set fits the measured usable RAM only by spending the "
            "1.75 GiB planning reserve. The prior Inkling footprint near 11 GB "
            "raised memory pressure to level 2."
        )
    if preset.hypothetical:
        out.append(
            "IQ2 and Q4 dense bytes are hypothetical requantizations. No Metal kernel "
            "and no quality evaluation exist for them on this checkpoint. A byte bound "
            "that uses them is not evidence that those bytes are available."
        )
    if not fits_ram:
        out.append("Memory does not fit.")
    return out


def sweep(context_tokens: int = 8192) -> dict:
    rows = [analyze(target, preset, context_tokens=context_tokens) for preset in PRESETS for target in TARGETS]
    return {
        "kind": "necessary_conditions",
        "not_a_measurement": True,
        "not_a_throughput_prediction": True,
        "model_executed": "grok-4.7",
        "effort_effective": "unknown",
        "checkpoint": "DeepSeek-V4.1-Flash-1214",
        "context_tokens": context_tokens,
        "hardware": {
            "dram_Bps_per_node_gemv_probe": GEMV_BPS,
            "dram_Bps_per_node_under_ssd": GEMV_UNDER_SSD_BPS,
            "gemm_flops_per_node_large_gemm": GEMM_FLOPS,
            "rdma_Bps_large_message": RDMA_BPS,
            "ssd_internal_sweep_Bps": SSD_INTERNAL_SWEEP_BPS,
            "ssd_internal_trace_Bps": SSD_INTERNAL_TRACE_BPS,
            "ssd_usb_Bps": SSD_USB_BPS,
            "usable_bytes": [USABLE_N1, USABLE_N2],
        },
        "challenged_legacy_full_hit_accepted_per_s": 1.0 / legacy_full_hit_seconds(),
        "legacy_software_s_per_step": legacy_software_seconds(),
        "physical_q6_iq2_full_hit_upper_bound_accepted_per_s": (
            1.0
            / dram_seconds(
                DENSE_Q6,
                LAYERS * TOP_K * IQ2_XXS_EXPERT_BYTES,
                0.0,
                0.0,
                dense_sharded=True,
                expert_sharded=True,
                draft_sharded=True,
            )
        ),
        "rows": rows,
    }


def _fmt_hit(value: float | None) -> str:
    if value is None:
        return "unpriced"
    return f"{value:.3f}"


def format_report(payload: dict) -> str:
    lines = [
        "Necessary conditions only. Upper bounds are not predictions or measurements.",
        f"Legacy software-loaded full-hit bound: "
        f"{payload['challenged_legacy_full_hit_accepted_per_s']:.2f} accepted/s",
        f"Same Q6+IQ2 bytes at the gemv probe, zero software tax: "
        f"{payload['physical_q6_iq2_full_hit_upper_bound_accepted_per_s']:.2f} accepted/s",
        "",
    ]
    current = None
    for row in payload["rows"]:
        if row["preset"] != current:
            current = row["preset"]
            lines.append(
                f"## {current}  expert={row['expert_kind']} dense={row['dense_kind']} "
                f"W={row['verify_positions']} draft={row['draft_positions']} "
                f"sharded_dense={row['dense_sharded']} placement={row['placement']}"
            )
            lines.append(
                "target  verdict                         min_union  uniform  min_A  max_U  "
                "hit_at_k  hit_uniform  residual_ms  priced"
            )
        max_u = row["max_unique_experts_per_layer_at_full_accept"]
        max_u_text = "n/a" if max_u is None else f"{max_u:5.1f}"
        lines.append(
            f"{row['target_accepted_per_s']:6.0f}  {row['verdict']:<32} "
            f"{row['upper_bound_accepted_per_s_at_min_union']:8.1f} "
            f"{row['upper_bound_accepted_per_s_at_uniform_union']:8.1f} "
            f"{row['min_accepted_per_step_at_min_union']:6.2f} "
            f"{max_u_text:>5}  "
            f"{_fmt_hit(row['min_hit_rate_even_with_perfect_ssd_overlap']):>8}  "
            f"{_fmt_hit(row['reference_hit_rate_if_uniform_union']):>11}  "
            f"{row['residual_s_if_dram_only']*1e3:11.2f}  "
            f"{'Y' if row['ssd_misses_priced'] else 'N'}"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print necessary-condition bounds.")
    parser.add_argument("--json", help="write the machine-readable bounds to this path")
    parser.add_argument("--context", type=int, default=8192)
    args = parser.parse_args()
    payload = sweep(args.context)
    print(format_report(payload), end="")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
