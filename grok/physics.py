"""Physical budgets for one DeepSeek-V4.1-Flash-1214 stream on the measured M6 pair.

Nothing in this module is a throughput measurement. Each function returns a
conditional bound: the stated clocks, the stated bytes, and the stated
overlap rule. Hardware clocks are the 2026-12-14 probe figures and the
checkpoint sweep quoted by the overnight record.
"""

from __future__ import annotations

import math

# Official text config (references/official1214/config.json).
LAYERS = 40
EXPERTS = 384
TOP_K = 6
HIDDEN = 5120
INTERMEDIATE = 2304
HEADS = 64
HEAD_DIM = 512
Q_LORA = 1280
O_LORA = 1024
O_GROUPS = 8

# Verified stored-byte table, logs/compute_arch.txt inside
# references/DEEPSEEK_WARPGRID_COMPLETE_REPORT.txt. Peer attention is derived
# below and is a subset of ATTENTION_BYTES.
ATTENTION_BYTES = 5_151_556_608
SHARED_BYTES = 1_416_960_000
LM_HEAD_BYTES = 1_323_827_200
ROUTER_BYTES = 157_409_280
ENGRAM_PROJ_BYTES = 315_043_840
NORMS_BYTES = 158_124_480
ENGRAM_TABLE_BYTES = 202_758_032_400
ROUTED_PARAMS = 543_581_798_400

# Measured clocks. Decimal SI units, matching the probe printouts.
GEMV_BPS = 140.1 * 10**9
GEMV_UNDER_SSD_BPS = 134.2 * 10**9
SSD_N1_BPS = 3.404 * 10**9
SSD_N2_BPS = 3.411 * 10**9
SSD_USB_BPS = 0.986 * 10**9
SSD_SMB_PAIR_BPS = 1.033 * 10**9
CHECKPOINT_BPS = 359.115 * 10**6
RDMA_LARGE_BPS = 37.38 * 10**9 / 8
RDMA_64K_S = 34.5e-6
RDMA_64K_B = 65536
RDMA_RTT_128_S = 5.72e-6
FRAME_BYTES = 40960
ATTN_EXCHANGES = 80  # 40 layers x wq_b and wo_b

USABLE_N1 = 10_371 * 1024**2
USABLE_N2 = 11_154 * 1024**2
FREE_N1 = 98 * 1024**3
FREE_N2 = 90 * 1024**3
FREE_USB = 160 * 1024**3
# Prior planning figure, not a new measurement.
RESERVE_BYTES = int(1.75 * 1024**3)

# Measured sustained rates from the overnight record. Used only as the
# denominator of a required speedup, never as a simulated ceiling.
MEASURED_EXTENDED_TPS = 0.249440
MEASURED_EXTENDED_REPEAT_TPS = 0.249311
MEASURED_POOLED_TPS = 0.249376
MEASURED_PROSE_TPS = 0.226293
MEASURED_EXTENDED_CHECKPOINT_MB = 520.893

MILESTONES = (0.5, 1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70)


def fp8_stored(params: int) -> int:
    """E4M3 payload plus one E8M0 scale per 32x32 block."""
    if params % 1024:
        raise ValueError("fp8 block does not divide the matrix")
    return params + params // 1024


def expert_params() -> int:
    return 3 * HIDDEN * INTERMEDIATE


def native_expert_bytes() -> int:
    """E2M1 nibble plus one E8M0 scale per 32 weights."""
    return expert_params() * 17 // 32


def iq2_xxs_expert_bytes() -> int:
    """llama.cpp IQ2_XXS block size, 2.0625 bits/weight. Hypothetical here."""
    return expert_params() * 33 // 128


def peer_attention_bytes() -> int:
    """Forty layers of FP8 wq_b and wo_b. Matches the logged 3,358,720,000-byte setup."""
    one = fp8_stored(Q_LORA * HEADS * HEAD_DIM)
    other = fp8_stored(O_GROUPS * O_LORA * HIDDEN)
    if one != other:
        raise ValueError("wq_b and wo_b stored sizes diverged")
    return LAYERS * (one + other)


def dense_bytes() -> int:
    total = (
        ATTENTION_BYTES
        + SHARED_BYTES
        + LM_HEAD_BYTES
        + ROUTER_BYTES
        + ENGRAM_PROJ_BYTES
        + NORMS_BYTES
    )
    if peer_attention_bytes() > ATTENTION_BYTES:
        raise ValueError("peer projections are not inside the attention table")
    return total


def dense_local_bytes() -> int:
    return dense_bytes() - peer_attention_bytes()


def routed_store_bytes() -> int:
    return EXPERTS * LAYERS * native_expert_bytes()


def routed_per_token() -> int:
    return TOP_K * LAYERS * native_expert_bytes()


def shared_stored_bytes() -> int:
    return LAYERS * fp8_stored(expert_params())


def bpw_routed_bytes(bits: float) -> int:
    """Stored bytes if the verified routed-parameter count were kept at `bits`."""
    return int(ROUTED_PARAMS * bits / 8)


def frame_seconds() -> float:
    """Scale the measured 64 KiB ping down to the 40,960-byte frame.

    This is an interpolation, not a ping at 40,960 bytes. The large-message
    rate plus the 128-byte RTT is a faster interpolation and is not used for
    the budget.
    """
    return RDMA_64K_S * (FRAME_BYTES / RDMA_64K_B)


def rdma_attn_seconds(positions: int = 1) -> float:
    return positions * ATTN_EXCHANGES * frame_seconds()


def integer_expert_balance() -> dict:
    """Place whole experts so the two DRAM streams differ by as little as possible.

    Node 2 already holds wq_b and wo_b. Node 1 holds the other resident dense
    weights. Both figures are read on every plain token.
    """
    expert = native_expert_bytes()
    best = None
    for keep in range(TOP_K * LAYERS + 1):
        n1 = dense_local_bytes() + keep * expert
        n2 = peer_attention_bytes() + (TOP_K * LAYERS - keep) * expert
        heavy = max(n1, n2)
        if best is None or heavy < best["heavy"]:
            best = {"keep_on_node1": keep, "node1": n1, "node2": n2, "heavy": heavy}
    best["seconds"] = best["heavy"] / GEMV_BPS
    best["ceiling_tps"] = 1.0 / best["seconds"]
    return best


def asymmetric_unbalanced_seconds() -> float:
    """Current placement: every routed expert stays on node 1."""
    heavy = dense_local_bytes() + routed_per_token()
    return heavy / GEMV_BPS


def parallel_resident_seconds(weight_bytes: int) -> float:
    """Even split of `weight_bytes` across the two gemv probes, no other term."""
    return (weight_bytes / 2) / GEMV_BPS


def cold_ssd_seconds(expert_bytes: int, rate: float, other_seconds: float, overlap: bool) -> float:
    io = expert_bytes / rate
    if overlap:
        return max(io, other_seconds)
    return io + other_seconds


def pipeline_cold_seconds(stage_ssd: float, stage_dram: float) -> float:
    """Two equal stages. The second SSD starts immediately on its own drive.

    GEMV of stage 1 waits for its SSD. GEMV of stage 2 waits for both its SSD
    and the end of stage 1. Independent of any software pipeline flag.
    """
    stage1_done = stage_ssd + stage_dram
    stage2_ready = max(stage1_done, stage_ssd)
    return stage2_ready + stage_dram


def milestone_table(seconds_per_accepted: float) -> dict:
    """A milestone is open when this step fits in its time budget."""
    ceiling = math.inf if seconds_per_accepted <= 0 else 1.0 / seconds_per_accepted
    rows = {}
    for target in MILESTONES:
        budget = 1.0 / target
        rows[f"{target:g}"] = {
            "open": seconds_per_accepted <= budget,
            "budget_s": budget,
            "slack_s": budget - seconds_per_accepted,
        }
    return {"ceiling_tps": ceiling, "milestones": rows}


def required_speedup(target: float, measured: float = MEASURED_POOLED_TPS) -> float:
    return target / measured


def checkpoint_service_seconds(megabytes: float = MEASURED_EXTENDED_CHECKPOINT_MB) -> float:
    return (megabytes * 10**6) / CHECKPOINT_BPS


def expert_slots(usable: int, occupied: int, reserve: int = 0) -> int:
    left = usable - occupied - reserve
    if left <= 0:
        return 0
    return left // native_expert_bytes()


def placement_slots(reserve_each: int = 0) -> dict:
    node2 = expert_slots(USABLE_N2, peer_attention_bytes(), reserve_each)
    node1 = expert_slots(USABLE_N1, dense_local_bytes(), reserve_each)
    return {"node1": node1, "node2": node2, "total": node1 + node2}


def storage_fit() -> dict:
    native = routed_store_bytes()
    iq2 = iq2_xxs_expert_bytes() * EXPERTS * LAYERS
    gsq = bpw_routed_bytes(2.0)
    internals = FREE_N1 + FREE_N2
    return {
        "native_bytes": native,
        "iq2_xxs_bytes": iq2,
        "gsq_2bpw_routed_bytes": gsq,
        "internal_free_bytes": internals,
        "native_fits_internals": native <= internals,
        "iq2_fits_internals": iq2 <= internals,
        "iq2_half_fits_each": iq2 / 2 <= min(FREE_N1, FREE_N2),
        "gsq_2bpw_fits_internals": gsq <= internals,
        "native_fits_usb": native <= FREE_USB,
        "engram_fits_beside_native_internals": native + ENGRAM_TABLE_BYTES <= internals,
    }
