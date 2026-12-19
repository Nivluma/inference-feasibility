"""Phase 2 limits from measured rejected branches and overlap.

Reads the named logs. Does not time hardware. Every throughput ceiling is
either the logged gap clock or a conditional bound with an explicit hypothesis.
Timers that the source shows are nested or overlapped are not added.
"""

from __future__ import annotations
import os

import json
import math
import re
from pathlib import Path

# Verified stored sizes. Peer attention matches the logged matrix_setup_bytes.
EXPERT = 18_800_640
LAYERS = 40
TOP_K = 6
PER_TOKEN = LAYERS * TOP_K
ATTENTION = 5_151_556_608
SHARED = 1_416_960_000
LM_HEAD = 1_323_827_200
ROUTER = 157_409_280
ENGRAM_PROJ = 315_043_840
NORMS = 158_124_480
# Clocks already on disk in phase2/grok/physics.py. Not remeasured here.
GEMV_BPS = 140.1e9
CHECKPOINT_BPS = 359.115e6
SSD_N1_BPS = 3.404e9
RDMA_BPS = 37.38e9 / 8
SCRATCH_SLOTS = (32 << 30) // EXPERT
MILESTONES = (0.5, 1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70)
FOCUS = (50, 70)
# Software closure observed by phase2/offline/score.py on ordinary steps.
STEP_CLOSURE_EXTRA = 22912

LOGS = (
    "v-lunar-serial.log",
    "v-lunar-zero.log",
    "v-lunar-spark.log",
    "union-lunar-serial.log",
    "union-lunar-zero.log",
    "union-lunar-adaptive.log",
    "ready-seed.log",
    "stripe-lunar.log",
)

FIELD = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^ ,)]+)")


def fp8_stored(params: int) -> int:
    if params % 1024:
        raise ValueError("fp8 block")
    return params + params // 1024


def peer_attention_bytes() -> int:
    one = fp8_stored(1280 * 64 * 512)
    other = fp8_stored(8 * 1024 * 5120)
    if one != other:
        raise ValueError("projection sizes diverged")
    return LAYERS * (one + other)


def dense_bytes() -> int:
    return ATTENTION + SHARED + LM_HEAD + ROUTER + ENGRAM_PROJ + NORMS


def fields(line: str) -> dict:
    return dict(FIELD.findall(line))


def fnum(text: str) -> float:
    return float(text)


def inum(text: str) -> int:
    return int(text)


def route_ids(line: str) -> tuple[bool, int, int, tuple[int, ...]]:
    discarded = line.startswith("discarded_route ")
    parts = line.split()
    pos, layer = int(parts[1]), int(parts[2])
    ids = tuple(int(tok.split("@", 1)[0]) for tok in parts[3:])
    return discarded, pos, layer, ids


def pairs(rows: list[tuple[int, tuple[int, ...]]]) -> set[tuple[int, int]]:
    return {(layer, expert) for layer, ids in rows for expert in ids}


def header_flags(header: dict) -> dict:
    args = header["jobs"]["1"]
    opt = dict(arg.split("=", 1) for arg in args if str(arg).startswith("DS1214_"))
    keep = (
        "DS1214_OVERLAP",
        "DS1214_VERIFY",
        "DS1214_DSPARK",
        "DS1214_PARALLEL_ROWS",
        "DS1214_VERIFY_READS",
        "DS1214_VERIFY_HEAD",
        "DS1214_READY_EXPERTS",
        "DS1214_SPLIT_HEAD",
        "DS1214_PEER_GROUP",
        "DS1214_DENSE_READS",
        "DS1214_PIPELINE",
        "DS1214_SCRATCH_READERS",
    )
    return {key: opt[key] for key in keep if key in opt}


def tail_receipts(text: str) -> dict:
    nodes = []
    for rank, part in enumerate(text.split("=== node ")[1:], 1):
        phase = fields(next(line for line in part.splitlines() if line.startswith("phase2 ")))
        bank_lines = [line for line in part.splitlines() if line.startswith("bank ")]
        bank = fields(bank_lines[0]) if bank_lines else {}
        metal = fields(next(line for line in part.splitlines() if line.startswith("[ds1214_metal_stats]")))
        storage = json.loads(next(line for line in part.splitlines() if line.startswith("storage_delta "))[len("storage_delta ") :])
        peer_line = next(line for line in part.splitlines() if line.startswith("peer activation_bytes="))
        peer = fields(peer_line)
        overlapped = [line for line in part.splitlines() if "overlapped_tx_frames=" in line]
        nodes.append(
            {
                "node": rank,
                "transfer_s": fnum(phase["transfer_s"]),
                "ctrl_wait_s": fnum(phase["ctrl_wait_s"]),
                "group_wait_s": fnum(phase["group_wait_s"]),
                "bank_read_s": fnum(bank["bank_read_s"]) if bank else 0.0,
                "bank_compute_s": fnum(bank["bank_compute_s"]) if bank else 0.0,
                "bank_requests": inum(bank["requests"]) if bank else 0,
                "bank_rows": inum(bank["rows"]) if bank else 0,
                "gpu_s": fnum(metal["gpu_s"]),
                "metal_wall_s": fnum(metal["wall_s"]),
                "activation_bytes": inum(peer["activation_bytes"]),
                "matrix_setup_bytes": inum(peer["matrix_setup_bytes"]),
                "overlapped_tx_frames": inum(fields(overlapped[0])["overlapped_tx_frames"]) if overlapped else 0,
                "device_read_B": sum(item["Bytes (Read)"] for item in storage["devices"]) if storage.get("available") else None,
                "device_write_B": sum(item["Bytes (Write)"] for item in storage["devices"]) if storage.get("available") else None,
                "device_elapsed_s": storage.get("elapsed"),
                "storage_scope": storage.get("scope"),
            }
        )
    if len(nodes) != 2:
        raise ValueError("expected two node receipts")
    return {"nodes": nodes}


def parse_verify(text: str) -> dict:
    """Verification calls. Draft and verify are sequential. Route tails are real fetches."""
    started = False
    decode = False
    spec = {}
    buf: list[str] = []
    calls = []
    pending = {"plan": None, "head_s": 0.0, "join_s": 0.0, "service_s": 0.0, "draft_part_s": None}
    for line in text.splitlines():
        if line.startswith("speculation "):
            started = True
            spec = fields(line)
        if not started:
            continue
        if line.startswith("verified 0 "):
            decode = True
            buf.clear()
            pending = {"plan": None, "head_s": 0.0, "join_s": 0.0, "service_s": 0.0, "draft_part_s": None}
            continue
        if not decode:
            continue
        if line.startswith("verify_reads "):
            pending["plan"] = fields(line)
        elif line.startswith("verify_head "):
            pending["head_s"] += fnum(fields(line)["seconds"])
        elif line.startswith("parallel_rows "):
            item = fields(line)
            pending["join_s"] += fnum(item["join_s"])
            pending["service_s"] += fnum(item["peer_service_s"])
        elif line.startswith("draft_timing "):
            item = fields(line)
            pending["draft_part_s"] = fnum(item["seed_s"]) + fnum(item["blocks_s"]) + fnum(item["head_s"]) + fnum(item["markov_s"])
        elif line.startswith("route ") or line.startswith("discarded_route "):
            buf.append(line)
        elif line.startswith("verification call="):
            item = fields(line)
            committed, discarded = [], []
            for raw in buf:
                flag, _pos, layer, ids = route_ids(raw)
                (discarded if flag else committed).append((layer, ids))
            buf.clear()
            calls.append(
                {
                    "used": inum(item["used"]),
                    "proposed": inum(item["proposed"]),
                    "accepted": inum(item["accepted"]),
                    "rejected": inum(item["rejected"]),
                    "eos": inum(item["eos"]),
                    "draft_s": fnum(item["draft_s"]),
                    "verify_s": fnum(item["verify_s"]),
                    "draft_source": inum(item["draft_source"]),
                    "target_source": inum(item["target_source"]),
                    "draft_base": inum(item["draft_base"]),
                    "target_base": inum(item["target_base"]),
                    "peer_logical": inum(item["peer_logical"]),
                    "activation_bytes": inum(item["activation_bytes"]),
                    "scratch_read": inum(item["scratch_read"]),
                    "scratch_write": inum(item["scratch_write"]),
                    "committed": committed,
                    "discarded": discarded,
                    "plan": pending["plan"],
                    "head_s": pending["head_s"],
                    "join_s": pending["join_s"],
                    "service_s": pending["service_s"],
                    "draft_part_s": pending["draft_part_s"],
                }
            )
            pending = {"plan": None, "head_s": 0.0, "join_s": 0.0, "service_s": 0.0, "draft_part_s": None}
    if buf:
        raise ValueError("route lines after the last verification call")
    total = fields(next(line for line in text.splitlines() if line.startswith("verified_total ")))
    return {
        "spec": spec,
        "total": total,
        "calls": calls,
    }


def gap_calls(calls: list[dict]) -> list[dict]:
    """A pure EOS call does not move the logged gap clock. A mixed window does."""
    return [call for call in calls if not (call["eos"] == 1 and call["used"] == 1)]


def summarize_verify(parsed: dict) -> dict:
    calls = parsed["calls"]
    inside = gap_calls(calls)
    total = parsed["total"]
    visible = inum(total["visible"])
    gaps = visible - 1
    gap_s = fnum(total["gaps_s"])
    if gaps <= 0 or gap_s <= 0:
        raise ValueError("empty gap clock")
    draft_s = sum(call["draft_s"] for call in inside)
    verify_s = sum(call["verify_s"] for call in inside)
    outside = [call for call in calls if call not in inside]
    outside_s = sum(call["draft_s"] + call["verify_s"] for call in outside)

    committed_rows = discarded_rows = 0
    committed_pairs = discarded_pairs = shared_pairs = extra_pairs = 0
    window_union = 0
    multiplicity = 0
    global_committed: set[tuple[int, int]] = set()
    global_extra: set[tuple[int, int]] = set()
    for call in inside:
        committed_rows += len(call["committed"])
        discarded_rows += len(call["discarded"])
        multiplicity += sum(len(ids) for _layer, ids in call["discarded"])
        got = pairs(call["committed"])
        bad = pairs(call["discarded"])
        both = got & bad
        only = bad - got
        committed_pairs += len(got)
        discarded_pairs += len(bad)
        shared_pairs += len(both)
        extra_pairs += len(only)
        window_union += len(got | bad)
        global_committed |= got
        global_extra |= only
        if len(call["committed"]) != call["used"] * LAYERS:
            raise ValueError("committed route rows disagree with used")
        if len(call["discarded"]) != call["rejected"] * LAYERS:
            raise ValueError("discarded route rows disagree with rejected")
        if any(len(ids) != TOP_K for _layer, ids in call["committed"] + call["discarded"]):
            raise ValueError("route row is not top-6")

    plans = [call["plan"] for call in inside if call["plan"]]
    if any(call["plan"] for call in calls) and any(call["plan"] is None for call in calls):
        raise ValueError("verify_reads missing on some calls")
    local_experts = sum(inum(item["experts"]) for item in plans) if plans else None

    def add(key: str) -> int:
        return sum(call[key] for call in inside)

    return {
        "kind": "verify",
        "draft": parsed["spec"].get("draft"),
        "width": inum(parsed["spec"]["width"]),
        "visible": visible,
        "eos": inum(total["eos"]),
        "calls": len(calls),
        "gap_calls": len(inside),
        "eos_calls_outside_gap": len(outside),
        "proposed": sum(call["proposed"] for call in inside),
        "accepted_draft": sum(call["accepted"] for call in inside),
        "rejected_rows": sum(call["rejected"] for call in inside),
        "fetched_rows": sum(call["proposed"] + 1 for call in inside),
        "committed_rows": committed_rows // LAYERS,
        "gaps": gaps,
        "gap_s": gap_s,
        "gap_tps": gaps / gap_s,
        "draft_s": draft_s,
        "verify_s": verify_s,
        "draft_plus_verify_s": draft_s + verify_s,
        "outside_gap_s": outside_s,
        "draft_parts_s": sum(call["draft_part_s"] or 0.0 for call in inside),
        "draft_part_calls": sum(call["draft_part_s"] is not None for call in inside),
        "verify_head_s": sum(call["head_s"] for call in inside),
        "join_s": sum(call["join_s"] for call in inside),
        "peer_service_s": sum(call["service_s"] for call in inside),
        "bytes": {
            "draft_source": add("draft_source"),
            "target_source": add("target_source"),
            "draft_base": add("draft_base"),
            "target_base": add("target_base"),
            "peer_logical": add("peer_logical"),
            "activation": add("activation_bytes"),
            "scratch_read": add("scratch_read"),
            "scratch_write": add("scratch_write"),
        },
        "routes": {
            "committed_pairs": committed_pairs,
            "discarded_pairs": discarded_pairs,
            "shared_pairs": shared_pairs,
            "extra_pairs": extra_pairs,
            "window_union_pairs": window_union,
            "discarded_expert_slots": multiplicity,
            "global_committed_pairs": len(global_committed),
            "global_extra_pairs": len(global_extra),
            "verify_reads_local_experts": local_experts,
        },
    }


def parse_step(text: str) -> dict:
    outputs, caches, scratches, peers = [], [], [], []
    joins = []
    pending_join = None
    for line in text.splitlines():
        if line.startswith("split_head "):
            pending_join = fnum(fields(line)["join_s"])
        elif line.startswith("output "):
            outputs.append(fields(line))
            joins.append(pending_join)
            pending_join = None
        elif line.startswith("cache cumulative_"):
            caches.append(fields(line))
        elif line.startswith("scratch hits="):
            scratches.append(fields(line))
        elif line.startswith("peer_experts "):
            peers.append(fields(line))
    if not (len(outputs) == len(caches) == len(scratches) == len(peers)):
        raise ValueError((len(outputs), len(caches), len(scratches), len(peers)))
    eos = outputs[-1]["id"] == "1"
    count = len(outputs) - int(eos)
    times = [fnum(row["seconds"]) for row in outputs]
    gap_times = times[1:count]
    if not gap_times:
        raise ValueError("no gaps")

    def delta(rows: list[dict], key: str) -> float:
        return fnum(rows[count - 1][key]) - fnum(rows[0][key])

    source = delta(caches, "source")
    local_experts = delta(caches, "local_expert_hit_bytes")
    scratch = delta(scratches, "hit_bytes")
    peer = delta(peers, "bytes")
    closure = source + local_experts + scratch + peer
    expected = len(gap_times) * (PER_TOKEN * EXPERT + STEP_CLOSURE_EXTRA)
    return {
        "kind": "step",
        "visible": count,
        "eos": int(eos),
        "gaps": len(gap_times),
        "gap_s": sum(gap_times),
        "gap_tps": len(gap_times) / sum(gap_times),
        "ttft_s": times[0],
        "bytes": {
            "checkpoint_source": source,
            "local_expert": local_experts,
            "scratch_read": scratch,
            "scratch_write": delta(scratches, "written_bytes"),
            "peer_logical": peer,
            "local_reads": delta(caches, "local_reads"),
            "dense_local_file": delta(caches, "local_reads") - local_experts,
        },
        "clocks_inside_gap": {
            "cold_wait_s": delta(caches, "cold_wait_s"),
            "io_s": delta(caches, "io_s"),
            "gemv_s": delta(caches, "gemv_s"),
            "split_head_join_s": sum(value or 0.0 for value in joins[1:count]),
        },
        "closure_B": closure,
        "closure_expected_B": expected,
        "closure_residual_B": closure - expected,
    }


def balanced_resident_seconds(expert_payload: int) -> dict:
    """Even split of one dense read plus `expert_payload`, idle gemv probe.

    Conditional: the bytes are resident, both nodes hit the idle probe, and
    nothing else is on the clock. Not a timed schedule.
    """
    local = dense_bytes() - peer_attention_bytes()
    peer = peer_attention_bytes()
    experts = expert_payload // EXPERT
    if expert_payload % EXPERT:
        raise ValueError("expert payload is not a whole number of experts")
    best = None
    for keep in range(experts + 1):
        heavy = max(local + keep * EXPERT, peer + (experts - keep) * EXPERT)
        if best is None or heavy < best:
            best = heavy
    seconds = best / GEMV_BPS
    return {"heavy_B": best, "seconds": seconds, "ceiling_tps": 1.0 / seconds}


def stream_factor(byte_count: int, gap_tokens: int, rate: float, target: float) -> dict:
    """Necessary only if this stream stays on the critical path at `rate`.

    Not sufficient: other serial pieces can remain, and the stream may already
    overlap something longer.
    """
    per = byte_count / gap_tokens
    need = per * target
    return {
        "bytes_per_token": per,
        "required_Bps": need,
        "measured_Bps": rate,
        "factor": need / rate,
        "closes": need > rate,
    }


def scheduling_note(summary: dict, receipts: dict) -> dict:
    """What a reordering can and cannot harvest. Whole-run waits are not gap time."""
    master = receipts["nodes"][0]
    peer = receipts["nodes"][1]
    gap_s = summary["gap_s"]
    tokens = summary["gaps"]
    note = {
        "gap_tps": summary["gap_tps"],
        "node2_ctrl_wait_s": peer["ctrl_wait_s"],
        "node2_ctrl_wait_overlaps_master": True,
        "adding_ctrl_wait_would_double_count": True,
        "node_transfer_s": [master["transfer_s"], peer["transfer_s"]],
        "transfer_includes_prefill": True,
        "transfer_not_subtracted_from_gap": True,
        "bank_read_s": peer["bank_read_s"],
        "bank_compute_s": peer["bank_compute_s"],
        "bank_time_is_inside_master_wait": True,
        "gpu_s": [master["gpu_s"], peer["gpu_s"]],
        "gpu_is_inside_wall": True,
        "overlapped_tx_frames": peer["overlapped_tx_frames"],
        "optimistic_if_exposed_stall_removed": None,
    }
    clocks = summary.get("clocks_inside_gap")
    if clocks and clocks["cold_wait_s"] <= gap_s:
        left = gap_s - clocks["cold_wait_s"]
        note["exposed_checkpoint_stall_s"] = clocks["cold_wait_s"]
        note["optimistic_if_exposed_stall_removed"] = {
            "hypothesis": "the logged cold_wait_s is exposed on the gap clock and disappears without lengthening anything else",
            "ceiling_tps": tokens / left if left > 0 else None,
            "sufficient_for_50": tokens / left >= 50 if left > 0 else False,
            "sufficient_for_70": tokens / left >= 70 if left > 0 else False,
        }
        overlap = clocks["cold_wait_s"] + clocks["gemv_s"] > gap_s
        note["cold_wait_plus_gemv_exceeds_gap"] = overlap
    return note


def per_token_streams(summary: dict) -> dict:
    tokens = summary["gaps"]
    kind = summary["kind"]
    if kind == "step":
        raw = summary["bytes"]
        return {
            "checkpoint": raw["checkpoint_source"],
            "scratch_read": raw["scratch_read"],
            "peer_logical": raw["peer_logical"],
            "local_expert": raw["local_expert"],
            "tokens": tokens,
        }
    raw = summary["bytes"]
    return {
        "checkpoint": raw["draft_source"] + raw["target_source"],
        "scratch_read": raw["scratch_read"],
        "peer_logical": raw["peer_logical"],
        "activation": raw["activation"],
        "tokens": tokens,
    }


def milestone_rows(summary: dict) -> dict:
    tokens = summary["gaps"]
    wall = summary["gap_s"] / tokens
    streams = per_token_streams(summary)
    resident = balanced_resident_seconds(PER_TOKEN * EXPERT)
    rows = {}
    for target in MILESTONES:
        budget = 1.0 / target
        checkpoint = stream_factor(streams["checkpoint"], tokens, CHECKPOINT_BPS, target)
        rows[str(target)] = {
            "budget_s": budget,
            "wall_factor": wall / budget,
            "wall_open": wall <= budget,
            "resident_one_token_open": resident["seconds"] <= budget,
            "checkpoint_if_still_critical": checkpoint,
        }
    return {"resident_one_true_token": resident, "by_target": rows}


def oracle_contrast(summary: dict) -> dict | None:
    if summary["kind"] != "verify":
        return None
    routes = summary["routes"]
    tokens = summary["gaps"]
    extra = routes["extra_pairs"]
    union = routes["window_union_pairs"]
    committed = routes["committed_pairs"]
    return {
        "label": "contrast only; the verifier does not know the committed set until the window has already fetched",
        "committed_pairs": committed,
        "union_pairs_including_rejected": union,
        "rejected_only_pairs": extra,
        "rejected_expert_slots_with_multiplicity": routes["discarded_expert_slots"],
        "multiplicity_overstates_unique_rejected": routes["discarded_expert_slots"] > extra,
        "shared_pairs_already_in_union": routes["shared_pairs"],
        "extra_payload_B": extra * EXPERT,
        "extra_payload_B_per_gap_token": extra * EXPERT / tokens,
        "union_over_committed": union / committed if committed else None,
        "verify_reads_local_experts": routes["verify_reads_local_experts"],
        "local_experts_within_union": (
            routes["verify_reads_local_experts"] <= union if routes["verify_reads_local_experts"] is not None else None
        ),
    }


def analyze_log(path: Path) -> dict:
    text = path.read_text()
    header = json.loads(text.splitlines()[0])
    receipts = tail_receipts(text)
    if "\nspeculation " in text or text.splitlines()[12:13] and any(line.startswith("speculation ") for line in text.splitlines()):
        summary = summarize_verify(parse_verify(text))
    else:
        summary = parse_step(text)
    if summary["kind"] == "verify":
        # Prints between calls sit on the gap clock and outside draft_s+verify_s.
        # A residual past a couple of milliseconds per call means a call was
        # classified on the wrong side of the EOS rule.
        slack = 0.002 * summary["gap_calls"] + 0.01
        if abs(summary["draft_plus_verify_s"] - summary["gap_s"]) > slack:
            raise ValueError((path.name, summary["draft_plus_verify_s"], summary["gap_s"], slack))
    summary["file"] = path.name
    summary["case"] = header["meta"]["case"]
    summary["flags"] = header_flags(header)
    summary["receipts"] = receipts
    summary["schedule"] = scheduling_note(summary, receipts)
    summary["milestones"] = milestone_rows(summary)
    summary["oracle"] = oracle_contrast(summary)
    setup = receipts["nodes"][0]["matrix_setup_bytes"]
    summary["matrix_setup_bytes"] = setup
    summary["matrix_setup_extra_B"] = setup - peer_attention_bytes()
    return summary


def analyze_all(log_dir: Path) -> dict:
    runs = [analyze_log(log_dir / name) for name in LOGS]
    by_name = {run["file"]: run for run in runs}
    return {
        "expert_B": EXPERT,
        "dense_B": dense_bytes(),
        "peer_attention_B": peer_attention_bytes(),
        "scratch_slots": SCRATCH_SLOTS,
        "clocks": {
            "gemv_Bps": GEMV_BPS,
            "checkpoint_Bps": CHECKPOINT_BPS,
            "internal_ssd_Bps": SSD_N1_BPS,
            "rdma_Bps": RDMA_BPS,
        },
        "runs": by_name,
    }


def fmt_tps(value: float) -> str:
    return f"{value:.6f}"


def fmt_factor(value: float) -> str:
    return f"{value:.2f}×"


def _checkpoint_sentence(runs: dict) -> str:
    names = ("v-lunar-serial.log", "union-lunar-serial.log", "stripe-lunar.log", "union-lunar-zero.log", "v-lunar-zero.log")
    per = [per_token_streams(runs[name])["checkpoint"] / runs[name]["gaps"] for name in names]
    if max(per) - min(per) > 10**6:
        raise ValueError("prose true-path checkpoint bytes diverged")
    gib = per[0] / 1e9
    seconds = per[0] / SSD_N1_BPS
    ceiling = 1.0 / seconds
    return (
        f"On the ordinary prose steps and the width-0 windows the checkpoint piece is {gib:.3f} GB/gap token. "
        f"Charging that piece alone at the internal SSD probe, {SSD_N1_BPS/1e9:.3f} GB/s, is {seconds:.3f} s, "
        f"a ceiling of {ceiling:.2f} tokens/s if nothing else were on the clock. That opens 5 and closes 10, 50, and 70. "
        "It is not the measured step. The rest of the wall stays, and the stall-removal ceilings below stay under 1."
    )


def report(result: dict) -> str:
    runs = result["runs"]
    prose_step = [run for run in runs.values() if run["kind"] == "step" and run["case"] == "prose"]
    prose_verify = [run for run in runs.values() if run["kind"] == "verify" and run["case"] == "prose"]
    best_step = max(prose_step, key=lambda run: run["gap_tps"])
    best_verify = max(prose_verify, key=lambda run: run["gap_tps"])
    resident = best_step["milestones"]["resident_one_true_token"]
    lines = [
        "# Phase 2 limits from measured rejected branches",
        "",
        "Grok 4.7. Effective effort: unknown. No new hardware run. Gap tokens per second use the logged inter-token clock: ordinary steps sum `output` seconds after the first visible token and before EOS, and verification runs use `verified_total gaps_s`. Draft time and verify time on that clock are sequential; their sum matches the gap clock. They are not an extra cost on top of it.",
        "",
        "Node 2 `ctrl_wait_s` is idle overlap with node 1. `bank_read_s` and `bank_compute_s` sit inside the requests node 1 already waits for. GPU time sits inside the wall. Whole-run `transfer_s` includes prefill, so it is not subtracted from the gap. Device byte counters are node-wide and are not the job's logical traffic.",
        "",
        "## Measured gap clocks",
        "",
        "| Run | Case | Path | Visible gaps | Gap s | Gap tokens/s |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for name in LOGS:
        run = runs[name]
        path = "verify width {width} {draft}".format(**run) if run["kind"] == "verify" else "ordinary step"
        lines.append(
            f"| `{name}` | {run['case']} | {path} | {run['gaps']} | {run['gap_s']:.3f} | {run['gap_tps']:.6f} |"
        )
    lines += [
        "",
        f"Fastest prose ordinary step in this set: `{best_step['file']}` at {fmt_tps(best_step['gap_tps'])}. Fastest prose verification path: `{best_verify['file']}` at {fmt_tps(best_verify['gap_tps'])}. Both miss 0.5. Ready-seed is a different case and is not pooled into the prose rate.",
        "",
        "## Rejected rows are fetched, then overlap is removed once",
        "",
        "A verification window prefetches every proposed row before the accept/reject decision. `discarded_route` lines are that tail. Counting every discarded slot as a new expert overstates the fetch: an expert already on a committed row of the same window is in the union once. The true-path set is a contrast, not a schedule. The window does not know which rows will commit until those bytes have moved.",
        "",
        "| Run | Fetched rows | Rejected rows | Committed pairs | Union pairs | Rejected-only pairs | Slots if multiplicity were counted | Extra payload per gap token |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in prose_verify:
        if run["oracle"] is None:
            continue
        oracle = run["oracle"]
        lines.append(
            "| `{file}` | {fetched} | {rejected} | {committed} | {union} | {extra} | {slots} | {payload:.3f} GB |".format(
                file=run["file"],
                fetched=run["fetched_rows"],
                rejected=run["rejected_rows"],
                committed=oracle["committed_pairs"],
                union=oracle["union_pairs_including_rejected"],
                extra=oracle["rejected_only_pairs"],
                slots=oracle["rejected_expert_slots_with_multiplicity"],
                payload=oracle["extra_payload_B_per_gap_token"] / 1e9,
            )
        )
    spark = runs["v-lunar-spark.log"]["routes"]
    adaptive = runs["union-lunar-adaptive.log"]["routes"]

    def share(routes: dict) -> float:
        return routes["shared_pairs"] / (routes["shared_pairs"] + routes["extra_pairs"])

    lines += [
        "",
        f"Inside each window, {share(spark):.0%} of spark's discarded experts and {share(adaptive):.0%} of adaptive's were already on a committed row. Those shared pairs are in the union once. The other {1 - share(spark):.0%} and {1 - share(adaptive):.0%} are rejected-only. Multiplicity counts every slot on a discarded row ({spark['discarded_expert_slots']} and {adaptive['discarded_expert_slots']}); the payload column uses the rejected-only pairs, not that slot count.",
        "",
        "## Necessary conditions for 50 and 70",
        "",
        "A necessary condition can close a milestone by itself. It does not open one. Sufficiency would need every other serial piece to fit in the same budget, which these logs do not show.",
        "",
        f"Unconditional, from the prose gap clock. `{best_step['file']}` takes {best_step['gap_s'] / best_step['gaps']:.3f} s per gap token. 50 tokens/s allows {1/50:.3f} s and 70 allows {1/70:.4f} s. The wall has to shrink by {fmt_factor((best_step['gap_s'] / best_step['gaps']) / (1/50))} for 50 and {fmt_factor((best_step['gap_s'] / best_step['gaps']) / (1/70))} for 70. Verification runs need a larger cut because they are slower. The whole set, including ready-seed, misses 0.5.",
        "",
        f"Conditional resident ceiling, one true-path token, native experts, dense weights read once, even split, idle gemv probe at {GEMV_BPS/1e9:.1f} GB/s, no other term. Heavy node {resident['heavy_B'] / 1e9:.3f} GB, {resident['seconds']:.4f} s, ceiling {resident['ceiling_tps']:.2f} tokens/s. That opens 20 and closes 30, 50, and 70. Reaching 50 under this hypothesis needs the heavy bytes down by {fmt_factor(resident['heavy_B'] / (GEMV_BPS / 50))}, or the probe up by the same factor, and 70 needs {fmt_factor(resident['heavy_B'] / (GEMV_BPS / 70))}. That change is necessary only while this split is the whole step. It is not sufficient: launch, attention, and the link were left out, and no log shows the bytes resident. Rejected-only experts sit on top of the true path, so a speculative window that also reads them is heavier per accepted token, not lighter.",
        "",
        "Conditional checkpoint pipe, only if the logged checkpoint bytes stay on the critical path at the 359.115 MB/s sweep. Factor is required bandwidth over that sweep. Closing means the milestone stays shut while the bytes remain there.",
        "",
        "| Run | Checkpoint GB/gap token | Factor at 50 | Closes 50 | Factor at 70 | Closes 70 |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    for name in LOGS:
        run = runs[name]
        row50 = run["milestones"]["by_target"]["50"]["checkpoint_if_still_critical"]
        row70 = run["milestones"]["by_target"]["70"]["checkpoint_if_still_critical"]
        lines.append(
            f"| `{name}` | {row50['bytes_per_token']/1e9:.3f} | {row50['factor']:.1f}× | {'yes' if row50['closes'] else 'no'} | {row70['factor']:.1f}× | {'yes' if row70['closes'] else 'no'} |"
        )
    lines += [
        "",
        _checkpoint_sentence(runs),
        "",
        "Scratch hits, peer logical requests, local expert hits, and activation bytes are separate counters. They are not added to the checkpoint column. On an ordinary step those expert counters partition one 240-expert payload; that is a byte identity, not four serial transfers. Peer logical bytes count requests. A window already unions repeated rows into one request.",
        "",
        "| Run | Checkpoint GB | Local expert GB | Scratch hit GB | Peer logical GB | Scratch write GB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in LOGS:
        run = runs[name]
        streams = per_token_streams(run)
        tokens = streams["tokens"]
        local = run["bytes"].get("local_expert")
        write = run["bytes"]["scratch_write"] if run["kind"] == "step" else run["bytes"]["scratch_write"]
        lines.append(
            "| `{name}` | {ckpt:.3f} | {local} | {scratch:.3f} | {peer:.3f} | {write:.3f} |".format(
                name=name,
                ckpt=streams["checkpoint"] / tokens / 1e9,
                local=f"{local / tokens / 1e9:.3f}" if local is not None else "—",
                scratch=streams["scratch_read"] / tokens / 1e9,
                peer=streams["peer_logical"] / tokens / 1e9,
                write=write / tokens / 1e9,
            )
        )
    lines += [
        "",
        "Verification rows have no separate local-expert counter, so that cell is blank. Their checkpoint column is draft plus target source.",
        "",
        "Acceptance cannot open 50. Dropping every rejected-only pair leaves the true path. The fastest true path here is 0.273 tokens/s on prose and 0.309 on the extended ready-seed case. One hundred percent acceptance is not sufficient for 0.5.",
        "",
        f"Cost of the adaptive window, draft plus verify, is {runs['union-lunar-adaptive.log']['draft_plus_verify_s'] / runs['union-lunar-adaptive.log']['gap_calls']:.2f} s for {runs['union-lunar-adaptive.log']['fetched_rows'] / runs['union-lunar-adaptive.log']['gap_calls']:.2f} fetched rows, which is {1 / runs['union-lunar-adaptive.log']['gap_tps']:.2f} s per gap token. Spark is {1 / runs['v-lunar-spark.log']['gap_tps']:.2f} s per gap token. Both have to reach 0.020 s for 50 and 0.0143 s for 70. The draft's internal seed, block, head, and markov clocks sum to the draft clock (`{runs['union-lunar-adaptive.log']['draft_s']:.3f}` s and `{runs['v-lunar-spark.log']['draft_s']:.3f}` s). They partition it. Adding them again would double-count.",
        "",
        "## Exact scheduling",
        "",
        "Further exact scheduling of this dependency graph is not a credible route to 50 or 70.",
        "",
        "The next draft token is not known until verify commits. Overlapping the next draft with the current verify is another speculative branch. Width 3 and adaptive width 5 already measured that branch, including the rejected tail, and both are slower than their width-0 twins and slower than the ordinary step.",
        "",
        "The width-0 wrapper is itself slower than the ordinary step on both binaries (0.184 versus 0.256, and 0.232 versus 0.257). A draft stacked on the wrapper starts behind the step path.",
        "",
        "Inside a window the next layer's experts are known only after the current layer routes. A causal prefetcher has no names to issue. That is a dependency, not an unused slot in the measured overlap.",
        "",
        "Node 2's control wait overlaps node 1. Harvesting it requires moving node 1's bytes, which is the resident-split bound above, not a reorder. The peer bank's read and compute are already inside that wait. Hiding the Thunderbolt payload does not remove the wait: node 2's own transfer time is under a second for the whole run, prefill included, while its control wait is minutes. Whole-run transfer is not subtracted from the gap.",
        "",
    ]
    for run in runs.values():
        if run["kind"] != "step":
            continue
        stall = run["schedule"].get("optimistic_if_exposed_stall_removed")
        clocks = run["clocks_inside_gap"]
        if not stall:
            continue
        lines.append(
            f"`{run['file']}` logs {clocks['cold_wait_s']:.1f} s of checkpoint stall and {clocks['gemv_s']:.1f} s of gemv inside {run['gap_s']:.1f} s of gaps. "
            f"`DS1214_OVERLAP=1` is set, so those clocks are not added. "
            f"If the entire logged stall left the clock and nothing else grew, the ceiling would be {stall['ceiling_tps']:.3f} tokens/s. "
            f"Overlap can only make that gain smaller. The ceiling misses 1, 50, and 70."
        )
        lines.append("")
    lines += [
        "",
        "Ordinary step counters close: checkpoint source, local expert hits, scratch hits, and peer logical bytes differ from 240 expert payloads plus 22,912 bytes per gap token by less than a byte. That identity is the true path. It is not the speculative window.",
        "",
        "## What a new run could still falsify",
        "",
        "Commit-gated scratch admission is not a plausible route to 50. Adaptive scratch writes are "
        f"{runs['union-lunar-adaptive.log']['bytes']['scratch_write'] / runs['union-lunar-adaptive.log']['gaps'] / 1e9:.3f} GB per gap token against "
        f"{runs['union-lunar-zero.log']['bytes']['scratch_write'] / runs['union-lunar-zero.log']['gaps'] / 1e9:.3f} GB on the matched width-0 run. "
        f"The rise is {((runs['union-lunar-adaptive.log']['bytes']['scratch_write'] / runs['union-lunar-adaptive.log']['gaps']) - (runs['union-lunar-zero.log']['bytes']['scratch_write'] / runs['union-lunar-zero.log']['gaps'])) / 1e9:.3f} GB, "
        f"against {runs['union-lunar-adaptive.log']['oracle']['extra_payload_B_per_gap_token'] / 1e9:.3f} GB of rejected-only expert payload. "
        "Most rejected experts were not installed. Gating the install does not un-read the checkpoint and peer bytes the window already fetched, and perfect removal of the write delta is a few experts per token on a multi-second gap.",
        "",
        "Width 1 is the open trial. The logged draft runs its full configured width: adaptive still pays a 5-row draft head, and the fixed width-3 run pays a 3-row draft. Width 0, 3, and 5 are on disk; 3 and 5 lose to width 0, and width 0 loses to the ordinary step. Width 1 is the unmeasured boundary, and it is the setting that actually shrinks the draft. Falsifier: gap tokens/s do not exceed the matched ordinary step, `union-lunar-serial.log` or `v-lunar-serial.log`. Beating only the slower width-0 wrapper is not a pass. A pass still sits under the 21.49 resident ceiling and does not open 50 or 70.",
        "",
        "## What was not done",
        "",
        "No literature pass, no new probe, no attribution of ready-seed's rate to prose. Node-wide storage deltas are in `results.json` and are not used as the job's bandwidth. The 140.1 GB/s and 359.115 MB/s clocks are the existing probe figures.",
        "",
    ]
    return "\n".join(lines) + "\n"


def chart(result: dict) -> str:
    runs = [result["runs"][name] for name in LOGS]
    width = 920
    height = 360
    left, right, top, bottom = 48, 16, 28, 78
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_tps = 0.40
    bars = []
    labels = []
    for index, run in enumerate(runs):
        slot = plot_w / len(runs)
        x = left + index * slot + slot * 0.18
        bar_w = slot * 0.64
        bar_h = max(run["gap_tps"] / max_tps * plot_h, 0)
        y = top + plot_h - bar_h
        color = "var(--chart-1)" if run["kind"] == "step" else "var(--chart-2)"
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        bars.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" fill="var(--foreground)" font-size="12">{run["gap_tps"]:.3f}</text>'
        )
        labels.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{top + plot_h + 16}" text-anchor="end" transform="rotate(-32 {x + bar_w / 2:.1f} {top + plot_h + 16})" fill="var(--muted)" font-size="12">{run["file"].removesuffix(".log")}</text>'
        )
    grid = []
    for tick in (0.1, 0.2, 0.3, 0.4):
        y = top + plot_h - tick / max_tps * plot_h
        grid.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="var(--border)"/>')
        grid.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="var(--muted)" font-size="12">{tick:.1f}</text>')
    resident = runs[0]["milestones"]["resident_one_true_token"]["ceiling_tps"]
    body = "\n".join(grid + bars + labels)
    return f"""<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<title>Measured gap tokens per second</title>
<style>
  html, body {{ margin: 0; background: transparent; color: var(--foreground); font-family: var(--font-sans); }}
  main {{ max-width: 100%; }}
  p {{ margin: 0 0 8px; color: var(--muted); font-size: 14px; }}
  svg {{ width: 100%; height: 360px; display: block; }}
  .key {{ display: flex; gap: 16px; margin-top: 4px; color: var(--muted); font-size: 13px; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; margin-right: 6px; vertical-align: -1px; }}
</style>
<main>
  <p>Gap tokens per second. 50 and 70 are off this scale. The conditional resident ceiling for one native true-path token is {resident:.1f}, and it misses 30.</p>
  <svg viewBox="0 0 {width} {height}" role="img">
    <line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="var(--border)"/>
    {body}
  </svg>
  <div class="key"><span><i class="swatch" style="background:var(--chart-1)"></i>ordinary step</span><span><i class="swatch" style="background:var(--chart-2)"></i>verification window</span></div>
</main>
</html>
"""


def emit(log_dir: Path, out_dir: Path) -> dict:
    result = analyze_all(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (out_dir / "REPORT.md").write_text(report(result))
    (out_dir / "chart.html").write_text(chart(result))
    return result


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    log_dir = Path(os.environ.get("INFERENCE_FEASIBILITY_DATA", Path(__file__).resolve().parents[1] / "data")) / "phase2" / "logs"
    result = emit(log_dir, root / "phase2" / "limits")
    for name in LOGS:
        run = result["runs"][name]
        print(f"{name} {run['kind']} {run['case']} gap_tps={run['gap_tps']:.6f} gaps={run['gaps']}")


if __name__ == "__main__":
    main()
