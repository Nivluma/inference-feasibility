"""Write the phase-2 budget tables next to this file.

Run from any cwd:

    python3 phase2/grok/evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

from physics import (
    CHECKPOINT_BPS,
    FRAME_BYTES,
    GEMV_BPS,
    GEMV_UNDER_SSD_BPS,
    MEASURED_EXTENDED_CHECKPOINT_MB,
    MEASURED_POOLED_TPS,
    MEASURED_PROSE_TPS,
    MILESTONES,
    RDMA_LARGE_BPS,
    SSD_N1_BPS,
    SSD_N2_BPS,
    SSD_SMB_PAIR_BPS,
    SSD_USB_BPS,
    asymmetric_unbalanced_seconds,
    checkpoint_service_seconds,
    dense_bytes,
    frame_seconds,
    integer_expert_balance,
    milestone_table,
    native_expert_bytes,
    peer_attention_bytes,
    pipeline_cold_seconds,
    placement_slots,
    rdma_attn_seconds,
    required_speedup,
    routed_per_token,
    storage_fit,
)
from traces import (
    DRAFTS,
    FAMILIES,
    ROOT,
    acceptance,
    leave_one_out,
    load_draft,
    load_routes,
    mod_balance,
    prefix_curve,
    stage_counts,
    true_path_windows,
    unique_pairs,
    window_unions,
)

HERE = Path(__file__).resolve().parent


def _call_traffic(group: list) -> dict:
    early, late = stage_counts(group)
    union = early + late
    positions = len(group)
    expert = native_expert_bytes()
    return {
        "positions": positions,
        "union": union,
        "early": early,
        "late": late,
        "expert_bytes": union * expert,
        "batched_bytes": dense_bytes() + union * expert,
        "loop_bytes": positions * (dense_bytes() + routed_per_token()),
    }


def _policy_traffic(decode: list, policy: dict) -> dict:
    groups = true_path_windows(decode, policy["starts"])
    calls = [_call_traffic(group) for group in groups]
    positions = sum(item["positions"] for item in calls)
    if positions != len(decode):
        raise ValueError("true-path windows do not cover decode")
    expert_bytes = sum(item["expert_bytes"] for item in calls)
    batched = sum(item["batched_bytes"] for item in calls)
    loop = sum(item["loop_bytes"] for item in calls)
    unknown = policy["scheduled_rows"] - len(decode)
    visible = policy["visible_gaps"]
    proposal = policy["proposal_s"]
    return {
        "policy": policy["policy"],
        "calls": policy["calls"],
        "visible_gaps": visible,
        "visible_per_call": visible / policy["calls"],
        "matched_proposals": policy["matched_proposals"],
        "proposal_s": proposal,
        "draft_only_tps": visible / proposal if proposal else None,
        "unknown_rows": unknown,
        "true_expert_bytes": expert_bytes,
        "true_expert_bytes_per_visible": expert_bytes / visible,
        "batched_bytes": batched,
        "batched_dram_s_one_node": batched / GEMV_BPS,
        "batched_dram_s_even": batched / (2 * GEMV_BPS),
        "loop_dram_s_one_node": loop / GEMV_BPS,
        "serial_with_draft_even_tps": visible / (proposal + batched / (2 * GEMV_BPS)),
        "overlap_with_draft_even_tps": visible / max(proposal, batched / (2 * GEMV_BPS)),
        "unknown_upper_expert_bytes": unknown * routed_per_token(),
    }


def schedule_bounds() -> dict:
    balance = integer_expert_balance()
    expert = native_expert_bytes()
    half_experts = (240 // 2) * expert
    stage_experts = (20 * 6) * expert
    stage_dense = dense_bytes() / 2
    stage_dram = (stage_dense + stage_experts) / GEMV_BPS
    stage_ssd = stage_experts / min(SSD_N1_BPS, SSD_N2_BPS)
    parallel_dram = balance["seconds"]
    n1_experts = balance["keep_on_node1"] * expert
    n2_experts = (240 - balance["keep_on_node1"]) * expert
    ssd_parallel = max(n1_experts / SSD_N1_BPS, n2_experts / SSD_N2_BPS)
    parallel_overlap = max(ssd_parallel, parallel_dram) + rdma_attn_seconds(1)
    parallel_serial = ssd_parallel + parallel_dram + rdma_attn_seconds(1)
    pipe = pipeline_cold_seconds(stage_ssd, stage_dram) + frame_seconds()
    pipe_resident = 2 * stage_dram + frame_seconds()
    checkpoint = routed_per_token() / CHECKPOINT_BPS + asymmetric_unbalanced_seconds()
    usb = routed_per_token() / SSD_USB_BPS + asymmetric_unbalanced_seconds()
    smb = routed_per_token() / SSD_SMB_PAIR_BPS + asymmetric_unbalanced_seconds()
    link = routed_per_token() / RDMA_LARGE_BPS + parallel_dram
    one_internal = routed_per_token() / SSD_N1_BPS + asymmetric_unbalanced_seconds()
    return {
        "asymmetric_dram_resident_s": asymmetric_unbalanced_seconds() + rdma_attn_seconds(1),
        "balanced_dram_resident_s": parallel_dram + rdma_attn_seconds(1),
        "balanced_internal_overlap_s": parallel_overlap,
        "balanced_internal_serial_s": parallel_serial,
        "pipeline_resident_s": pipe_resident,
        "pipeline_internal_prefetch_s": pipe,
        "checkpoint_serial_s": checkpoint,
        "one_internal_serial_s": one_internal,
        "usb_serial_s": usb,
        "smb_pair_serial_s": smb,
        "rdma_ships_experts_s": link,
        "half_expert_bytes": half_experts,
        "balance": {
            "keep_on_node1": balance["keep_on_node1"],
            "heavy_bytes": balance["heavy"],
            "ceiling_tps": balance["ceiling_tps"],
        },
        "stage_dram_s": stage_dram,
        "stage_ssd_s": stage_ssd,
        "rdma_80_frames_s": rdma_attn_seconds(1),
        "frame_s": frame_seconds(),
        "balanced_dram_under_ssd_probe_s": parallel_dram * (GEMV_BPS / GEMV_UNDER_SSD_BPS) + rdma_attn_seconds(1),
    }


def oracle_windows(traces: dict) -> dict:
    out = {}
    for name, trace in traces.items():
        out[name] = {}
        for width in (1, 2, 4, 6):
            groups = window_unions(trace["decode"], width)
            expert = sum(item["union"] for item in groups) * native_expert_bytes()
            positions = sum(item["positions"] for item in groups)
            early = [item["early"] for item in groups]
            late = [item["late"] for item in groups]
            out[name][str(width)] = {
                "calls": len(groups),
                "positions": positions,
                "expert_bytes_per_position": expert / positions if positions else None,
                "mean_early": sum(early) / len(early) if early else None,
                "mean_late": sum(late) / len(late) if late else None,
            }
            per_pos = []
            for item in groups:
                call = dense_bytes() + item["union"] * native_expert_bytes()
                per_pos.append((call / (2 * GEMV_BPS)) / item["positions"])
            out[name][str(width)]["mean_even_batched_s"] = sum(per_pos) / len(per_pos) if per_pos else None
            out[name][str(width)]["ceiling_tps"] = (
                1 / out[name][str(width)]["mean_even_batched_s"] if per_pos else None
            )
    return out


COMPONENTS = {"stage_dram_s", "stage_ssd_s", "rdma_80_frames_s", "frame_s"}


def heldout_path(row: dict) -> dict:
    """Price a static RAM profile. Hits still cross DRAM. Misses are the SSD term."""
    tokens = row["decode_tokens"]
    misses = row["requests"] - row["heldout_hits"]
    miss_bytes = misses / tokens * native_expert_bytes()
    dram = (dense_bytes() + routed_per_token()) / 2 / GEMV_BPS
    internal = max(miss_bytes / 2 / SSD_N1_BPS, dram)
    checkpoint = max(miss_bytes / CHECKPOINT_BPS, dram)
    return {
        "miss_bytes_per_token": miss_bytes,
        "heldout_hit_rate": row["heldout_hits"] / row["requests"],
        "internal_overlap_s": internal,
        "internal_ceiling_tps": 1 / internal,
        "checkpoint_overlap_s": checkpoint,
        "checkpoint_ceiling_tps": 1 / checkpoint,
    }


def build() -> dict:
    traces = {name: load_routes(ROOT / rel) for name, rel in FAMILIES.items()}
    slots = placement_slots(0)
    reserved = placement_slots(int((1.75 * 1024**3) / 2))
    heldout = leave_one_out(traces, slots["total"])
    heldout_reserved = leave_one_out(traces, reserved["total"])
    drafts = {}
    for family, (rel, expect) in DRAFTS.items():
        draft = load_draft(ROOT / rel, expect)
        policies = acceptance(draft)
        decode = traces[family]["decode"]
        priced = []
        for policy in policies:
            item = _policy_traffic(decode, policy)
            item.pop("starts", None)
            priced.append(item)
        drafts[family] = {
            "anchors": len(draft["rows"]),
            "setup_s": draft["setup_s"],
            "elapsed_s": draft["elapsed_s"],
            "prefix": prefix_curve(draft),
            "policies": priced,
        }
    bounds = schedule_bounds()
    schedules = {key: value for key, value in bounds.items() if key.endswith("_s") and key not in COMPONENTS}
    tables = {name: milestone_table(seconds) for name, seconds in schedules.items()}
    catalog = set()
    for trace in traces.values():
        for token in trace["decode"]:
            catalog.update(token)
    measured = {
        "pooled_tps": MEASURED_POOLED_TPS,
        "prose_tps": MEASURED_PROSE_TPS,
        "extended_checkpoint_mb": MEASURED_EXTENDED_CHECKPOINT_MB,
        "checkpoint_service_s": checkpoint_service_seconds(),
        "checkpoint_only_ceiling_tps": 1 / checkpoint_service_seconds(),
        "speedup_vs_pooled": {f"{m:g}": required_speedup(m) for m in MILESTONES},
        "rdma_share_of_budget": {f"{m:g}": rdma_attn_seconds(1) * m for m in MILESTONES},
    }
    balance_rows = {name: mod_balance(trace["decode"]) for name, trace in traces.items()}
    families = {
        name: {
            "prompt_len": trace["prompt_len"],
            "positions": trace["positions"],
            "decode_tokens": len(trace["decode"]),
            "unique_decode_pairs": unique_pairs(trace["decode"]),
        }
        for name, trace in traces.items()
    }
    return {
        "classes": {
            "measurement": "clocks and acceptance counts taken from archived logs or the cited probe record",
            "conditional_bound": "a ceiling that holds only with the stated bytes, split, and overlap",
            "simulation": "a cache or window replay on archived routes; not a timed cache",
            "third_party": "a published figure for other hardware, weights, or code",
        },
        "bytes": {
            "native_expert": native_expert_bytes(),
            "peer_attention": peer_attention_bytes(),
            "dense": dense_bytes(),
            "routed_per_token": routed_per_token(),
            "frame": FRAME_BYTES,
        },
        "slots": {"full_usable": slots, "reserve_0.875GiB_each": reserved},
        "storage": storage_fit(),
        "families": families,
        "heldout_static": heldout,
        "heldout_path": {row["family"]: heldout_path(row) for row in heldout},
        "heldout_static_with_reserve": heldout_reserved,
        "decode_catalog_pairs": len(catalog),
        "decode_catalog_bytes": len(catalog) * native_expert_bytes(),
        "mod2_balance": balance_rows,
        "schedules_s": schedules,
        "schedule_meta": {key: value for key, value in bounds.items() if key not in schedules},
        "schedule_milestones": tables,
        "oracle_windows": oracle_windows(traces),
        "drafts": drafts,
        "measured": measured,
    }


def _html(payload: dict) -> str:
    labels = [f"{m:g}" for m in MILESTONES]
    series = [
        ("checkpoint", "checkpoint_serial_s"),
        ("two internal SSDs", "balanced_internal_overlap_s"),
        ("balanced DRAM", "balanced_dram_resident_s"),
        ("pipeline prefetch", "pipeline_internal_prefetch_s"),
        ("RDMA carries experts", "rdma_ships_experts_s"),
    ]
    width, height, pad_l, pad_r, pad_t, pad_b = 720, 420, 44, 150, 28, 36
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    max_y = 24
    def x(i):
        return pad_l + plot_w * i / (len(labels) - 1)
    def y(value):
        return pad_t + plot_h * (1 - min(value, max_y) / max_y)
    colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)", "var(--chart-5)"]
    parts = []
    for i, label in enumerate(labels):
        parts.append(f'<line x1="{x(i):.1f}" y1="{pad_t}" x2="{x(i):.1f}" y2="{height - pad_b}" stroke="var(--border)"/>')
        parts.append(
            f'<text x="{x(i):.1f}" y="{height - 14}" text-anchor="middle" font-size="11" fill="var(--muted-foreground)">{label}</text>'
        )
    ident = " ".join(f"{x(i):.1f},{y(float(label)):.1f}" for i, label in enumerate(labels))
    parts.append(f'<polyline fill="none" stroke="var(--foreground)" stroke-dasharray="4 3" points="{ident}"/>')
    for (name, key), color in zip(series, colors):
        ceiling = min(1 / payload["schedules_s"][key], max_y)
        points = " ".join(f"{x(i):.1f},{y(ceiling):.1f}" for i in range(len(labels)))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>')
        parts.append(
            f'<text x="{x(len(labels) - 1) + 8:.0f}" y="{y(ceiling) + 4:.0f}" font-size="11" fill="{color}">{name}</text>'
        )
    parts.append(f'<text x="{pad_l}" y="16" font-size="12" fill="var(--foreground)">ceiling, accepted tokens/s</text>')
    parts.append(
        f'<text x="{pad_l + plot_w / 2}" y="{height - 2}" text-anchor="middle" font-size="12" fill="var(--muted-foreground)">milestone</text>'
    )
    body = "\n".join(parts)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>M6 pair conditional ceilings</title>
<style>
  html, body {{ margin: 0; }}
  p {{ margin: 8px 0 0; color: var(--muted-foreground); font-family: var(--font-sans); font-size: 13px; line-height: 1.4; }}
</style></head>
<body>
<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">
{body}
</svg>
<p>A schedule meets a milestone where its line is on or above the dashed line. Lines above 24 tokens/s are clipped. These are conditional bounds for one unreused native token.</p>
</body></html>
"""


def main() -> None:
    # dense_bytes is a function; the mistaken import is corrected by calling it in _call_traffic.
    payload = build()
    (HERE / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (HERE / "chart.html").write_text(_html(payload))
    lines = ["phase2 grok budgets", ""]
    lines.append("schedule seconds per plain token, then open milestones")
    for name, seconds in payload["schedules_s"].items():
        table = payload["schedule_milestones"][name]
        open_at = [m for m, row in table["milestones"].items() if row["open"]]
        lines.append(
            f"{name} {seconds:.6f}s ceiling {table['ceiling_tps']:.4f} open {','.join(open_at) or 'none'}"
        )
    lines.append("")
    lines.append(
        f"decode catalog pairs {payload['decode_catalog_pairs']} "
        f"bytes {payload['decode_catalog_bytes']}"
    )
    lines.append("held-out static profile, full usable slots")
    for row in payload["heldout_static"]:
        path = payload["heldout_path"][row["family"]]
        lines.append(
            f"{row['family']} tokens {row['decode_tokens']} unique {row['unique_pairs']} "
            f"heldout {row['heldout_hits']}/{row['requests']} "
            f"insample {row['insample_hits']}/{row['requests']} "
            f"lru {row['lru_hits']}/{row['lru_requests']} "
            f"internal_ceiling {path['internal_ceiling_tps']:.4f} "
            f"checkpoint_ceiling {path['checkpoint_ceiling_tps']:.4f}"
        )
    lines.append("")
    lines.append("measured proposal acceptance")
    for family, draft in payload["drafts"].items():
        for row in draft["prefix"]:
            lines.append(
                f"{family} prefix {row['prefix']} {row['matched']}/{row['eligible']} "
                f"conditional {row['conditional_denominator']}"
            )
        for row in draft["policies"]:
            lines.append(
                f"{family} policy {row['policy']} calls {row['calls']} "
                f"per_call {row['visible_per_call']:.4f} proposal_s {row['proposal_s']:.3f} "
                f"draft_only {row['draft_only_tps']:.4f} "
                f"serial_even {row['serial_with_draft_even_tps']:.4f} "
                f"unknown_rows {row['unknown_rows']}"
            )
    text = "\n".join(lines) + "\n"
    (HERE / "budget.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
