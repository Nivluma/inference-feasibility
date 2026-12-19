"""Held-out route traces and the two archived DSpark proposal logs.

Route ids are read from the checkout's logs. Rejected draft continuations have
no target route; those rows stay unpriced. Acceptance counts are whatever the
logged proposals did on the greedy target path.
"""

from __future__ import annotations
import os

import re
from collections import Counter, OrderedDict
from pathlib import Path

from physics import (
    LAYERS,
    TOP_K,
    native_expert_bytes,
)

ROOT = Path(os.environ.get("INFERENCE_FEASIBILITY_DATA", Path(__file__).resolve().parents[1] / "data"))

# One log per prompt family. Variants of the same prompt are not a second family.
# prose-v5-r2 and copy-v5-copy2 are the traces named inside the draft logs.
FAMILIES = {
    "prose": "logs/prose-v5-r2.log",
    "extended": "logs/extended-v6-repeat.log",
    "copy": "logs/copy-v5-copy2.log",
    "code": "logs/code-m6-r1.log",
    "needle512": "logs/needle-v6-512-50.log",
    "math": "logs/math-m6-r1.log",
}

DRAFTS = {
    "prose": ("logs/draft-lunar.log", "prose"),
    "copy": ("logs/draft-pilot.log", "copy"),
}


def load_routes(path: Path) -> dict:
    raw = path.read_text()
    prompt = re.search(r"prompt=([0-9,]+) greedy n=(\d+)", raw)
    if prompt is None or raw.count("guard exit=0") < 1:
        raise ValueError(f"incomplete route log {path}")
    ids = [int(x) for x in prompt.group(1).rstrip(",").split(",") if x != ""]
    seq: list[list[tuple[int, int]]] = []
    for line in raw.splitlines():
        if not line.startswith("route "):
            continue
        _tag, pos_s, layer_s, *pairs = line.split()
        pos, layer = int(pos_s), int(layer_s)
        if pos == len(seq):
            seq.append([])
        if (pos, layer) != (len(seq) - 1, len(seq[-1]) // TOP_K):
            raise ValueError(f"nonsequential route in {path}")
        experts = []
        weights = []
        for pair in pairs:
            expert_s, weight_s = pair.split("@")
            experts.append(int(expert_s))
            weights.append(float(weight_s))
        if (
            len(experts) != TOP_K
            or len(set(experts)) != TOP_K
            or any(e < 0 or e >= 384 for e in experts)
            or abs(sum(weights) - 1.5) > 2e-5
        ):
            raise ValueError(f"bad route {line}")
        seq[-1].extend((layer, e) for e in experts)
    if not seq or any(len(row) != LAYERS * TOP_K for row in seq):
        raise ValueError(f"incomplete layers in {path}")
    n = len(ids)
    if len(seq) < n:
        raise ValueError(f"fewer routes than prompt tokens in {path}")
    return {
        "path": str(path),
        "prompt_len": n,
        "positions": len(seq),
        "decode": seq[n:],
        "all": seq,
    }


def unique_pairs(tokens: list[list[tuple[int, int]]]) -> int:
    return len({pair for token in tokens for pair in token})


def stage_counts(tokens: list[list[tuple[int, int]]]) -> tuple[int, int]:
    early = late = 0
    seen = set()
    for token in tokens:
        for layer, expert in token:
            key = (layer, expert)
            if key in seen:
                continue
            seen.add(key)
            if layer < LAYERS // 2:
                early += 1
            else:
                late += 1
    return early, late


def static_hot(tokens: list[list[tuple[int, int]]], slots: int) -> set[tuple[int, int]]:
    freq = Counter(pair for token in tokens for pair in token)
    ranked = sorted(freq.items(), key=lambda item: (-item[1], item[0]))
    return {key for key, _count in ranked[:slots]}


def hit_count(tokens: list[list[tuple[int, int]]], hot: set[tuple[int, int]]) -> tuple[int, int]:
    total = sum(len(token) for token in tokens)
    hits = sum(1 for token in tokens for pair in token if pair in hot)
    return hits, total


def lru_hits(tokens: list[list[tuple[int, int]]], slots: int) -> tuple[int, int]:
    cache: OrderedDict[tuple[int, int], None] = OrderedDict()
    hits = total = 0
    for token in tokens:
        for pair in token:
            total += 1
            if pair in cache:
                hits += 1
                cache.move_to_end(pair)
            else:
                cache[pair] = None
                if len(cache) > slots:
                    cache.popitem(last=False)
    return hits, total


def mod_balance(tokens: list[list[tuple[int, int]]]) -> dict:
    """Expert-id parity is a fixed owner function, not a tuned placement."""
    heavy = light = 0
    for token in tokens:
        left = sum(1 for _layer, expert in token if expert % 2 == 0)
        right = len(token) - left
        heavy += max(left, right)
        light += min(left, right)
    requests = heavy + light
    return {
        "requests": requests,
        "heavy_share": heavy / requests if requests else 0.0,
        "heavy_bytes_per_token": (heavy / len(tokens)) * native_expert_bytes() if tokens else 0,
    }


def leave_one_out(traces: dict[str, dict], slots: int) -> list[dict]:
    rows = []
    for name, trace in traces.items():
        others = [token for other, item in traces.items() if other != name for token in item["decode"]]
        hot = static_hot(others, slots)
        insample = static_hot(trace["decode"], slots)
        held_hits, total = hit_count(trace["decode"], hot)
        own_hits, _total = hit_count(trace["decode"], insample)
        lru_h, lru_t = lru_hits(trace["decode"], slots)
        rows.append(
            {
                "family": name,
                "decode_tokens": len(trace["decode"]),
                "requests": total,
                "unique_pairs": unique_pairs(trace["decode"]),
                "unique_bytes": unique_pairs(trace["decode"]) * native_expert_bytes(),
                "heldout_hits": held_hits,
                "insample_hits": own_hits,
                "lru_hits": lru_h,
                "lru_requests": lru_t,
                "fit_families": [other for other in traces if other != name],
            }
        )
    return rows


def window_unions(tokens: list[list[tuple[int, int]]], width: int) -> list[dict]:
    groups = []
    for start in range(0, len(tokens), width):
        chunk = tokens[start : start + width]
        early, late = stage_counts(chunk)
        groups.append(
            {
                "positions": len(chunk),
                "union": early + late,
                "early": early,
                "late": late,
            }
        )
    return groups


def replay(tokens: list[int], proposals: list[list[int]], width: int, confidence=None):
    """Same walk as scripts/draft_stats.py. EOS id 1 earns no accepted credit."""
    if not 1 <= width <= 5 or len(proposals) != len(tokens) - 1:
        raise ValueError("length")
    i = accepted = paid = drafted = 0
    starts = []
    while i < len(tokens) - 1:
        starts.append(i)
        window = width
        if confidence is not None:
            for j in range(window):
                if confidence[i][j] < 0:
                    window = j
                    break
        drafted += window
        paid += 1 + window
        k = 0
        while k < window and i + 1 + k < len(tokens) and proposals[i][k] == tokens[i + 1 + k]:
            if tokens[i + 1 + k] != 1:
                accepted += 1
            k += 1
        i += min(1 + k, len(tokens) - i - 1)
    return starts, accepted, paid, drafted


def load_draft(path: Path, expect_name: str) -> dict:
    raw = path.read_text()
    if not re.search(r"^guard exit=0 ", raw, re.M):
        raise ValueError(f"draft log did not finish {path}")
    header = re.search(r"^draft_history (\S+) (\d+) (.+)$", raw, re.M)
    if header is None or header.group(1) != expect_name:
        raise ValueError(f"unexpected draft history in {path}")
    prompt_len = int(header.group(2))
    history = [int(x) for x in header.group(3).split()]
    setup = re.search(r"^draft_setup (\S+) (\d+)$", raw, re.M)
    end = re.search(r"^draft_end (\d+) elapsed (\S+) bytes (\d+)$", raw, re.M)
    rows = []
    for line in raw.splitlines():
        if not line.startswith("draft "):
            continue
        parts = line.split()
        anchor = int(parts[1])
        ids = [int(x) for x in parts[3:9]]
        seconds = float(parts[9])
        payload = int(parts[10])
        scores = [float(x) for x in parts[12:17]]
        if anchor != len(rows) or len(scores) != 5:
            raise ValueError(line)
        rows.append(
            {
                "known": ids[0],
                "proposals": ids[1:],
                "seconds": seconds,
                "bytes": payload,
                "scores": scores,
            }
        )
    if end is None or setup is None or int(end.group(1)) != len(rows):
        raise ValueError(f"draft coverage {path}")
    outputs = history[prompt_len:]
    if [row["known"] for row in rows] != outputs[: len(rows)]:
        raise ValueError("draft anchors do not follow the history")
    return {
        "name": expect_name,
        "prompt_len": prompt_len,
        "history": history,
        "outputs": outputs,
        "rows": rows,
        "setup_s": float(setup.group(1)),
        "setup_bytes": int(setup.group(2)),
        "elapsed_s": float(end.group(2)),
        "elapsed_bytes": int(end.group(3)),
    }


def acceptance(draft: dict) -> list[dict]:
    tokens = draft["outputs"]
    proposals = [row["proposals"] for row in draft["rows"]]
    confidence = [row["scores"] for row in draft["rows"]]
    visible = len(tokens) - int(tokens[-1] == 1)
    policies = []
    for width in (1, 2, 3, 4, 5, 0):
        starts, matched, scheduled, offered = replay(
            tokens, proposals, width or 5, None if width else confidence
        )
        service = sum(draft["rows"][i]["seconds"] for i in starts)
        payload = sum(draft["rows"][i]["bytes"] for i in starts)
        policies.append(
            {
                "policy": width or "stop_at_negative_confidence",
                "calls": len(starts),
                "matched_proposals": matched,
                "offered": offered,
                "scheduled_rows": scheduled,
                "visible_gaps": visible - 1,
                "proposal_s": service,
                "draft_bytes": payload,
                "starts": starts,
            }
        )
    return policies


def true_path_windows(decode: list, starts: list[int]) -> list[list]:
    if not starts or starts[0] != 0 or starts[-1] >= len(decode):
        raise ValueError("draft walk does not cover the decode routes")
    bounds = list(starts) + [len(decode)]
    return [decode[a:b] for a, b in zip(bounds, bounds[1:])]


def prefix_curve(draft: dict) -> list[dict]:
    tokens = draft["outputs"]
    proposals = [row["proposals"] for row in draft["rows"]]
    visible = len(tokens) - int(tokens[-1] == 1)
    curve = []
    n = len(proposals)
    for k in range(1, 6):
        eligible = [i for i in range(n) if i + k < visible]
        if not eligible:
            break
        at_risk = [i for i in eligible if proposals[i][: k - 1] == tokens[i + 1 : i + k]]
        matched = [i for i in at_risk if proposals[i][k - 1] == tokens[i + k]]
        curve.append(
            {
                "prefix": k,
                "matched": len(matched),
                "eligible": len(eligible),
                "conditional_denominator": len(at_risk),
            }
        )
    return curve
