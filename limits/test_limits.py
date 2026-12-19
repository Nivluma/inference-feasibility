"""Claims in the limits report, checked against the raw logs."""

import os
import json
import unittest
from pathlib import Path

import analyze

LOGS = Path(os.environ.get("INFERENCE_FEASIBILITY_DATA", Path(__file__).resolve().parents[1] / "data")) / "phase2" / "logs"


def load():
    return analyze.analyze_all(LOGS)


class LimitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = load()

    def test_constants_match_the_logged_setup(self):
        self.assertEqual(analyze.EXPERT, 18_800_640)
        self.assertEqual(analyze.peer_attention_bytes(), 3_358_720_000)
        self.assertEqual(analyze.SCRATCH_SLOTS, 1827)
        heavy = analyze.balanced_resident_seconds(240 * analyze.EXPERT)
        self.assertEqual(heavy["heavy_B"], 6_517_847_488)
        self.assertGreater(heavy["ceiling_tps"], 20)
        self.assertLess(heavy["ceiling_tps"], 30)

    def test_gap_clock_matches_an_independent_parse(self):
        for name, run in self.result["runs"].items():
            text = (LOGS / name).read_text()
            if run["kind"] == "verify":
                total = analyze.fields(next(line for line in text.splitlines() if line.startswith("verified_total ")))
                visible = int(total["visible"])
                gap_s = float(total["gaps_s"])
                self.assertEqual(run["gaps"], visible - 1)
                self.assertAlmostEqual(run["gap_tps"], (visible - 1) / gap_s, places=9)
            else:
                outs = [analyze.fields(line) for line in text.splitlines() if line.startswith("output ")]
                eos = outs[-1]["id"] == "1"
                count = len(outs) - int(eos)
                gap_s = sum(float(row["seconds"]) for row in outs[1:count])
                self.assertEqual(run["gaps"], count - 1)
                self.assertAlmostEqual(run["gap_s"], gap_s, places=6)
                self.assertAlmostEqual(run["gap_tps"], (count - 1) / gap_s, places=9)

    def test_ordinary_expert_counters_partition_the_payload(self):
        for run in self.result["runs"].values():
            if run["kind"] != "step":
                continue
            self.assertEqual(run["closure_residual_B"], 0.0)
            extra = run["receipts"]["nodes"][0]["matrix_setup_bytes"] - analyze.peer_attention_bytes()
            self.assertIn(extra, (0, 526_909_440))

    def test_rejected_union_does_not_use_multiplicity(self):
        for run in self.result["runs"].values():
            if run["kind"] != "verify":
                continue
            routes = run["routes"]
            self.assertEqual(routes["committed_pairs"] + routes["extra_pairs"], routes["window_union_pairs"])
            self.assertEqual(routes["shared_pairs"] + routes["extra_pairs"], routes["discarded_pairs"])
            self.assertEqual(routes["discarded_expert_slots"], run["rejected_rows"] * 240)
            self.assertGreaterEqual(routes["discarded_expert_slots"], routes["discarded_pairs"])
            oracle = run["oracle"]
            self.assertEqual(oracle["extra_payload_B"], routes["extra_pairs"] * analyze.EXPERT)
            if run["rejected_rows"]:
                self.assertLess(oracle["extra_payload_B"], routes["discarded_expert_slots"] * analyze.EXPERT)
            if routes["verify_reads_local_experts"] is not None:
                self.assertLessEqual(routes["verify_reads_local_experts"], routes["window_union_pairs"])
            if run["draft_part_calls"]:
                self.assertEqual(run["draft_part_calls"], run["gap_calls"])
                self.assertAlmostEqual(run["draft_parts_s"], run["draft_s"], places=3)
            self.assertLess(run["verify_head_s"] + run["join_s"], run["verify_s"] + 1e-9)
            self.assertLess(abs(run["draft_plus_verify_s"] - run["gap_s"]), 0.002 * run["gap_calls"] + 0.01)

    def test_wide_windows_lose_and_overlap_is_not_summed(self):
        runs = self.result["runs"]
        self.assertLess(runs["v-lunar-spark.log"]["gap_tps"], runs["v-lunar-zero.log"]["gap_tps"])
        self.assertLess(runs["v-lunar-zero.log"]["gap_tps"], runs["v-lunar-serial.log"]["gap_tps"])
        self.assertLess(runs["union-lunar-adaptive.log"]["gap_tps"], runs["union-lunar-zero.log"]["gap_tps"])
        self.assertLess(runs["union-lunar-zero.log"]["gap_tps"], runs["union-lunar-serial.log"]["gap_tps"])
        for run in runs.values():
            self.assertTrue(run["schedule"]["transfer_not_subtracted_from_gap"])
            self.assertTrue(run["schedule"]["adding_ctrl_wait_would_double_count"])
            self.assertLess(run["receipts"]["nodes"][1]["transfer_s"], 1.0)
            self.assertGreater(run["receipts"]["nodes"][1]["ctrl_wait_s"], 60)
            row = run["milestones"]["by_target"]
            self.assertFalse(row["50"]["wall_open"])
            self.assertFalse(row["70"]["wall_open"])
            self.assertFalse(row["50"]["resident_one_token_open"])
            self.assertTrue(row["50"]["checkpoint_if_still_critical"]["closes"])
            stall = run["schedule"].get("optimistic_if_exposed_stall_removed")
            if stall:
                clocks = run["clocks_inside_gap"]
                self.assertAlmostEqual(stall["ceiling_tps"], run["gaps"] / (run["gap_s"] - clocks["cold_wait_s"]), places=6)
                self.assertFalse(stall["sufficient_for_50"])
                self.assertLess(stall["ceiling_tps"], 1)

    def test_report_quotes_the_recomputed_figures(self):
        text = analyze.report(self.result)
        stripe = self.result["runs"]["stripe-lunar.log"]
        heavy = stripe["milestones"]["resident_one_true_token"]
        self.assertIn(f"{stripe['gap_tps']:.6f}", text)
        self.assertIn(f"{heavy['ceiling_tps']:.2f}", text)
        self.assertIn(f"{heavy['heavy_B'] / (analyze.GEMV_BPS / 50):.2f}×", text)
        self.assertIn("not a schedule", text)
        self.assertIn("payload column uses the rejected-only pairs, not that slot count", text)
        adaptive = self.result["runs"]["union-lunar-adaptive.log"]
        zero = self.result["runs"]["union-lunar-zero.log"]
        rise = adaptive["bytes"]["scratch_write"] / adaptive["gaps"] - zero["bytes"]["scratch_write"] / zero["gaps"]
        self.assertIn(f"{rise / 1e9:.3f} GB", text)
        self.assertLess(rise, adaptive["oracle"]["extra_payload_B_per_gap_token"])


if __name__ == "__main__":
    unittest.main()
