#!/usr/bin/env python3
"""Stdlib tests for the necessary-condition calculator. No throughput claims."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import feasibility as f


def preset(name):
    for item in f.PRESETS:
        if item.name == name:
            return item
    raise KeyError(name)


class Architecture(unittest.TestCase):
    def test_dense_parts_sum_to_stored_resident(self):
        self.assertEqual(f.DENSE_AS_STORED, 8_522_921_408)

    def test_native_and_iq2_expert_bytes(self):
        self.assertEqual(f.NATIVE_EXPERT_BYTES, 18_800_640)
        self.assertEqual(f.IQ2_XXS_EXPERT_BYTES, 9_123_840)
        self.assertEqual(f.LAYER_EXPERTS * f.NATIVE_EXPERT_BYTES, 288_777_830_400)

    def test_routed_active_params(self):
        self.assertEqual(f.ROUTED_ACTIVE_PARAMS, 8_493_465_600)
        self.assertLess(f.ROUTED_ACTIVE_PARAMS, f.ACTIVE_PARAMS)

    def test_engram_tables_are_not_step_traffic(self):
        row = f.analyze(10, preset("native_plain_sharded"))
        step_bytes = row["dram_s_at_min_union"] * (2 * f.GEMV_BPS)
        self.assertLess(step_bytes, f.ENGRAM_TABLE_BYTES / 10)

    def test_layers_multiply_the_union(self):
        # Six experts on one layer are not the token's whole expert traffic.
        one_layer = f.TOP_K * f.NATIVE_EXPERT_BYTES
        full = f.TOP_K * f.LAYERS * f.NATIVE_EXPERT_BYTES
        self.assertEqual(full, one_layer * f.LAYERS)
        self.assertEqual(full, 240 * f.NATIVE_EXPERT_BYTES)


class LegacyChallenge(unittest.TestCase):
    def test_prior_ceiling_is_the_software_loaded_model(self):
        tps = 1.0 / f.legacy_full_hit_seconds()
        self.assertGreater(tps, 17.3)
        self.assertLess(tps, 17.6)

    def test_same_bytes_at_the_gemv_probe_are_a_higher_bound(self):
        physical = f.dram_seconds(
            f.DENSE_Q6,
            f.LAYERS * f.TOP_K * f.IQ2_XXS_EXPERT_BYTES,
            0.0,
            0.0,
            dense_sharded=True,
            expert_sharded=True,
            draft_sharded=True,
        )
        self.assertGreater(1.0 / physical, 30.0)
        self.assertGreater(1.0 / physical, 1.5 / f.legacy_full_hit_seconds())


class Necessary(unittest.TestCase):
    def test_plain_native_50_and_70_are_impossible(self):
        for target in (50, 60, 70):
            row = f.analyze(target, preset("native_plain_sharded"))
            self.assertEqual(row["verdict"], f.IMPOSSIBLE)
            self.assertIsNone(row["min_hit_rate_even_with_perfect_ssd_overlap"])
            self.assertIsNone(row["max_unique_experts_per_layer_at_full_accept"])

    def test_uniform_reference_is_stricter_than_perfect_reuse(self):
        row = f.analyze(70, preset("iq2_q4dense_dspark_w6_sharded"))
        self.assertGreater(
            row["reference_hit_rate_if_uniform_union"],
            row["min_hit_rate_even_with_perfect_ssd_overlap"],
        )
        self.assertLess(
            row["upper_bound_accepted_per_s_at_uniform_union"],
            row["upper_bound_accepted_per_s_at_min_union"],
        )

    def test_plain_native_30_impossible_and_10_open(self):
        self.assertEqual(f.analyze(30, preset("native_plain_sharded"))["verdict"], f.IMPOSSIBLE)
        row = f.analyze(10, preset("native_plain_sharded"))
        self.assertEqual(row["verdict"], f.OPEN)
        self.assertGreater(row["residual_s_if_dram_only"], 0.04)

    def test_replicated_dense_makes_20_impossible(self):
        sharded = f.analyze(20, preset("native_plain_sharded"))
        replicated = f.analyze(20, preset("native_plain_dense_replicated"))
        self.assertNotEqual(sharded["verdict"], f.IMPOSSIBLE)
        self.assertEqual(replicated["verdict"], f.IMPOSSIBLE)
        self.assertGreater(
            replicated["dram_s_at_min_union"], sharded["dram_s_at_min_union"]
        )

    def test_smallest_hypothetical_plain_decode_misses_50(self):
        small = preset("iq2_q4dense_plain_sharded")
        self.assertEqual(f.analyze(50, small)["verdict"], f.IMPOSSIBLE)
        forty = f.analyze(40, small)
        self.assertNotEqual(forty["verdict"], f.IMPOSSIBLE)
        self.assertLess(forty["residual_s_if_dram_only"], 0.001)
        self.assertTrue(forty["hypothetical_weights"])

    def test_uniform_native_union_does_not_fit_in_ram(self):
        row = f.analyze(50, preset("native_dspark_w6_sharded"))
        self.assertLess(
            row["max_unique_resident_without_reserve"],
            row["uniform_expected_unique_per_layer"],
        )
        self.assertGreater(row["max_unique_resident_without_reserve"], float(f.TOP_K))
        self.assertLess(
            row["max_unique_resident_with_reserve"],
            row["max_unique_resident_without_reserve"],
        )

    def test_native_dspark_50_needs_tighter_than_uniform_reuse(self):
        row = f.analyze(50, preset("native_dspark_w6_sharded"))
        self.assertEqual(row["verdict"], f.OPEN_REUSE)
        self.assertFalse(row["uniform_reference_meets_dram_budget"])
        self.assertLess(row["max_unique_experts_per_layer_at_full_accept"], row["uniform_expected_unique_per_layer"])
        self.assertGreater(row["min_accepted_per_step_at_min_union"], 1.0)
        self.assertLess(row["min_accepted_per_step_at_min_union"], row["verify_positions"])

    def test_rejected_draft_still_limits_acceptance(self):
        row = f.analyze(70, preset("native_dspark_w6_sharded"))
        self.assertGreater(row["rejected_positions_at_that_acceptance"], 0.0)
        self.assertLess(row["min_accepted_per_step_at_min_union"], row["verify_positions"])
        # Accepting fewer tokens than the min cannot clear the same union.
        self.assertGreater(row["dram_s_at_min_union"], 1.0 / 70)

    def test_uniform_union_matches_the_prior_reference(self):
        # Prior report: uniform T=6 -> 34.62 unique experts per layer.
        unique = f.expected_unique(384, 6, 6)
        self.assertAlmostEqual(unique, 34.62, delta=0.05)
        self.assertLess(f.expected_unique(384, 6, 1), 6.01)
        self.assertGreater(f.expected_unique(384, 6, 1), 5.99)

    def test_shared_usb_does_not_sum_bandwidth(self):
        miss = 1e9
        shared = f.ssd_seconds(miss, "usb_shared", f.SSD_INTERNAL_SWEEP_BPS)
        independent = f.ssd_seconds(miss, "independent_internals", f.SSD_INTERNAL_SWEEP_BPS)
        one_usb = f.ssd_seconds(miss, "usb", f.SSD_INTERNAL_SWEEP_BPS)
        self.assertAlmostEqual(shared, miss / f.SSD_USB_SHARED_PAIR_BPS)
        self.assertAlmostEqual(one_usb, miss / f.SSD_USB_BPS)
        self.assertLess(independent * 2, shared)

    def test_native_experts_do_not_fit_internal_free_space(self):
        self.assertFalse(
            f.placement_fits(f.NATIVE_EXPERT_BYTES, "independent_internals", include_draft=False)
        )
        self.assertFalse(f.placement_fits(f.NATIVE_EXPERT_BYTES, "usb", include_draft=False))
        self.assertTrue(
            f.placement_fits(f.IQ2_XXS_EXPERT_BYTES, "independent_internals", include_draft=True)
        )

    def test_checkpoint_misses_are_unpriced(self):
        row = f.analyze(10, preset("native_plain_sharded"))
        self.assertIsNone(row["min_hit_rate_even_with_perfect_ssd_overlap"])
        self.assertFalse(row["ssd_misses_priced"])
        self.assertTrue(any("unmeasured" in line for line in row["necessary_conditions"]))

    def test_usb_demands_a_higher_hit_rate_than_two_internals(self):
        internal = f.analyze(10, preset("iq2_plain_sharded"))
        usb = f.analyze(10, preset("iq2_plain_usb"))
        self.assertGreater(
            usb["min_hit_rate_even_with_perfect_ssd_overlap"],
            internal["min_hit_rate_even_with_perfect_ssd_overlap"],
        )
        self.assertTrue(internal["ssd_misses_priced"])
        self.assertTrue(usb["ssd_misses_priced"])

    def test_acceptance_scales_the_upper_bound(self):
        plain = f.analyze(10, preset("native_plain_sharded"))
        wide = f.analyze(10, preset("native_dspark_w5_sharded"))
        # Width 5 can amortize dense bytes; the bound is higher than plain and below 5x
        # once draft traffic is included.
        self.assertGreater(wide["upper_bound_accepted_per_s_at_min_union"], plain["upper_bound_accepted_per_s_at_min_union"])
        self.assertLess(
            wide["upper_bound_accepted_per_s_at_min_union"],
            5 * plain["upper_bound_accepted_per_s_at_min_union"],
        )

    def test_rdma_is_not_the_binding_term_at_70(self):
        row = f.analyze(70, preset("native_dspark_w6_sharded"))
        self.assertLess(row["rdma_s_per_step"], 0.002)
        self.assertGreater(row["dram_s_at_min_union"], 20 * row["rdma_s_per_step"])
        self.assertGreater(row["dram_s_at_min_union"], 5 * row["gemm_probe_s_per_step"])

    def test_output_does_not_present_a_prediction(self):
        payload = f.sweep()
        self.assertTrue(payload["not_a_measurement"])
        self.assertTrue(payload["not_a_throughput_prediction"])

        banned = ("predicted", "forecast", "achievable_tps", "measured_tps")

        def walk(obj):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    for word in banned:
                        self.assertNotIn(word, key)
                    walk(value)
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)

        walk(payload)
        encoded = json.dumps(payload)
        self.assertNotIn("predicted_tps", encoded)


if __name__ == "__main__":
    unittest.main()
