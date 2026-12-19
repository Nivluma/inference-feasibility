"""Checks for the phase-2 budget. The lunar and copy figures are the archived audit."""

from __future__ import annotations

import unittest

from physics import (
    CHECKPOINT_BPS,
    FREE_N1,
    FREE_N2,
    GEMV_BPS,
    MEASURED_POOLED_TPS,
    MILESTONES,
    SSD_N1_BPS,
    asymmetric_unbalanced_seconds,
    checkpoint_service_seconds,
    dense_bytes,
    expert_params,
    fp8_stored,
    frame_seconds,
    integer_expert_balance,
    iq2_xxs_expert_bytes,
    milestone_table,
    native_expert_bytes,
    peer_attention_bytes,
    rdma_attn_seconds,
    routed_per_token,
    routed_store_bytes,
    shared_stored_bytes,
    storage_fit,
)
from traces import replay


class Bytes(unittest.TestCase):
    def test_official_shapes(self):
        self.assertEqual(expert_params(), 35_389_440)
        self.assertEqual(native_expert_bytes(), 18_800_640)
        self.assertEqual(routed_store_bytes(), 288_777_830_400)
        self.assertEqual(routed_per_token(), 4_512_153_600)
        self.assertEqual(peer_attention_bytes(), 3_358_720_000)
        self.assertEqual(shared_stored_bytes(), 1_416_960_000)
        self.assertEqual(dense_bytes(), 8_522_921_408)
        self.assertEqual(fp8_stored(41_943_040), 41_984_000)
        self.assertEqual(iq2_xxs_expert_bytes(), 9_123_840)

    def test_storage(self):
        fit = storage_fit()
        self.assertFalse(fit["native_fits_internals"])
        self.assertFalse(fit["native_fits_usb"])
        self.assertTrue(fit["iq2_fits_internals"])
        self.assertTrue(fit["iq2_half_fits_each"])
        self.assertGreater(FREE_N1 + FREE_N2, fit["iq2_xxs_bytes"])
        self.assertLess(FREE_N1 + FREE_N2, fit["native_bytes"])


class Schedules(unittest.TestCase):
    def test_balance_matches_even_split(self):
        balance = integer_expert_balance()
        even = (dense_bytes() + routed_per_token()) / 2 / GEMV_BPS
        self.assertAlmostEqual(balance["seconds"], even, delta=1e-4)
        self.assertGreater(balance["ceiling_tps"], 21)
        self.assertLess(balance["ceiling_tps"], 22)
        self.assertLess(1 / asymmetric_unbalanced_seconds(), 15)

    def test_milestones(self):
        cold = routed_per_token() / CHECKPOINT_BPS
        table = milestone_table(cold)
        self.assertFalse(table["milestones"]["0.5"]["open"])
        self.assertLess(table["ceiling_tps"], 0.1)
        internal = (routed_per_token() / 2) / SSD_N1_BPS
        internal_table = milestone_table(internal)
        self.assertTrue(internal_table["milestones"]["1"]["open"])
        self.assertFalse(internal_table["milestones"]["2"]["open"])
        resident = integer_expert_balance()["seconds"]
        resident_table = milestone_table(resident)
        self.assertTrue(resident_table["milestones"]["20"]["open"])
        self.assertFalse(resident_table["milestones"]["30"]["open"])
        self.assertFalse(resident_table["milestones"]["70"]["open"])

    def test_rdma_does_not_set_the_low_milestones(self):
        self.assertLess(rdma_attn_seconds(1), 0.002)
        self.assertLess(frame_seconds() * 80, 1 / 70)
        self.assertLess(checkpoint_service_seconds(), 2)
        self.assertGreater(checkpoint_service_seconds(), 1)
        self.assertGreater(1 / checkpoint_service_seconds(), MEASURED_POOLED_TPS)
        self.assertLess(1 / checkpoint_service_seconds(), 1)

    def test_every_milestone_has_a_speedup(self):
        self.assertEqual(len(MILESTONES), 12)


class Replay(unittest.TestCase):
    def test_published_vectors(self):
        ids = list(range(10, 19))
        perfect = [list(range(i + 1, i + 6)) for i in ids[:-1]]
        bad = [[99] * 5 for _ in ids[:-1]]
        self.assertEqual(replay(ids, perfect, 5), ([0, 6], 7, 12, 10))
        self.assertEqual(replay(ids, bad, 5), (list(range(8)), 0, 48, 40))
        self.assertEqual(replay(ids, perfect, 5, [[-1] * 5] * 8), (list(range(8)), 0, 8, 0))
        perfect[0][2] = 99
        self.assertEqual(replay(ids, perfect, 5), ([0, 3], 7, 12, 10))
        self.assertEqual(replay([10, 11, 12, 1], [[11], [12], [1]], 1), ([0, 2], 1, 4, 2))


class Archived(unittest.TestCase):
    def test_lunar_and_holdout(self):
        from evaluate import build

        payload = build()
        prose = payload["drafts"]["prose"]
        self.assertEqual(prose["prefix"][0], {"prefix": 1, "matched": 37, "eligible": 53, "conditional_denominator": 53})
        self.assertEqual(prose["prefix"][4]["matched"], 0)
        policy1 = next(row for row in prose["policies"] if row["policy"] == 1)
        policy2 = next(row for row in prose["policies"] if row["policy"] == 2)
        self.assertEqual(policy1["calls"], 33)
        self.assertEqual(policy1["visible_gaps"], 53)
        self.assertAlmostEqual(policy1["proposal_s"], 244.809068293, places=5)
        self.assertAlmostEqual(policy2["visible_per_call"], 53 / 25, places=6)
        self.assertLess(max(row["draft_only_tps"] for row in prose["policies"]), 0.5)
        self.assertLess(policy2["draft_only_tps"], 0.5)
        self.assertGreater(payload["heldout_path"]["prose"]["internal_ceiling_tps"], 2)
        self.assertLess(payload["heldout_path"]["prose"]["checkpoint_ceiling_tps"], 0.2)
        self.assertGreater(payload["decode_catalog_bytes"], 0)
        self.assertLess(policy2["serial_with_draft_even_tps"], policy2["draft_only_tps"])
        self.assertGreater(policy1["unknown_rows"], 0)
        copy = payload["drafts"]["copy"]
        self.assertEqual(copy["anchors"], 4)
        self.assertEqual(copy["prefix"][0]["matched"], 3)
        for row in payload["heldout_static"]:
            self.assertGreaterEqual(row["insample_hits"], row["heldout_hits"])
            self.assertLessEqual(row["heldout_hits"], row["requests"])
            self.assertNotIn(row["family"], row["fit_families"])
            self.assertEqual(len(row["fit_families"]), 5)
        native = payload["schedules_s"]
        self.assertLess(1 / native["balanced_dram_resident_s"], 22)
        self.assertGreater(1 / native["checkpoint_serial_s"], 0.05)
        self.assertLess(1 / native["checkpoint_serial_s"], 0.5)
        self.assertLess(1 / native["pipeline_resident_s"], 1 / native["balanced_dram_resident_s"])


if __name__ == "__main__":
    unittest.main()
