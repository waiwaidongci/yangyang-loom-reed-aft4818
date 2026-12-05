"""End-to-end protocol tests for the two-version reed-life blind trial."""

import os
import tempfile
import unittest

from src.domain.trial import TrialError, engine
from src.domain.trial.engine import JUDGED, NO_VERDICT, PLANNED, SEALED
from src.domain.trial.store import Store

WEIBULL = lambda scale, shape: {"distribution": "weibull", "scale": scale, "shape": shape}
EXPON = lambda rate: {"distribution": "exponential", "rate": rate}
T0 = "2026-12-01T08:00:00+00:00"
T1 = "2026-12-01T09:00:00+00:00"
T2 = "2026-12-01T10:00:00+00:00"
T3 = "2026-12-01T11:00:00+00:00"


class TrialTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Store(os.path.join(self.tmp.name, "trial.json"))
        engine.create_trial(self.store, "trial-1", "model-a", "model-b")

    def register_looms(self, primaries=("r1", "r2", "r3"), backups=("bk1", "bk2"),
                       trained=("tr1",), loom="loom-1"):
        for reed_id in primaries:
            engine.add_reed(self.store, reed_id, loom)
        for reed_id in backups:
            engine.add_reed(self.store, reed_id, loom, backup=True)
        for reed_id in trained:
            engine.add_reed(self.store, reed_id, loom, trained_by=["model-a", "model-b"])

    def seal_all(self, reed_ids, params_for, at=T1, round_id="round-1"):
        for reed_id in reed_ids:
            for version_id in ("model-a", "model-b"):
                engine.seal_prediction(self.store, round_id, version_id, reed_id,
                                       params_for(version_id, reed_id), at=at)

    def outcome(self, reed_ids, hours=400.0, events=None):
        events = events or {}
        return [
            {
                "reed_id": reed_id,
                "hours": hours,
                "burr_found": events.get(reed_id, 0),
                "burr_record": ("first burr at probe" if events.get(reed_id) else None),
            }
            for reed_id in reed_ids
        ]


class SetupGuardTest(TrialTestCase):

    def test_duplicate_versions_rejected(self):
        with self.assertRaises(TrialError):
            engine.create_trial(
                Store(os.path.join(self.tmp.name, "dup.json")), "t", "same", "same"
            )

    def test_trained_reeds_are_barred_from_blind_batches(self):
        self.register_looms()
        with self.assertRaises(TrialError):
            engine.create_round(self.store, "round-1", ["r1", "tr1"])
        # A clean batch opens fine.
        result = engine.create_round(self.store, "round-1", ["r1", "r2"])
        self.assertEqual(result["reed_ids"], ["r1", "r2"])

    def test_unknown_reed_and_duplicate_round(self):
        self.register_looms()
        with self.assertRaises(TrialError):
            engine.create_round(self.store, "round-1", ["r1", "ghost"])
        engine.create_round(self.store, "round-1", ["r1"])
        with self.assertRaises(TrialError):
            engine.create_round(self.store, "round-1", ["r2"])


class SealingTest(TrialTestCase):

    def setUp(self):
        super().setUp()
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1", "r2"])

    def test_status_tracks_seal_completion_and_resealing_is_audited(self):
        engine.seal_prediction(self.store, "round-1", "model-a", "r1", WEIBULL(100, 2), at=T0)
        view = engine.readback(self.store, "round-1")
        self.assertEqual(view["status"], PLANNED)
        self.assertEqual([item["reed_id"] for item in view["missing_seals"]], ["r1", "r2"])
        self.assertEqual(view["missing_seals"][0]["missing_versions"], ["model-b"])
        # Re-seal before unblinding: the old envelope is retained.
        engine.seal_prediction(self.store, "round-1", "model-a", "r1", WEIBULL(120, 2), at=T1)
        view = engine.readback(self.store, "round-1")
        self.assertEqual(view["superseded_seal_count"], 1)
        self.seal_all(["r1", "r2"], lambda v, r: WEIBULL(100, 2))
        view = engine.readback(self.store, "round-1")
        self.assertEqual(view["status"], SEALED)
        self.assertEqual(view["missing_seals"], [])

    def test_seal_rejects_reed_outside_current_batch(self):
        with self.assertRaises(TrialError):
            engine.seal_prediction(self.store, "round-1", "model-a", "r3", WEIBULL(1, 1))

    def test_readback_hides_hours_and_burr_records_before_unblinding(self):
        self.seal_all(["r1", "r2"], lambda v, r: WEIBULL(100, 2))
        digest = engine.deposit_outcomes(
            self.store, "round-1", self.outcome(["r1", "r2"], events={"r1": 1})
        )
        self.assertEqual(len(digest), 64)
        view = engine.readback(self.store, "round-1")
        self.assertTrue(view["outcomes_hidden"])
        self.assertIsNone(view["outcomes"])
        self.assertIsNone(view["scores"])
        self.assertEqual(view["sealed_outcomes_sha256"], digest)
        # Prediction parameters are visible; measured data is not.
        self.assertEqual(len(view["sealed_prediction_params"]), 4)


class RemediationTest(TrialTestCase):

    def test_missing_seal_swaps_in_same_loom_backup_and_completes(self):
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1", "r2"])
        # Only r1 gets sealed by both versions; r2 stays unsealed.
        self.seal_all(["r1"], lambda v, r: WEIBULL(100, 2))
        result = engine.remediate(self.store, "round-1", at=T2)
        self.assertEqual(result["status"], PLANNED)
        self.assertEqual(len(result["replacements"]), 1)
        change = result["replacements"][0]
        self.assertEqual(change["removed_reed_id"], "r2")
        self.assertEqual(change["replacement_reed_id"], "bk1")
        self.assertEqual(change["loom"], "loom-1")
        view = engine.readback(self.store, "round-1")
        self.assertNotIn("r2", view["reed_ids"])
        self.assertIn("bk1", view["reed_ids"])
        self.assertTrue(view["replacements"])
        # The new backup reed must be sealed before the round is comparable.
        self.seal_all(["bk1"], lambda v, r: WEIBULL(110, 2))
        self.assertEqual(engine.readback(self.store, "round-1")["status"], SEALED)
        # A removed primary reed can never flow back into the same round.
        again = engine.remediate(self.store, "round-1", at=T2)
        self.assertEqual(again["replacements"], [])

    def test_backup_order_is_prearranged_and_skips_used_reeds(self):
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1", "r2", "r3"])
        self.seal_all(["r1"], lambda v, r: WEIBULL(100, 2))
        first = engine.remediate(self.store, "round-1", at=T2)
        self.assertEqual([c["replacement_reed_id"] for c in first["replacements"]],
                         ["bk1", "bk2"])
        # Both backup slots are now in the batch and still unsealed; sealing completes it.
        self.seal_all(["bk1", "bk2"], lambda v, r: WEIBULL(100, 2))
        self.assertEqual(engine.readback(self.store, "round-1")["status"], SEALED)

    def test_no_backup_means_no_verdict_even_after_unblinding(self):
        self.register_looms(backups=())
        engine.create_round(self.store, "round-1", ["r1", "r2"])
        self.seal_all(["r1"], lambda v, r: WEIBULL(100, 2))
        result = engine.remediate(self.store, "round-1", at=T2)
        self.assertEqual(result["status"], NO_VERDICT)
        self.assertIn("no eligible backup", result["no_verdict_reason"])
        # Outcomes can still be revealed for the record, but no winner exists.
        unblinded = engine.unblind(self.store, "round-1", self.outcome(["r1", "r2"]), at=T3)
        self.assertEqual(unblinded["status"], NO_VERDICT)
        view = engine.readback(self.store, "round-1")
        self.assertIsNone(view["winner"])
        self.assertIsNone(view["scores"])
        self.assertFalse(view["outcomes_hidden"])


class ScoringTest(TrialTestCase):

    def setUp(self):
        super().setUp()
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1", "r2"])

    def test_lower_mean_nll_wins_on_event_heavy_batch(self):
        # Both reeds burr early: the short-life model-a (scale 300) fits better
        # than the long-life model-b (scale 900).
        def params(version_id, reed_id):
            return WEIBULL(300.0, 2.0) if version_id == "model-a" else WEIBULL(900.0, 2.0)

        self.seal_all(["r1", "r2"], params)
        outcomes = [
            {"reed_id": "r1", "hours": 320.0, "burr_found": 1, "burr_record": "first burr at probe"},
            {"reed_id": "r2", "hours": 260.0, "burr_found": 1, "burr_record": "first burr at probe"},
        ]
        result = engine.unblind(self.store, "round-1", outcomes, at=T3)
        self.assertEqual(result["status"], JUDGED)
        self.assertEqual(result["winner"], "model-a")
        view = engine.readback(self.store, "round-1")
        self.assertEqual(view["scores"]["reed_count"], 2)
        self.assertLess(view["scores"]["mean_nll"]["model-a"],
                        view["scores"]["mean_nll"]["model-b"])
        # Per-reed rows carry the exact-event contributions.
        self.assertEqual(len(view["scores"]["per_reed"]), 2)

    def test_lower_mean_nll_wins_on_pure_censoring(self):
        engine.create_round(self.store, "round-2", ["r1", "r2"])
        # Both reeds survive well past model-a's scale: the long-life model-b wins.
        def params(version_id, reed_id):
            return WEIBULL(300.0, 2.0) if version_id == "model-a" else WEIBULL(900.0, 2.0)

        self.seal_all(["r1", "r2"], params, round_id="round-2")
        outcomes = [
            {"reed_id": "r1", "hours": 400.0, "burr_found": 0, "burr_record": None},
            {"reed_id": "r2", "hours": 500.0, "burr_found": 0, "burr_record": None},
        ]
        result = engine.unblind(self.store, "round-2", outcomes, at=T3)
        self.assertEqual(result["winner"], "model-b")
        self.assertLess(result["mean_nll"]["model-b"], result["mean_nll"]["model-a"])

    def test_exact_tie_is_a_draw(self):
        same = WEIBULL(250.0, 1.5)
        self.seal_all(["r1", "r2"], lambda v, r: same)
        result = engine.unblind(self.store, "round-1",
                                self.outcome(["r1", "r2"], hours=200.0, events={"r1": 1}), at=T3)
        self.assertIsNone(result["winner"])
        self.assertEqual(engine.readback(self.store, "round-1")["scores"]["decision"], "draw")

    def test_event_and_censored_contributions_are_distinguished(self):
        self.seal_all(["r1", "r2"], lambda v, r: EXPON(0.01))
        engine.unblind(
            self.store, "round-1",
            self.outcome(["r1", "r2"], hours=100.0, events={"r1": 1}), at=T3,
        )
        rows = {row["reed_id"]: row for row in
                engine.readback(self.store, "round-1")["scores"]["per_reed"]}
        self.assertAlmostEqual(rows["r1"]["model-a_nll"], 1.0 + 4.605170186, places=6)
        self.assertAlmostEqual(rows["r2"]["model-a_nll"], 1.0, places=6)

    def test_unblind_without_complete_seals_is_blocked(self):
        self.seal_all(["r1"], lambda v, r: WEIBULL(100, 2))
        with self.assertRaises(TrialError):
            engine.unblind(self.store, "round-1", self.outcome(["r1", "r2"]), at=T3)

    def test_seal_after_unblinding_time_is_rejected_but_concurrent_seal_is_kept(self):
        # A seal stamped exactly at the unblinding instant is the allowed concurrent case.
        self.seal_all(["r1"], lambda v, r: WEIBULL(100, 2), at=T3)
        engine.seal_prediction(self.store, "round-1", "model-a", "r2", WEIBULL(100, 2), at=T3)
        engine.seal_prediction(self.store, "round-1", "model-b", "r2", WEIBULL(100, 2), at=T2)
        result = engine.unblind(self.store, "round-1", self.outcome(["r1", "r2"]), at=T3)
        self.assertEqual(result["status"], JUDGED)
        # After unblinding the batch is frozen.
        with self.assertRaises(TrialError):
            engine.seal_prediction(self.store, "round-1", "model-a", "r1", WEIBULL(1, 1), at=T3)

    def test_deposit_coverage_and_tamper_resistance(self):
        self.seal_all(["r1", "r2"], lambda v, r: WEIBULL(100, 2))
        with self.assertRaises(TrialError):
            engine.deposit_outcomes(self.store, "round-1", self.outcome(["r1"]))
        engine.deposit_outcomes(self.store, "round-1", self.outcome(["r1", "r2"]))
        with self.assertRaises(TrialError):
            engine.unblind(self.store, "round-1", self.outcome(["r1", "r2"]), at=T3)
        result = engine.unblind(self.store, "round-1", at=T3)
        self.assertEqual(result["status"], JUDGED)


class PersistenceAndReuseTest(TrialTestCase):

    def test_interrupted_round_resumes_with_same_reeds_and_seals(self):
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1", "r2"])
        engine.seal_prediction(self.store, "round-1", "model-a", "r1", WEIBULL(100, 2), at=T0)
        # A brand-new store handle (simulating a process restart) sees identical state.
        resumed = Store(self.store.path)
        view = engine.readback(resumed, "round-1")
        self.assertEqual(view["reed_ids"], ["r1", "r2"])
        self.assertEqual(view["sealed_count"], 1)
        self.assertTrue(view["outcomes_hidden"])

    def test_reed_id_shared_across_rounds_but_not_duplicated_within_one(self):
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1"])
        engine.create_round(self.store, "round-2", ["r1", "r2"])
        summary = engine.trial_summary(self.store)
        self.assertEqual([item["round_id"] for item in summary["rounds"]], ["round-1", "round-2"])
        with self.assertRaises(TrialError):
            engine.create_round(self.store, "round-3", ["r1", "r1"])

    def test_judged_round_survives_process_restart_with_same_reeds_and_winner(self):
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1", "r2"])
        self.seal_all(["r1", "r2"], lambda v, r: WEIBULL(100, 2))
        engine.unblind(self.store, "round-1", self.outcome(["r1", "r2"]), at=T3)

        resumed = Store(self.store.path)
        view = engine.readback(resumed, "round-1")
        self.assertEqual(view["status"], JUDGED)
        self.assertEqual(view["reed_ids"], ["r1", "r2"])
        self.assertIsNotNone(view["scores"])
        self.assertFalse(view["outcomes_hidden"])
        # Sealed predictions remain frozen after the restart.
        with self.assertRaises(TrialError):
            engine.seal_prediction(resumed, "round-1", "model-a", "r1", WEIBULL(1, 1))

    def test_audit_trail_records_every_mutation_with_replacement_reasons(self):
        self.register_looms()
        engine.create_round(self.store, "round-1", ["r1", "r2"])
        self.seal_all(["r1"], lambda v, r: WEIBULL(100, 2))
        engine.remediate(self.store, "round-1", at=T2)
        events = [entry["event"] for entry in engine.audit_trail(self.store)]
        self.assertIn("reed_replaced", events)
        replacement_event = next(
            entry for entry in engine.audit_trail(self.store) if entry["event"] == "reed_replaced"
        )
        self.assertEqual(replacement_event["details"]["removed_reed_id"], "r2")
        self.assertTrue(replacement_event["details"]["reason"])
        # Sequence numbers are gapless.
        seq = [entry["seq"] for entry in engine.audit_trail(self.store)]
        self.assertEqual(seq, list(range(1, len(seq) + 1)))


if __name__ == "__main__":
    unittest.main()
