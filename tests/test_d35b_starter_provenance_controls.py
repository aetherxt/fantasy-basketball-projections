"""Focused D35b starter provenance and persistence controls.

The fixtures are synthetic contract-only temporary databases.  They verify
that a box-only repeat keeps the original verified starter observation,
a fresh verified flag starts a new provenance chain, and team/DNP/conflict
changes withhold stale starter evidence.
"""
from __future__ import annotations

import unittest
from pathlib import Path

from . import final_coverage as fc
from . import player_outputs, revision_store, service
from .test_d35b_reconcile_role_period_discipline import (
    TEAM_C, TEAM_D, T1, T1B, T2, _box_only_row, _dnp_row, _played_row,
    _provenance, _tempdir,
)

T1C = "2026-12-02T12:00:00+00:00"


class StarterProvenanceControls(unittest.TestCase):
    def test_identical_repeats_preserve_origin_and_persist_with_role_read(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=False,
                          source="archive_fixture")
        incoming = _box_only_row(tf=0, ff=0)
        merged, _ = fc.reconcile_row(
            old, incoming,
            old_provenance=_provenance(
                T1, revision_id="rev-original", source="archive_fixture"),
            observed_at=T1B)
        self.assertIs(merged["starter"], True)
        self.assertIs(merged["starterFallback"], True)
        self.assertEqual(merged["starterSource"], "player_game_logs")
        self.assertEqual(merged["starterInheritedFromKnownFrom"], T1)

        merged_again, _ = fc.reconcile_row(
            merged, incoming,
            old_provenance=_provenance(T1B, revision_id="rev-repeat"),
            observed_at=T2)
        self.assertEqual(merged_again, merged)
        self.assertEqual(
            merged_again["starterInheritedFromKnownFrom"], T1)

        with _tempdir() as tmp:
            db = service.connect(Path(tmp) / "starter-repeat.db")
            try:
                service._save_appearances(db, [old], T1)
                db.commit()
                service._save_appearances(db, [incoming], T1B)
                db.commit()
                service._save_appearances(
                    db, [_box_only_row(tf=0, ff=0)], T1C)
                db.commit()
                first = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-02T11:30:00+00:00")["body"]
                second = revision_store.resolve_at(
                    db, revision_store.APPEARANCE, "g1", "p1",
                    "2026-12-02T12:30:00+00:00")["body"]
                self.assertEqual(second, first)
                self.assertEqual(first["starterInheritedFromKnownFrom"], T1)
                self.assertEqual(second["starterInheritedFromKnownFrom"], T1)
                rows = revision_store.appearance_rows_at(
                    db, "2026-12-02T12:30:00+00:00", player="p1")
                role = player_outputs.role_comparison(
                    rows, {"pts": 1.0},
                    as_of="2026-12-02T12:30:00+00:00",
                    cutoff_date="2026-12-01")
                self.assertEqual(role["recent"]["starts"], 1)
                self.assertEqual(role["recent"]["startStatusKnown"], 1)
                self.assertEqual(
                    role["recent"]["missingStarterLabels"], 0)
            finally:
                db.close()

    def test_verified_new_starter_flag_starts_new_provenance_chain(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=False,
                          source="archive_fixture")
        inherited, _ = fc.reconcile_row(
            old, _box_only_row(tf=0, ff=0),
            old_provenance=_provenance(T1), observed_at=T1B)
        self.assertEqual(inherited["starterInheritedFromKnownFrom"], T1)
        for value in (False, True):
            with self.subTest(value=value):
                verified = _box_only_row(tf=0, ff=0, starter=value)
                merged, report = fc.reconcile_row(
                    inherited, verified,
                    old_provenance=_provenance(
                        T1B, revision_id="rev-verified"),
                    observed_at=T2)
                self.assertIs(merged["starter"], value)
                self.assertNotIn("starterFallback", merged)
                self.assertNotIn("starterInheritedFromKnownFrom", merged)
                self.assertNotIn(
                    "starterConflict", merged)
                self.assertNotIn("starter", report["preserved"])

    def test_conflict_team_swap_and_dnp_withhold_stale_starter(self):
        old = _played_row(tf=0, ff=0, verified=True, evidence=True,
                          starter=True)
        conflict = _box_only_row(tf=0, ff=0, starter=True)
        conflict["starterConflict"] = True
        conflict["starterEvidenceStatus"] = "conflict"
        merged, report = fc.reconcile_row(
            old, conflict, old_provenance=_provenance(T1),
            observed_at=T1B)
        self.assertNotIn("starter", merged)
        self.assertIs(merged["starterConflict"], True)
        self.assertNotIn("starterInheritedFromKnownFrom", merged)
        self.assertIn("starter", report["invalidated"])
        self.assertNotIn("starter", report["preserved"])

        swapped = _box_only_row(tf=0, ff=0, team=TEAM_C, opponent=TEAM_D)
        merged, report = fc.reconcile_row(
            old, swapped, old_provenance=_provenance(T1),
            observed_at=T1B)
        self.assertNotIn("starter", merged)
        self.assertNotIn("starterInheritedFromKnownFrom", merged)
        self.assertIn("starter", report["invalidated"])
        self.assertIn("source_identity_changed", report["reasons"])

        merged, report = fc.reconcile_row(
            old, _dnp_row(tf=0, ff=0),
            old_provenance=_provenance(T1), observed_at=T1B)
        self.assertNotIn("starter", merged)
        self.assertNotIn("starterInheritedFromKnownFrom", merged)
        self.assertIn("starter", report["invalidated"])
        self.assertIn("participation_changed", report["reasons"])


if __name__ == "__main__":
    unittest.main()
