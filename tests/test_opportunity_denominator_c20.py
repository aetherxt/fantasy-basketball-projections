"""C20 acceptance tests: genuine opportunity denominators, units, ledger.

All synthetic fixtures are explicitly marker-labelled and never represent
real player/game/OOF evidence or activation approval.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import ml_counts as mc
from . import ml_counts_oof as mo
from . import ml_replay as mr
from . import opportunity_denominator as od
from .test_ml_counts_oof import FIXED_TIMESTAMP, fit_fold_for_tests

CUTOFF = "2026-10-02T00:00:00+00:00"
OBSERVED = "2026-10-01T12:00:00+00:00"


def _record(stat, value, *, observed_at=OBSERVED, game="G1", player="P1",
            target_date="2026-10-01", team="T1", opponent="T2",
            source_id="verified_provider_fixture", source_revision_id="rev1",
            units="game_count", evidence_kind="synthetic_fixture",
            synthetic_only=True, not_real_evidence=True, fixture_only=True,
            diagnostic_only=True, **kwargs):
    contract = od.DENOMINATOR_CONTRACTS[stat]
    values = {contract["canonicalDenominatorKey"]: value}
    return od.build_opportunity_record(
        values, source_id=source_id, source_revision_id=source_revision_id,
        observed_at=observed_at, game_id=game, player_id=player,
        target_date=target_date, team_id=team, opponent_team_id=opponent,
        units=units, evidence_kind=evidence_kind,
        synthetic_only=synthetic_only, not_real_evidence=not_real_evidence,
        fixture_only=fixture_only, diagnostic_only=diagnostic_only, **kwargs)


def _outcome(stat, event, *, record=None, box=True, **identity):
    outcome = {
        "outcomeId": f"{identity.get('target_date', '2026-10-01')}|"
                     f"{identity.get('game', 'G1')}|"
                     f"{identity.get('player', 'P1')}",
        "gameId": identity.get("game", "G1"),
        "playerId": identity.get("player", "P1"),
        "targetDate": identity.get("target_date", "2026-10-01"),
        "team": identity.get("team", "T1"),
        "opponent": identity.get("opponent", "T2"),
        "revisionKnownFrom": "2026-10-01T13:00:00+00:00",
    }
    if box:
        outcome["boxScore"] = {stat: int(event)}
    else:
        outcome[stat] = int(event)
    if record is not None:
        outcome["opportunityEvidence"] = record
    outcome["opportunityVerified"] = True
    outcome["opportunityAvailableAt"] = OBSERVED
    return outcome


def _real_shaped_exposures_copy(exposure_fixtures):
    exposures = copy.deepcopy(exposure_fixtures)
    for exposure in exposures.values():
        n = int(exposure.get("drawCount", len(exposure.get("gameMinutes", []))))
        exposure.pop("fixtureVersion", None)
        exposure["sourceFlags"] = ["shared_sampled_minutes"] * n
        if isinstance(exposure.get("rng"), dict):
            exposure["rng"]["stream"] = "a09a-shared-sampled-minutes-1"
        exposure["provenance"] = {
            "source": "shared_sampled_minutes_exposure",
            "contract": "shared-exposure-1",
            "note": "structural exposure probe",
        }
    return exposures


def _real_shaped_outcome_copy(outcomes, *, keep_opportunity=True):
    """Return outcomes without synthetic fixture provenance markers.

    C02/C19b require real-mode fit evidence to be free of fixture markers;
    C20 tests exercise the separate opportunity source-verification seam, so
    grading/source metadata is normalized while opportunity records keep their
    own explicit markers or are removed for supplied-seam tests.
    """
    cleaned = copy.deepcopy(outcomes)
    for outcome in cleaned.values():
        if not isinstance(outcome, dict):
            continue
        grading = outcome.get("gradingFinal")
        if isinstance(grading, dict):
            grading["source"] = "verified_stats_repository"
        if not keep_opportunity:
            outcome.pop("opportunityEvidence", None)
            outcome.pop("opportunityVerified", None)
            outcome.pop("opportunityAvailableFrom", None)
    return cleaned


class OpportunityDenominatorContractTests(unittest.TestCase):
    def test_audit_regression_bare_target_stat_is_never_denominator(self):
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            row = {stat: 4, "opportunityVerified": True,
                   "opportunityAvailableAt": "2026-10-01T12:00:00Z"}
            value, reason = mo.extract_verified_opportunity_exposure(
                row, stat, cutoff="2026-10-02")
            self.assertIsNone(value, stat)
            self.assertEqual(
                reason, "opportunity_denominator_source_record_missing",
                stat)
            self.assertIsNone(mo._opportunity_value_from_outcome(row, stat))
            self.assertIsNone(mc.outcome_opportunity_exposure(row, stat))
            self.assertFalse(mo.outcome_has_opportunity_evidence(row) is False)

    def test_source_native_contracts_units_scope_and_shared_rebounds(self):
        summary = od.denominator_contracts_summary()
        self.assertEqual(
            summary["ast"]["canonicalDenominatorKey"], "potentialAssists")
        self.assertEqual(summary["ast"]["scope"], "player_game")
        self.assertEqual(summary["ast"]["unit"], "game_count")
        self.assertEqual(
            summary["oreb"]["canonicalDenominatorKey"], "reboundChances")
        self.assertEqual(summary["dreb"]["canonicalDenominatorKey"],
                         "reboundChances")
        self.assertEqual(summary["oreb"]["sharedDenominatorWith"], ["dreb"])
        self.assertTrue(summary["oreb"]["sharedDefinition"])
        for stat, key in (
                ("stl", "opponentLiveBallTurnovers"),
                ("blk", "opponentNearRimFga")):
            self.assertEqual(summary[stat]["canonicalDenominatorKey"], key)
            self.assertEqual(summary[stat]["scope"], "opponent_team_game")
            self.assertEqual(summary[stat]["unit"], "game_count")
            self.assertIn("Per100", summary[stat]["separatePredictorFields"][1])
        self.assertFalse(summary["tov"]["supported"])
        self.assertIsNone(mc.OPPORTUNITY_SPECS["tov"]["key"])
        value, reason = mo.extract_verified_opportunity_exposure(
            {"opportunityEvidence": _record("tov", 3)},
            "tov", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "no_verified_opportunity_denominator_defined")

    def test_valid_counts_canonical_root_and_typed_shorthand(self):
        for stat, event, denom in (
                ("ast", 4, 7), ("oreb", 2, 6), ("dreb", 5, 8),
                ("stl", 1, 5), ("blk", 2, 6)):
            record = _record(stat, denom)
            outcome = _outcome(stat, event, record=record)
            value, reason = mo.extract_verified_opportunity_exposure(
                outcome, stat, cutoff=CUTOFF)
            self.assertEqual(value, float(denom), (stat, reason))
            self.assertIsNone(reason)
            # Canonical root key paired with source record metadata is valid.
            root_outcome = _outcome(stat, event)
            root_outcome[od.DENOMINATOR_CONTRACTS[stat][
                "canonicalDenominatorKey"]] = denom
            record_no_values = copy.deepcopy(record)
            record_no_values.pop("values")
            record_no_values["contentSha256"] = od.compute_content_sha256(
                record_no_values,
                canonical_values={od.DENOMINATOR_CONTRACTS[stat][
                    "canonicalDenominatorKey"]: denom},
                observed_at_iso=OBSERVED)
            root_outcome["opportunityEvidence"] = record_no_values
            value2, reason2 = mo.extract_verified_opportunity_exposure(
                root_outcome, stat, cutoff=CUTOFF)
            self.assertEqual(value2, float(denom), (stat, reason2))
        # Per-stat shorthand inside clearly typed container with unit/source.
        typed = od.build_opportunity_record(
            {"ast": 9}, source_id="verified_provider_fixture",
            source_revision_id="rev-short", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            key_semantics="per_stat_canonical_denominator",
            stat_definitions={"ast": "potentialAssists"},
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        typed_outcome = _outcome("ast", 4, record=typed)
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                typed_outcome, "ast", cutoff=CUTOFF), (9.0, None))
        # A clearly typed opportunityExposure container may carry canonical
        # keys directly (not nested under values) with source proof/unit.
        direct_rec = _record("ast", 7)
        direct_rec.pop("values")
        direct_rec["potentialAssists"] = 7
        direct_rec["contentSha256"] = od.compute_content_sha256(
            direct_rec, canonical_values={"potentialAssists": 7},
            observed_at_iso=OBSERVED)
        direct_outcome = _outcome("ast", 4)
        direct_outcome.pop("opportunityEvidence", None)
        direct_outcome["opportunityExposure"] = direct_rec
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                direct_outcome, "ast", cutoff=CUTOFF), (7.0, None))

    def test_informative_zero_and_invalid_counts(self):
        zero_record = _record("ast", 0)
        zero_outcome = _outcome("ast", 0, record=zero_record)
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                zero_outcome, "ast", cutoff=CUTOFF), (0.0, None))
        # Zero opportunities with positive realized events is impossible.
        value, reason = mo.extract_verified_opportunity_exposure(
            _outcome("ast", 1, record=zero_record), "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_denominator_zero_with_positive_events")
        # Zero events unknown cannot be called an informative zero.
        unknown = _outcome("ast", 0, record=zero_record, box=False)
        unknown.pop("ast", None)
        value, reason = mo.extract_verified_opportunity_exposure(
            unknown, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason,
            "opportunity_zero_exposure_requires_verified_zero_events")
        for raw, expected_reason in (
                (-1, "opportunity_denominator_negative"),
                (5.5, "opportunity_denominator_noninteger_count")):
            record = _record("ast", raw)
            outcome = _outcome("ast", 0, record=record)
            value, reason = mo.extract_verified_opportunity_exposure(
                outcome, "ast", cutoff=CUTOFF)
            self.assertIsNone(value, raw)
            self.assertEqual(reason, expected_reason, raw)
        for raw, expected_reason in (
                (float("nan"), "opportunity_denominator_nonfinite"),
                (float("inf"), "opportunity_denominator_nonfinite"),
                (True, "opportunity_denominator_invalid_type"),
                ("4", "opportunity_denominator_invalid_type")):
            tampered = _record("ast", 4)
            tampered["values"]["potentialAssists"] = raw
            tampered["contentSha256"] = "0" * 64
            value, reason = mo.extract_verified_opportunity_exposure(
                _outcome("ast", 0, record=tampered), "ast", cutoff=CUTOFF)
            self.assertIsNone(value, raw)
            self.assertEqual(reason, expected_reason, raw)
        # Denominator smaller than verified realized events rejected.
        value, reason = mo.extract_verified_opportunity_exposure(
            _outcome("ast", 5, record=_record("ast", 4)), "ast",
            cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_denominator_smaller_than_realized_events")

    def test_ambiguous_aliases_conflicts_units_identity_source_and_late(self):
        base = _outcome("ast", 4, record=_record("ast", 7))
        # Ambiguous untyped nested stat alias / legacy container.
        ambiguous = _outcome("ast", 4)
        ambiguous["opportunityExposure"] = {"ast": 7}
        value, reason = mo.extract_verified_opportunity_exposure(
            ambiguous, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_ambiguous_stat_shorthand_alias")
        legacy = _outcome("ast", 4)
        legacy["opportunities"] = {"potentialAssists": 7}
        value, reason = mo.extract_verified_opportunity_exposure(
            legacy, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_legacy_container_rejected")
        # Plain shorthand inside a record without keySemantics/statDefinitions.
        plain_short = copy.deepcopy(base)
        plain_short["opportunityEvidence"]["values"] = {"ast": 7}
        plain_short["opportunityEvidence"]["contentSha256"] = \
            od.compute_content_sha256(
                plain_short["opportunityEvidence"],
                canonical_values={"potentialAssists": 7},
                observed_at_iso=OBSERVED)
        value, reason = mo.extract_verified_opportunity_exposure(
            plain_short, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_ambiguous_stat_shorthand_alias")
        # Per-stat shorthand in typed record but missing canonical definition.
        typed_ok = od.build_opportunity_record(
            {"ast": 7}, source_id="verified_provider_fixture",
            source_revision_id="rev-short2", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            key_semantics="per_stat_canonical_denominator",
            stat_definitions={"ast": "potentialAssists"},
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        # Conflicting root canonical vs record value.
        conflict = _outcome("ast", 4, record=typed_ok)
        conflict["potentialAssists"] = 5
        value, reason = mo.extract_verified_opportunity_exposure(
            conflict, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(
            reason, "opportunity_conflicting_denominator_fields")
        # Noncanonical alias and per-100 rate fields.
        alias = _outcome("ast", 4, record=typed_ok)
        alias["opportunityEvidence"]["values"] = {"potential_assists": 7}
        alias["opportunityEvidence"]["contentSha256"] = "0" * 64
        value, reason = mo.extract_verified_opportunity_exposure(
            alias, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_noncanonical_denominator_alias")
        for stat in ("stl", "blk"):
            contract = od.DENOMINATOR_CONTRACTS[stat]
            per100_key = contract["separatePredictorFields"][1]
            rec = od.build_opportunity_record(
                {per100_key: 14.0}, source_id="verified_provider_fixture",
                source_revision_id="rev-rate", observed_at=OBSERVED,
                game_id="G1", player_id="P1", target_date="2026-10-01",
                team_id="T1", opponent_team_id="T2",
                units="per_100_possessions",
                evidence_kind="synthetic_fixture", synthetic_only=True,
                not_real_evidence=True, fixture_only=True,
                diagnostic_only=True)
            out = _outcome(stat, 1, record=rec)
            value, reason = mo.extract_verified_opportunity_exposure(
                out, stat, cutoff=CUTOFF)
            self.assertIsNone(value)
            self.assertEqual(
                reason, "opportunity_denominator_per100_rate_not_game_count")
            rec_with_poss = od.build_opportunity_record(
                {contract["canonicalDenominatorKey"]: 14.0},
                source_id="verified_provider_fixture",
                source_revision_id="rev-rate-poss", observed_at=OBSERVED,
                game_id="G1", player_id="P1", target_date="2026-10-01",
                team_id="T1", opponent_team_id="T2",
                units="per_100_possessions",
                verified_possession_context={"verified": True,
                                             "possessions": 101.0},
                evidence_kind="synthetic_fixture", synthetic_only=True,
                not_real_evidence=True, fixture_only=True,
                diagnostic_only=True)
            out2 = _outcome(stat, 1, record=rec_with_poss)
            value, reason = mo.extract_verified_opportunity_exposure(
                out2, stat, cutoff=CUTOFF)
            self.assertIsNone(value)
            self.assertEqual(
                reason,
                "opportunity_denominator_per100_verified_possessions_"
                "conversion_unsupported")
        # Incorrect player/game/team identity.
        for mutated in (
                _record("ast", 7, player="P2"),
                _record("ast", 7, game="G2"),
                _record("ast", 7, target_date="2026-10-02"),
                _record("ast", 7, team="T9")):
            out = _outcome("ast", 4, record=mutated)
            value, reason = mo.extract_verified_opportunity_exposure(
                out, "ast", cutoff=CUTOFF)
            self.assertIsNone(value)
            self.assertEqual(reason, "opportunity_identity_mismatch")
        opponent_bad = _outcome("stl", 1, record=_record("stl", 5,
                                                         opponent="T9"))
        value, reason = mo.extract_verified_opportunity_exposure(
            opponent_bad, "stl", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_identity_mismatch")
        # Fake verified flag/timestamp without source fields.
        fake = _outcome("ast", 4)
        fake["opportunityEvidence"] = {
            "contractVersion": od.RECORD_CONTRACT_VERSION,
            "verified": True, "observedAt": OBSERVED,
            "gameId": "G1", "playerId": "P1",
            "targetDate": "2026-10-01", "teamId": "T1",
            "units": "game_count", "values": {"potentialAssists": 7},
        }
        value, reason = mo.extract_verified_opportunity_exposure(
            fake, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_missing_source_id")
        # Missing source revision/hash and digest mismatch.
        no_rev = copy.deepcopy(base)
        no_rev["opportunityEvidence"].pop("sourceRevisionId")
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                no_rev, "ast", cutoff=CUTOFF)[1],
            "opportunity_missing_source_revision_id")
        no_hash = copy.deepcopy(base)
        no_hash["opportunityEvidence"].pop("sourceRecordSha256")
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                no_hash, "ast", cutoff=CUTOFF)[1],
            "opportunity_missing_source_record_sha256")
        tampered = copy.deepcopy(base)
        tampered["opportunityEvidence"]["values"]["potentialAssists"] = 8
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                tampered, "ast", cutoff=CUTOFF)[1],
            "opportunity_denominator_content_digest_mismatch")
        # Late observed correction.
        late_rec = _record("ast", 7, observed_at="2026-10-03T12:00:00+00:00")
        late_out = _outcome("ast", 4, record=late_rec)
        late_out["opportunityAvailableAt"] = "2026-10-03T12:00:00+00:00"
        value, reason = mo.extract_verified_opportunity_exposure(
            late_out, "ast", cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "verified_opportunity_after_fit_cutoff")
        # Conflicting outer availability before observedAt.
        early = copy.deepcopy(base)
        early["opportunityAvailableAt"] = "2026-10-01T00:00:00+00:00"
        self.assertEqual(
            mo.extract_verified_opportunity_exposure(
                early, "ast", cutoff=CUTOFF)[1],
            "opportunity_availability_conflict")
        # Fixture record claiming real evidence conflict.
        conflict_marker = od.build_opportunity_record(
            {"potentialAssists": 7}, source_id="verified_provider_fixture",
            source_revision_id="rev-real-conflict", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count", evidence_kind="real",
            synthetic_only=True)
        value, reason = mo.extract_verified_opportunity_exposure(
            _outcome("ast", 4, record=conflict_marker), "ast",
            cutoff=CUTOFF)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_fixture_real_claim_conflict")

    def test_source_verifier_fail_closed_override_and_snapshot_conflict(self):
        real_rec = od.build_opportunity_record(
            {"potentialAssists": 7}, source_id="nba_stats_tracking",
            source_revision_id="rev-real-1", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count", evidence_kind="real")
        real_out = _outcome("ast", 4, record=real_rec)
        value, reason = mo.extract_verified_opportunity_exposure(
            real_out, "ast", cutoff=CUTOFF,
            require_independent_source=True)
        self.assertIsNone(value)
        self.assertEqual(reason, "opportunity_source_unverified")
        verifier = lambda binding: {
            "verified": True, "sourceId": binding["sourceId"],
            "sourceRevisionId": binding["sourceRevisionId"],
            "sourceRecordSha256": binding["sourceRecordSha256"],
            "contentSha256": binding["contentSha256"],
            "verificationId": "test-only-seam",
        }
        evidence = od.resolve_opportunity_stat_evidence(
            real_out, "ast", cutoff=CUTOFF, source_verifier=verifier,
            require_independent_source=True)
        self.assertTrue(evidence["eligible"])
        self.assertTrue(evidence["authoritativeSourceVerified"])
        self.assertEqual(evidence["exposure"], 7.0)
        mismatch = lambda binding: {
            "verified": True, "sourceId": "different_source",
            "sourceRevisionId": binding["sourceRevisionId"]}
        result = od.resolve_opportunity_stat_evidence(
            real_out, "ast", cutoff=CUTOFF, source_verifier=mismatch,
            require_independent_source=True)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["reason"],
                         "opportunity_source_verifier_binding_mismatch")
        # Fixture markers override verifier and are rejected for authoritative.
        fixture_out = _outcome("ast", 4, record=_record("ast", 7))
        result = od.resolve_opportunity_stat_evidence(
            fixture_out, "ast", cutoff=CUTOFF, source_verifier=verifier,
            allow_fixture=False, require_independent_source=True)
        self.assertFalse(result["eligible"])
        self.assertEqual(
            result["reason"],
            "opportunity_fixture_marker_in_authoritative_fit")
        result_diag = od.resolve_opportunity_stat_evidence(
            fixture_out, "ast", cutoff=CUTOFF, source_verifier=verifier,
            allow_fixture=True, require_independent_source=True)
        self.assertTrue(result_diag["eligible"])
        self.assertFalse(result_diag["authoritativeSourceVerified"])
        # Conflicting available snapshot/external revisions rejected.
        rec_rev2 = od.build_opportunity_record(
            {"potentialAssists": 8}, source_id="verified_provider_fixture",
            source_revision_id="rev2", observed_at=OBSERVED,
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        external = _outcome("ast", 4, record=rec_rev2)
        conflict = od.resolve_opportunity_stat_evidence(
            fixture_out, "ast",
            claims=[("external", external)], cutoff=CUTOFF,
            allow_fixture=True)
        self.assertFalse(conflict["eligible"])
        self.assertEqual(conflict["reason"],
                         "opportunity_source_revision_conflict")
        # Late snapshot correction ignored when earlier matching revision
        # available externally; late-only rejected.
        late_rec = od.build_opportunity_record(
            {"potentialAssists": 8}, source_id="verified_provider_fixture",
            source_revision_id="rev-late", observed_at="2026-10-03T12:00:00+00:00",
            game_id="G1", player_id="P1", target_date="2026-10-01",
            team_id="T1", units="game_count",
            evidence_kind="synthetic_fixture", synthetic_only=True,
            not_real_evidence=True, fixture_only=True, diagnostic_only=True)
        late_snapshot_out = _outcome("ast", 4, record=late_rec)
        late_snapshot_out["opportunityAvailableAt"] = \
            "2026-10-03T12:00:00+00:00"
        earlier_available = _outcome("ast", 4, record=_record("ast", 7))
        resolved = od.resolve_opportunity_stat_evidence(
            late_snapshot_out, "ast",
            claims=[("external", earlier_available)], cutoff=CUTOFF,
            allow_fixture=True)
        self.assertTrue(resolved["eligible"])
        self.assertEqual(resolved["exposure"], 7.0)
        self.assertEqual(resolved["lateClaimsIgnored"], 1)
        late_only = od.resolve_opportunity_stat_evidence(
            late_snapshot_out, "ast", cutoff=CUTOFF, allow_fixture=True)
        self.assertFalse(late_only["eligible"])
        self.assertEqual(late_only["reason"],
                         "verified_opportunity_after_fit_cutoff")

    def test_ledger_fit_metadata_roundtrip_and_no_fixture_authority(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        model, _fold = fit_fold_for_tests(
            fixture, 1, opportunity_min_rows=4)
        # Labelled diagnostic/synthetic fixture only; never authoritative.
        self.assertFalse(model.artifact_authoritative)
        self.assertTrue(model.synthetic_only)
        self.assertFalse(model.opportunity_authority)
        self.assertEqual(model.opportunity_evidence_kind,
                         "synthetic_fixture")
        ledger = model.fit_manifest.get("opportunityConsumedLedger")
        self.assertIsInstance(ledger, dict)
        self.assertEqual(
            ledger.get("ledgerSha256"), model.opportunity_ledger["ledgerSha256"])
        self.assertEqual(
            model.fit_manifest.get("opportunityConsumedLedgerSha256"),
            ledger["ledgerSha256"])
        self.assertTrue(ledger["entryCount"] > 0)
        self.assertFalse(
            ledger["authoritativeOpportunitySourceAvailableInRepository"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            entry = model.opportunity_metadata[stat]
            self.assertTrue(entry["available"], stat)
            self.assertEqual(entry["unit"], "game_count")
            self.assertEqual(entry["consumedLedgerSha256"],
                             ledger["ledgerSha256"])
            self.assertFalse(entry["opportunityAuthority"])
            self.assertTrue(entry["fixtureMarked"])
            stat_entries = [row for row in ledger["entries"]
                            if row["stat"] == stat]
            self.assertTrue(stat_entries)
            for row in stat_entries:
                self.assertEqual(row["unit"], "game_count")
                self.assertEqual(row["denominator"], od.DENOMINATOR_CONTRACTS[
                    stat]["canonicalDenominatorKey"])
                self.assertIn("sourceId", row)
                self.assertIn("sourceRevisionId", row)
                self.assertTrue(row["sourceRecordSha256"])
                self.assertTrue(row["contentSha256"])
                self.assertTrue(row["labelRevisionKnownFrom"])
                self.assertEqual(
                    row["labelRevisionKnownFrom"],
                    fixture["outcomes"][row["outcomeId"]]["revisionKnownFrom"])
                self.assertEqual(row["fitCutoff"],
                                 "2025-12-25T11:59:59.999999+00:00")
                self.assertEqual(row["observedAt"],
                                 row["effectiveAvailability"])
                self.assertEqual(row["entrySha256"],
                                 od.canonical_sha256({
                                     k: v for k, v in row.items()
                                     if k != "entrySha256"}))
        self.assertFalse(model.opportunity_metadata["tov"]["available"])
        self.assertEqual(model.opportunity_metadata["tov"]["denominator"],
                         "per_minute")
        case = next(c for c in fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        exposure = fixture["exposureFixtures"][case["caseId"]]
        out = model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        metadata = out["metadata"]
        self.assertTrue(metadata["predictedOpportunitiesGeneratedBeforeTargetOutcomes"])
        self.assertFalse(metadata["targetGameOpportunitiesUsedAsPredictors"])
        self.assertFalse(metadata["opportunityAuthority"])
        self.assertEqual(metadata["opportunityEvidenceKind"],
                         "synthetic_fixture")
        self.assertEqual(metadata["opportunityLedger"]["ledgerSha256"],
                         ledger["ledgerSha256"])
        self.assertTrue(metadata["opportunityForecastInputs"][
            "originKnownCaseFeatures"])
        self.assertFalse(metadata["opportunityForecastInputs"][
            "actualTargetStatsUsed"])
        self.assertFalse(metadata["opportunityForecastInputs"][
            "laterOpportunitiesUsed"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            stat_meta = metadata["perStat"][stat]
            if stat_meta["opportunity_used"]:
                self.assertEqual(stat_meta["unit"], "game_count")
                self.assertEqual(
                    stat_meta["denominatorContract"]["canonicalDenominatorKey"],
                    od.DENOMINATOR_CONTRACTS[stat]["canonicalDenominatorKey"])
                self.assertTrue(
                    stat_meta["predictedOpportunitiesOriginKnownOnly"])
                self.assertFalse(
                    stat_meta["targetGameOpportunitiesUsedAsPredictors"])
                self.assertEqual(stat_meta["opportunityLedgerSha256"],
                                 ledger["ledgerSha256"])
                self.assertTrue(stat_meta["denominatorModelUsed"])
                self.assertIn("gamma_25_",
                              stat_meta["denominatorDistribution"])
        # Target-game opportunity fields never affect predictions.
        altered = copy.deepcopy(case)
        altered["opportunityEvidence"] = _record("ast", 999)
        altered["opportunityVerified"] = True
        altered["opportunityAvailableAt"] = OBSERVED
        altered_out = model.predict_counts(
            altered, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        for stat in mo.STATS:
            np.testing.assert_array_equal(out["counts"][stat],
                                          altered_out["counts"][stat])
        # Artifact round-trip preserves ledger; tampering ledger rejected.
        with tempfile.TemporaryDirectory(prefix="c20-opportunity-art-") as tmp:
            artifact_dir = Path(tmp) / "fold_1"
            model.save_artifact(artifact_dir)
            loaded, manifest = mo.load_fold_artifact(artifact_dir)
            self.assertEqual(
                loaded.fit_manifest["opportunityConsumedLedger"]["ledgerSha256"],
                ledger["ledgerSha256"])
            self.assertEqual(loaded.opportunity_ledger_binding["ledgerSha256"],
                             ledger["ledgerSha256"])
            self.assertFalse(loaded.opportunity_authority)
            payload_path = artifact_dir / "payload.json"
            manifest_path = artifact_dir / "artifact_manifest.json"
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            art_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["fitManifest"]["opportunityConsumedLedger"][
                "entries"][0]["value"] = 12345
            payload_text = json.dumps(payload, ensure_ascii=False,
                                      sort_keys=True, separators=(",", ":"))
            payload_path.write_text(payload_text, encoding="utf-8")
            import hashlib
            art_manifest["files"]["payload.json"] = hashlib.sha256(
                payload_path.read_bytes()).hexdigest()
            unsigned = {k: v for k, v in art_manifest.items()
                        if k != "manifestSha256"}
            art_manifest["manifestSha256"] = mo.canonical_sha256(unsigned)
            manifest_path.write_text(
                json.dumps(art_manifest, ensure_ascii=False, sort_keys=True,
                           indent=2) + "\n", encoding="utf-8")
            with self.assertRaises((ValueError, mr.ConsumerEvidenceError)):
                mo.load_fold_artifact(artifact_dir)

    def test_independent_verifier_real_claim_fit_membership(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        modified_outcomes = copy.deepcopy(fixture["outcomes"])
        for outcome in modified_outcomes.values():
            record = outcome.get("opportunityEvidence")
            if not isinstance(record, dict):
                continue
            record.update({
                "evidenceKind": "real", "syntheticOnly": False,
                "notRealEvidence": False, "fixtureOnly": False,
                "diagnosticOnly": False, "contractFixtureOnly": False,
                "sourceId": "nba_stats_tracking",
                "sourceRevisionId": "tracking:"
                + record["sourceRevisionId"].split(":")[-1],
            })
            canonical_values = {}
            for stat in ("ast", "oreb", "dreb", "stl", "blk"):
                key = od.DENOMINATOR_CONTRACTS[stat][
                    "canonicalDenominatorKey"]
                if key in record["values"]:
                    canonical_values[key] = record["values"][key]
            record["sourceRecordSha256"] = od.canonical_sha256({
                "sourceId": record["sourceId"],
                "sourceRevisionId": record["sourceRevisionId"],
                "gameId": record["gameId"],
                "playerId": record["playerId"],
                "targetDate": record["targetDate"],
                "teamId": record.get("teamId"),
                "opponentTeamId": record.get("opponentTeamId"),
                "values": {key: od._canonical_number(value)
                           for key, value in canonical_values.items()},
            })
            record["contentSha256"] = od.compute_content_sha256(
                record, canonical_values=canonical_values,
                observed_at_iso=record["observedAt"])

        def verifier(binding):
            return {
                "verified": True,
                "sourceId": binding["sourceId"],
                "sourceRevisionId": binding["sourceRevisionId"],
                "sourceRecordSha256": binding["sourceRecordSha256"],
                "contentSha256": binding["contentSha256"],
                "verificationId": "c20-test-only-verifier-seam",
            }
        modified_fixture = dict(fixture)
        modified_fixture["outcomes"] = _real_shaped_outcome_copy(
            modified_outcomes, keep_opportunity=True)
        modified_fixture["exposureFixtures"] = _real_shaped_exposures_copy(
            fixture["exposureFixtures"])
        # C19b authoritative prediction requires the frozen feature-row digest
        # on cases; the shared synthetic builder omits it for diagnostic use.
        modified_fixture["cases"] = [
            dict(case, featureRowDigest=mo._c19b_case_feature_row_digest(case))
            for case in fixture["cases"]
        ]
        model, _fold = fit_fold_for_tests(
            modified_fixture, 1, opportunity_min_rows=4,
            extra_kwargs={"opportunity_source_verifier": verifier,
                          "synthetic_only": False,
                          "source_verifier": lambda binding, context=None: {
                              "verified": True,
                              "sourceId": "nba_stats_tracking"}})
        self.assertTrue(model.opportunity_authority)
        self.assertEqual(model.opportunity_evidence_kind, "verified_real")
        ledger = model.fit_manifest["opportunityConsumedLedger"]
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            entry = model.opportunity_metadata[stat]
            self.assertTrue(entry["available"], stat)
            self.assertTrue(entry["opportunityAuthority"], stat)
            self.assertTrue(entry["authoritativeSourceVerified"], stat)
            self.assertFalse(entry["fixtureMarked"], stat)
            by_stat = ledger["byStat"][stat]
            self.assertGreater(by_stat["authoritativeRows"], 0, stat)
            self.assertEqual(by_stat["fixtureRows"], 0, stat)
            self.assertIn("nba_stats_tracking", by_stat["sourceIds"])
        case = next(c for c in modified_fixture["cases"]
                    if "2026-01-01" <= c["targetDate"] <= "2026-01-28")
        exposure = modified_fixture["exposureFixtures"][case["caseId"]]
        out = model.predict_counts(
            case, exposure, seed=case["seed"],
            scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertTrue(out["metadata"]["opportunityAuthority"])
        self.assertEqual(out["metadata"]["opportunityLedger"]["ledgerSha256"],
                         ledger["ledgerSha256"])
        # Test-only verifier seam; this is not real evidence or activation.

    def test_strict_authoritative_fit_rejects_fixture_opportunity_evidence(self):
        fixture = mo.build_synthetic_fold_fixture(
            players_per_date=2, draw_count=8, include_opportunity=True)
        from .test_ml_counts_oof import fold_spec
        plan = mo.build_fold_plan(
            fixture["cases"], fixture["outcomes"],
            revision_store=fixture["revisionStore"],
            folds=[fold_spec(1)], scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            execution_timestamp=FIXED_TIMESTAMP)
        cutoff = plan["folds"][0]["staticFitCutoff"]
        snapshot = mo.resolve_training_label_snapshot(
            fixture["outcomes"], cutoff=cutoff,
            revision_store=fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        rows, _cases, summary = mo._select_training_rows(
            fixture["cases"],
            _real_shaped_outcome_copy(
                fixture["outcomes"], keep_opportunity=False),
            snapshot,
            cutoff=cutoff,
            feature_columns=mc.resolve_feature_columns(None),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            synthetic_only=False,
            opportunity_evidence=fixture["outcomes"])
        opportunity = summary["opportunity"]
        self.assertTrue(opportunity["tableAvailable"])
        self.assertFalse(opportunity["verifiedAvailable"])
        self.assertEqual(opportunity["reason"],
                         "opportunity_fixture_evidence_not_authoritative")
        self.assertEqual(opportunity["evidenceKind"], "unspecified")
        self.assertFalse(opportunity["opportunityAuthority"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            self.assertEqual(opportunity["eligibleRowsByStat"][stat], 0)
            self.assertTrue(opportunity["rejectedReasonsByStat"][stat].get(
                "opportunity_fixture_marker_in_authoritative_fit"))
            self.assertNotIn(stat, rows[0]["opportunity"])
        self.assertFalse(opportunity["perMinuteFallbackRetained"] is False)
        # A real-claim record without an independent source verifier is
        # rejected fail-closed too (current main has no authoritative source).
        modified_outcomes = copy.deepcopy(fixture["outcomes"])
        for outcome in modified_outcomes.values():
            record = outcome.get("opportunityEvidence")
            if isinstance(record, dict):
                record["evidenceKind"] = "real"
                record["syntheticOnly"] = False
                record["notRealEvidence"] = False
                record["fixtureOnly"] = False
                record["diagnosticOnly"] = False
                record["sourceId"] = "nba_stats_tracking"
                record["sourceRevisionId"] = (
                    "tracking-rev:" + record["sourceRevisionId"].split(":")[-1])
                # Recompute source hash/content under the changed identity.
                record["sourceRecordSha256"] = od.canonical_sha256({
                    "sourceId": record["sourceId"],
                    "sourceRevisionId": record["sourceRevisionId"],
                    "gameId": record["gameId"],
                    "playerId": record["playerId"],
                    "targetDate": record["targetDate"],
                    "teamId": record.get("teamId"),
                    "opponentTeamId": record.get("opponentTeamId"),
                    "values": {k: od._canonical_number(v)
                               for k, v in record["values"].items()},
                })
                canonical_values = {
                    od.DENOMINATOR_CONTRACTS[
                        stat]["canonicalDenominatorKey"]: record["values"][
                            od.DENOMINATOR_CONTRACTS[
                                stat]["canonicalDenominatorKey"]]
                    for stat in ("ast", "oreb", "dreb", "stl", "blk")
                    if od.DENOMINATOR_CONTRACTS[
                        stat]["canonicalDenominatorKey"] in record["values"]
                }
                record["contentSha256"] = od.compute_content_sha256(
                    record, canonical_values=canonical_values,
                    observed_at_iso=record["observedAt"])
        modified_outcomes = _real_shaped_outcome_copy(
            modified_outcomes, keep_opportunity=True)
        snapshot_real = mo.resolve_training_label_snapshot(
            modified_outcomes, cutoff=cutoff,
            revision_store=fixture["revisionStore"],
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True)
        _rows, _cases, summary_real = mo._select_training_rows(
            fixture["cases"], modified_outcomes, snapshot_real,
            cutoff=cutoff,
            feature_columns=mc.resolve_feature_columns(None),
            scoring_weights=mr.PRIMARY_WEIGHTS,
            require_authoritative=True,
            synthetic_only=False)
        opportunity_real = summary_real["opportunity"]
        self.assertFalse(opportunity_real["verifiedAvailable"])
        self.assertEqual(
            opportunity_real["reason"],
            "opportunity_source_unverified_no_authoritative_source")
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            self.assertTrue(opportunity_real["rejectedReasonsByStat"][stat].get(
                "opportunity_source_unverified"))

    def test_ml_counts_consumed_ledger_metadata_and_legacy_denominator(self):
        # ml_counts legacy path requires the same structured record/ledger.
        bare = _outcome("ast", 4)
        bare.pop("opportunityEvidence", None)
        self.assertIsNone(mc.outcome_opportunity_exposure(bare, "ast"))
        outcome = _outcome("ast", 4, record=_record("ast", 7))
        self.assertEqual(mc.outcome_opportunity_exposure(
            outcome, "ast", cutoff=CUTOFF), 7.0)
        real_rec = od.build_opportunity_record(
            {"potentialAssists": 7}, source_id="nba_stats_tracking",
            source_revision_id="rev-real-no-verifier",
            observed_at=OBSERVED, game_id="G1", player_id="P1",
            target_date="2026-10-01", team_id="T1",
            units="game_count", evidence_kind="real")
        self.assertIsNone(mc.outcome_opportunity_exposure(
            _outcome("ast", 4, record=real_rec), "ast", cutoff=CUTOFF,
            require_independent_source=True))
        # Direct ml_counts fit retains ledger and never claims real authority
        # for synthetic diagnostic records.
        from .test_ml_counts import fit_small, future_case, marginal_exposure, \
            synthetic_training_set
        cases, outcomes = synthetic_training_set(count=12, opportunity=True)
        model = fit_small(cases, outcomes)
        summary = model.opportunity_summary()
        self.assertTrue(summary["ast"]["available"])
        self.assertFalse(summary["ast"]["opportunityAuthority"])
        self.assertTrue(summary["ast"]["fixtureMarked"])
        self.assertEqual(summary["ast"]["unit"], "game_count")
        self.assertEqual(summary["ast"]["denominatorContract"][
            "canonicalDenominatorKey"], "potentialAssists")
        ledger = model.fit_manifest.get("opportunityConsumedLedger")
        self.assertIsInstance(ledger, dict)
        self.assertEqual(ledger["ledgerSha256"],
                         summary["ast"]["consumedLedgerSha256"])
        self.assertEqual(model.opportunity_ledger_binding["ledgerSha256"],
                         ledger["ledgerSha256"])
        case = future_case(cases[0])
        exposure = marginal_exposure(case, 40)
        out = model.predict_counts(case, exposure, seed=case["seed"])
        self.assertTrue(out["metadata"]["predictedOpportunitiesGeneratedBeforeTargetOutcomes"])
        self.assertFalse(out["metadata"]["opportunityAuthority"])
        self.assertEqual(out["metadata"]["opportunityLedger"]["ledgerSha256"],
                         ledger["ledgerSha256"])
        self.assertEqual(out["componentOutput"]["provenance"][
            "opportunityLedgerSha256"], ledger["ledgerSha256"])
        for stat in ("ast", "oreb", "dreb", "stl", "blk"):
            meta = out["metadata"]["perStat"][stat]
            if meta.get("opportunityUsed"):
                self.assertEqual(meta["unit"], "game_count")
                self.assertIn("gamma_25_", meta["denominatorDistribution"])


if __name__ == "__main__":
    unittest.main()
