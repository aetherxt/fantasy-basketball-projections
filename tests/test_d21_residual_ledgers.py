"""Focused D21 tests for residual-ledger verification and ensemble consumption.

All fixtures are synthetic contract-only data built in temporary directories;
they never represent real OOF evidence or activate a candidate.
"""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from . import ml_components as mc
from . import ml_components_a09d as a09d
from . import ml_counts_oof as mco
from . import ml_ensemble_evidence as ev
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module


class ResidualLedgerD21Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mco.build_synthetic_fold_fixture(players_per_date=1)
        cls.outcomes = cls.fixture["outcomes"]
        cls.cases = cls.fixture["cases"]
        cls.cases_by_id = {str(case["caseId"]): case for case in cls.cases}
        cls.primary_weights = dict(mr.PRIMARY_WEIGHTS)
        cls.scoring_version = model_module.scoring_version(
            cls.primary_weights)
        cls.outcome_id = sorted(cls.outcomes)[0]
        cls.case = next(
            case for case in cls.cases
            if case.get("outcomeId") == cls.outcome_id
            and case.get("originLeadOffsetDays") == 1)
        cls.current_origin = "2025-12-20T12:00:00+00:00"
        cls.current_cutoff = "2025-12-19T12:00:00+00:00"

    def _raw(self, case=None, outcome_id=None, box=None, minutes=None,
             **overrides):
        case = case or self.case
        outcome_id = outcome_id or self.outcome_id
        raw = {
            "armId": "independent_heads__combined",
            "caseId": case["caseId"],
            "outcomeId": outcome_id,
            "gameId": case.get("gameId"),
            "playerId": case.get("playerId"),
            "origin": case.get("origin"),
            "targetDate": case.get("targetDate"),
            "fold": 1,
            "outOfFold": True,
            "status": "usable",
            "scoringVersion": self.scoring_version,
            "featureVersion": mf.FEATURE_VERSION,
            "box": copy.deepcopy(box or {
                "pts": [1, 2], "oreb": [1, 1], "dreb": [0, 1],
                "ast": [0, 1], "stl": [0, 0], "blk": [0, 0], "tov": [0, 1],
            }),
            "minutes": list(minutes or [20, 30]),
            "artifactIdentities": {
                "candidateFitManifestSha256": "a" * 64,
                "headFitManifestSha256": {
                    kind: "b" * 64
                    for kind in ("minutes", "shooting", "counts")},
                "headArtifactManifestSha256": {
                    kind: "c" * 64
                    for kind in ("minutes", "shooting", "counts")},
            },
            "cutoffValidation": {
                "valid": True,
                "headEvidence": {
                    kind: {
                        "fitInformationCutoff": "2025-10-19T00:00:00+00:00",
                        "maxInputAvailability": "2025-10-18T12:00:00+00:00",
                        "cutoffStrictlyBeforeOrigin": True,
                        "evaluatedOutcomeDisjoint": True,
                    } for kind in ("minutes", "shooting", "counts")},
            },
        }
        raw.update(overrides)
        return raw

    def _real_outcome(self, outcome_id=None, *, league=None, known_from=None):
        outcome_id = outcome_id or self.outcome_id
        outcome = copy.deepcopy(self.outcomes[outcome_id])
        outcome.pop("gradingFinal", None)
        outcome["source"] = "recorded_appearance_revision"
        outcome["authoritative"] = True
        outcome["revisionId"] = f"revision:{outcome_id}"
        outcome["bodySha256"] = "d" * 64
        if league not in (None, ""):
            outcome["league"] = league
        if known_from not in (None, ""):
            outcome["revisionKnownFrom"] = known_from
        return outcome

    def _build(self, raws, outcomes=None, *, cases_by_id=None, **kwargs):
        cases_by_id = cases_by_id or self.cases_by_id
        params = dict(
            current_block_id="fold_2",
            current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION,
            require_authoritative=True,
        )
        params.update(kwargs)
        return a09d.build_earlier_oof_residual_rows(
            raws, cases_by_id,
            outcomes if outcomes is not None else self.outcomes, **params)

    def _valid_ledger(self):
        outcome = self._real_outcome()
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: outcome})
        self.assertEqual(len(rows), 1)
        return {"identity": identity, "rows": rows}

    def _ledger_with_rows(self, identity, rows, **identity_updates):
        """Recompute consistency summaries so only the targeted check fails."""
        rows = copy.deepcopy(rows)
        ident = copy.deepcopy(identity)
        ident["rowsSha256"] = a09d._canonical_sha256(rows)
        ident["rowCount"] = len(rows)
        outcome_ids = sorted({
            str(row.get("outcomeId")) for row in rows
            if row.get("outcomeId") not in (None, "")})
        case_ids = sorted({
            str(row.get("sourceCaseId")) for row in rows
            if row.get("sourceCaseId") not in (None, "")})
        ident["outcomeIds"] = outcome_ids
        ident["outcomeIdsSha256"] = a09d._canonical_sha256(outcome_ids)
        ident["sourceCaseIds"] = case_ids
        ident["sourceCaseIdsSha256"] = a09d._canonical_sha256(case_ids)
        fold_counts = {}
        for row in rows:
            key = str(int(row.get("fold") or 0))
            fold_counts[key] = fold_counts.get(key, 0) + 1
        ident["sourceFoldCounts"] = fold_counts
        known_values = []
        input_values = []
        target_values = []
        for row in rows:
            if row.get("revisionKnownFrom"):
                known_values.append(a09d.replay.canonical_timestamp(
                    row["revisionKnownFrom"]))
            if row.get("maxInputAvailability"):
                input_values.append(a09d.replay.canonical_timestamp(
                    row["maxInputAvailability"]))
            if row.get("targetDate"):
                target_values.append(str(row["targetDate"])[:10])
        if known_values:
            ident["maxKnownTimestampUsed"] = max(
                known_values, key=a09d.replay.parse_timestamp)
            ident["maxOutcomeRevisionAvailability"] = ident[
                "maxKnownTimestampUsed"]
        if input_values:
            ident["maxInputAvailability"] = max(
                input_values, key=a09d.replay.parse_timestamp)
        if target_values:
            ident["maxTargetDateUsed"] = max(target_values)
        membership = ident.get("membership")
        if isinstance(membership, dict):
            membership["selectedOutcomeIds"] = outcome_ids
            membership["selectedOutcomeIdsSha256"] = a09d._canonical_sha256(
                outcome_ids)
            membership["selectedCaseIds"] = case_ids
            membership["selectedCaseIdsSha256"] = a09d._canonical_sha256(
                case_ids)
            membership["outcomeOverlapCount"] = 0
            membership["caseOverlapCount"] = 0
            membership["targetOverlapCount"] = 0
        ident.update(identity_updates)
        return {"identity": ident, "rows": rows}

    def _compact_summary(self, *, authoritative=True, **updates):
        identity = {
            "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
            "identityVersion": a09d.RESIDUAL_EVIDENCE_VERSION,
            "contractVersion": a09d.COMPOSER_EVIDENCE_CONTRACT_VERSION,
            "cutoffContractVersion": a09d.COMPOSER_CUTOFF_CONTRACT_VERSION,
            "blockId": "fold_2",
            "currentBlockId": "fold_2",
            "currentFold": 2,
            "earliestValidationOrigin": "2026-01-29T12:00:00Z",
            "currentFitInformationCutoff": "2026-01-28T23:59:59Z",
            "currentFitInformationCutoffBoundary": "2026-01-28T23:59:59+00:00",
            "currentFitInformationCutoffSource": (
                "explicit_current_block_fit_information_cutoff"),
            "currentFitInformationCutoffAuthoritative": True,
            "currentFitInformationCutoffInclusiveAtBoundary": True,
            "currentFitCutoffStrictlyBeforeCurrentOrigin": True,
            "currentFitCutoffError": None,
            "effectiveAvailabilityBoundary": "2026-01-28T23:59:59+00:00",
            "scoringVersion": self.scoring_version,
            "scoringWeightsSha256": a09d._canonical_sha256(
                a09d._json_safe({
                    str(k): float(v)
                    for k, v in self.primary_weights.items()})),
            "scoringIdentity": {
                "scoringVersion": self.scoring_version,
                "scoringWeightsSha256": a09d._canonical_sha256(
                    a09d._json_safe({
                        str(k): float(v)
                        for k, v in self.primary_weights.items()})),
            },
            "featureVersion": mf.FEATURE_VERSION,
            "modelVersion": a09d.A09D_CANDIDATE_VERSION,
            "leagueId": "fixture-league-primary",
            "season": "2026",
            "rowCount": 1,
            "rowsSha256": "e" * 64,
            "outcomeIds": ["outcome-compact-1"],
            "outcomeIdsSha256": a09d._canonical_sha256(
                ["outcome-compact-1"]),
            "sourceCaseIds": ["case-compact-1"],
            "sourceCaseIdsSha256": a09d._canonical_sha256(
                ["case-compact-1"]),
            "sourceFoldCounts": {"1": 1},
            "maxKnownTimestampUsed": "2026-01-20T12:00:00Z",
            "maxOutcomeRevisionAvailability": "2026-01-20T12:00:00Z",
            "maxInputAvailability": "2026-01-20T12:00:00Z",
            "maxTargetDateUsed": "2026-01-20",
            "allRowsStrictlyEarlierThanCurrentOrigin": True,
            "allRowsOutOfFold": True,
            "allRowsExactOutcomeObservationTimestamp": True,
            "authoritative": authoritative,
            "fixtureMarker": False,
            "syntheticOnly": False,
            "notRealEvidence": False,
            "evidenceKind": a09d.REAL_EVIDENCE_KIND,
            "membership": {
                "evaluatedBlockId": "fold_2",
                "evaluatedCaseIds": ["evaluated-case-1"],
                "evaluatedOutcomeIds": ["evaluated-outcome-1"],
                "evaluatedCaseIdsSha256": a09d._canonical_sha256(
                    ["evaluated-case-1"]),
                "evaluatedOutcomeIdsSha256": a09d._canonical_sha256(
                    ["evaluated-outcome-1"]),
                "selectedCaseIds": ["case-compact-1"],
                "selectedOutcomeIds": ["outcome-compact-1"],
                "selectedCaseIdsSha256": a09d._canonical_sha256(
                    ["case-compact-1"]),
                "selectedOutcomeIdsSha256": a09d._canonical_sha256(
                    ["outcome-compact-1"]),
                "caseOverlapCount": 0,
                "outcomeOverlapCount": 0,
                "targetOverlapCount": 0,
                "disjointFromEvaluatedBlock": True,
            },
        }
        identity.update(updates)
        return {"identity": identity}


class CompactLedgerD21Tests(ResidualLedgerD21Base):
    def test_compact_authoritative_summary_rejections_and_reporting(self):
        # Exact audit reproduction shape: rejected even though it lacks some
        # newer summary fields.
        exact = {
            "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
            "authoritative": True,
            "rowCount": 1,
            "currentFold": 2,
            "blockId": "fold_2",
            "currentFitInformationCutoff": "2026-01-28T23:59:59Z",
            "earliestValidationOrigin": "2026-01-29T12:00:00Z",
            "maxKnownTimestampUsed": "2026-02-02T00:00:00Z",
            "outcomeIds": ["overlap"],
            "currentFitCutoffStrictlyBeforeCurrentOrigin": True,
            "allRowsStrictlyEarlierThanCurrentOrigin": True,
            "allRowsOutOfFold": True,
        }
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": exact}, require_authoritative=True,
                current_block_id="fold_2", current_fold=2,
                current_block_membership={"outcomeIds": ["overlap"]})
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_summary_incomplete")
        # Complete summary: a Feb 2 observation claim against Jan 28 cutoff.
        late_known = self._compact_summary(
            maxKnownTimestampUsed="2026-02-02T00:00:00Z",
            maxOutcomeRevisionAvailability="2026-02-02T00:00:00Z")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_known, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Summary used-availability after cutoff is also leakage.
        late_input = self._compact_summary(
            maxInputAvailability="2026-01-29T00:00:00Z")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_input, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Summary observation at the earliest evaluated origin is rejected
        # (without a cutoff bound the exact earliest-origin check fires).
        at_origin = self._compact_summary(
            authoritative=False,
            maxKnownTimestampUsed="2026-01-29T12:00:00Z",
            maxOutcomeRevisionAvailability="2026-01-29T12:00:00Z",
            maxInputAvailability="2026-01-29T12:00:00Z")
        at_origin["identity"].pop("currentFitInformationCutoff", None)
        at_origin["identity"].pop(
            "currentFitInformationCutoffBoundary", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                at_origin, require_authoritative=False,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_origin_leakage")
        # With a normal cutoff earlier than the origin, a summary observation
        # at/after origin is caught as cutoff leakage first.
        at_origin_strict = self._compact_summary(
            maxKnownTimestampUsed="2026-01-29T12:00:00Z",
            maxOutcomeRevisionAvailability="2026-01-29T12:00:00Z",
            maxInputAvailability="2026-01-29T12:00:00Z")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                at_origin_strict, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Cutoff equal to earliest origin rejected.
        equal_cutoff = self._compact_summary(
            currentFitInformationCutoff="2026-01-29T12:00:00Z",
            currentFitInformationCutoffBoundary=(
                "2026-01-29T12:00:00+00:00"))
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                equal_cutoff, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(
            ctx.exception.code,
            "current_fit_cutoff_not_strictly_before_current_origin")
        # Target date at earliest origin date rejected.
        late_target = self._compact_summary(
            maxTargetDateUsed="2026-01-29")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_target, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_target_leakage")
        # Overlapping evaluated outcome rejected even for a row-less summary.
        overlap = self._compact_summary(
            outcomeIds=["evaluated-outcome-1"],
            outcomeIdsSha256=a09d._canonical_sha256(
                ["evaluated-outcome-1"]),
            membership={
                **self._compact_summary()["identity"]["membership"],
                "selectedOutcomeIds": ["evaluated-outcome-1"],
                "selectedOutcomeIdsSha256": a09d._canonical_sha256(
                    ["evaluated-outcome-1"]),
            })
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                overlap, require_authoritative=True,
                current_block_id="fold_2", current_fold=2,
                current_block_membership={
                    "outcomeIds": ["evaluated-outcome-1"]})
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # A clean row-less authoritative summary still cannot resolve rows.
        clean = self._compact_summary()
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                clean, require_authoritative=True,
                current_block_id="fold_2", current_fold=2,
                current_block_membership={
                    "outcomeIds": ["evaluated-outcome-1"],
                    "caseIds": ["evaluated-case-1"]})
        self.assertEqual(ctx.exception.code, "residual_ledger_rows_unresolved")
        # Even a non-authoritative request rejects an unbacked authoritative
        # nonempty compact claim.
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                clean, require_authoritative=False,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_rows_unresolved")
        # Compact non-authoritative reporting is allowed, but unperformed
        # checks are reported unavailable (None), never True.
        report_only = self._compact_summary(authoritative=False)
        report = a09d.validate_dependence_residual_ledger(
            report_only, require_authoritative=False,
            current_block_id="fold_2", current_fold=2,
            current_block_membership={
                "outcomeIds": ["evaluated-outcome-1"],
                "caseIds": ["evaluated-case-1"]})
        self.assertTrue(report["valid"])
        self.assertTrue(report["summaryOnly"])
        self.assertFalse(report["rowsPresent"])
        self.assertFalse(report["available"])
        self.assertFalse(report["authoritative"])
        for key in ("rowsHash", "rowCount", "rowFieldCompleteness",
                    "outOfFold", "exactObservationTimestamps",
                    "exactOriginAndFitAvailability", "producerFitIdentity",
                    "residualChannelsFinite", "residualRatesRecomputed",
                    "uniqueOutcomes", "fitEvidenceBeforePredictionOrigin"):
            self.assertIsNone(report["checks"][key], key)
            self.assertIn(key, report["unavailableChecks"])
        self.assertTrue(report["checks"]["summaryCutoffAndEarliestBounds"])
        self.assertTrue(report["checks"]["disjointEvaluatedBlock"])
        self.assertTrue(report["checks"]["scoringAndConfigIdentity"])

    def test_compact_canonical_source_and_resolver(self):
        ledger = self._valid_ledger()
        tmp = Path(tempfile.mkdtemp(prefix="d21-source-"))
        try:
            rows_path = tmp / "retained_residual_rows.json"
            rows_path.write_text(json.dumps({
                "rows": ledger["rows"]}, sort_keys=True), encoding="utf-8")
            compact = {
                "identity": copy.deepcopy(ledger["identity"]),
                "canonicalRowsSource": {
                    "kind": "json_file",
                    "path": str(rows_path),
                    "rowsSha256": ledger["identity"]["rowsSha256"],
                },
            }
            report = a09d.validate_dependence_residual_ledger(
                compact, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
            self.assertTrue(report["rowsPresent"])
            self.assertTrue(report["checks"]["rowsHash"])
            self.assertTrue(
                report["checks"]["rowsResolvedFromCanonicalSource"])
            self.assertEqual(report["rowsResolvedFrom"]["kind"], "json_file")
            self.assertEqual(report["rowsResolvedFrom"]["rowsSha256"],
                             ledger["identity"]["rowsSha256"])
            # Tampered source file cannot resolve authoritative rows.
            tampered = copy.deepcopy(ledger["rows"])
            tampered[0]["residualRates"]["pts"] += 1.0
            rows_path.write_text(json.dumps({
                "rows": tampered}, sort_keys=True), encoding="utf-8")
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    compact, require_authoritative=True,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_unresolved")
            # Caller-supplied exact-rows resolver seam works and fails closed.
            calls = []

            def resolver(source, identity=None, context=None):
                calls.append(source)
                return {"rows": ledger["rows"], "sourceId": "retained-1"}

            compact_resolver = {
                "identity": copy.deepcopy(ledger["identity"]),
                "canonicalRowsSource": {"kind": "retained_store",
                                        "sourceId": "retained-1"},
            }
            resolved = a09d.validate_dependence_residual_ledger(
                compact_resolver, require_authoritative=True,
                rows_resolver=resolver, current_block_id="fold_2",
                current_fold=2)
            self.assertTrue(calls)
            self.assertEqual(resolved["rowsResolvedFrom"]["kind"],
                             "rows_resolver")
            self.assertEqual(resolved["rowsResolvedFrom"]["sourceId"],
                             "retained-1")

            def refusing_resolver(source, identity=None, context=None):
                return {"available": False, "reason": "retained_source_missing"}

            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    compact_resolver, require_authoritative=True,
                    rows_resolver=refusing_resolver,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_unresolved")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class FullRowLedgerD21Tests(ResidualLedgerD21Base):
    def test_full_rows_missing_evidence_and_invalid_channels(self):
        ledger = self._valid_ledger()
        identity = ledger["identity"]
        row = ledger["rows"][0]
        # Each required field removal is rejected for an authoritative ledger.
        cases = [
            ("origin", [("origin", None), ("predictionOrigin", None)]),
            ("fitEvidenceMaxInputAvailability", None),
            ("residualRates", None),
            ("rawPredictionDigest", None),
            ("producerFitId", None),
            ("outcomeRevisionHash", None),
        ]
        for label, removals in cases:
            rows = [copy.deepcopy(row)]
            if removals is None:
                rows[0].pop(label, None)
            else:
                for key, _ in removals:
                    rows[0].pop(key, None)
            entry = self._ledger_with_rows(identity, rows)
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    entry, require_authoritative=True,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_row_incomplete", label)
        # Full rows without the recorded rows digest rejected strictly, and
        # non-strict validation reports rowsHash unavailable rather than true.
        no_digest_identity = copy.deepcopy(identity)
        no_digest_identity.pop("rowsSha256", None)
        no_digest_identity["authoritative"] = False
        no_digest = {"identity": no_digest_identity,
                     "rows": copy.deepcopy(ledger["rows"])}
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                no_digest, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_rows_digest_missing")
        nonstrict = a09d.validate_dependence_residual_ledger(
            no_digest, require_authoritative=False,
            current_block_id="fold_2", current_fold=2)
        self.assertIsNone(nonstrict["checks"]["rowsHash"])
        self.assertIn("rowsHash", nonstrict["unavailableChecks"])
        # Missing channel / nonfinite channel / recompute mismatch.
        missing_channel = [copy.deepcopy(row)]
        missing_channel[0]["residualRates"].pop("ast", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, missing_channel),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_channels_missing")
        nonfinite = [copy.deepcopy(row)]
        nonfinite[0]["residualRates"]["pts"] = float("nan")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, nonfinite),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_channels_nonfinite")
        mismatch = [copy.deepcopy(row)]
        mismatch[0]["residualRates"]["pts"] += 0.25
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, mismatch),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_rate_recompute_mismatch")

    def test_actual_used_availability_and_summary_checks(self):
        ledger = self._valid_ledger()
        identity = ledger["identity"]
        row = ledger["rows"][0]
        # Missing actual used maxInputAvailability rejected.
        rows = [copy.deepcopy(row)]
        rows[0].pop("maxInputAvailability", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, rows),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Row-level actual availability after the fit cutoff rejected even
        # when the identity summary keeps the valid earlier value.
        late_rows = [copy.deepcopy(row)]
        late_rows[0]["maxInputAvailability"] = (
            "2025-12-19T12:00:00.000001+00:00")
        late_entry = self._ledger_with_rows(
            identity, late_rows,
            maxInputAvailability=identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Row-level actual availability at/after the earliest evaluated
        # origin is rejected; with an earlier cutoff present the cutoff check
        # reports first, and with no cutoff bound the exact origin check fires.
        origin_rows = [copy.deepcopy(row)]
        origin_rows[0]["maxInputAvailability"] = self.current_origin
        origin_entry = self._ledger_with_rows(
            identity, origin_rows,
            maxInputAvailability=identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                origin_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        origin_identity = copy.deepcopy(identity)
        origin_identity["authoritative"] = False
        origin_identity.pop("currentFitInformationCutoff", None)
        origin_identity.pop("currentFitInformationCutoffBoundary", None)
        origin_no_cutoff = self._ledger_with_rows(
            origin_identity, origin_rows,
            maxInputAvailability=origin_identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                origin_no_cutoff, require_authoritative=False,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_origin_leakage")
        # Actual availability earlier than the retained observation/fit
        # evidence is rejected at the row level.
        early_rows = [copy.deepcopy(row)]
        early_rows[0]["maxInputAvailability"] = "2025-10-01T00:00:00+00:00"
        early_entry = self._ledger_with_rows(
            identity, early_rows,
            maxInputAvailability=identity["maxInputAvailability"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                early_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Missing per-head fit evidence timing mapping.
        no_fit = [copy.deepcopy(row)]
        no_fit[0].pop("fitEvidence", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, no_fit),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Consumed fit evidence flag and exact cutoff leakage.
        flagged = [copy.deepcopy(row)]
        flagged[0]["fitEvidence"]["counts"][
            "cutoffStrictlyBeforeOrigin"] = False
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, flagged),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_fit_evidence_leakage")
        leak_fit = [copy.deepcopy(row)]
        for head in leak_fit[0]["fitEvidence"].values():
            head["fitInformationCutoff"] = row["origin"]
        leak_fit[0]["fitEvidenceMaxInputAvailability"] = row["origin"]
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, leak_fit),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_fit_evidence_leakage")
        # Full-row identity summary cutoff bounds are re-verified.
        late_summary = self._ledger_with_rows(
            identity, [copy.deepcopy(row)],
            maxKnownTimestampUsed="2025-12-19T12:00:00.000001+00:00",
            maxOutcomeRevisionAvailability="2025-12-19T12:00:00.000001+00:00")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_summary, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Hash-consistent row summary disagreements are tamper.
        summary_overrides = (
            ("maxKnownTimestampUsed", {
                "maxKnownTimestampUsed": "2025-10-20T00:00:00+00:00",
                "maxOutcomeRevisionAvailability": "2025-10-20T00:00:00+00:00"}),
            ("maxTargetDateUsed", {"maxTargetDateUsed": "2025-10-20"}),
            ("sourceFoldCounts", {"sourceFoldCounts": {"1": 2}}),
            ("outcomeIds", {
                "outcomeIds": ["other-outcome"],
                "outcomeIdsSha256": a09d._canonical_sha256(
                    ["other-outcome"])}),
            ("sourceCaseIds", {
                "sourceCaseIds": ["other-case"],
                "sourceCaseIdsSha256": a09d._canonical_sha256(
                    ["other-case"])}),
        )
        for label, overrides in summary_overrides:
            entry = self._ledger_with_rows(
                identity, [copy.deepcopy(row)], **overrides)
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.validate_dependence_residual_ledger(
                    entry, require_authoritative=True,
                    current_block_id="fold_2", current_fold=2)
            self.assertEqual(ctx.exception.code, "dependence_rows_tamper",
                             label)

    def test_exact_boundaries_fit_scope_scoring_duplicates_hash_and_revisions(self):
        ledger = self._valid_ledger()
        identity = ledger["identity"]
        row = ledger["rows"][0]
        # Valid ledger passes strict validation and logs exact revisions.
        report = a09d.validate_dependence_residual_ledger(
            ledger, require_authoritative=True, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(report["valid"])
        self.assertEqual(report["uniqueOutcomeCount"], 1)
        self.assertEqual(report["duplicateOutcomeCount"], 0)
        self.assertTrue(report["outcomeRevisions"])
        revision = report["outcomeRevisions"][0]
        self.assertEqual(revision["outcomeRevisionId"],
                         row["outcomeRevisionId"])
        self.assertEqual(revision["outcomeRevisionHash"],
                         row["outcomeRevisionHash"])
        self.assertEqual(revision["outcomeRevisionSource"],
                         row["outcomeRevisionSource"])
        self.assertEqual(revision["revisionKnownFrom"],
                         row["revisionKnownFrom"])
        self.assertEqual(report["outcomeRevisionsSha256"],
                         a09d._canonical_sha256(report["outcomeRevisions"]))
        self.assertEqual(report["scoringIdentity"]["scoringVersion"],
                         self.scoring_version)
        self.assertEqual(report["scoringIdentity"]["featureVersion"],
                         mf.FEATURE_VERSION)
        self.assertEqual(report["scoringIdentity"]["leagueId"],
                         row["league"])
        self.assertTrue(report["checks"]["disjointEvaluatedBlock"])
        # Exact cutoff boundary (revisionKnownFrom == cutoff) accepted.
        boundary_outcome = self._real_outcome(known_from=self.current_cutoff)
        boundary_rows, boundary_identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: boundary_outcome})
        self.assertEqual(len(boundary_rows), 1)
        boundary_report = a09d.validate_dependence_residual_ledger(
            {"identity": boundary_identity, "rows": boundary_rows},
            require_authoritative=True, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(boundary_report["checks"]["rowsHash"])
        # One microsecond after cutoff rejected as cutoff leakage.
        late_rows = copy.deepcopy(ledger["rows"])
        late_rows[0]["revisionKnownFrom"] = (
            "2025-12-19T12:00:00.000001+00:00")
        late_entry = self._ledger_with_rows(
            identity, late_rows,
            maxKnownTimestampUsed=self.current_cutoff,
            maxOutcomeRevisionAvailability=self.current_cutoff,
            maxInputAvailability=self.current_cutoff)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                late_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Prediction origin at earliest evaluated origin rejected.
        origin_rows = copy.deepcopy(ledger["rows"])
        origin_rows[0]["origin"] = self.current_origin
        origin_rows[0]["predictionOrigin"] = self.current_origin
        origin_entry = self._ledger_with_rows(
            identity, origin_rows,
            maxKnownTimestampUsed=self.current_cutoff,
            maxOutcomeRevisionAvailability=self.current_cutoff,
            maxInputAvailability=self.current_cutoff,
            maxTargetDateUsed="2025-10-27")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                origin_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_origin_leakage")
        # Observation at earliest evaluated origin is caught as cutoff leakage
        # when a normal earlier cutoff is present.
        at_origin_rows = copy.deepcopy(ledger["rows"])
        at_origin_rows[0]["revisionKnownFrom"] = self.current_origin
        at_origin_entry = self._ledger_with_rows(
            identity, at_origin_rows,
            maxKnownTimestampUsed=self.current_cutoff,
            maxOutcomeRevisionAvailability=self.current_cutoff,
            maxInputAvailability=self.current_cutoff)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                at_origin_entry, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Cutoff equal to earliest origin rejected.
        equal_identity = copy.deepcopy(identity)
        equal_identity["currentFitInformationCutoff"] = self.current_origin
        equal_identity["currentFitInformationCutoffBoundary"] = (
            self.current_origin)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": equal_identity, "rows": ledger["rows"]},
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(
            ctx.exception.code,
            "current_fit_cutoff_not_strictly_before_current_origin")
        # Missing origin rejected even when rows hash refreshed.
        no_origin_rows = [copy.deepcopy(row)]
        no_origin_rows[0].pop("origin", None)
        no_origin_rows[0].pop("predictionOrigin", None)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, no_origin_rows),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_row_incomplete")
        # Fit availability disagreement / leakage.
        fit_mismatch = [copy.deepcopy(row)]
        fit_mismatch[0]["fitEvidenceMaxInputAvailability"] = (
            "2025-10-17T00:00:00+00:00")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, fit_mismatch),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_fit_mismatch")
        fit_leak = [copy.deepcopy(row)]
        for head in fit_leak[0]["fitEvidence"].values():
            head["fitInformationCutoff"] = row["origin"]
            head["maxInputAvailability"] = row["origin"]
        fit_leak[0]["fitEvidenceMaxInputAvailability"] = row["origin"]
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, fit_leak),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "dependence_fit_evidence_leakage")
        # Wrong fit: row block manifest / producer fit head set / expected
        # block manifest mismatch.
        wrong_fit = [copy.deepcopy(row)]
        wrong_fit[0]["currentBlockManifestSha256"] = "f" * 64
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_fit),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_fit_mismatch")
        wrong_head = [copy.deepcopy(row)]
        wrong_head[0]["producerFitManifestSha256"]["extra"] = "e" * 64
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_head),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_fit_mismatch")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2,
                current_block_manifest_sha256="0" * 64)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_manifest_mismatch")
        # Wrong scope and scoring/config identities.
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2, expected_league_id="other-league")
        self.assertEqual(ctx.exception.code, "residual_ledger_scope_mismatch")
        wrong_scope = [copy.deepcopy(row)]
        wrong_scope[0]["league"] = "other-league"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_scope),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_scope_mismatch")
        wrong_scoring = [copy.deepcopy(row)]
        wrong_scoring[0]["scoringVersion"] = "alternate-scoring"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_scoring),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2, expected_scoring_version="alternate")
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2,
                expected_scoring_weights=dict(mr.ALTERNATE_WEIGHTS))
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        wrong_feature = [copy.deepcopy(row)]
        wrong_feature[0]["featureVersion"] = "other-features"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, wrong_feature),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "residual_ledger_model_mismatch")
        # Duplicate outcomes rejected even after refreshing hashes/summaries.
        duplicate_rows = [copy.deepcopy(row), copy.deepcopy(row)]
        duplicate_rows[1]["sourceCaseId"] = "other-source-case"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                self._ledger_with_rows(identity, duplicate_rows),
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_duplicate_outcome")
        # Hash and count disagreement rejected.
        tampered_rows = copy.deepcopy(ledger["rows"])
        tampered_rows[0]["residualRates"]["pts"] += 1.0
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": identity, "rows": tampered_rows},
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        wrong_count = {"identity": copy.deepcopy(identity),
                       "rows": copy.deepcopy(ledger["rows"])}
        wrong_count["identity"]["rowCount"] = 2
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                wrong_count, require_authoritative=True,
                current_block_id="fold_2", current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        # Optional independent retained-outcome-revision verifier seam.
        verified = a09d.validate_dependence_residual_ledger(
            ledger, require_authoritative=True, current_block_id="fold_2",
            current_fold=2, outcome_revision_resolver=lambda info: True)
        self.assertTrue(
            verified["outcomeRevisionIndependentVerification"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                ledger, require_authoritative=True, current_block_id="fold_2",
                current_fold=2,
                outcome_revision_resolver=lambda info: {
                    "verified": False, "reason": "revision_missing"})
        self.assertEqual(
            ctx.exception.code, "residual_ledger_outcome_revision_mismatch")
        # Embedded membership summary conflict rejected.
        bad_membership = copy.deepcopy(identity)
        bad_membership["membership"]["disjointFromEvaluatedBlock"] = False
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": bad_membership, "rows": ledger["rows"]},
                require_authoritative=True, current_block_id="fold_2",
                current_fold=2)
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")

    def test_empty_unavailable_ledger_fallback_provenance(self):
        empty_identity = {
            "identityVersion": a09d.RESIDUAL_EVIDENCE_VERSION,
            "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
            "blockId": "fold_1",
            "currentFold": 1,
            "rowsSha256": a09d._canonical_sha256([]),
            "rowCount": 0,
            "authoritative": False,
            "fixtureMarker": False,
            "unavailableReason": "no_verified_earlier_oof_residual_rows",
        }
        entry = {"identity": empty_identity, "rows": []}
        report = a09d.validate_dependence_residual_ledger(
            entry, require_authoritative=True, current_block_id="fold_1",
            current_fold=1)
        self.assertTrue(report["valid"])
        self.assertTrue(report["emptyUnavailable"])
        self.assertFalse(report["available"])
        self.assertFalse(report["authoritative"])
        self.assertTrue(report["fallbackProvenance"][
            "independentReferenceRetained"])
        self.assertEqual(
            report["fallbackProvenance"]["reason"],
            "no_verified_earlier_oof_residual_rows")
        for key in ("rowsHash", "rowCount", "outOfFold",
                    "exactObservationTimestamps",
                    "fitEvidenceBeforePredictionOrigin",
                    "residualChannelsFinite", "uniqueOutcomes"):
            self.assertIsNone(report["checks"][key], key)
            self.assertIn(key, report["unavailableChecks"])
        claiming = copy.deepcopy(entry)
        claiming["identity"]["authoritative"] = True
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                claiming, require_authoritative=True,
                current_block_id="fold_1", current_fold=1)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_empty_authority_conflict")
        # Existing independent-reference fallback remains explicit in the
        # dependence estimator when no earlier residuals are available.
        correlation, metadata = mc.estimate_oof_residual_correlation(
            [], as_of_origin=self.current_origin,
            as_of_target_date="2025-10-27", min_rows=1)
        self.assertIsNone(correlation)
        self.assertFalse(metadata["available"])
        self.assertEqual(metadata["reason"],
                         "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
        self.assertEqual(metadata["rowCount"], 0)

    def test_genuine_empty_fallback_replay(self):
        # Builder with no eligible earlier rows produces a genuine empty
        # non-authoritative ledger that stays on the independent fallback.
        rows, identity = self._build({})
        self.assertEqual(rows, [])
        self.assertEqual(identity.get("rowCount"), 0)
        self.assertFalse(identity.get("authoritative"))
        self.assertEqual(identity.get("unavailableReason"),
                         "no_verified_earlier_oof_residual_rows")
        ledger = {"identity": identity, "rows": rows}
        report = a09d.validate_dependence_residual_ledger(
            ledger, require_authoritative=True, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(report["valid"])
        self.assertTrue(report["emptyUnavailable"])
        self.assertFalse(report["available"])
        self.assertFalse(report["authoritative"])
        provenance = report["fallbackProvenance"]
        self.assertTrue(provenance["independentReferenceRetained"])
        self.assertEqual(provenance["reason"],
                         "no_verified_earlier_oof_residual_rows")
        self.assertEqual(provenance["ledgerRowCount"], 0)
        for key in ("rowsHash", "rowCount", "rowFieldCompleteness",
                    "outOfFold", "exactObservationTimestamps",
                    "exactOriginAndFitAvailability", "producerFitIdentity",
                    "residualChannelsFinite", "residualRatesRecomputed",
                    "uniqueOutcomes", "fitEvidenceBeforePredictionOrigin"):
            self.assertIsNone(report["checks"][key], key)
            self.assertIn(key, report["unavailableChecks"])
        # Replay through the ensemble consumer: the genuine empty ledger is
        # accepted as fallback and carries its provenance without claiming
        # row-level checks.
        package = ev.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        component_id = package["componentIds"][0]
        package["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(ledger)}
        self.assertTrue(ev.validate_ensemble_package(package).get(
            "valid", True))
        result = ev._validate_dependence_ledgers(
            package, context="d21 empty fallback replay",
            require_authoritative=True,
            evaluated_membership={"outcomeIds": ["evaluated-outcome-1"],
                                  "caseIds": ["evaluated-case-1"],
                                  "targetDates": []},
            scoring_version=self.scoring_version,
            scoring_weights=self.primary_weights,
            feature_version=mf.FEATURE_VERSION)
        self.assertTrue(result["present"])
        entry = next(item for item in result["ledgers"]
                     if item.get("emptyUnavailable"))
        self.assertTrue(entry["emptyUnavailable"])
        self.assertTrue(entry["fallbackProvenance"][
            "independentReferenceRetained"])
        self.assertIn("rowsHash", entry["unavailableChecks"])
        self.assertIsNone(entry["checks"]["rowsHash"])
        # The estimator retains its existing independent-reference fallback.
        correlation, metadata = mc.estimate_oof_residual_correlation(
            rows, as_of_origin=self.current_origin,
            as_of_target_date="2025-10-27", min_rows=1)
        self.assertIsNone(correlation)
        self.assertFalse(metadata["available"])
        self.assertEqual(metadata["reason"],
                         "INSUFFICIENT_RESIDUAL_RANK_COVERAGE")
        self.assertEqual(metadata["rowCount"], 0)
        self.assertFalse(metadata["authoritative"])

    def _package_ledger(self, package):
        """Build a compatible producer fixture matching package context."""
        league = package.get("leagueId")
        cases = copy.deepcopy(self.cases)
        cases_by_id = {}
        for case in cases:
            case["league"] = league
            cases_by_id[str(case["caseId"])] = case
        outcome = self._real_outcome(league=league)
        raw = self._raw(case=self.case, league=league)
        rows, identity = self._build(
            {self.case["caseId"]: raw},
            outcomes={self.outcome_id: outcome},
            cases_by_id=cases_by_id,
            league_id=league)
        self.assertEqual(len(rows), 1)
        return {"identity": identity, "rows": rows}

    def test_ensemble_consumer_membership_scope_scoring_and_compact(self):
        package = ev.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        component_id = package["componentIds"][0]
        bundle = package["components"][component_id]
        evaluated_cases = [
            case for case in bundle["cases"]
            if str(case.get("fold")) not in ("1", "2", "3", "4")
            or str(case.get("split") or case.get("evaluationSplit"))
            in ("development", "confirmation", "untouched_holdout")]
        evaluated_outcome = evaluated_cases[0]["outcomeId"]
        evaluated_case = evaluated_cases[0]["caseId"]
        package_ledger = self._package_ledger(package)
        # Valid matching producer fixture is accepted downstream.
        valid_pkg = copy.deepcopy(package)
        valid_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(package_ledger)}
        validated = ev.validate_ensemble_package(valid_pkg)
        self.assertTrue(validated.get("valid", True))
        # Same valid ledger through durable canonical JSON source accepted.
        tmp = Path(tempfile.mkdtemp(prefix="d21-ens-"))
        try:
            source_path = tmp / "rows.json"
            source_path.write_text(json.dumps(
                {"rows": package_ledger["rows"]}, sort_keys=True),
                encoding="utf-8")
            compact_source = {
                "identity": copy.deepcopy(package_ledger["identity"]),
                "canonicalRowsSource": {
                    "kind": "json_file", "path": str(source_path),
                    "rowsSha256":
                        package_ledger["identity"]["rowsSha256"]},
            }
            from_source = copy.deepcopy(package)
            from_source["components"][component_id][
                "dependencePriorResidualRows"] = {"fold_2": compact_source}
            self.assertTrue(ev.validate_ensemble_package(
                from_source).get("valid", True))
            # Caller-supplied resolver seam through ensemble entry point.
            def resolver(source, identity=None, context=None):
                return {"rows": package_ledger["rows"]}
            resolver_pkg = copy.deepcopy(package)
            resolver_pkg["components"][component_id][
                "dependencePriorResidualRows"] = {
                    "fold_2": {
                        "identity": copy.deepcopy(
                            package_ledger["identity"]),
                        "canonicalRowsSource": {
                            "kind": "retained_store",
                            "sourceId": "store-1"},
                    }}
            self.assertTrue(ev.validate_ensemble_package(
                resolver_pkg, residual_rows_resolver=resolver).get(
                    "valid", True))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        # Compact authoritative summary claiming Feb 2 observation against the
        # Jan 28 cutoff and overlapping evaluated outcome is rejected.
        compact_entry = self._compact_summary(
            authoritative=True, leagueId=package["leagueId"],
            earliestValidationOrigin="2026-01-29T12:00:00Z",
            maxKnownTimestampUsed="2026-02-02T00:00:00Z",
            maxOutcomeRevisionAvailability="2026-02-02T00:00:00Z",
            outcomeIds=[evaluated_outcome],
            outcomeIdsSha256=a09d._canonical_sha256([evaluated_outcome]),
            sourceCaseIds=[evaluated_case],
            sourceCaseIdsSha256=a09d._canonical_sha256([evaluated_case]))
        compact_entry["identity"]["membership"]["selectedOutcomeIds"] = [
            evaluated_outcome]
        compact_entry["identity"]["membership"][
            "selectedOutcomeIdsSha256"] = a09d._canonical_sha256(
                [evaluated_outcome])
        compact_entry["identity"]["membership"]["selectedCaseIds"] = [
            evaluated_case]
        compact_entry["identity"]["membership"][
            "selectedCaseIdsSha256"] = a09d._canonical_sha256(
                [evaluated_case])
        compact_pkg = copy.deepcopy(package)
        compact_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(compact_entry)}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(compact_pkg)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Same compact summary with valid dates but evaluated overlap rejected.
        overlap_entry = copy.deepcopy(compact_entry)
        overlap_entry["identity"]["maxKnownTimestampUsed"] = (
            "2026-01-20T12:00:00Z")
        overlap_entry["identity"]["maxOutcomeRevisionAvailability"] = (
            "2026-01-20T12:00:00Z")
        overlap_entry["identity"]["maxInputAvailability"] = (
            "2026-01-20T12:00:00Z")
        overlap_pkg = copy.deepcopy(package)
        overlap_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": copy.deepcopy(overlap_entry)}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(overlap_pkg)
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # Outer require_authoritative also rejects the compact summary before
        # any non-ledger synthetic/weights checks.
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(
                overlap_pkg, require_authoritative=True)
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # Full-row negative variants rejected by the ensemble consumer.
        for label in ("origin", "fitEvidenceMaxInputAvailability",
                      "residualRates", "rawPredictionDigest"):
            rows = copy.deepcopy(package_ledger["rows"])
            rows[0].pop(label, None)
            if label == "origin":
                rows[0].pop("predictionOrigin", None)
            entry = self._ledger_with_rows(
                package_ledger["identity"], rows)
            bad_pkg = copy.deepcopy(package)
            bad_pkg["components"][component_id][
                "dependencePriorResidualRows"] = {"fold_2": entry}
            with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
                ev.validate_ensemble_package(bad_pkg)
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_row_incomplete", label)
        # Missing recorded rows digest rejected downstream.
        missing_digest = copy.deepcopy(package_ledger)
        missing_digest["identity"].pop("rowsSha256", None)
        digest_pkg = copy.deepcopy(package)
        digest_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {"fold_2": missing_digest}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(digest_pkg)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_rows_digest_missing")
        # Wrong scope / scoring / duplicate outcome / hash disagreement.
        wrong_scope_rows = copy.deepcopy(package_ledger["rows"])
        wrong_scope_rows[0]["league"] = "other-league"
        wrong_scope_entry = self._ledger_with_rows(
            package_ledger["identity"], wrong_scope_rows,
            leagueId="other-league")
        wrong_scope_pkg = copy.deepcopy(package)
        wrong_scope_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {"fold_2": wrong_scope_entry}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(wrong_scope_pkg)
        self.assertEqual(ctx.exception.code, "residual_ledger_scope_mismatch")
        wrong_scoring = copy.deepcopy(package_ledger["identity"])
        wrong_scoring["scoringVersion"] = "alternate-scoring"
        wrong_scoring_pkg = copy.deepcopy(package)
        wrong_scoring_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": {"identity": wrong_scoring,
                           "rows": copy.deepcopy(package_ledger["rows"])}}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(wrong_scoring_pkg)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_scoring_mismatch")
        duplicate_rows = [copy.deepcopy(package_ledger["rows"][0]),
                          copy.deepcopy(package_ledger["rows"][0])]
        duplicate_rows[1]["sourceCaseId"] = "other-source-case"
        duplicate_entry = self._ledger_with_rows(
            package_ledger["identity"], duplicate_rows)
        duplicate_pkg = copy.deepcopy(package)
        duplicate_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {"fold_2": duplicate_entry}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(duplicate_pkg)
        self.assertEqual(ctx.exception.code,
                         "residual_ledger_duplicate_outcome")
        tampered_rows = copy.deepcopy(package_ledger["rows"])
        tampered_rows[0]["residualRates"]["pts"] += 1.0
        tampered_pkg = copy.deepcopy(package)
        tampered_pkg["components"][component_id][
            "dependencePriorResidualRows"] = {
                "fold_2": {
                    "identity": copy.deepcopy(package_ledger["identity"]),
                    "rows": tampered_rows}}
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(tampered_pkg)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        # Compact non-authoritative report summary inside a record is allowed
        # only when a matching validated full ledger is present, and otherwise
        # reports checks unavailable rather than true.
        summary_report = a09d.validate_dependence_residual_ledger(
            self._compact_summary(authoritative=False),
            require_authoritative=False, current_block_id="fold_2",
            current_fold=2)
        self.assertTrue(summary_report["summaryOnly"])
        self.assertIsNone(summary_report["checks"]["rowsHash"])
        report_doc = {
            "dependence": {
                "ledger": {
                    "ledgerVersion": a09d.RESIDUAL_LEDGER_VERSION,
                    "rowsSha256": "e" * 64,
                    "rowCount": 1,
                    "maxInputAvailability": "2026-01-20T12:00:00Z",
                    "maxKnownTimestampUsed": "2026-01-20T12:00:00Z",
                    "currentFitInformationCutoff": "2026-01-28T23:59:59Z",
                    "currentFitInformationCutoffBoundary":
                        "2026-01-28T23:59:59+00:00",
                    "currentBlockManifestSha256": None,
                    "authoritative": False,
                    "fixtureMarker": False,
                    "evidenceKind": a09d.REAL_EVIDENCE_KIND,
                    "syntheticOnly": False,
                    "notRealEvidence": False,
                    "predictionPackageSha256": None,
                    "diagnosticRowCount": None,
                    "unavailableReason": None,
                }
            }
        }
        report_result = ev._validate_dependence_ledgers(
            report_doc, context="d21 report summary",
            require_authoritative=False,
            evaluated_membership={"outcomeIds": ["evaluated-outcome-1"],
                                  "caseIds": ["evaluated-case-1"],
                                  "targetDates": []},
            scoring_version=self.scoring_version,
            scoring_weights=self.primary_weights,
            feature_version=mf.FEATURE_VERSION)
        self.assertTrue(report_result["present"])
        self.assertEqual(report_result["validatedCount"], 1)
        self.assertTrue(report_result["ledgers"][0]["summaryOnly"])
        # A compact summary that disagrees with an included full ledger fails.
        mismatched = copy.deepcopy(valid_pkg)
        first_record = mismatched["components"][component_id]["cases"][0]
        first_record["dependence"] = {
            "ledger": {
                **{k: v for k, v in package_ledger["identity"].items()
                   if k in (
                       "ledgerVersion", "rowsSha256", "rowCount",
                       "maxInputAvailability", "maxKnownTimestampUsed",
                       "currentFitInformationCutoff",
                       "currentFitInformationCutoffBoundary",
                       "authoritative", "fixtureMarker", "evidenceKind",
                       "syntheticOnly", "notRealEvidence",
                       "predictionPackageSha256")},
                "rowCount": 99,
            }
        }
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(mismatched)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")

    def test_composer_export_rejects_tampered_ledger(self):
        cases = [
            {
                "caseId": "case-d21-a", "outcomeId": "out-d21-a",
                "gameId": "game-d21-a", "playerId": "player-d21-a",
                "origin": "2026-01-10T12:00:00+00:00",
                "targetDate": "2026-01-11", "league": "fixture-league-primary",
                "season": "2026",
            },
            {
                "caseId": "case-d21-b", "outcomeId": "out-d21-b",
                "gameId": "game-d21-b", "playerId": "player-d21-b",
                "origin": "2026-01-11T12:00:00+00:00",
                "targetDate": "2026-01-12", "league": "fixture-league-primary",
                "season": "2026",
            },
        ]
        blocks = [{
            "blockId": "fold_2", "fold": 2, "kind": "rolling_fold",
            "validationStart": "2026-01-01", "validationEnd": "2026-01-31",
        }]
        manifest = a09d.build_common_case_manifest(
            cases, blocks=blocks,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND,
            synthetic_only=True,
            generated_at_utc="2026-01-01T00:00:00+00:00")
        tmp = Path(tempfile.mkdtemp(prefix="d21-export-"))
        try:
            compact = self._compact_summary(
                authoritative=True, leagueId="fixture-league-primary",
                season="2026",
                currentFitInformationCutoff="2026-01-10T00:00:00+00:00",
                currentFitInformationCutoffBoundary=(
                    "2026-01-10T00:00:00+00:00"),
                earliestValidationOrigin="2026-01-11T12:00:00+00:00",
                maxKnownTimestampUsed="2026-01-09T12:00:00+00:00",
                maxOutcomeRevisionAvailability="2026-01-09T12:00:00+00:00",
                maxInputAvailability="2026-01-09T12:00:00+00:00",
                maxTargetDateUsed="2026-01-09")
            result = {
                "scoringConfigurations": a09d._normalize_scoring_configs(),
                "drawCount": 1,
                "generatedAtUtc": "2026-01-01T00:00:00+00:00",
                "commonCaseManifest": manifest,
                "commonCaseManifestSha256": manifest["manifestSha256"],
                "selectedCaseIds": [case["caseId"] for case in cases],
                "authoritative": True,
                "syntheticOnly": False,
                "dependencePriorResidualRows": {"fold_2": compact},
            }
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.export_a09d_result(
                    result, tmp / "export", outcomes={}, overwrite=True,
                    generated_at_utc="2026-01-01T00:00:00+00:00")
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_unresolved")
            # Full rows missing required evidence rejected at export too,
            # including when the outer report claims real evidence.
            ledger = self._valid_ledger()
            base_row = copy.deepcopy(ledger["rows"][0])
            base_row["league"] = "fixture-league-primary"
            base_row["season"] = "2026"
            base_identity = copy.deepcopy(ledger["identity"])
            base_identity["leagueId"] = "fixture-league-primary"
            base_identity["season"] = "2026"
            missing_cases = (
                ("origin", ("origin", "predictionOrigin")),
                ("fitEvidenceMaxInputAvailability", ()),
                ("residualRates", ()),
            )
            for index, (field, extra_pop) in enumerate(missing_cases):
                rows = [copy.deepcopy(base_row)]
                rows[0].pop(field, None)
                for extra in extra_pop:
                    rows[0].pop(extra, None)
                bad_full = self._ledger_with_rows(base_identity, rows)
                result["dependencePriorResidualRows"] = {"fold_2": bad_full}
                with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                    a09d.export_a09d_result(
                        result, tmp / f"export_missing_{index}", outcomes={},
                        overwrite=True,
                        generated_at_utc="2026-01-01T00:00:00+00:00")
                self.assertEqual(ctx.exception.code,
                                 "residual_ledger_row_incomplete", field)
            # Missing recorded rows digest rejected at export.
            no_digest_identity = copy.deepcopy(base_identity)
            no_digest_identity.pop("rowsSha256", None)
            result["dependencePriorResidualRows"] = {
                "fold_2": {"identity": no_digest_identity,
                           "rows": [copy.deepcopy(base_row)]}}
            with self.assertRaises(a09d.A09DEvidenceError) as ctx:
                a09d.export_a09d_result(
                    result, tmp / "export_no_digest", outcomes={},
                    overwrite=True,
                    generated_at_utc="2026-01-01T00:00:00+00:00")
            self.assertEqual(ctx.exception.code,
                             "residual_ledger_rows_digest_missing")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
