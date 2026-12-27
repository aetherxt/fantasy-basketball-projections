"""Focused C23b tests for verified earlier OOF residual/dependence evidence.

All fixture rows are synthetic contract fixtures built in temp directories;
they are never real OOF evidence and never activate a candidate.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np

from . import ml_components as mc
from . import ml_components_a09d as a09d
from . import ml_counts_oof as mco
from . import ml_ensemble_evidence as ev
from . import ml_features as mf
from . import ml_replay as mr
from . import model as model_module
from . import replay_origin as replay


class ResidualEvidenceSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = mco.build_synthetic_fold_fixture(players_per_date=1)
        cls.outcomes = cls.fixture["outcomes"]
        cls.cases = cls.fixture["cases"]
        cls.cases_by_id = {str(c["caseId"]): c for c in cls.cases}
        cls.primary_weights = dict(mr.PRIMARY_WEIGHTS)
        cls.scoring_version = model_module.scoring_version(cls.primary_weights)
        cls.outcome_id = sorted(cls.outcomes)[0]
        cls.case = next(
            c for c in cls.cases
            if c.get("outcomeId") == cls.outcome_id
            and c.get("originLeadOffsetDays") == 1)
        cls.other_case = next(
            c for c in cls.cases
            if c.get("outcomeId") == cls.outcome_id
            and c.get("originLeadOffsetDays") == 3)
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
                "pts": [1, 2],
                "oreb": [1, 1],
                "dreb": [0, 1],
                "ast": [0, 1],
                "stl": [0, 0],
                "blk": [0, 0],
                "tov": [0, 1],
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

    def _real_outcome(self, outcome_id=None):
        outcome_id = outcome_id or self.outcome_id
        outcome = copy.deepcopy(self.outcomes[outcome_id])
        outcome.pop("gradingFinal", None)
        outcome["source"] = "recorded_appearance_revision"
        outcome["authoritative"] = True
        outcome["revisionId"] = f"revision:{outcome_id}"
        outcome["bodySha256"] = "d" * 64
        return outcome

    def _build(self, raws, outcomes=None, **kwargs):
        params = dict(
            current_block_id="fold_2",
            current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION,
        )
        params.update(kwargs)
        return a09d.build_earlier_oof_residual_rows(
            raws, self.cases_by_id,
            outcomes if outcomes is not None else self.outcomes, **params)

    def test_missing_timestamp_probe_no_real_residual_or_strict_claim(self):
        # Exact audit reproduction: missing known-time keys/minutesTarget with
        # finite [1,2] channel arrays and [20,30] minutes, fold 2 origin
        # 2025-12-20 12:00Z.
        outcome = copy.deepcopy(self.outcomes[self.outcome_id])
        for key in ("revisionKnownFrom", "knownFrom", "revisionAvailableAt",
                    "revisionProvenance", "minutesTarget"):
            outcome.pop(key, None)
        raw = self._raw(
            box={
                "pts": [1, 2], "oreb": [1, 2], "dreb": [1, 2],
                "ast": [1, 2], "stl": [1, 2], "blk": [1, 2],
                "tov": [1, 2],
            },
            minutes=[20, 30])
        # Minimal self-asserted entry (no artifact/fit binding).
        rows, identity = self._build(
            {self.case["caseId"]: raw}, outcomes={self.outcome_id: outcome})
        self.assertEqual(rows, [])
        self.assertFalse(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertFalse(identity["authoritative"])
        self.assertFalse(identity["strictEarlierClaimAllowed"])
        self.assertFalse(identity["authoritativeStrictEarlierClaim"])
        self.assertEqual(identity["rowCount"], 0)
        self.assertTrue(identity["diagnosticRows"])
        diagnostic = identity["diagnosticRows"][0]
        self.assertFalse(diagnostic["authoritative"])
        self.assertFalse(diagnostic["strictlyEarlierThanCurrentFoldOrigin"])
        self.assertTrue(diagnostic["excludedFromFit"])
        self.assertEqual(diagnostic["unavailableReason"],
                         "missing_actual_observation_timestamp")
        # Bound prediction with missing outcome timestamp remains excluded
        # from real rows and is explicitly non-authoritative diagnostic only.
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: outcome})
        self.assertEqual(rows2, [])
        self.assertFalse(identity2["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertFalse(identity2["authoritative"])
        self.assertEqual(identity2["diagnosticRows"][0]["unavailableReason"],
                         "missing_actual_observation_timestamp")
        self.assertIn("missing_actual_observation_timestamp",
                      identity2["excludedCounts"])

    def test_date_only_timestamp_excluded(self):
        outcome = self._real_outcome()
        outcome["revisionKnownFrom"] = "2025-10-27"
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: outcome})
        self.assertEqual(rows, [])
        self.assertFalse(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertIn("date_only_actual_observation_timestamp",
                      identity["excludedCounts"])
        self.assertTrue(any(
            row["unavailableReason"] ==
            "date_only_actual_observation_timestamp"
            for row in identity["diagnosticRows"]))
        missing = dict(outcome)
        missing["revisionKnownFrom"] = None
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: missing})
        self.assertEqual(rows2, [])
        self.assertIn("missing_actual_observation_timestamp",
                      identity2["excludedCounts"])

    def test_late_correction_uses_preserved_earlier_revision(self):
        late = self._real_outcome()
        late["revisionKnownFrom"] = "2026-06-01T00:00:00+00:00"
        earlier = self._real_outcome()
        earlier["revisionKnownFrom"] = "2025-10-28T00:00:00+00:00"
        earlier["revisionId"] = "revision:earlier"
        earlier["bodySha256"] = "e" * 64
        earlier["pts"] = 9
        earlier["boxScore"]["pts"] = 9
        earlier["boxScore"]["fgm"] = 4
        earlier["boxScore"]["fg3m"] = 1
        earlier["boxScore"]["ftm"] = 0
        store = {self.outcome_id: [late, earlier]}
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()}, outcomes={self.outcome_id: late},
            outcome_revision_store=store)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["actual"]["pts"], 9.0)
        self.assertEqual(row["revisionKnownFrom"], "2025-10-28T00:00:00+00:00")
        self.assertTrue(row["laterCorrectionExcluded"])
        self.assertTrue(row["preservesEarlierRevision"])
        self.assertTrue(row["outcomeRevisionResolvedFromStore"])
        self.assertEqual(row["outcomeRevisionId"], "revision:earlier")
        self.assertEqual(row["outcomeRevisionHash"], "e" * 64)
        # If the store has no eligible earlier revision, fail closed.
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()}, outcomes={self.outcome_id: late},
            outcome_revision_store={self.outcome_id: [late]})
        self.assertEqual(rows2, [])
        self.assertIn("actual_revision_not_known_before_fit_cutoff",
                      identity2["excludedCounts"])

    def test_missing_source_or_time_excluded(self):
        no_source = self._real_outcome()
        no_source.pop("source", None)
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: no_source})
        self.assertEqual(rows, [])
        self.assertIn("missing_outcome_source_provenance",
                      identity["excludedCounts"])
        no_time = self._real_outcome()
        no_time.pop("revisionKnownFrom", None)
        rows2, identity2 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: no_time})
        self.assertEqual(rows2, [])
        self.assertIn("missing_actual_observation_timestamp",
                      identity2["excludedCounts"])
        self.assertTrue(identity2["diagnosticRows"])
        # Invalid/corrupt actual box line.
        broken = self._real_outcome()
        broken["boxScore"]["pts"] = 999
        rows3, identity3 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: broken})
        self.assertEqual(rows3, [])
        self.assertIn("invalid_or_missing_actual_line", identity3["excludedCounts"])

    def test_wrong_case_target_fold_identity_excluded(self):
        cases = [
            ("case_identity_mismatch", {self.case["caseId"]: self._raw(
                caseId="other-case")}),
            ("target_identity_mismatch", {self.case["caseId"]: self._raw(
                targetDate="2025-10-28")}),
            ("case_identity_mismatch", {self.case["caseId"]: self._raw(
                gameId="wrong-game")}),
            ("current_or_later_fold_excluded", {self.case["caseId"]: self._raw(
                fold=2)}),
            ("outcome_identity_mismatch", {self.case["caseId"]: self._raw(
                outcomeId="wrong-outcome")}),
        ]
        for reason, raws in cases:
            rows, identity = self._build(raws)
            self.assertEqual(rows, [], reason)
            self.assertIn(reason, identity["excludedCounts"])
        # Wrong canonical fold on the case record.
        case_bad = copy.deepcopy(self.case)
        case_bad["fold"] = 2
        cases_bad = dict(self.cases_by_id)
        cases_bad[self.case["caseId"]] = case_bad
        rows, identity = a09d.build_earlier_oof_residual_rows(
            {self.case["caseId"]: self._raw()}, cases_bad, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION)
        self.assertEqual(rows, [])
        self.assertIn("wrong_fold_identity", identity["excludedCounts"])

    def test_duplicate_outcome_deterministic_single_row(self):
        raws = {
            self.case["caseId"]: self._raw(self.case),
            self.other_case["caseId"]: self._raw(self.other_case),
        }
        rows, identity = self._build(raws)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sourceCaseId"], self.case["caseId"])
        self.assertEqual(identity["duplicateOutcomeCandidates"], 1)
        self.assertGreater(
            identity["duplicateOutcomeCounts"].get(
                "duplicate_outcome_candidates", 0), 0)
        # Reverse insertion order yields the same deterministic selection.
        rows_rev, identity_rev = self._build(dict(reversed(list(raws.items()))))
        self.assertEqual(len(rows_rev), 1)
        self.assertEqual(rows_rev[0]["sourceCaseId"], rows[0]["sourceCaseId"])
        self.assertEqual(rows_rev[0]["rawPredictionDigest"],
                         rows[0]["rawPredictionDigest"])

    def test_invalid_distribution_arrays_rejected(self):
        base = self._raw()
        variants = [
            {**base, "box": {**base["box"], "pts": [1]}},
            {**base, "minutes": [20]},
            {**base, "box": {**base["box"], "ast": [0, float("nan")]}},
            {**base, "box": {**base["box"], "stl": [0, -1]}},
            {**base, "box": {**base["box"], "blk": [0, 1.5]}},
            {**base, "box": {**base["box"], "reb": [9, 9]}},
            {**base, "box": {k: v for k, v in base["box"].items()
                             if k != "tov"}},
            {**base, "minutes": [20, float("inf")]},
            {**base, "box": {**base["box"], "tov": [0, 2**60]}},
        ]
        for index, raw in enumerate(variants):
            rows, identity = self._build({self.case["caseId"]: raw})
            self.assertEqual(rows, [], f"variant {index}")
            self.assertIn("invalid_prediction_distribution",
                          identity["excludedCounts"], f"variant {index}")

    def test_current_evaluated_block_overlap_excluded(self):
        for membership, reason in (
                ({"outcomeIds": [self.outcome_id]},
                 "evaluated_block_outcome_overlap"),
                ({"caseIds": [self.case["caseId"]]},
                 "evaluated_block_case_overlap"),
                ({"targetDates": [self.case["targetDate"]]},
                 "target_overlap_with_evaluated_block"),
                ({"validationStart": "2025-10-01",
                  "validationEnd": "2025-11-01"},
                 "target_overlap_with_evaluated_block")):
            rows, identity = self._build(
                {self.case["caseId"]: self._raw()},
                current_block_membership=membership)
            self.assertEqual(rows, [])
            self.assertIn(reason, identity["excludedCounts"])
        # Membership scope mismatch.
        case_other_league = copy.deepcopy(self.case)
        case_other_league["league"] = "other-league"
        cases_scope = dict(self.cases_by_id)
        cases_scope[self.case["caseId"]] = case_other_league
        rows, identity = a09d.build_earlier_oof_residual_rows(
            {self.case["caseId"]: self._raw(self.case)},
            cases_scope, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION,
            league_id="expected-league")
        self.assertEqual(rows, [])
        self.assertIn("scope_mismatch", identity["excludedCounts"])
        # Invalid case weight.
        rows, identity = self._build(
            {self.case["caseId"]: self._raw(caseWeight=0)})
        self.assertEqual(rows, [])
        self.assertIn("invalid_case_weight", identity["excludedCounts"])

    def test_fixture_marker_non_authoritative_and_real_authoritative(self):
        # Synthetic fixture outcome marker cannot become authoritative.
        rows, identity = self._build({self.case["caseId"]: self._raw()})
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["authoritative"])
        self.assertTrue(rows[0]["fixtureMarker"])
        self.assertTrue(rows[0]["syntheticOnly"])
        self.assertTrue(rows[0]["notRealEvidence"])
        self.assertFalse(identity["authoritative"])
        self.assertTrue(identity["fixtureMarker"])
        self.assertTrue(identity["syntheticOnly"])
        # Real/authoritative mode rejects fixture-marked rows.
        rows_fixture_auth, ident_auth = self._build(
            {self.case["caseId"]: self._raw()}, require_authoritative=True)
        self.assertEqual(rows_fixture_auth, [])
        self.assertIn("fixture_marked_residual_evidence_not_authoritative",
                      ident_auth["excludedCounts"])
        # Genuine-structure contract row (synthetic fixture values but no
        # fixture marker) can be authoritative only when explicitly requested.
        real_outcome = self._real_outcome()
        rows_real, ident_real = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(len(rows_real), 1)
        row = rows_real[0]
        self.assertTrue(row["authoritative"])
        self.assertFalse(row["fixtureMarker"])
        self.assertEqual(row["evidenceKind"], a09d.REAL_EVIDENCE_KIND)
        self.assertTrue(ident_real["authoritative"])
        self.assertTrue(ident_real["allRowsAuthoritative"])
        self.assertFalse(ident_real["syntheticOnly"])
        self.assertEqual(
            ident_real["predictionPackageAuthoritative"], False)
        # Manifest/raw marker conflict is rejected.
        rows_marker, ident_marker = self._build(
            {self.case["caseId"]: self._raw(syntheticOnly=True)},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(rows_marker, [])
        self.assertIn("fixture_marked_residual_evidence_not_authoritative",
                      ident_marker["excludedCounts"])

    def test_prediction_package_binding_and_tamper(self):
        real_outcome = self._real_outcome()
        raw = self._raw()
        package = a09d.build_earlier_oof_prediction_package(
            {self.case["caseId"]: raw}, self.cases_by_id,
            evidence_kind=a09d.REAL_EVIDENCE_KIND, synthetic_only=False,
            not_real_evidence=False,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION)
        self.assertTrue(package["manifest"]["manifestSha256"])
        self.assertEqual(package["manifest"]["entryCount"], 1)
        rows, identity = self._build(
            package["predictions"],
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True,
            prediction_package_manifest=package["manifest"])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["authoritative"])
        self.assertEqual(rows[0]["predictionPackageSha256"],
                         package["manifest"]["manifestSha256"])
        self.assertEqual(rows[0]["rawPredictionDigest"],
                         package["manifest"]["entries"][0]["rawPredictionDigest"])
        # Tampered package manifest hash excludes all rows.
        tampered = copy.deepcopy(package["manifest"])
        tampered["entries"][0]["targetDate"] = "2099-01-01"
        rows_tamper, ident_tamper = self._build(
            package["predictions"],
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True,
            prediction_package_manifest=tampered)
        self.assertEqual(rows_tamper, [])
        self.assertIn("prediction_package_manifest_tamper",
                      ident_tamper["excludedCounts"])
        # Digest mismatch in a bound prediction.
        raw_bad = copy.deepcopy(package["predictions"][self.case["caseId"]])
        raw_bad["predictionBinding"]["rawPredictionDigest"] = "0" * 64
        rows_digest, ident_digest = self._build(
            {self.case["caseId"]: raw_bad},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(rows_digest, [])
        self.assertIn("prediction_digest_mismatch",
                      ident_digest["excludedCounts"])
        # Unrecognized fallback rows are never admitted.
        rows_fb, ident_fb = self._build(
            {self.case["caseId"]: self._raw(status="fallback")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows_fb, [])
        self.assertIn("recognized_fallback_prediction_excluded",
                      ident_fb["excludedCounts"])
        rows_fb2, ident_fb2 = self._build(
            {self.case["caseId"]: self._raw(fallback=True)},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows_fb2, [])
        self.assertIn("unrecognized_fallback_prediction",
                      ident_fb2["excludedCounts"])

    def test_incompatible_identity_and_threshold_equality(self):
        real_outcome = self._real_outcome()
        # Scoring mismatch in raw and case record.
        rows, identity = self._build(
            {self.case["caseId"]: self._raw(scoringVersion="alternate")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows, [])
        self.assertIn("incompatible_scoring", identity["excludedCounts"])
        case_bad = copy.deepcopy(self.case)
        case_bad["scoringVersion"] = "alternate"
        cases_bad = dict(self.cases_by_id)
        cases_bad[self.case["caseId"]] = case_bad
        rows2, ident2 = a09d.build_earlier_oof_residual_rows(
            {self.case["caseId"]: self._raw()}, cases_bad, self.outcomes,
            current_block_id="fold_2", current_fold_number=2,
            current_earliest_origin=self.current_origin,
            current_fit_information_cutoff=self.current_cutoff,
            scoring_weights=self.primary_weights,
            scoring_version=self.scoring_version,
            feature_version=mf.FEATURE_VERSION,
            model_version=a09d.A09D_CANDIDATE_VERSION)
        self.assertEqual(rows2, [])
        self.assertIn("incompatible_scoring", ident2["excludedCounts"])
        # Feature and model digit mismatch.
        rows3, ident3 = self._build(
            {self.case["caseId"]: self._raw(featureVersion="other")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows3, [])
        self.assertIn("incompatible_feature_version", ident3["excludedCounts"])
        rows4, ident4 = self._build(
            {self.case["caseId"]: self._raw(modelVersion="other-model")},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows4, [])
        self.assertIn("incompatible_model_identity", ident4["excludedCounts"])
        # Shared C23a/C23b cutoff semantics: availability at the exact fit
        # cutoff boundary is included, but it must remain strictly before the
        # evaluated origin and origins equality is rejected.
        equal_cutoff = copy.deepcopy(real_outcome)
        equal_cutoff["revisionKnownFrom"] = self.current_cutoff
        rows5, ident5 = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: equal_cutoff})
        self.assertEqual(len(rows5), 1)
        self.assertEqual(rows5[0]["revisionKnownFrom"], self.current_cutoff)
        self.assertTrue(ident5["currentFitInformationCutoffInclusiveAtBoundary"])
        self.assertTrue(ident5["allRowsStrictlyEarlierThanCurrentOrigin"])
        equal_origin = copy.deepcopy(real_outcome)
        equal_origin["revisionKnownFrom"] = self.current_origin
        rows5b, ident5b = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: equal_origin})
        self.assertEqual(rows5b, [])
        self.assertIn("actual_not_known_before_current_fold_origin",
                      ident5b["excludedCounts"])
        # An explicit current fit cutoff equal to the evaluated origin is
        # rejected (cutoff must be strictly earlier than every origin).
        rows5c, ident5c = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            current_fit_information_cutoff=self.current_origin)
        self.assertEqual(rows5c, [])
        self.assertIn("current_fit_cutoff_not_strictly_before_current_origin",
                      ident5c["excludedCounts"])
        # Fit evidence cutoff/max input equal to prediction origin excluded.
        raw_fit_equal = self._raw()
        for evidence in raw_fit_equal["cutoffValidation"]["headEvidence"].values():
            evidence["fitInformationCutoff"] = self.case["origin"]
        rows6, ident6 = self._build(
            {self.case["caseId"]: raw_fit_equal},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows6, [])
        self.assertIn("fit_evidence_not_before_prediction_origin",
                      ident6["excludedCounts"])

    def test_legitimate_earlier_known_structure_and_saved_forecast(self):
        real_outcome = self._real_outcome()
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        for field in (
                "predictionArtifactId", "producerFitId",
                "producerArtifactManifestSha256", "rawPredictionDigest",
                "producerDistributionSha256", "canonicalCaseManifestSha256",
                "outcomeRevisionId", "outcomeRevisionHash",
                "outcomeRevisionSource", "predictionKind"):
            self.assertTrue(row.get(field) or field == "canonicalCaseManifestSha256",
                            field)
        self.assertEqual(row["predictionKind"], "reconstructed_earlier_fold")
        self.assertEqual(row["revisionKnownFrom"],
                         real_outcome["revisionKnownFrom"])
        self.assertTrue(row["strictlyEarlierThanCurrentFoldOrigin"])
        self.assertTrue(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertTrue(identity["allRowsExactOutcomeObservationTimestamp"])
        self.assertTrue(identity["authoritativeStrictEarlierClaim"])
        self.assertEqual(identity["rowCount"], 1)
        self.assertEqual(identity["rowsSha256"],
                         a09d._canonical_sha256(rows))
        self.assertGreaterEqual(
            replay.parse_timestamp(identity["maxInputAvailability"]),
            replay.parse_timestamp(row["revisionKnownFrom"]))
        report = a09d.validate_dependence_residual_ledger(
            {"identity": identity, "rows": rows},
            require_authoritative=True, current_block_id="fold_2",
            current_fold=2,
            current_fit_information_cutoff=self.current_cutoff)
        self.assertTrue(report["valid"])
        self.assertEqual(report["rowCount"], 1)
        # Saved earlier forecast distinction (explicit pre-event saved time).
        raw_saved = self._raw(
            predictionKind="saved_forecast",
            savedAt="2025-10-26T11:00:00+00:00")
        rows_saved, identity_saved = self._build(
            {self.case["caseId"]: raw_saved},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        self.assertEqual(len(rows_saved), 1)
        self.assertEqual(rows_saved[0]["predictionKind"], "saved_forecast")
        self.assertEqual(rows_saved[0]["savedAt"],
                         "2025-10-26T11:00:00+00:00")
        raw_late_saved = self._raw(
            predictionKind="saved_forecast",
            savedAt="2025-10-28T11:00:00+00:00")
        rows_late, ident_late = self._build(
            {self.case["caseId"]: raw_late_saved},
            outcomes={self.outcome_id: real_outcome})
        self.assertEqual(rows_late, [])
        self.assertIn("saved_forecast_after_target",
                      ident_late["excludedCounts"])

    def test_ledger_validator_rejects_tamper_fixture_and_leakage(self):
        real_outcome = self._real_outcome()
        rows, identity = self._build(
            {self.case["caseId"]: self._raw()},
            outcomes={self.outcome_id: real_outcome},
            require_authoritative=True)
        entry = {"identity": identity, "rows": rows}
        # Tampered row hash.
        tampered_rows = copy.deepcopy(rows)
        tampered_rows[0]["revisionKnownFrom"] = "2025-10-29T00:00:00+00:00"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": identity, "rows": tampered_rows},
                require_authoritative=True)
        self.assertEqual(ctx.exception.code, "dependence_rows_tamper")
        # Recompute hash but row known after cutoff -> cutoff leakage.
        leak_known = "2025-12-19T12:00:00.000001+00:00"
        leak_rows = copy.deepcopy(rows)
        leak_rows[0]["revisionKnownFrom"] = leak_known
        leak_identity = copy.deepcopy(identity)
        leak_identity["rowsSha256"] = a09d._canonical_sha256(leak_rows)
        leak_identity["maxKnownTimestampUsed"] = leak_known
        leak_identity["maxInputAvailability"] = leak_known
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": leak_identity, "rows": leak_rows},
                require_authoritative=True)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Fixture ledger rejected for authoritative validation.
        fixture_rows, fixture_identity = self._build(
            {self.case["caseId"]: self._raw()})
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": fixture_identity, "rows": fixture_rows},
                require_authoritative=True)
        self.assertEqual(ctx.exception.code,
                         "fixture_residual_evidence_rejected")
        # Fixture marker with authoritative claim is a conflict.
        conflict_identity = copy.deepcopy(fixture_identity)
        conflict_identity["authoritative"] = True
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": conflict_identity, "rows": fixture_rows})
        self.assertEqual(ctx.exception.code,
                         "synthetic_real_evidence_conflict")
        # Diagnostic statement row in fit rows rejected.
        diag_entry = {"identity": copy.deepcopy(identity),
                      "rows": [dict(rows[0], recordType=(
                          "a09d_diagnostic_oof_residual_row"),
                          diagnosticOnly=True, authoritative=False)]}
        diag_entry["identity"]["rowsSha256"] = a09d._canonical_sha256(
            diag_entry["rows"])
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(diag_entry)
        self.assertEqual(ctx.exception.code, "diagnostic_residual_row_in_fit")
        # Overlap with evaluated block membership.
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                entry, require_authoritative=True,
                current_block_membership={"outcomeIds": [self.outcome_id]})
        self.assertEqual(ctx.exception.code, "dependence_target_overlap")
        # Unsupported future version rejected.
        bad_version = copy.deepcopy(identity)
        bad_version["ledgerVersion"] = "unknown-ledger-9"
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.validate_dependence_residual_ledger(
                {"identity": bad_version, "rows": rows})
        self.assertEqual(ctx.exception.code,
                         "unsupported_residual_ledger_version")

    def test_estimator_strict_timestamp_authority_and_clamp(self):
        def rows():
            base = replay.parse_timestamp("2026-11-01T12:00:00+00:00")
            result = []
            for index in range(40):
                day = (base + timedelta(days=index)).date().isoformat()
                result.append({
                    "outOfFold": True,
                    "targetDate": day,
                    "revisionKnownFrom": day + "T23:00:00+00:00",
                    "origin": (base + timedelta(days=index - 1)).isoformat(),
                    "minutes": 28.0,
                    "residualRates": {
                        channel: float((index % 5) - 2 + offset * 0.1)
                        for offset, channel in enumerate(mc.DEPENDENCE_CHANNELS)},
                    "authoritative": False,
                    "fixtureMarker": True,
                    "diagnosticOnly": True,
                    "strictlyEarlierThanCurrentFoldOrigin": True,
                })
            return result
        origin = "2026-12-20T12:00:00+00:00"
        target = "2026-12-21"
        base_rows = rows()
        corr, meta = mc.estimate_oof_residual_correlation(
            base_rows, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3)
        self.assertIsNotNone(corr)
        self.assertTrue(meta["available"])
        # Missing/date-only timestamps never fall back to target-date logic.
        missing = copy.deepcopy(base_rows)
        missing[0]["revisionKnownFrom"] = None
        missing[1]["revisionKnownFrom"] = missing[1]["targetDate"]
        _, meta_missing = mc.estimate_oof_residual_correlation(
            missing, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3)
        self.assertTrue(meta_missing["available"])
        self.assertEqual(meta_missing["rowCount"], 38)
        self.assertEqual(meta_missing["missingTimestampRows"], 2)
        # Authoritative fit excludes fixture/non-authoritative rows.
        corr_auth, meta_auth = mc.estimate_oof_residual_correlation(
            base_rows, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3, require_authoritative=True)
        self.assertIsNone(corr_auth)
        self.assertFalse(meta_auth["available"])
        self.assertEqual(meta_auth["rowCount"], 0)
        self.assertEqual(meta_auth["unauthorizedRows"], 40)
        # Huge finite residual rates are clamped safely.
        clamped = copy.deepcopy(base_rows)
        for index, row in enumerate(clamped):
            row["residualRates"] = {
                channel: (
                    (2_000_000.0 + index) if index % 2 == 0
                    else (-2_000_000.0 - index)
                    if channel == "pts" else float((index % 7) - 3) * 0.2 + 0.1)
                for channel in mc.DEPENDENCE_CHANNELS}
        corr_clamped, meta_clamped = mc.estimate_oof_residual_correlation(
            clamped, as_of_origin=origin, as_of_target_date=target,
            min_rows=30, seed=3)
        self.assertIsNotNone(corr_clamped)
        self.assertGreater(meta_clamped["clampedResidualValues"], 0)


class ResidualEvidenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="c23b-test-"))
        cls.bundle_root = cls._tmp / "synthetic_matched_bundle"
        cls.bundle_summary = a09d.build_synthetic_matched_head_bundle(
            cls.bundle_root, draw_count=4, minutes_draw_count=4,
            execution_timestamp="2026-12-22T13:27:41+00:00",
            generated_at_utc="2026-12-22T13:27:41+00:00",
            overwrite=True, fast=True, tuning_configs=((15, 40),),
            minimum_rows=1)
        cls.dataset = mf.read_feature_dataset(cls.bundle_root / "dataset")
        cls.corrected_manifest = json.loads(
            (cls.bundle_root / "corrected_manifest.json").read_text())
        cls.common_manifest = a09d.build_common_case_manifest(
            cls.dataset["cases"],
            corrected_manifest=cls.corrected_manifest,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc="2026-12-22T13:27:41+00:00", seed=20261220)
        cls.fold_bundle = a09d.load_a09d_fold_heads(
            cls.bundle_root / "minutes", cls.bundle_root / "shooting",
            cls.bundle_root / "counts", allow_synthetic_fixture=True,
            require_authoritative=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    @staticmethod
    def _cli_env():
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(key, "2")
        return env

    def test_composed_export_ledger_and_cli_diagnostic_mode(self):
        result = a09d.run_a09d_composition(
            self.dataset["cases"], self.dataset["outcomes"],
            fold_bundle=self.fold_bundle,
            common_manifest=self.common_manifest,
            blocks=["fold_1", "fold_2"],
            arm_ids=["independent_heads__combined",
                     "residual_dependence__oof_residual_rank__combined"],
            draw_count=4, auto_synthetic_comparator=True,
            allow_synthetic_fixture=True, min_oof_rows=4,
            min_donor_rows=12,
            generated_at_utc="2026-12-22T13:27:41+00:00",
            execution_timestamp="2026-12-22T13:27:41+00:00")
        fold2_prior = result["dependencePriorResidualRows"]["fold_2"]
        rows = fold2_prior["rows"]
        identity = fold2_prior["identity"]
        self.assertEqual(len(rows), 8)
        self.assertEqual(identity["rowCount"], 8)
        self.assertEqual(identity["rowsSha256"], a09d._canonical_sha256(rows))
        self.assertTrue(identity["fixtureMarker"])
        self.assertFalse(identity["authoritative"])
        self.assertTrue(identity["allRowsStrictlyEarlierThanCurrentOrigin"])
        self.assertEqual(identity["ledgerVersion"], a09d.RESIDUAL_LEDGER_VERSION)
        package = result["earlierOofPredictionPackage"]
        self.assertTrue(package["manifestSha256"])
        self.assertTrue(package["syntheticOnly"])
        self.assertFalse(package["authoritative"])
        # Every residual row is bound to the frozen package and exact source
        # artifact/fit/outcome revision identity.
        for row in rows:
            self.assertEqual(row["predictionPackageSha256"],
                             package["manifestSha256"])
            self.assertTrue(row["predictionArtifactId"])
            self.assertTrue(row["rawPredictionDigest"])
            self.assertTrue(row["producerFitId"])
            self.assertTrue(row["outcomeRevisionId"])
            self.assertTrue(row["outcomeRevisionHash"])
            self.assertIn("T", row["revisionKnownFrom"])
            self.assertEqual(row["predictionKind"],
                             "reconstructed_earlier_fold")
            self.assertFalse(row["authoritative"])
            self.assertTrue(row["fixtureMarker"])
            self.assertLessEqual(
                replay.parse_timestamp(row["revisionKnownFrom"]),
                replay.parse_timestamp(identity[
                    "currentFitInformationCutoffBoundary"]))
        export_dir = self._tmp / "export"
        exported = a09d.export_a09d_result(
            result, export_dir, outcomes=self.dataset["outcomes"],
            overwrite=True,
            generated_at_utc="2026-12-22T13:27:41+00:00")
        self.assertEqual(exported["arms"], sorted([
            "independent_heads__combined",
            "residual_dependence__oof_residual_rank__combined"]))
        report = a09d.verify_a09d_export(export_dir)
        self.assertTrue(report["valid"])
        self.assertTrue(report["checks"]["dependenceResidualEvidenceVerified"])
        self.assertEqual(report["residualLedgerVersion"],
                         a09d.RESIDUAL_LEDGER_VERSION)
        export_manifest = json.loads(
            (export_dir / "export_manifest.json").read_text())
        exported_ledger = export_manifest["dependencePriorResidualRows"]["fold_2"]
        self.assertEqual(exported_ledger["identity"]["rowsSha256"],
                         identity["rowsSha256"])
        self.assertEqual(exported_ledger["identity"]["ledgerVersion"],
                         a09d.RESIDUAL_LEDGER_VERSION)
        self.assertEqual(
            export_manifest["earlierOofPredictionPackage"]["manifestSha256"],
            package["manifestSha256"])
        # Same-source compare: independently materialize the exported
        # independent arm and recompute exact prediction digest/means and
        # residual rates from the same source draws and actual outcomes.
        independent = a09d.load_a09d_arm_export(
            export_dir, "independent_heads__combined",
            materialize_draws=True)
        independent_by_case = {
            str(record["caseId"]): record for record in independent["records"]}
        for row in rows:
            source = independent_by_case[row["sourceCaseId"]]
            self.assertEqual(source["status"], "usable")
            validated, error = a09d._validate_prediction_arrays({
                "box": source["boxScoreDraws"],
                "minutes": source["minutesDraws"],
                "distribution": source.get("distribution"),
            })
            self.assertIsNone(error)
            self.assertEqual(validated["rawPredictionDigest"],
                             row["rawPredictionDigest"])
            for channel in mc.DEPENDENCE_CHANNELS:
                self.assertAlmostEqual(
                    validated["predicted"][channel],
                    row["predicted"][channel], places=9)
                rate = (row["actual"][channel] - row["predicted"][channel]) / \
                    validated["meanMinutes"]
                self.assertAlmostEqual(rate, row["residualRates"][channel],
                                       places=9)
        arm_manifest = json.loads(
            (export_dir / "arms" /
             "residual_dependence__oof_residual_rank__combined" /
             "arm_manifest.json").read_text())
        self.assertEqual(
            arm_manifest["dependencePriorResidualRows"]["fold_2"]["identity"][
                "rowsSha256"], identity["rowsSha256"])
        self.assertEqual(
            arm_manifest["artifactIdentities"]["dependencePriorResidualRows"][
                "fold_2"]["rowsSha256"], identity["rowsSha256"])
        # Downstream ensemble validation consumes a supplied ledger and rejects
        # cutoff/fixture-claim tampering.
        package_doc = ev.build_synthetic_evidence_package(
            ensemble_kind="score_only")
        component_id = package_doc["componentIds"][0]
        bundle = package_doc["components"][component_id]
        bundle["dependencePriorResidualRows"] = {
            "fold_2": {"identity": identity, "rows": rows}}
        validated = ev.validate_ensemble_package(package_doc)
        self.assertTrue(validated.get("valid", True))
        bad_package = copy.deepcopy(package_doc)
        bad_bundle = bad_package["components"][component_id]
        bad_ledger = bad_bundle["dependencePriorResidualRows"]["fold_2"]
        bad_row = bad_ledger["rows"][0]
        bad_known_dt = replay.parse_timestamp(identity[
            "currentFitInformationCutoffBoundary"]) + timedelta(microseconds=1)
        bad_row["revisionKnownFrom"] = bad_known_dt.isoformat()
        bad_ledger["identity"]["rowsSha256"] = a09d._canonical_sha256(
            bad_ledger["rows"])
        with self.assertRaises(ev.EnsembleEvidenceError) as ctx:
            ev.validate_ensemble_package(bad_package)
        self.assertEqual(ctx.exception.code, "dependence_cutoff_leakage")
        # Normal CLI diagnostic mode: synthetic-only compose + verify and
        # blocker probe reporting no genuine earlier OOF evidence.
        cli_dir = self._tmp / "cli_export"
        cli_summary = self._tmp / "cli_summary.json"
        proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "a09d-compose",
             "--input", str(self.bundle_root / "dataset"),
             "--manifest", str(self.bundle_root / "corrected_manifest.json"),
             "--minutes-root", str(self.bundle_root / "minutes"),
             "--shooting-root", str(self.bundle_root / "shooting"),
             "--counts-root", str(self.bundle_root / "counts"),
             "--output-dir", str(cli_dir),
             "--blocks", "fold_1,fold_2",
             "--arms", "independent_heads__combined,residual_dependence__oof_residual_rank__combined",
             "--draw-count", "4", "--synthetic-fixture",
             "--min-oof-rows", "4",
             "--generated-at-utc", "2026-12-22T13:27:41+00:00",
             "--execution-timestamp", "2026-12-22T13:27:41+00:00",
             "--overwrite", "--output", str(cli_summary)],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._cli_env(), timeout=240)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(cli_summary.read_text())
        self.assertTrue(summary["verification"]["valid"])
        self.assertTrue(summary["verification"]["syntheticOnly"])
        self.assertFalse(summary["verification"]["authoritative"])
        cli_manifest = json.loads(
            (cli_dir / "export_manifest.json").read_text())
        self.assertEqual(cli_manifest["residualLedgerVersion"],
                         a09d.RESIDUAL_LEDGER_VERSION)
        self.assertEqual(
            cli_manifest["dependencePriorResidualRows"]["fold_2"]["identity"][
                "rowCount"], 8)
        blocker_proc = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml",
             "a09d-real-blockers",
             "--minutes-root", str(self.bundle_root / "minutes"),
             "--shooting-root", str(self.bundle_root / "shooting"),
             "--counts-root", str(self.bundle_root / "counts")],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True, text=True, env=self._cli_env(), timeout=120)
        self.assertEqual(blocker_proc.returncode, 0, blocker_proc.stderr)
        blocker_report = json.loads(blocker_proc.stdout)
        self.assertFalse(blocker_report["residualEvidenceAvailable"])
        self.assertFalse(blocker_report["activationAllowed"])
        self.assertTrue(blocker_report["residualEvidenceBlockers"])
        self.assertTrue(any(
            "earlier_oof" in item for item in blocker_report["blockers"]))


if __name__ == "__main__":
    unittest.main()
