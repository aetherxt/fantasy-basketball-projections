"""A04a acceptance tests for the shared prediction fallback/coverage contract."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_components as mc
from . import ml_direct as md
from . import ml_ensemble as me
from . import ml_features as mf
from . import ml_forest as ff
from . import ml_prediction_contract as mpc
from . import ml_replay as mr
from . import model
from . import test_ml_components as tc
from . import test_ml_direct as td
from . import test_ml_ensemble as te
from . import test_ml_forest as tf
from . import test_ml_replay as tr

A03B_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "a03b"
A17A_FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "a17a"


# ---------------------------------------------------------------------------
# Shared test fixtures
def _identity(day, pid, game, *, split="reserved_diagnostic", origin=None,
              weight=1.0, override=False, strata=None):
    return tr.make_case(day, pid, game, split=split, origin=origin, weight=weight,
                        override=override, strata=strata)


def _load_a03b_fixture():
    signature = json.loads(
        (A03B_FIXTURE_DIR / "provider_signature.json").read_text(encoding="utf-8"))
    fixture = json.loads(
        (A03B_FIXTURE_DIR / "provider_fixture.json").read_text(encoding="utf-8"))
    return signature, fixture


class _A03bFixtureProvider:
    """Published A03b checkpoint-0 fixture stub provider (test adapter).

    Mirrors the published ``released-comparator-provider-1`` shape without
    depending on the A03b track merge: identity/capability attributes plus
    ``describe()``, ``source_fit_manifest()`` and ``predict(case, ...)``.
    """

    def __init__(self, *, score_only=False):
        signature, fixture = _load_a03b_fixture()
        self.signature = signature
        self.fixture = fixture
        provider = fixture["provider"]
        self.contractVersion = fixture["contractVersion"]
        self.interfaceVersion = self.contractVersion
        self.providerId = provider["providerId"]
        self.providerVersion = provider["providerVersion"]
        self.providerKind = "fixture_stub"
        self.authoritative = False
        self.productionEquivalent = False
        self.capabilities = dict(provider["capabilities"])
        self.originValidated = False
        self.score_only = bool(score_only)
        self.cases = fixture["cases"]
        self.calls = []

    def source_fit_manifest(self):
        return {
            "contractVersion": self.contractVersion,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "stub": True,
            "authoritative": False,
            "productionEquivalent": False,
            "fixtureSha256": self.signature["fixtureFileSha256"],
            "sourceFitManifest": copy.deepcopy(
                self.fixture["provider"].get("sourceFitManifest") or {}),
        }

    def describe(self):
        manifest = self.source_fit_manifest()
        return {
            "contractVersion": self.contractVersion,
            "providerId": self.providerId,
            "providerVersion": self.providerVersion,
            "providerKind": self.providerKind,
            "authoritative": False,
            "productionEquivalent": False,
            "stub": True,
            "capabilities": copy.deepcopy(self.capabilities),
            "fixtureSha256": self.signature["fixtureFileSha256"],
            "sourceFitManifestSha256": mpc._sha256_json(manifest),
            "note": "A03b checkpoint-0 fixture stub; non-production.",
        }

    def predict(self, case, draw_count=320, seed=None, scoring_weights=None,
                metadata=None):
        cid = str(case.get("caseId"))
        if cid not in self.cases:
            raise ValueError(f"fixture provider has no case: {cid!r}")
        record = copy.deepcopy(self.cases[cid])
        n = int(record.get("drawCount", int(draw_count)))
        if int(draw_count) != n:
            raise ValueError(
                f"fixture case drawCount mismatch: fixture {n} vs {int(draw_count)}")
        fixture_seed = record.get("seed")
        if seed is not None and fixture_seed is not None and \
                int(seed) != int(fixture_seed):
            raise ValueError("fixture case seed mismatch")
        record["seed"] = int(fixture_seed if fixture_seed is not None
                             else (seed or 0))
        weights = dict(scoring_weights or self.fixture["defaultScoringWeights"])
        requested_version = model.scoring_version(weights)
        source_version = record.get("scoringVersion")
        if record.get("boxScoreDraws") is not None and not self.score_only:
            lines = []
            for index in range(n):
                line = {field: int(record["boxScoreDraws"][field][index])
                        for field in model.COUNTS}
                if "min" in weights and record.get("minutesDraws") is not None:
                    line["min"] = float(record["minutesDraws"][index])
                lines.append(line)
            record["scoreDraws"] = [
                float(model.score(line, weights)) for line in lines]
            record["scoringVersion"] = requested_version
            record["scoringWeights"] = weights
        elif record.get("scoreDraws") is not None:
            if requested_version != source_version:
                raise ValueError(
                    "fixture score-only output cannot be rescored under "
                    "different scoring weights")
        if self.score_only:
            record["boxScoreDraws"] = None
            record["minutesDraws"] = None
        record["contractVersion"] = self.contractVersion
        record["featureVersion"] = case.get("featureVersion", mf.FEATURE_VERSION)
        record["providerId"] = self.providerId
        record["providerVersion"] = self.providerVersion
        record["providerKind"] = self.providerKind
        record["configuration"] = {
            "classification": "fixture_stub_non_production",
            "authoritative": False,
            "productionEquivalent": False,
            "verifiedProduction": False,
            "historicalReference": False,
            "diagnosticOnly": True,
            "reasons": ["FIXTURE_STUB_NOT_PRODUCTION"],
            "approximationLabels": ["FIXTURE_STUB_PROVIDER"],
            "modelVersion": record.get("modelVersion", "fixture-stub-1"),
            "scoringVersion": requested_version,
        }
        record.setdefault("flags", {})
        record.setdefault("provenance", {"source": "checkpoint0_fixture_record"})
        record.setdefault("sourceVersions", {"fixture": self.providerVersion})
        coverage = dict(record.get("coverage") or {})
        line_evidence = record.get("lineEvidence") or {}
        discipline = line_evidence.get("discipline")
        if (not record.get("overrideApplied")
                and record.get("flags", {}).get("disciplineRequiredByScoring")
                and isinstance(discipline, dict)
                and discipline.get("allVerified") is False):
            coverage["status"] = "fallback"
            coverage["reason"] = "DISCIPLINE_PARTIALLY_VERIFIED"
        record["coverage"] = coverage
        self.calls.append(cid)
        return record


def _fixture_case(role, *, split="fixture_a03b_eval"):
    _signature, fixture = _load_a03b_fixture()
    key = {
        "complete": "2027-01-11T12:00:00+00:00|2027-01-12|900002|0022700102",
        "partial_discipline": "2027-01-10T12:00:00+00:00|2027-01-11|900004|0022700101",
        "sparse_history": "2027-01-09T12:00:00+00:00|2027-01-10|900001|0022700100",
        "official_zero": "2027-01-14T12:00:00+00:00|2027-01-15|900005|0022700104",
        "unavailable": "fixture|2027-01-11T12:00:00+00:00|2027-01-12|999999|0022709999",
    }[role]
    case = copy.deepcopy(fixture["caseTemplates"][key])
    case["split"] = split
    # Integration feature contract is pit-ml-features-2; the shared A03b
    # synthetic fixture templates predate that version bump.
    case["featureVersion"] = mf.FEATURE_VERSION
    return case


def _fixture_outcome(case, *, line=None):
    outcome = tr.make_outcome(
        case["targetDate"], case["playerId"], case["gameId"],
        line=line or tr.fixed_box_line(pts=18, fgm=7, fga=14, fg3m=2, fg3a=5,
                                       ftm=2, fta=2, oreb=2, dreb=5, ast=4,
                                       stl=1, blk=1, tov=2, pf=2, tf=0, ff=0),
        league=case["league"])
    assert outcome["outcomeId"] == case["outcomeId"]
    return outcome


class _SegmentedCandidate:
    """Candidate whose per-player mode exercises every contract status."""

    candidateId = "segmented_candidate"
    candidateVersion = "test-1"
    outputKind = "score_only"
    training_cutoff = "2026-12-31"

    def __init__(self, modes, *, draw_value=10.0):
        self.modes = dict(modes)
        self.draw_value = float(draw_value)
        self.fit_calls = []
        self.predict_calls = []

    def fit(self, training_cases, training_outcomes, **kwargs):
        self.fit_calls.append([case["caseId"] for case in training_cases])
        return self

    def predict(self, case, draw_count=320, seed=0, scoring_weights=None):
        weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        scoring_version = model.scoring_version(weights)
        self.predict_calls.append(case["caseId"])
        mode = self.modes.get(case["playerId"], "usable")
        n = int(draw_count)
        base = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "fixture-league-primary",
            "scoringVersion": scoring_version,
            "featureVersion": case["featureVersion"],
            "origin": case["origin"], "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": self.outputKind,
            "forecastBasis": "segmented_direct",
            "coverage": {"status": "usable"},
            "trainingCutoff": "2026-12-31",
            "sourceVersions": {"candidate": self.candidateVersion},
            "seed": int(seed),
            "provenance": {
                "source": "segmented_candidate_source",
                "version": "segmented-1",
            },
        }
        if mode in ("fallback", "excluded", "unavailable"):
            if mode == "fallback":
                base["coverage"] = {"status": "fallback",
                                    "reason": "segmented_fallback"}
                base["forecastBasis"] = "segmented_fallback"
                base["scoreDraws"] = [self.draw_value] * n
            elif mode == "excluded":
                base["coverage"] = {"status": "excluded",
                                    "reason": "segmented_unavailable"}
                base["forecastBasis"] = "segmented_excluded"
            else:
                base["coverage"] = {"status": "unavailable",
                                    "reason": "segmented_unavailable"}
                base["forecastBasis"] = "segmented_unavailable"
                base.update(mpc.unavailable_output_fields(
                    "segmented_unavailable",
                    provenance=dict(base["provenance"]),
                    scoring_version=scoring_version, scoring_weights=weights))
            return base
        value = 0.0 if mode == "zero" else self.draw_value
        base["scoreDraws"] = [value] * n
        return base


class _BoxReleasedProvider:
    """Minimal released-provider-1 fixture returning coherent whole box lines."""

    isReleasedProvider = True
    interfaceVersion = mpc.RELEASED_PROVIDER_INTERFACE_VERSION
    providerId = "box_released_provider"
    providerVersion = "box-released-provider-1"
    originValidated = True
    source = "released_box_simulator"
    version = "released-box-simulator-1"

    def __init__(self, line=None, minutes=27.5):
        self.line = dict(line or tr.fixed_box_line(
            pts=15, fgm=6, fga=12, fg3m=1, fg3a=3, ftm=2, fta=2,
            oreb=1, dreb=4, ast=3, stl=1, blk=1, tov=2, pf=2, tf=0, ff=0))
        self.minutes = float(minutes)

    def predict_case(self, case, *, draw_count=320, seed=0,
                     scoring_weights=None, scoring_version=None):
        n = int(draw_count)
        return {
            "candidateId": self.providerId,
            "candidateVersion": self.providerVersion,
            "source": self.source,
            "version": self.version,
            "originValid": True,
            "scoringVersion": str(scoring_version) if scoring_version else None,
            "forecastBasis": "released_box_fixture",
            "boxScoreDraws": {
                field: [int(value)] * n for field, value in self.line.items()},
            "minutesDraws": [self.minutes] * n,
            "provenance": {
                "source": self.source, "version": self.version,
                "providerId": self.providerId,
                "providerVersion": self.providerVersion,
                "originValid": True,
            },
            "coverage": {"status": "usable", "reason": "released_box_fixture"},
        }


class _ScoreComponentCandidate:
    """Candidate adapter returning a prebuilt component dictionary."""

    candidateId = "score_component_candidate"
    candidateVersion = "test-1"

    def __init__(self, mode="excluded", *, output_kind="score_only",
                 box_provider=None):
        self.mode = mode
        self.output_kind = output_kind
        self.outputKind = output_kind
        self.box_provider = box_provider
        self.training_cutoff = "2027-01-05"

    def fit(self, training_cases, training_outcomes, **kwargs):
        return self

    def predict(self, case, draw_count=320, seed=0, scoring_weights=None):
        weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        n = int(draw_count)
        base = {
            "candidateId": self.candidateId,
            "candidateVersion": self.candidateVersion,
            "league": case.get("league") or "fixture-league-primary",
            "scoringVersion": model.scoring_version(weights),
            "featureVersion": case["featureVersion"],
            "origin": case["origin"], "gameId": case["gameId"],
            "playerId": case["playerId"],
            "outputKind": self.output_kind,
            "forecastBasis": "component_unavailable_fixture",
            "coverage": {"status": "excluded",
                         "reason": "component_candidate_unavailable"},
            "trainingCutoff": self.training_cutoff,
            "sourceVersions": {"candidate": self.candidateVersion},
            "seed": int(seed),
            "provenance": {"source": self.candidateId,
                           "version": self.candidateVersion},
        }
        if self.mode == "unavailable":
            base["coverage"] = {"status": "unavailable",
                                "reason": "component_candidate_unavailable"}
            base.update(mpc.unavailable_output_fields(
                "component_candidate_unavailable",
                provenance=dict(base["provenance"]),
                scoring_version=base["scoringVersion"],
                scoring_weights=weights))
        return base


class _EnsembleCandidate:
    """Wrap sample_ensemble_case behind the shared replay candidate API."""

    candidateId = "ensemble_replay_adapter"
    candidateVersion = me.ENSEMBLE_VERSION
    outputKind = "score_only"

    def __init__(self):
        self.training_cutoff = "2026-12-31"

    def fit(self, training_cases, training_outcomes, **kwargs):
        return self

    @staticmethod
    def _component_draws(pid):
        if pid == "p2":
            return [10.0, 12.0, 14.0, 16.0]
        return [8.0, 9.0, 10.0, 11.0]

    def predict(self, case, draw_count=320, seed=0, scoring_weights=None):
        weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
        scoring_version = model.scoring_version(weights)
        pid = case["playerId"]
        direct = {
            "outputKind": "score_only", "status": "usable",
            "trainingCutoff": self.training_cutoff,
            "scoringVersion": scoring_version,
            "scoreDraws": self._component_draws(pid),
            "coverage": {"status": "usable"},
            "provenance": {"source": "direct_component", "version": "1"},
        }
        forest = {
            "outputKind": "score_only", "status": "usable",
            "trainingCutoff": self.training_cutoff,
            "scoringVersion": scoring_version,
            "scoreDraws": [11.0 + i for i in range(4)],
            "coverage": {"status": "usable"},
            "provenance": {"source": "forest_component", "version": "1"},
        }
        if pid == "p3":
            meta = mpc.build_fallback_metadata(
                source="released_simulator_ref", version="released-1",
                reason="candidate_unavailable", usable_draw_count=4,
                scoring_version=scoring_version, scoring_weights=weights,
                delegated_to_released=True)
            released_fb = {
                "outputKind": "score_only", "status": "fallback",
                "reason": "candidate_unavailable",
                "trainingCutoff": self.training_cutoff,
                "scoringVersion": scoring_version,
                "scoreDraws": [1.0, 2.0, 3.0, 4.0],
                "coverage": {"status": "fallback",
                             "reason": "candidate_unavailable",
                             "fallback": copy.deepcopy(meta)},
                "fallbackMetadata": copy.deepcopy(meta),
                "delegatedToReleased": True,
                "provenance": {"source": "released_simulator_ref",
                               "version": "released-1",
                               "fallback": copy.deepcopy(meta),
                               "delegatedToReleased": True},
            }
            predictions = {"direct": direct, "released_fb": released_fb}
            ensemble_weights = {"direct": 0.5, "released_fb": 0.5}
        else:
            predictions = {"direct": direct, "forest": forest}
            ensemble_weights = {"direct": 0.5, "forest": 0.5}
        return me.sample_ensemble_case(
            case, predictions, ensemble_weights, ensemble_kind="score_only",
            scoring_weights=weights, scoring_version=scoring_version,
            draw_count=int(draw_count), seed=int(seed),
            training_cutoff=self.training_cutoff)


# ---------------------------------------------------------------------------
# Contract/policy tests
class SharedPredictionContractTest(unittest.TestCase):
    def test_declared_fallback_policies_and_status_normalization(self):
        for name in ("direct", "forest", "composer", "ensemble", "replay"):
            policy = mpc.policy_for(name)
            self.assertFalse(policy["deterministicZeroForUnavailable"], name)
            self.assertTrue(policy["realPlayedZeroAllowed"], name)
            self.assertTrue(policy["officialStatusZeroAllowed"], name)
        direct = mpc.policy_for("direct")
        self.assertTrue(direct["scoreOnly"])
        self.assertFalse(direct["boxOrMinutesFallbackAllowed"])
        self.assertEqual(direct["incompatibleScoringArtifacts"],
                         "reject_no_silent_rescore")
        self.assertEqual(direct["staleFitVersions"], "reject_no_silent_rescore")
        forest = mpc.policy_for("forest")
        self.assertEqual(forest["rawBoxFallback"], "coherent_whole_lines_only")
        composer = mpc.policy_for("composer")
        self.assertTrue(composer[
            "scoreOnlyFallbackCannotInventBoxesOrMinutes"])
        self.assertFalse(composer["partialHeadInventionAllowed"])
        ensemble = mpc.policy_for("ensemble")
        self.assertFalse(ensemble["delegatedComponentIsIndependentEvidence"])
        self.assertEqual(ensemble["scoreOnlyInBoxMixture"], "reject")
        self.assertTrue(ensemble["effectiveWeightsRequired"])
        replay = mpc.policy_for("replay")
        self.assertTrue(replay["releasedComparatorOriginValidityRequired"])
        self.assertTrue(replay["fallbackMustMatchReleasedReferenceDistribution"])
        self.assertTrue(replay["gradeCommonUsableSeparatelyFromAllEligible"])
        self.assertEqual(replay["coverageStratification"],
                         ["roleBucket", "historyBucket", "leadBucket"])
        direct["deterministicZeroForUnavailable"] = True
        self.assertFalse(mpc.policy_for("direct")["deterministicZeroForUnavailable"])
        with self.assertRaises(KeyError):
            mpc.policy_for("unknown_adapter")
        self.assertEqual(mpc.CANONICAL_STATUSES,
                         ("usable", "fallback", "excluded",
                          "official_status_zero"))
        self.assertEqual(mpc.normalize_status("usable"), "usable")
        self.assertEqual(mpc.normalize_status("fallback"), "fallback")
        self.assertEqual(mpc.normalize_status("excluded"), "excluded")
        self.assertEqual(mpc.normalize_status("unavailable"), "excluded")
        self.assertEqual(mpc.normalize_status("not_available"), "excluded")
        self.assertEqual(mpc.normalize_status("official_status_zero"),
                         "official_status_zero")
        self.assertEqual(mpc.normalize_status("official-zero"),
                         "official_status_zero")
        self.assertIsNone(mpc.normalize_status("mystery"))
        self.assertIsNone(mpc.normalize_status(None))

    def test_scoring_identity_and_classify_output(self):
        first = mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION,
                                     mr.PRIMARY_WEIGHTS)
        reversed_weights = dict(reversed(list(mr.PRIMARY_WEIGHTS.items())))
        second = mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION,
                                      reversed_weights)
        self.assertEqual(first, second)
        self.assertEqual(len(first["scoringWeightsSha256"]), 64)
        self.assertEqual(len(first["scoringIdentitySha256"]), 64)
        alternate = mpc.scoring_identity(mr.ALTERNATE_SCORING_VERSION,
                                         mr.ALTERNATE_WEIGHTS)
        self.assertNotEqual(first["scoringIdentitySha256"],
                            alternate["scoringIdentitySha256"])
        with self.assertRaises(ValueError):
            mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION,
                                 {"pts": float("inf")})
        self.assertEqual(mpc.classify_output(
            {"coverage": {"status": "usable"}}), "usable")
        self.assertEqual(mpc.classify_output(
            {"coverage": {"status": "fallback", "reason": "x"}}), "fallback")
        self.assertEqual(mpc.classify_output(
            {"forecastBasis": "some_fallback_basis"}), "fallback")
        self.assertEqual(mpc.classify_output(
            {"fallbackMetadata": {"source": "s"}}), "fallback")
        self.assertEqual(mpc.classify_output({"delegatedToReleased": True}),
                         "fallback")
        self.assertEqual(mpc.classify_output({"fallback": True}), "fallback")
        self.assertEqual(mpc.classify_output(
            {"coverage": {"status": "unavailable"}, "reason": "x"}),
            "excluded")
        # Excluded/unavailable takes precedence over a fallback-looking basis.
        self.assertEqual(mpc.classify_output(
            {"forecastBasis": "fallback_basis",
             "coverage": {"status": "excluded", "reason": "x"}}),
            "excluded")
        self.assertEqual(mpc.classify_output(
            {"coverage": {"status": "usable", "overrideApplied": True},
             "scoreDraws": [0.0, 0.0]}), "official_status_zero")
        self.assertEqual(mpc.classify_output(
            {"predictionOutcome": {"status": "official_status_zero"}}),
            "official_status_zero")
        self.assertEqual(mpc.raw_output_status(
            {"coverage": {"status": "unavailable"}}), "unavailable")
        self.assertTrue(mpc.is_official_zero_output(
            {"forecastBasis": "official_status_zero"}))
        self.assertFalse(mpc.is_official_zero_output(
            {"forecastBasis": "official_status_override"}))

    def test_fallback_metadata_and_prediction_outcome_validation(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        with self.assertRaises(ValueError):
            mpc.build_fallback_metadata(
                source="", version="v1", reason="r", usable_draw_count=4,
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=weights)
        with self.assertRaises(ValueError):
            mpc.build_fallback_metadata(
                source="s", version="", reason="r", usable_draw_count=4,
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=weights)
        with self.assertRaises(ValueError):
            mpc.build_fallback_metadata(
                source="s", version="v1", reason="", usable_draw_count=4,
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=weights)
        with self.assertRaises(ValueError):
            mpc.build_fallback_metadata(
                source="s", version="v1", reason="r", usable_draw_count=0,
                scoring_version=mr.PRIMARY_SCORING_VERSION,
                scoring_weights=weights)
        with self.assertRaises(ValueError):
            mpc.build_fallback_metadata(
                source="s", version="v1", reason="r", usable_draw_count=4,
                scoring_version=None, scoring_weights=weights)
        delegated = mpc.build_fallback_metadata(
            source="released_source", version="rel-1",
            reason="candidate_unavailable", usable_draw_count=4,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=weights, delegated_to_released=True)
        self.assertTrue(delegated["delegatedToReleased"])
        self.assertFalse(delegated["independentEvidence"])
        self.assertEqual(delegated["usableDrawCount"], 4)
        self.assertEqual(delegated["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(delegated["scoringWeightsSha256"],
                         mpc.scoring_identity(
                             mr.PRIMARY_SCORING_VERSION,
                             weights)["scoringWeightsSha256"])
        local = mpc.build_fallback_metadata(
            source="local_source", version="local-1", reason="thin_support",
            usable_draw_count=4, scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=weights, delegated_to_released=False,
            extra={"detail": 1})
        self.assertFalse(local["delegatedToReleased"])
        self.assertTrue(local["independentEvidence"])
        self.assertEqual(local["provenance"], {"detail": 1})

        # Excluded/unavailable outcome: zero draws + structured reason.
        excluded = mpc.unavailable_output_fields(
            "missing_features", scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=weights, provenance={"source": "direct"})
        self.assertEqual(excluded["predictionOutcome"]["status"], "excluded")
        self.assertEqual(excluded["predictionOutcome"]["rawStatus"],
                         "unavailable")
        self.assertEqual(excluded["predictionOutcome"]["usableDrawCount"], 0)
        self.assertEqual(excluded["predictionOutcome"]["reason"],
                         "missing_features")
        self.assertIsNone(excluded["predictionOutcome"]["fallbackMetadata"])
        validated = mpc.validate_prediction_outcome(
            excluded["predictionOutcome"])
        self.assertEqual(validated["status"], "excluded")
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(
                excluded["predictionOutcome"], output={"scoreDraws": [1.0]})
        missing_reason = copy.deepcopy(excluded["predictionOutcome"])
        missing_reason["reason"] = None
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(missing_reason)
        with_draws = copy.deepcopy(excluded["predictionOutcome"])
        with_draws["usableDrawCount"] = 4
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(with_draws)
        with_meta = copy.deepcopy(excluded["predictionOutcome"])
        with_meta["fallbackMetadata"] = delegated
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(with_meta)

        # Fallback outcome requires complete metadata and draw count alignment.
        fallback_output = {
            "forecastBasis": "released_model_fallback",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "coverage": {"status": "fallback", "reason": "candidate_unavailable"},
            "scoreDraws": [10.0, 11.0, 12.0, 13.0],
            "provenance": {"source": "released_source", "version": "rel-1"},
        }
        outcome = mpc.build_prediction_outcome(
            fallback_output, status="fallback",
            usable_draw_count=4, scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=weights)
        self.assertEqual(outcome["status"], "fallback")
        self.assertEqual(outcome["usableDrawCount"], 4)
        self.assertIsNotNone(outcome["fallbackMetadata"])
        self.assertEqual(outcome["fallbackMetadata"]["reason"],
                         "candidate_unavailable")
        self.assertFalse(outcome["delegatedToReleased"])
        mpc.validate_prediction_outcome(outcome)
        missing_meta = copy.deepcopy(outcome)
        missing_meta["fallbackMetadata"] = None
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(missing_meta)
        contradictory = copy.deepcopy(outcome)
        contradictory["fallbackMetadata"]["delegatedToReleased"] = True
        contradictory["fallbackMetadata"]["independentEvidence"] = True
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(contradictory)
        count_mismatch = copy.deepcopy(outcome)
        count_mismatch["usableDrawCount"] = 3
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(count_mismatch)
        zero_fallback = copy.deepcopy(outcome)
        zero_fallback["usableDrawCount"] = 0
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(zero_fallback)

        # Official status zero outcome: exact zeros, no boxes/minutes.
        official_fields = mpc.official_zero_outcome_fields(
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=weights, draw_count=4)
        official_output = {
            "forecastBasis": "official_status_zero",
            "coverage": {"status": "usable", "overrideApplied": True},
            "scoreDraws": [0.0, 0.0, 0.0, 0.0],
        }
        official_output.update(official_fields)
        self.assertEqual(official_output["predictionOutcome"]["status"],
                         "official_status_zero")
        self.assertTrue(official_output["predictionOutcome"][
            "officialStatusZero"])
        mpc.validate_prediction_outcome(
            official_output["predictionOutcome"], output=official_output,
            expected_draw_count=4)
        nonzero = copy.deepcopy(official_output)
        nonzero["scoreDraws"] = [0.0, 1.0, 0.0, 0.0]
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(
                official_output["predictionOutcome"], output=nonzero)
        boxed = copy.deepcopy(official_output)
        boxed["boxScoreDraws"] = {"pts": [0, 0, 0, 0]}
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(
                official_output["predictionOutcome"], output=boxed)
        not_official = copy.deepcopy(official_output["predictionOutcome"])
        not_official["officialStatusZero"] = False
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(not_official)

        # Usable outcome rejects fallback metadata and zero draws.
        usable_output = {
            "forecastBasis": "direct_gbdt_quantile_inverse_cdf",
            "scoringVersion": mr.PRIMARY_SCORING_VERSION,
            "coverage": {"status": "usable", "reason": "usable"},
            "scoreDraws": [0.0, 0.0, 0.0, 0.0],
        }
        usable = mpc.build_prediction_outcome(
            usable_output, status="usable", usable_draw_count=4,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=weights)
        self.assertEqual(usable["status"], "usable")
        self.assertIsNone(usable["fallbackMetadata"])
        mpc.validate_prediction_outcome(usable)
        with_meta_usable = copy.deepcopy(usable)
        with_meta_usable["fallbackMetadata"] = delegated
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(with_meta_usable)
        zero_usable = copy.deepcopy(usable)
        zero_usable["usableDrawCount"] = 0
        with self.assertRaises(ValueError):
            mpc.validate_prediction_outcome(zero_usable)

    def test_component_independence_effective_weights_and_coverage_summaries(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        meta = mpc.build_fallback_metadata(
            source="released_simulator", version="rel-1",
            reason="candidate_unavailable", usable_draw_count=4,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            scoring_weights=weights, delegated_to_released=True)
        delegated_fallback = {
            "forecastBasis": "released_model_fallback",
            "coverage": {"status": "fallback", "reason": "candidate_unavailable",
                         "fallback": meta},
            "fallbackMetadata": meta,
            "delegatedToReleased": True,
        }
        independence = mpc.component_independence(delegated_fallback)
        self.assertEqual(independence["status"], "fallback")
        self.assertTrue(independence["delegatedToReleased"])
        self.assertFalse(independence["independentEvidence"])
        self.assertEqual(independence["fallbackSource"], "released_simulator")
        self.assertEqual(independence["fallbackVersion"], "rel-1")
        usable_independence = mpc.component_independence(
            {"coverage": {"status": "usable"}, "scoreDraws": [1.0, 2.0]})
        self.assertTrue(usable_independence["independentEvidence"])
        self.assertFalse(usable_independence["delegatedToReleased"])
        excluded_independence = mpc.component_independence("excluded")
        self.assertFalse(excluded_independence["independentEvidence"])
        self.assertFalse(excluded_independence["delegatedToReleased"])
        official_independence = mpc.component_independence(
            {"forecastBasis": "official_status_zero",
             "coverage": {"overrideApplied": True}})
        self.assertEqual(official_independence["status"],
                         "official_status_zero")
        self.assertFalse(official_independence["independentEvidence"])

        # expected_effective_weights mirrors ml_ensemble._effective_component_weights.
        configured = {"baseline": 0.6, "component": 0.4}
        scenarios = [
            ({"baseline": True, "component": True},
             {"baseline": "usable", "component": "usable"},
             "renormalize", "baseline"),
            ({"baseline": True, "component": False},
             {"baseline": "usable", "component": "missing"},
             "renormalize", "baseline"),
            ({"baseline": True, "component": True},
             {"baseline": "usable", "component": "fallback"},
             "renormalize", "baseline"),
            ({"baseline": True, "component": False},
             {"baseline": "usable", "component": "missing"},
             "baseline_fallback", "baseline"),
            ({"baseline": False, "component": True},
             {"baseline": "excluded", "component": "usable"},
             "baseline_fallback", "baseline"),
            ({"baseline": False, "component": False},
             {"baseline": "excluded", "component": "missing"},
             "renormalize", "baseline"),
        ]
        for availability, statuses, policy, baseline_id in scenarios:
            contract = mpc.expected_effective_weights(
                configured, availability, statuses, policy=policy,
                baseline_component_id=baseline_id)
            ensemble = me._effective_component_weights(
                configured, availability, statuses, policy=policy,
                baseline_component_id=baseline_id)
            self.assertEqual(contract["effectiveWeights"],
                             ensemble["effectiveWeights"])
            self.assertEqual(contract["reason"], ensemble["reason"])
            self.assertEqual(contract["renormalized"], ensemble["renormalized"])
            self.assertEqual(contract["missingComponents"],
                             ensemble["missingComponents"])
            self.assertEqual(contract["fallbackUsed"], ensemble["fallbackUsed"])
            self.assertAlmostEqual(sum(contract["effectiveWeights"].values()),
                                   0.0 if not contract["effectiveWeights"] else 1.0)
        with self.assertRaises(ValueError):
            mpc.expected_effective_weights(
                configured, {"baseline": True, "component": True},
                {"baseline": "usable", "component": "usable"},
                policy="mystery")

        # Coverage summaries: all-eligible vs common-usable denominators and
        # strata buckets, with ensemble accounting per bucket.
        ensemble_usable = {
            "configuredWeights": {"direct": 0.5, "forest": 0.5},
            "effectiveWeights": {"direct": 0.5, "forest": 0.5},
            "effectiveWeightSumValid": True,
            "fallbackPolicy": "renormalize",
            "renormalized": False,
            "componentStatuses": {"direct": "usable", "forest": "usable"},
            "componentIndependence": {
                "direct": {"independentEvidence": True,
                           "delegatedToReleased": False},
                "forest": {"independentEvidence": True,
                           "delegatedToReleased": False},
            },
        }
        ensemble_fallback = {
            "configuredWeights": {"direct": 0.5, "released_fb": 0.5},
            "effectiveWeights": {"direct": 0.5, "released_fb": 0.5},
            "effectiveWeightSumValid": True,
            "fallbackPolicy": "renormalize",
            "renormalized": False,
            "componentStatuses": {"direct": "usable",
                                  "released_fb": "fallback"},
            "componentIndependence": {
                "direct": {"independentEvidence": True,
                           "delegatedToReleased": False},
                "released_fb": {"independentEvidence": False,
                                "delegatedToReleased": True},
            },
        }
        records = [
            {"status": "usable", "eligible": True, "scored": True,
             "baselineAvailable": True, "caseWeight": 0.5,
             "outcomeId": "o1",
             "strata": {"roleBucket": "starter",
                        "historyBucket": "established_20_plus",
                        "leadBucket": "lead_0_48h"},
             "ensemble": ensemble_usable},
            {"status": "fallback", "eligible": True, "scored": True,
             "baselineAvailable": True, "caseWeight": 1.0,
             "outcomeId": "o2",
             "fallbackMetadata": meta,
             "strata": {"roleBucket": "bench",
                        "historyBucket": "sparse_1_4",
                        "leadBucket": "lead_0_48h"},
             "ensemble": ensemble_fallback},
            {"status": "official_status_zero", "eligible": True, "scored": True,
             "baselineAvailable": True, "caseWeight": 1.0,
             "outcomeId": "o3",
             "strata": {"roleBucket": "bench",
                        "historyBucket": "established_20_plus",
                        "leadBucket": "lead_48_168h"},
             "ensemble": None},
            {"status": "excluded", "eligible": True, "scored": False,
             "baselineAvailable": False, "caseWeight": 1.0,
             "outcomeId": "o4",
             "strata": {"roleBucket": "bench",
                        "historyBucket": "sparse_1_4",
                        "leadBucket": "lead_48_168h"},
             "ensemble": None},
            {"status": "usable", "eligible": False, "scored": False,
             "baselineAvailable": False, "caseWeight": 1.0,
             "outcomeId": "o5",
             "strata": {"roleBucket": "starter",
                        "historyBucket": "established_20_plus",
                        "leadBucket": "lead_0_48h"},
             "ensemble": None},
            {"status": "usable", "eligible": True, "scored": True,
             "baselineAvailable": False, "caseWeight": 1.0,
             "outcomeId": "o6",
             "strata": {"roleBucket": "starter",
                        "historyBucket": "sparse_1_4",
                        "leadBucket": "lead_0_48h"},
             "ensemble": None},
        ]
        summary = mpc.summarize_coverage_records(records)
        self.assertEqual(summary["contractVersion"], mpc.CONTRACT_VERSION)
        self.assertEqual(summary["denominators"], mpc.COVERAGE_DENOMINATORS)
        counts = summary["counts"]
        self.assertEqual(counts["evaluationCases"], 6)
        self.assertEqual(counts["eligiblePlayedCases"], 5)
        self.assertEqual(counts["allEligibleScoredCases"], 4)
        self.assertEqual(counts["commonUsableScoredCases"], 1)
        self.assertEqual(counts["usableStrictScoredCases"], 2)
        self.assertEqual(counts["fallbackScoredCases"], 1)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(counts["excludedEligibleCases"], 1)
        self.assertEqual(summary["allEligible"]["cases"], 4)
        self.assertAlmostEqual(summary["allEligible"]["weightSum"], 3.5)
        self.assertEqual(summary["allEligible"]["statusCounts"],
                         {"usable": 2, "fallback": 1, "officialStatusZero": 1,
                          "excluded": 0})
        self.assertEqual(summary["allEligible"]["statusCounts"]["usable"], 2)
        self.assertEqual(summary["allEligible"]["statusCounts"]["fallback"], 1)
        self.assertEqual(summary["allEligible"]["statusCounts"]
                         ["officialStatusZero"], 1)
        self.assertEqual(summary["commonUsable"]["cases"], 1)
        self.assertAlmostEqual(summary["commonUsable"]["weightSum"], 0.5)
        self.assertEqual(summary["commonUsable"]["statusCounts"]["usable"], 1)
        self.assertEqual(summary["usableStrict"]["cases"], 2)
        self.assertEqual(summary["fallback"]["cases"], 1)
        self.assertEqual(summary["excluded"]["cases"], 1)
        self.assertEqual(summary["officialStatusZero"]["cases"], 1)
        starter = summary["strata"]["roleBucket"]["starter"]
        self.assertEqual(starter["evaluationCases"], 3)
        self.assertEqual(starter["eligiblePlayedCases"], 2)
        self.assertEqual(starter["allEligibleScoredCases"], 2)
        self.assertEqual(starter["commonUsableScoredCases"], 1)
        self.assertEqual(starter["statusCounts"], {
            "usable": 3, "fallback": 0, "excluded": 0,
            "officialStatusZero": 0})
        bench = summary["strata"]["roleBucket"]["bench"]
        self.assertEqual(bench["evaluationCases"], 3)
        self.assertEqual(bench["eligiblePlayedCases"], 3)
        self.assertEqual(bench["allEligibleScoredCases"], 2)
        self.assertEqual(bench["commonUsableScoredCases"], 0)
        self.assertEqual(bench["statusCounts"], {
            "usable": 0, "fallback": 1, "excluded": 1,
            "officialStatusZero": 1})
        self.assertEqual(bench["ensembleAccounting"]["ensembleCases"], 1)
        self.assertEqual(bench["ensembleAccounting"]["casesWithFallback"], 1)
        self.assertEqual(
            bench["ensembleAccounting"]["nonIndependentComponentIds"],
            ["released_fb"])
        history_sparse = summary["strata"]["historyBucket"]["sparse_1_4"]
        self.assertEqual(history_sparse["evaluationCases"], 3)
        self.assertEqual(history_sparse["commonUsableScoredCases"], 0)
        lead_48 = summary["strata"]["leadBucket"]["lead_48_168h"]
        self.assertEqual(lead_48["evaluationCases"], 2)
        self.assertEqual(lead_48["commonUsableScoredCases"], 0)
        accounting = summary["ensembleAccounting"]
        self.assertEqual(accounting["ensembleCases"], 2)
        self.assertEqual(accounting["casesWithEffectiveWeights"], 2)
        self.assertEqual(accounting["casesWithFallback"], 1)
        self.assertEqual(accounting["componentStatusCounts"]["released_fb"],
                         {"fallback": 1})
        self.assertEqual(accounting["componentIndependenceCounts"]
                         ["released_fb"]["nonIndependent"], 1)
        self.assertEqual(accounting["nonIndependentComponentIds"],
                         ["released_fb"])
        self.assertTrue(accounting["allEffectiveWeightSumsValid"])
        self.assertEqual(
            mpc.summarize_ensemble_accounting([]),
            {"ensembleCases": 0, "casesWithEffectiveWeights": 0,
             "casesWithFallback": 0, "casesRenormalized": 0,
             "fallbackPolicyCounts": {}, "componentStatusCounts": {},
             "componentIndependenceCounts": {},
             "nonIndependentComponentIds": [],
             "effectiveWeightSignatures": {},
             "allEffectiveWeightSumsValid": True})

    def test_released_provider_stub_interface_validation(self):
        provider = mpc.StubReleasedProvider(
            base_score=18.0, spread=12.0, seed_salt=3)
        case = tr.make_case("2027-01-10", "p1", "g1")
        self.assertTrue(mpc.is_released_provider(provider))
        descriptor = mpc.provider_descriptor(provider)
        self.assertEqual(descriptor["providerId"], "stub_released_comparator")
        self.assertEqual(descriptor["providerVersion"],
                         "stub-released-provider-1")
        self.assertEqual(descriptor["providerKind"], "fixture_stub")
        self.assertEqual(descriptor["interfaceVersion"],
                         "released-comparator-provider-1")
        self.assertEqual(descriptor["contractVersion"],
                         mpc.RELEASED_PROVIDER_CONTRACT_VERSION)
        self.assertEqual(descriptor["interfaceVersion"],
                         mpc.RELEASED_PROVIDER_INTERFACE_VERSION)
        self.assertTrue(descriptor["originValidated"])
        self.assertFalse(descriptor["authoritative"])
        self.assertFalse(descriptor["productionEquivalent"])
        self.assertTrue(descriptor["isFixtureStub"])
        self.assertTrue(mpc.is_published_released_provider(provider))
        self.assertEqual(provider.describe()["providerId"],
                         "stub_released_comparator")
        self.assertEqual(provider.describe()["contractVersion"],
                         mpc.RELEASED_PROVIDER_CONTRACT_VERSION)
        self.assertIsInstance(provider.source_fit_manifest(), dict)
        self.assertTrue(provider.source_fit_manifest())
        result = mpc.invoke_released_provider(
            provider, case, draw_count=8, seed=int(case["seed"]),
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertTrue(result["originValid"])
        self.assertEqual(result["providerKind"], "fixture_stub")
        self.assertFalse(result["authoritative"])
        self.assertFalse(result["productionEquivalent"])
        self.assertEqual(result["originValidationMode"],
                         "published_provider_output_identity")
        self.assertEqual(result["source"], "stub_released_simulator")
        self.assertEqual(result["version"], "stub-released-simulator-1")
        self.assertEqual(result["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(result["usableDrawCount"], 8)
        self.assertEqual(len(result["scoreDraws"]), 8)
        self.assertTrue(any(value != 0.0 for value in result["scoreDraws"]))
        self.assertEqual(result["drawCount"], 8)
        self.assertEqual(result["seed"], int(case["seed"]))
        self.assertEqual(result["providerDescriptor"]["providerKind"],
                         "fixture_stub")
        again = mpc.invoke_released_provider(
            provider, case, draw_count=8, seed=int(case["seed"]),
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(result["scoreDraws"], again["scoreDraws"])
        with self.assertRaises(mpc.ReleasedProviderError) as context:
            mpc.invoke_released_provider(
                mpc.StubReleasedProvider(
                    unavailable_cases=[case["caseId"]]),
                case, draw_count=8, seed=int(case["seed"]),
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(context.exception.code,
                         "released_provider_case_unavailable")
        with self.assertRaises(mpc.ReleasedProviderError) as context:
            mpc.invoke_released_provider(
                mpc.StubReleasedProvider(
                    invalid_origin_cases=[case["caseId"]]),
                case, draw_count=8, seed=int(case["seed"]),
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(context.exception.code,
                         "released_provider_origin_invalid")
        with self.assertRaises(mpc.ReleasedProviderError) as context:
            mpc.invoke_released_provider(
                mpc.StubReleasedProvider(
                    scoring_version_override=mr.ALTERNATE_SCORING_VERSION),
                case, draw_count=8, seed=int(case["seed"]),
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(context.exception.code,
                         "released_provider_scoring_version_mismatch")
        with self.assertRaises(mpc.ReleasedProviderError) as context:
            mpc.invoke_released_provider(
                None, case, draw_count=8, seed=1,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(context.exception.code, "released_provider_missing")
        fixture_provider = mpc.StubReleasedProvider(
            draws_by_case={case["caseId"]: [1.0, 2.0]})
        with self.assertRaises(mpc.ReleasedProviderError) as context:
            mpc.invoke_released_provider(
                fixture_provider, case, draw_count=8, seed=1,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(context.exception.code,
                         "stub_provider_fixture_draw_count_mismatch")


# ---------------------------------------------------------------------------
# Direct model fallback contract
class DirectFallbackContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = mf.read_feature_dataset(td.FIXTURE_DATASET)
        cls.cases = cls.dataset["cases"]
        cls.outcomes = cls.dataset["outcomes"]
        cls.candidate = td.tiny_fit(
            cls.cases, cls.outcomes, cutoff="2027-01-15",
            feature_matrix=cls.dataset["features"])
        cls.base_case = copy.deepcopy(cls.cases[0])
        cls.base_case["targetDate"] = "2027-01-17"
        cls.base_case["origin"] = "2027-01-16T12:00:00+00:00"
        cls.base_case["informationCutoff"] = cls.base_case["origin"]
        cls.base_case["knownDateBound"] = cls.base_case["origin"]
        cls.base_case["outcomeId"] = mf.outcome_id(
            cls.base_case["targetDate"], cls.base_case["gameId"],
            cls.base_case["playerId"])
        cls.base_case["caseId"] = mr.replay.case_id(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["playerId"], cls.base_case["gameId"])
        cls.base_case["seed"] = mf.case_seed(
            cls.base_case["origin"], cls.base_case["targetDate"],
            cls.base_case["gameId"], cls.base_case["playerId"],
            cls.base_case.get("scoringVersion", mr.PRIMARY_SCORING_VERSION),
            cls.base_case["featureVersion"])
        cls.seed = int(cls.base_case["seed"])
        cls.weights = dict(mr.PRIMARY_WEIGHTS)

    def predict(self, case=None, *, candidate=None, draw_count=8, seed=None,
                scoring_weights=None):
        candidate = candidate or self.candidate
        case = case if case is not None else self.base_case
        seed = self.seed if seed is None else seed
        weights = (scoring_weights if scoring_weights is not None
                   else self.weights)
        return candidate.predict(case, draw_count=draw_count, seed=seed,
                                 scoring_weights=weights)

    def assert_excluded_output(self, output, case, expected_reason,
                               *, draw_count=8, seed=None, validate=True):
        seed = self.seed if seed is None else seed
        self.assertFalse(output["fallback"])
        self.assertNotIn("scoreDraws", output)
        self.assertNotIn("boxScoreDraws", output)
        self.assertNotIn("minutesDraws", output)
        self.assertEqual(output["forecastBasis"],
                         "direct_gbdt_quantile_unavailable")
        self.assertEqual(output["coverage"]["status"], "unavailable")
        self.assertIn(expected_reason, output["coverage"]["reason"])
        outcome = output["predictionOutcome"]
        self.assertEqual(outcome["status"], "excluded")
        self.assertEqual(outcome["rawStatus"], "unavailable")
        self.assertEqual(outcome["usableDrawCount"], 0)
        self.assertEqual(outcome["reason"], output["coverage"]["reason"])
        self.assertIsNone(outcome["fallbackMetadata"])
        self.assertFalse(outcome["delegatedToReleased"])
        self.assertEqual(outcome["scoringIdentity"]["scoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        if not validate:
            return
        validation = mr.validate_candidate_output(
            output, case, draw_count=draw_count, scoring_weights=self.weights,
            expected_seed=seed, allow_rescore=False)
        self.assertEqual(validation["contractStatus"], "excluded")
        # Validator reports the canonical outcome status; the raw
        # "unavailable" status is preserved in predictionOutcome.rawStatus.
        self.assertEqual(validation["rawStatus"], "excluded")
        self.assertEqual(validation["predictionOutcome"]["status"], "excluded")
        self.assertEqual(validation["drawCount"], 0)
        self.assertIsNone(validation["scoreDraws"])

    def test_unavailable_wrong_scoring_stale_cutoff_and_official_zero(self):
        # Unfitted candidate: structured unavailable, never zero draws.
        unfitted = md.DirectQuantileCandidate()
        output = self.predict(candidate=unfitted)
        self.assert_excluded_output(output, self.base_case, "not_fitted")
        self.assertEqual(output["predictionOutcome"]["reasons"],
                         ["not_fitted"])
        # Official override is checked before fit and returns valid zero draws.
        override_case = copy.deepcopy(self.base_case)
        override_case["coverage"]["statusOverride"] = True
        override_output = self.predict(case=override_case, candidate=unfitted,
                                       draw_count=6)
        self.assertEqual(override_output["forecastBasis"],
                         "official_status_zero")
        self.assertEqual(override_output["scoreDraws"], [0.0] * 6)
        self.assertNotIn("boxScoreDraws", override_output)
        self.assertNotIn("minutesDraws", override_output)
        self.assertEqual(override_output["predictionOutcome"]["status"],
                         "official_status_zero")
        self.assertTrue(override_output["predictionOutcome"]["officialStatusZero"])
        self.assertEqual(override_output["predictionOutcome"]["usableDrawCount"], 6)
        validation = mr.validate_candidate_output(
            override_output, override_case, draw_count=6,
            scoring_weights=self.weights,
            expected_seed=int(override_case["seed"]), allow_rescore=False)
        self.assertEqual(validation["contractStatus"], "official_status_zero")
        np.testing.assert_array_equal(validation["scoreDraws"],
                                      np.zeros(6, dtype=float))
        with self.assertRaisesRegex(ValueError, "cannot be rescored"):
            unfitted.predict(override_case, draw_count=6, seed=1,
                             scoring_weights=mr.ALTERNATE_WEIGHTS)

        # Wrong scoring artifacts are rejected, never silently rescored.
        with self.assertRaisesRegex(ValueError, "cannot be rescored"):
            self.predict(scoring_weights=mr.ALTERNATE_WEIGHTS)
        output = self.predict()
        with self.assertRaisesRegex(ValueError,
                                    "cannot be rescored with different weights"):
            mr.validate_candidate_output(
                output, self.base_case, draw_count=8,
                scoring_weights=mr.ALTERNATE_WEIGHTS,
                expected_seed=self.seed, allow_rescore=False)
        wrong_case = copy.deepcopy(self.base_case)
        wrong_case["scoringVersion"] = mr.ALTERNATE_SCORING_VERSION
        with self.assertRaisesRegex(ValueError, "scoringVersion"):
            self.predict(case=wrong_case)

        # Stale fit/cutoff: target date at or before training cutoff.
        stale_case = copy.deepcopy(self.base_case)
        stale_case["targetDate"] = "2027-01-15"
        stale = self.predict(case=stale_case)
        self.assert_excluded_output(
            stale, stale_case, "target_date_not_after_training_cutoff")
        old_case = copy.deepcopy(self.base_case)
        old_case["targetDate"] = "2027-01-01"
        old = self.predict(case=old_case)
        self.assert_excluded_output(
            old, old_case, "target_date_not_after_training_cutoff")

        # Missing/invalid feature rows: no valid features -> unavailable.
        truncated = copy.deepcopy(self.base_case)
        truncated["features"] = truncated["features"][:100]
        truncated["featureVectorLength"] = 100
        self.assert_excluded_output(
            self.predict(case=truncated), truncated, "missing_feature_columns")
        mismatched_length = copy.deepcopy(self.base_case)
        mismatched_length["features"] = mismatched_length["features"][:100]
        self.assert_excluded_output(
            self.predict(case=mismatched_length), mismatched_length,
            "feature_vector_length_mismatch")
        wrong_version = copy.deepcopy(self.base_case)
        wrong_version["featureVersion"] = "feature-version-wrong"
        self.assert_excluded_output(
            self.predict(case=wrong_version), wrong_version,
            "feature_version_mismatch", validate=False)
        wrong_schema = copy.deepcopy(self.base_case)
        wrong_schema["featureColumnsSha256"] = "0" * 64
        self.assert_excluded_output(
            self.predict(case=wrong_schema), wrong_schema,
            "feature_schema_mismatch")
        for bad_features in (
                [None] * td.FEATURE_COUNT,
                [float("nan")] * td.FEATURE_COUNT,
                ["not-a-number"] * td.FEATURE_COUNT):
            bad_case = copy.deepcopy(self.base_case)
            bad_case["features"] = list(bad_features)
            self.assert_excluded_output(
                self.predict(case=bad_case), bad_case, "no_valid_features")
        unusable = copy.deepcopy(self.base_case)
        unusable["coverage"]["usableForPlayedModeling"] = False
        self.assert_excluded_output(
            self.predict(case=unusable), unusable,
            "coverage_unusable_for_played_modeling")

    def test_real_played_zero_finite_features_and_zero_outcomes_remain_usable(self):
        zero_line = td.box_line(
            pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0, oreb=0,
            dreb=0, ast=0, stl=0, blk=0, tov=0, pf=0, tf=0, ff=0)
        training_cases, training_outcomes = [], {}
        for index in range(6):
            day = f"2027-01-{10 + index:02d}"
            outcome = td.make_outcome(day, f"z{index}", f"gz-{index}",
                                      line=zero_line, minutes=18.0)
            training_outcomes[outcome["outcomeId"]] = outcome
            case = td.make_case(
                day, f"z{index}", f"gz-{index}", split="training",
                features=[0.0] * td.FEATURE_COUNT)
            training_cases.append(case)
        candidate = td.tiny_fit(
            training_cases, training_outcomes, cutoff="2027-01-20")
        future = td.make_case(
            "2027-01-22", "zero_target", "gz-target", split="development",
            features=[0.0] * td.FEATURE_COUNT,
            origin="2027-01-21T12:00:00+00:00")
        output = candidate.predict(
            future, draw_count=4, seed=int(future["seed"]),
            scoring_weights=dict(mr.PRIMARY_WEIGHTS))
        self.assertFalse(output["fallback"])
        self.assertEqual(output["coverage"]["status"], "usable")
        self.assertEqual(output["forecastBasis"],
                         "direct_gbdt_quantile_inverse_cdf")
        self.assertEqual(output["outputKind"], "score_only")
        self.assertNotIn("boxScoreDraws", output)
        self.assertNotIn("minutesDraws", output)
        np.testing.assert_array_equal(np.asarray(output["scoreDraws"], dtype=float),
                                      np.zeros(4, dtype=float))
        outcome = output["predictionOutcome"]
        self.assertEqual(outcome["status"], "usable")
        self.assertEqual(outcome["usableDrawCount"], 4)
        self.assertIsNone(outcome["fallbackMetadata"])
        self.assertFalse(outcome["officialStatusZero"])
        self.assertFalse(outcome["delegatedToReleased"])
        validation = mr.validate_candidate_output(
            output, future, draw_count=4,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            expected_seed=int(future["seed"]), allow_rescore=False)
        self.assertEqual(validation["contractStatus"], "usable")
        self.assertEqual(validation["drawCount"], 4)
        np.testing.assert_array_equal(validation["scoreDraws"],
                                      np.zeros(4, dtype=float))
        # A real played-zero outcome (playedVerified with positive minutes and
        # zero box score) is valid played evidence, never DNP/official zero.
        played_zero = td.make_outcome(
            "2027-01-22", "zero_target", "gz-target2", line=zero_line,
            minutes=18.0)
        self.assertTrue(played_zero["playedVerified"])
        self.assertEqual(mf.score_outcome(played_zero, mr.PRIMARY_WEIGHTS), 0.0)
        self.assertEqual(self.predict(
            candidate=candidate,
            case=td.make_case(
                "2027-01-22", "zero_target", "gz-target2",
                split="development", features=[0.0] * td.FEATURE_COUNT),
            draw_count=4)["predictionOutcome"]["status"], "usable")

    def test_dev_export_unavailable_sentinel_and_official_zero_row(self):
        training_cases, training_outcomes = [], {}
        for index in range(8):
            day = (date(2026, 9, 1) + timedelta(days=index % 10)).isoformat()
            outcome = td.make_outcome(day, f"t{index}", f"gt-{index}",
                                      line=td.box_line(pts=10 + index))
            training_outcomes[outcome["outcomeId"]] = outcome
            training_cases.append(td.make_case(
                day, f"t{index}", f"gt-{index}", split="training",
                weight=1.0 / 3.0, features=td.make_features(index),
                origin=(date.fromisoformat(day) - timedelta(days=1)).isoformat()
                + "T12:00:00+00:00"))
        raw5 = td.tiny_fit(training_cases, training_outcomes, cutoff="2026-09-30")
        raw6 = td.tiny_fit(training_cases, training_outcomes, cutoff="2026-10-28")
        knots = np.clip(np.linspace(0.0, 1.0, md.CALIBRATION_KNOT_COUNT) * 0.9,
                        0.0, 1.0)
        calibration = {
            "mode": md.CALIBRATION_MODE_PIT,
            "method": "test_linear_knots",
            "calibrationInformationCutoff": "2026-09-30",
            "calibrationVersion": "direct-pit-calibration-1",
            "inversePitKnots": [float(v) for v in knots],
            "knotsSha256": mr.canonical_sha256([float(v) for v in knots]),
            "sampleCaseCount": 2,
            "evaluationOutcomesUsed": False,
        }
        dev_cases, dev_outcomes = [], {}
        specs = [
            ("2026-10-20", "d-usable", "gd-usable", False, False),
            ("2026-10-21", "d-unavail", "gd-unavail", True, False),
            ("2026-10-29", "d-official", "gd-official", False, True),
        ]
        line = td.box_line(pts=14, fgm=6, fga=11, fg3m=0, fg3a=1, ftm=2, fta=2)
        for day, pid, game, unusable, override in specs:
            outcome = td.make_outcome(day, pid, game, line=line)
            dev_outcomes[outcome["outcomeId"]] = outcome
            case = td.make_case(
                day, pid, game, split="development", weight=1.0 / 3.0,
                features=td.make_features(6), override=override,
                origin=(date.fromisoformat(day) - timedelta(days=1)).isoformat()
                + "T12:00:00+00:00")
            if unusable:
                case["coverage"]["usableForPlayedModeling"] = False
            dev_cases.append(case)
        with tempfile.TemporaryDirectory(prefix="a04a-dev-export-") as tmp:
            out_dir = Path(tmp) / "dev-draws"
            summary = md.export_development_score_draws(
                training_cases + dev_cases, dev_outcomes,
                fold_candidates={
                    5: {"raw": raw5, "calibrated": raw5.with_calibration(calibration)},
                    6: {"raw": raw6, "calibrated": raw6.with_calibration(calibration)}},
                output_dir=out_dir, draw_count=8,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                calibration_block=calibration,
                fold_model_metadata={"fold5": {"cutoff": "2026-09-30"},
                                     "fold6": {"cutoff": "2026-10-28"}})
            self.assertTrue(summary["readBackVerified"])
            self.assertEqual(summary["caseCount"], 3)
            self.assertEqual(summary["drawDtype"], "int32")
            loaded = mr.load_artifact(out_dir, read_only=True)
            arrays, payload = loaded["arrays"], loaded["payload"]
            order = {str(cid): index for index, cid in enumerate(arrays["caseIds"])}
            usable_row = order[dev_cases[0]["caseId"]]
            unavailable_row = order[dev_cases[1]["caseId"]]
            official_row = order[dev_cases[2]["caseId"]]
            # Usable row: ordinary status code 1, reason code 0.
            self.assertEqual(int(arrays["rawPredictionStatusCode"][usable_row]), 1)
            self.assertEqual(int(arrays["rawFallbackReasonCode"][usable_row]), 0)
            # Unavailable row: sentinel draws, NaN quantiles, status 3,
            # 1-based reason code label, never a fabricated zero row.
            self.assertTrue(np.all(
                arrays["rawDrawsCents"][unavailable_row]
                == md.UNAVAILABLE_DRAW_SENTINEL))
            self.assertTrue(np.all(
                arrays["calibratedDrawsCents"][unavailable_row]
                == md.UNAVAILABLE_DRAW_SENTINEL))
            self.assertTrue(np.all(np.isnan(
                arrays["rawQuantiles"][unavailable_row])))
            self.assertTrue(np.all(np.isnan(
                arrays["calibratedQuantiles"][unavailable_row])))
            self.assertEqual(
                int(arrays["rawPredictionStatusCode"][unavailable_row]), 3)
            self.assertEqual(
                int(arrays["calibratedPredictionStatusCode"][unavailable_row]), 3)
            reason_index = int(arrays["rawFallbackReasonCode"][unavailable_row])
            self.assertGreaterEqual(reason_index, 1)
            self.assertEqual(payload["fallbackReasonLabels"][reason_index - 1],
                             "coverage_unusable_for_played_modeling")
            # Official Out/Doubtful row: real zero draws, zero quantiles,
            # status code 4, reason code 0.
            np.testing.assert_array_equal(
                arrays["rawDrawsCents"][official_row], np.zeros(8, dtype=np.int32))
            np.testing.assert_array_equal(
                arrays["calibratedDrawsCents"][official_row],
                np.zeros(8, dtype=np.int32))
            np.testing.assert_array_equal(
                arrays["rawQuantiles"][official_row],
                np.zeros(len(md.QUANTILE_GRID), dtype=np.float32))
            self.assertEqual(
                int(arrays["rawPredictionStatusCode"][official_row]), 4)
            self.assertEqual(
                int(arrays["calibratedPredictionStatusCode"][official_row]), 4)
            self.assertEqual(int(arrays["rawFallbackReasonCode"][official_row]), 0)
            self.assertEqual(
                int(arrays["calibratedFallbackReasonCode"][official_row]), 0)
            self.assertEqual(md.PREDICTION_STATUS_CODES["official_status_zero"], 4)
            self.assertTrue(payload["scoreEncoding"]["noFabricatedZeroDraws"])
            for name in arrays:
                self.assertNotIn("box", name.casefold())
                self.assertNotIn("minute", name.casefold())


# ---------------------------------------------------------------------------
# Shared replay fallback contract and coverage denominators
class ReplayFallbackContractTest(unittest.TestCase):
    def _provider_dataset(self):
        cases, outcomes = [], {}
        for index, (day, pid, game) in enumerate([
                ("2027-01-02", "pt1", "gt1"),
                ("2027-01-03", "pt2", "gt2"),
                ("2027-01-04", "pt3", "gt3")]):
            case = tr.make_case(day, pid, game, split="training")
            cases.append(case)
            outcomes[case["outcomeId"]] = tr.make_outcome(
                day, pid, game, line=tr.fixed_box_line(pts=10 + index))
        specs = [
            ("u1", "2027-01-10", "p_u1", "g_u1", None),
            ("u2", "2027-01-11", "p_u2", "g_u2", None),
            ("e1", "2027-01-12", "p_e1", "g_e1", None),
            ("f1", "2027-01-13", "p_f1", "g_f1", None),
            ("u3", "2027-01-14", "p_u3", "g_u3", None),
        ]
        eval_cases = []
        for index, (label, day, pid, game, origin) in enumerate(specs):
            case = tr.make_case(day, pid, game, split="reserved_diagnostic",
                                origin=origin)
            case["fixtureLabel"] = label
            cases.append(case)
            eval_cases.append(case)
            outcomes[case["outcomeId"]] = tr.make_outcome(
                day, pid, game,
                line=tr.fixed_box_line(pts=11 + index, ast=2 + index,
                                       dreb=3 + index),
                minutes=24.0 + index)
        modes = {"p_u2": "unavailable", "p_e1": "excluded",
                 "p_f1": "fallback"}
        return cases, outcomes, eval_cases, modes

    def _denominator_dataset(self):
        cases, outcomes = [], {}
        for index, (day, pid, game) in enumerate([
                ("2027-01-02", "pt1", "gt1"),
                ("2027-01-03", "pt2", "gt2"),
                ("2027-01-04", "pt3", "gt3")]):
            case = tr.make_case(day, pid, game, split="training")
            cases.append(case)
            outcomes[case["outcomeId"]] = tr.make_outcome(
                day, pid, game, line=tr.fixed_box_line(pts=12 + index))
        starter = {"roleBucket": "starter",
                   "historyBucket": "established_20_plus",
                   "leadBucket": "lead_0_48h"}
        starter_sparse = {"roleBucket": "starter",
                          "historyBucket": "sparse_1_4",
                          "leadBucket": "lead_0_48h"}
        bench_sparse = {"roleBucket": "bench",
                        "historyBucket": "sparse_1_4",
                        "leadBucket": "lead_0_48h"}
        specs = [
            ("u1", "2027-01-10", "p_u1", "g_u1", None, starter, False),
            ("u2", "2027-01-11", "p_u2", "g_u2",
             "2027-01-01T12:00:00+00:00", starter, False),
            ("f1", "2027-01-12", "p_f1", "g_f1", None, starter_sparse, False),
            ("x1", "2027-01-13", "p_x1", "g_x1", None, bench_sparse, False),
            ("o1", "2027-01-14", "p_o1", "g_o1", None, bench_sparse, True),
            ("d1", "2027-01-15", "p_d1", "g_d1", None, starter_sparse, False),
            ("m1", "2027-01-16", "p_m1", "g_m1", None, bench_sparse, False),
        ]
        eval_cases = []
        for index, (label, day, pid, game, origin, strata, override) in enumerate(specs):
            case = tr.make_case(
                day, pid, game, split="reserved_diagnostic", origin=origin,
                override=override, strata=strata)
            case["fixtureLabel"] = label
            cases.append(case)
            eval_cases.append(case)
            if pid == "p_m1":
                continue
            if pid == "p_d1":
                outcomes[case["outcomeId"]] = tr.make_outcome(
                    day, pid, game, played=False, status="dnp")
            else:
                outcomes[case["outcomeId"]] = tr.make_outcome(
                    day, pid, game,
                    line=tr.fixed_box_line(pts=10 + index, ast=2 + index,
                                           dreb=3 + index))
        modes = {"p_f1": "fallback", "p_x1": "excluded"}
        return cases, outcomes, eval_cases, modes

    def test_released_fallback_exact_distribution_and_provider_failures(self):
        cases, outcomes, eval_cases, modes = self._provider_dataset()
        candidate = _SegmentedCandidate(modes, draw_value=10.0)
        weights = dict(mr.PRIMARY_WEIGHTS)
        provider = mpc.StubReleasedProvider(
            base_score=21.0, spread=10.0, seed_salt=7)
        result = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            released_comparator=provider, thresholds=[5.0, 10.0],
            bootstrap_replicates=5, include_case_lists=True)
        counts = result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 5)
        self.assertEqual(counts["usablePredictionCases"], 2)
        self.assertEqual(counts["fallbackPredictionCases"], 3)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        self.assertEqual(counts["usableScoredCases"], 2)
        self.assertEqual(counts["fallbackScoredCases"], 3)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 2)
        self.assertEqual(counts["releasedFallbackScoredCases"], 2)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 2)
        self.assertEqual(result["releasedFallback"]["cases"], 2)
        self.assertEqual(result["releasedFallback"]["scoredCases"], 2)
        self.assertEqual(
            result["releasedFallback"]["exactReferenceDistributionMatches"], 2)
        self.assertEqual(
            result["releasedFallback"]["sourceVersionCounts"],
            {"stub_released_simulator@stub-released-simulator-1": 2})
        self.assertEqual(result["releasedFallback"]["reasonCounts"],
                         {"segmented_unavailable": 2})
        self.assertEqual(result["releasedFallback"]["failureReasons"], {})
        self.assertEqual(result["fallbackReasons"],
                         {"segmented_fallback": 1, "segmented_unavailable": 2})
        self.assertEqual(result["fallbackSources"],
                         {"segmented_candidate_source": 1,
                          "stub_released_simulator": 2})
        self.assertEqual(result["fallbackVersions"],
                         {"segmented-1": 1, "stub-released-simulator-1": 2})
        self.assertEqual(result["excludedReasons"], {})
        self.assertEqual(
            result["coverageContract"]["releasedComparator"]
            ["exactReferenceDistributionMatches"], 2)
        self.assertEqual(
            result["coverageContract"]["releasedComparator"]["providerKind"],
            "fixture_stub")
        self.assertFalse(
            result["coverageContract"]["releasedComparator"]
            ["isProductionComparator"])
        # Baseline reference identity is the A03 provider, honestly labelled as
        # a non-production fixture stub.
        baseline_ref = result["baselineReference"]
        self.assertEqual(baseline_ref["role"], "released_comparator_provider")
        self.assertEqual(baseline_ref["id"], "stub_released_comparator")
        self.assertEqual(baseline_ref["version"], "stub-released-provider-1")
        self.assertEqual(baseline_ref["providerKind"], "fixture_stub")
        self.assertTrue(baseline_ref["isReleasedComparator"])
        self.assertFalse(baseline_ref["isProductionEquivalentComparator"])
        self.assertFalse(baseline_ref["productionEquivalent"])
        self.assertFalse(baseline_ref["authoritative"])
        self.assertTrue(baseline_ref["isFixtureStub"])
        self.assertTrue(baseline_ref["originValidated"])
        self.assertIn("fixture stub", baseline_ref["label"])
        self.assertIn("non-production", baseline_ref["label"])
        self.assertEqual(
            baseline_ref["descriptor"]["interfaceVersion"],
            "released-comparator-provider-1")
        self.assertFalse(result["releasedFallback"]["isProductionComparator"])
        self.assertFalse(result["releasedFallback"]["productionEquivalent"])
        self.assertEqual(result["releasedFallback"]["providerKind"], "fixture_stub")
        self.assertEqual(
            result["baselineComparison"]["referenceProviderKind"], "fixture_stub")
        self.assertFalse(
            result["baselineComparison"]["referenceProductionEquivalent"])
        self.assertTrue(result["baselineComparison"]["referenceIsReleasedComparator"])
        self.assertFalse(result["baselineComparison"]["referenceAuthoritative"])
        # Case-level metadata and exact distribution to the released reference.
        statuses = {entry["caseId"]: entry
                    for entry in result["casePredictionStatuses"]}
        cases_by_label = {
            case["fixtureLabel"]: case for case in eval_cases}
        expected_fallback_labels = ["u2", "e1", "f1"]
        weighted_crps = 0.0
        weight_sum = 0.0
        for label in expected_fallback_labels:
            case = cases_by_label[label]
            entry = statuses[case["caseId"]]
            self.assertEqual(entry["predictionStatus"], "fallback")
            self.assertEqual(entry["contractStatus"], "fallback")
            self.assertEqual(entry["usableDrawCount"], 6)
            meta = entry["fallbackMetadata"]
            self.assertEqual(meta["usableDrawCount"], 6)
            self.assertEqual(meta["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
            self.assertEqual(
                meta["scoringWeightsSha256"],
                mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION,
                                     weights)["scoringWeightsSha256"])
            if label == "f1":
                self.assertEqual(entry["forecastBasis"], "segmented_fallback")
                self.assertFalse(entry["releasedFallback"])
                self.assertEqual(meta["source"], "segmented_candidate_source")
                self.assertEqual(meta["version"], "segmented-1")
                self.assertEqual(meta["reason"], "segmented_fallback")
                self.assertFalse(meta["delegatedToReleased"])
                self.assertTrue(meta["independentEvidence"])
                draws = [10.0] * 6
            else:
                self.assertEqual(entry["forecastBasis"],
                                 "released_model_fallback")
                self.assertTrue(entry["releasedFallback"])
                self.assertEqual(meta["source"], "stub_released_simulator")
                self.assertEqual(meta["version"], "stub-released-simulator-1")
                self.assertEqual(meta["reason"], "segmented_unavailable")
                self.assertTrue(meta["delegatedToReleased"])
                self.assertFalse(meta["independentEvidence"])
                descriptor = meta["provenance"]["providerDescriptor"]
                self.assertEqual(descriptor["providerKind"], "fixture_stub")
                self.assertFalse(descriptor["productionEquivalent"])
                draws = mpc.invoke_released_provider(
                    provider, case, draw_count=6, seed=int(case["seed"]),
                    scoring_weights=weights,
                    scoring_version=mr.PRIMARY_SCORING_VERSION)["scoreDraws"]
            actual = mf.score_outcome(outcomes[case["outcomeId"]], weights)
            metric = mr.case_score_metrics(
                np.asarray(draws, dtype=float), actual, result["thresholds"])
            weighted_crps += metric["crps"] * float(case["caseWeight"])
            weight_sum += float(case["caseWeight"])
        self.assertAlmostEqual(
            result["metrics"]["fallback"]["metrics"]["crps"],
            weighted_crps / weight_sum, places=9)
        # Direct helper: released reference and fallback output exactly match
        # provider draws and use score-only policy for score-only candidates.
        u2_case = cases_by_label["u2"]
        u2_seed = int(u2_case["seed"])
        reference = mr._released_reference_predict(
            provider, u2_case, 6, u2_seed, weights,
            mr.PRIMARY_SCORING_VERSION)
        direct_provider = mpc.StubReleasedProvider(
            base_score=21.0, spread=10.0, seed_salt=7)
        provider_output = direct_provider.predict(
            u2_case, draw_count=6, seed=u2_seed, scoring_weights=weights)
        expected_draws = [float(value) for value in provider_output["scoreDraws"]]
        self.assertEqual(reference["scoreDraws"].tolist(), expected_draws)
        fallback_output = mr._released_fallback_output(
            candidate, u2_case, reference, 6, u2_seed, weights,
            mr.PRIMARY_SCORING_VERSION, "2027-01-04", "segmented_unavailable")
        self.assertNotIn("boxScoreDraws", fallback_output)
        self.assertNotIn("minutesDraws", fallback_output)
        self.assertEqual(
            fallback_output["coverage"]["boxLinePolicy"],
            "score_only_no_boxes_or_minutes_invented")
        self.assertEqual(fallback_output["scoreDraws"], expected_draws)
        validation = mr.validate_candidate_output(
            fallback_output, u2_case, draw_count=6, scoring_weights=weights,
            expected_seed=u2_seed, allow_rescore=False)
        self.assertEqual(validation["contractStatus"], "fallback")
        self.assertFalse(validation["rescored"])
        self.assertEqual(validation["scoreDraws"].tolist(), expected_draws)
        outcome = fallback_output["predictionOutcome"]
        self.assertEqual(outcome["status"], "fallback")
        self.assertTrue(outcome["delegatedToReleased"])
        self.assertEqual(outcome["fallbackMetadata"]["source"],
                         "stub_released_simulator")
        self.assertEqual(outcome["fallbackMetadata"]["provenance"]
                         ["providerDescriptor"]["providerKind"], "fixture_stub")

        # Provider unavailable for one case: that case is explicitly excluded,
        # the other unavailable/excluded case still falls back exactly.
        partial_provider = mpc.StubReleasedProvider(
            unavailable_cases=[cases_by_label["u2"]["caseId"]],
            base_score=21.0, spread=10.0, seed_salt=7)
        partial = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, released_provider=partial_provider,
            thresholds=[5.0, 10.0], bootstrap_replicates=5)
        self.assertEqual(partial["caseCounts"]["releasedFallbackPredictionCases"], 1)
        self.assertEqual(partial["caseCounts"]["excludedPredictionCases"], 1)
        self.assertEqual(partial["caseCounts"]["fallbackPredictionCases"], 2)
        self.assertEqual(
            partial["releasedFallback"]["failureReasons"],
            {"no_origin_valid_released_comparator:"
             "released_provider_case_unavailable": 1})
        self.assertIn(
            "segmented_unavailable|no_origin_valid_released_comparator:"
            "released_provider_case_unavailable",
            partial["excludedReasons"])
        # Origin-invalid provider result: explicit exclusion, never fallback.
        invalid_provider = mpc.StubReleasedProvider(
            invalid_origin_cases=[cases_by_label["e1"]["caseId"]],
            base_score=21.0, spread=10.0, seed_salt=7)
        invalid = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, released_provider=invalid_provider,
            thresholds=[5.0, 10.0], bootstrap_replicates=5)
        self.assertEqual(invalid["caseCounts"]["excludedPredictionCases"], 1)
        self.assertEqual(invalid["caseCounts"]["releasedFallbackPredictionCases"], 1)
        self.assertEqual(
            invalid["releasedFallback"]["failureReasons"],
            {"no_origin_valid_released_comparator:"
             "released_provider_origin_invalid": 1})
        self.assertIn(
            "segmented_unavailable|no_origin_valid_released_comparator:"
            "released_provider_origin_invalid",
            invalid["excludedReasons"])
        # Score-only provider carrying an incompatible scoring version cannot
        # be silently rescored: every structurally unavailable candidate case
        # is excluded with the scoring mismatch recorded.
        wrong_provider = mpc.StubReleasedProvider(
            scoring_version_override=mr.ALTERNATE_SCORING_VERSION,
            base_score=21.0, spread=10.0, seed_salt=7)
        wrong = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, released_provider=wrong_provider,
            thresholds=[5.0, 10.0], bootstrap_replicates=5)
        self.assertEqual(wrong["caseCounts"]["releasedFallbackPredictionCases"], 0)
        self.assertEqual(wrong["caseCounts"]["fallbackPredictionCases"], 1)
        self.assertEqual(wrong["caseCounts"]["excludedPredictionCases"], 2)
        self.assertEqual(
            wrong["releasedFallback"]["failureReasons"],
            {"no_origin_valid_released_comparator:"
             "released_provider_scoring_version_mismatch": 2})
        self.assertEqual(
            wrong["excludedReasons"],
            {"segmented_unavailable|no_origin_valid_released_comparator:"
             "released_provider_scoring_version_mismatch": 2})
        # No configured provider: explicit exclusion + diagnostic baseline
        # identity (never mislabelled as the released comparator).
        none = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, thresholds=[5.0, 10.0],
            bootstrap_replicates=5)
        self.assertEqual(none["caseCounts"]["releasedFallbackPredictionCases"], 0)
        self.assertEqual(none["caseCounts"]["fallbackPredictionCases"], 1)
        self.assertEqual(none["caseCounts"]["excludedPredictionCases"], 2)
        self.assertFalse(none["releasedFallback"]["releasedProviderConfigured"])
        self.assertEqual(
            none["releasedFallback"]["failureReasons"],
            {"no_origin_valid_released_comparator:not_configured": 2})
        self.assertEqual(
            none["excludedReasons"],
            {"segmented_unavailable|no_origin_valid_released_comparator:"
             "not_configured": 2})
        self.assertEqual(none["baselineReference"]["role"],
                         "recent_empirical_baseline_diagnostic")
        self.assertEqual(none["baselineReference"]["providerKind"],
                         "diagnostic_recent_scores_baseline")
        self.assertFalse(none["baselineReference"]["isReleasedComparator"])
        self.assertFalse(none["baselineReference"]["isProductionEquivalentComparator"])
        self.assertFalse(none["baselineReference"]["productionEquivalent"])
        self.assertIn("NOT the released simulator comparator",
                      none["baselineReference"]["label"])

    def test_all_eligible_vs_common_usable_denominators_and_strata(self):
        cases, outcomes, eval_cases, modes = self._denominator_dataset()
        candidate = _SegmentedCandidate(modes, draw_value=10.0)
        weights = dict(mr.PRIMARY_WEIGHTS)
        result = mr.run_replay(
            candidate, cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, bootstrap_replicates=5,
            include_case_lists=True)
        counts = result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 7)
        self.assertEqual(counts["eligiblePlayedCases"], 5)
        self.assertEqual(counts["allEligibleScoredCases"], 4)
        self.assertEqual(counts["commonUsableScoredCases"], 1)
        self.assertEqual(counts["usablePredictionCases"], 4)
        self.assertEqual(counts["fallbackPredictionCases"], 1)
        self.assertEqual(counts["excludedPredictionCases"], 2)
        self.assertEqual(counts["scoredPlayedCases"], 4)
        self.assertEqual(counts["usableScoredCases"], 3)
        self.assertEqual(counts["fallbackScoredCases"], 1)
        self.assertEqual(counts["contractUsablePredictionCases"], 3)
        self.assertEqual(counts["contractFallbackPredictionCases"], 1)
        self.assertEqual(counts["contractExcludedPredictionCases"], 2)
        self.assertEqual(counts["officialStatusZeroPredictionCases"], 1)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(counts["baselineUnavailableScoredCases"], 1)
        self.assertEqual(counts["outcomeExcludedNonPlayed"], 1)
        self.assertEqual(counts["missingOutcomes"], 1)
        # Legacy usable metrics include official override, while strict
        # contract-usable and common-usable denominators do not.
        self.assertEqual(result["metrics"]["allEligible"]["cases"], 4)
        self.assertEqual(result["metrics"]["pooledScored"]["cases"], 4)
        self.assertEqual(result["metrics"]["usable"]["cases"], 3)
        self.assertEqual(result["metrics"]["fallback"]["cases"], 1)
        self.assertEqual(result["metrics"]["commonUsable"]["cases"], 1)
        self.assertEqual(result["metrics"]["usableStrict"]["cases"], 2)
        coverage = result["coverageContract"]
        self.assertEqual(coverage["denominators"], mpc.COVERAGE_DENOMINATORS)
        self.assertEqual(result["coveragePolicy"], mpc.COVERAGE_DENOMINATORS)
        self.assertEqual(coverage["counts"], {
            "evaluationCases": 7, "eligiblePlayedCases": 5,
            "allEligibleScoredCases": 4, "commonUsableScoredCases": 1,
            "usableStrictScoredCases": 2, "fallbackScoredCases": 1,
            "officialStatusZeroScoredCases": 1, "excludedEligibleCases": 1,
            "statusCounts": {"usable": 3, "fallback": 1, "excluded": 2,
                             "officialStatusZero": 1},
            "eligibleStatusCounts": {"usable": 2, "fallback": 1, "excluded": 1,
                                     "officialStatusZero": 1},
        })
        self.assertEqual(coverage["allEligible"]["cases"], 4)
        self.assertEqual(coverage["allEligible"]["weightSum"], 4.0)
        self.assertEqual(coverage["allEligible"]["statusCounts"],
                         {"usable": 2, "fallback": 1, "excluded": 0,
                          "officialStatusZero": 1})
        self.assertEqual(coverage["commonUsable"]["cases"], 1)
        self.assertEqual(coverage["commonUsable"]["statusCounts"],
                         {"usable": 1, "fallback": 0, "excluded": 0,
                          "officialStatusZero": 0})
        self.assertEqual(coverage["usableStrict"]["cases"], 2)
        self.assertEqual(coverage["fallback"]["cases"], 1)
        self.assertEqual(coverage["officialStatusZero"]["cases"], 1)
        self.assertEqual(coverage["excluded"]["eligibleCases"], 1)
        self.assertEqual(coverage["excluded"]["cases"], 1)
        # Strata by role/history/lead: all-eligible vs common-usable counts.
        role = coverage["strata"]["roleBucket"]
        self.assertEqual(role["starter"]["evaluationCases"], 4)
        self.assertEqual(role["starter"]["eligiblePlayedCases"], 3)
        self.assertEqual(role["starter"]["allEligibleScoredCases"], 3)
        self.assertEqual(role["starter"]["commonUsableScoredCases"], 1)
        self.assertEqual(role["starter"]["statusCounts"],
                         {"usable": 3, "fallback": 1, "excluded": 0,
                          "officialStatusZero": 0})
        self.assertEqual(role["starter"]["eligibleStatusCounts"],
                         {"usable": 2, "fallback": 1, "excluded": 0,
                          "officialStatusZero": 0})
        self.assertEqual(role["bench"]["evaluationCases"], 3)
        self.assertEqual(role["bench"]["eligiblePlayedCases"], 2)
        self.assertEqual(role["bench"]["allEligibleScoredCases"], 1)
        self.assertEqual(role["bench"]["commonUsableScoredCases"], 0)
        self.assertEqual(role["bench"]["statusCounts"],
                         {"usable": 0, "fallback": 0, "excluded": 2,
                          "officialStatusZero": 1})
        self.assertEqual(role["bench"]["eligibleStatusCounts"],
                         {"usable": 0, "fallback": 0, "excluded": 1,
                          "officialStatusZero": 1})
        history = coverage["strata"]["historyBucket"]
        self.assertEqual(history["established_20_plus"]["evaluationCases"], 2)
        self.assertEqual(history["established_20_plus"]["allEligibleScoredCases"], 2)
        self.assertEqual(history["established_20_plus"]["commonUsableScoredCases"], 1)
        self.assertEqual(history["sparse_1_4"]["evaluationCases"], 5)
        self.assertEqual(history["sparse_1_4"]["eligiblePlayedCases"], 3)
        self.assertEqual(history["sparse_1_4"]["allEligibleScoredCases"], 2)
        self.assertEqual(history["sparse_1_4"]["commonUsableScoredCases"], 0)
        lead = coverage["strata"]["leadBucket"]["lead_0_48h"]
        self.assertEqual(lead["evaluationCases"], 7)
        self.assertEqual(lead["eligiblePlayedCases"], 5)
        self.assertEqual(lead["allEligibleScoredCases"], 4)
        self.assertEqual(lead["commonUsableScoredCases"], 1)
        # Baseline comparison uses paired scored cases, separately from the
        # all-eligible and common-usable denominator counts.
        comparison = result["baselineComparison"]
        self.assertEqual(comparison["commonScoredCases"], 3)
        self.assertEqual(comparison["baselineUnavailableScoredCases"], 1)
        self.assertEqual(comparison["referenceRole"],
                         "recent_empirical_baseline_diagnostic")
        self.assertFalse(comparison["referenceIsReleasedComparator"])
        self.assertEqual(comparison["referenceProviderKind"],
                         "diagnostic_recent_scores_baseline")
        self.assertFalse(comparison["referenceProductionEquivalent"])
        self.assertFalse(comparison["referenceIsFixtureStub"])
        self.assertIn("crps", comparison["metricDifferences"])
        self.assertEqual(comparison["predictionOutcomeContractVersion"],
                         mpc.CONTRACT_VERSION)
        # Case lists separate legacy usable membership from canonical contract
        # statuses (override is legacy usable but official_status_zero; DNP is
        # listed usable but never scored; missing outcome is excluded).
        by_label = {case["fixtureLabel"]: case for case in eval_cases}
        contract_ids = result["caseIdsByContractStatus"]
        self.assertEqual(
            contract_ids["usable"],
            [by_label[label]["caseId"] for label in ("u1", "u2", "d1")])
        self.assertEqual(contract_ids["fallback"], [by_label["f1"]["caseId"]])
        self.assertEqual(
            contract_ids["excluded"],
            [by_label[label]["caseId"] for label in ("x1", "m1")])
        self.assertEqual(contract_ids["official_status_zero"],
                         [by_label["o1"]["caseId"]])
        prediction_ids = result["caseIdsByPredictionStatus"]
        self.assertEqual(
            prediction_ids["usable"],
            [by_label[label]["caseId"] for label in ("u1", "u2", "o1", "d1")])
        self.assertEqual(prediction_ids["fallback"],
                         [by_label["f1"]["caseId"]])
        self.assertEqual(prediction_ids["excluded"],
                         [by_label[label]["caseId"] for label in ("x1", "m1")])
        self.assertEqual(prediction_ids["official_status_zero"],
                         [by_label["o1"]["caseId"]])
        statuses = {entry["caseId"]: entry
                    for entry in result["casePredictionStatuses"]}
        override = statuses[by_label["o1"]["caseId"]]
        self.assertEqual(override["predictionStatus"], "usable")
        self.assertEqual(override["contractStatus"], "official_status_zero")
        self.assertEqual(override["rawStatus"], "official_status_zero")
        self.assertTrue(override["overrideApplied"])
        self.assertEqual(override["reasons"], ["official_status_override"])
        self.assertEqual(override["usableDrawCount"], 6)
        dnp = statuses[by_label["d1"]["caseId"]]
        self.assertEqual(dnp["predictionStatus"], "usable")
        self.assertEqual(dnp["contractStatus"], "usable")
        self.assertEqual(dnp["scoringExcludedReason"], "outcome_not_played:dnp")
        self.assertEqual(dnp["usableDrawCount"], 6)
        missing = statuses[by_label["m1"]["caseId"]]
        self.assertEqual(missing["predictionStatus"], "excluded")
        self.assertEqual(missing["contractStatus"], "excluded")
        self.assertEqual(missing["rawStatus"], "missing_outcome_record")
        self.assertEqual(missing["reasons"], ["missing_outcome_record"])
        self.assertEqual(missing["usableDrawCount"], 0)

    def test_raw_box_fallback_coherent_lines_and_score_only_omits_boxes(self):
        cases, outcomes, eval_cases, modes = self._provider_dataset()
        # Restrict to two unavailable/excluded cases so both become released
        # fallbacks under the raw-box and score-only adapters below.
        chosen = [case for case in eval_cases
                  if case["fixtureLabel"] in ("u2", "e1")]
        selected_cases = [case for case in cases
                          if case["split"] == "training"] + chosen
        line = tr.fixed_box_line(pts=17, fgm=6, fga=12, fg3m=2, fg3a=4,
                                 ftm=3, fta=4, oreb=1, dreb=5, ast=4, stl=1,
                                 blk=1, tov=2, pf=2, tf=0, ff=0)
        provider = _BoxReleasedProvider(line=line, minutes=27.5)
        weights = dict(mr.PRIMARY_WEIGHTS)
        box_candidate = _ScoreComponentCandidate(
            output_kind="rescoreable_box", mode="excluded")
        raw_result = mr.run_replay(
            box_candidate, cases=copy.deepcopy(selected_cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=5, scoring_weights=weights, released_provider=provider,
            thresholds=[5.0, 10.0], bootstrap_replicates=3,
            include_case_lists=True)
        self.assertEqual(raw_result["caseCounts"]["fallbackPredictionCases"], 2)
        self.assertEqual(raw_result["caseCounts"]["fallbackScoredCases"], 2)
        self.assertEqual(
            raw_result["releasedFallback"]["exactReferenceDistributionMatches"], 2)
        self.assertEqual(raw_result["releasedFallback"]["cases"], 2)
        self.assertEqual(raw_result["releasedFallback"]["scoredCases"], 2)
        self.assertEqual(raw_result["releasedFallback"]["sourceVersionCounts"],
                         {"released_box_simulator@released-box-simulator-1": 2})
        self.assertEqual(raw_result["fallbackReasons"],
                         {"component_candidate_unavailable": 2})
        fallback_metrics = raw_result["metrics"]["fallback"]
        self.assertEqual(fallback_metrics["cases"], 2)
        self.assertIn("ast", fallback_metrics["componentMetrics"])
        self.assertIn("dreb", fallback_metrics["componentMetrics"])
        ast_metric = fallback_metrics["componentMetrics"]["ast"]
        expected_line_fields = {
            field: [int(line[field])] * 5 for field in model.COUNTS}
        for outcome in [outcomes[case["outcomeId"]] for case in chosen]:
            expected_component = mr.component_probability_metrics(
                expected_line_fields, mf.outcome_line_for_scoring(outcome))
            if "ast" in expected_component:
                self.assertAlmostEqual(
                    ast_metric["meanPredictedP1Plus"],
                    expected_component["ast"]["p1Plus"], places=12)
                self.assertAlmostEqual(
                    ast_metric["meanPredictedP2Plus"],
                    expected_component["ast"]["p2Plus"], places=12)
        self.assertIsNotNone(fallback_metrics["minutesMetrics"])
        expected_minutes_crps = np.mean([
            abs(27.5 - float(outcomes[case["outcomeId"]]["minutes"]))
            for case in chosen])
        self.assertAlmostEqual(fallback_metrics["minutesMetrics"]["crps"],
                               float(expected_minutes_crps), places=12)
        expected_line_score = model.score(line, weights)
        expected_crps = np.mean([
            mr.case_score_metrics(
                np.full(5, expected_line_score), 
                mf.score_outcome(outcomes[case["outcomeId"]], weights),
                raw_result["thresholds"])["crps"]
            for case in chosen])
        self.assertAlmostEqual(fallback_metrics["metrics"]["crps"],
                               float(expected_crps), places=12)
        statuses = {entry["caseId"]: entry
                    for entry in raw_result["casePredictionStatuses"]}
        for case in chosen:
            entry = statuses[case["caseId"]]
            self.assertEqual(entry["predictionStatus"], "fallback")
            self.assertEqual(entry["contractStatus"], "fallback")
            self.assertTrue(entry["releasedFallback"])
            self.assertEqual(entry["forecastBasis"], "released_model_fallback")
            meta = entry["fallbackMetadata"]
            self.assertEqual(meta["source"], "released_box_simulator")
            self.assertEqual(meta["version"], "released-box-simulator-1")
            self.assertEqual(meta["reason"], "component_candidate_unavailable")
            self.assertEqual(meta["usableDrawCount"], 5)
            self.assertTrue(meta["delegatedToReleased"])
            self.assertFalse(meta["independentEvidence"])
        # Direct coherence checks: raw-box candidate receives whole lines and
        # minutes; score-only candidate receives neither boxes nor minutes.
        u2_case = next(case for case in chosen
                       if case["fixtureLabel"] == "u2")
        u2_seed = int(u2_case["seed"])
        reference = mr._released_reference_predict(
            provider, u2_case, 5, u2_seed, weights,
            mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(reference["boxScoreDraws"],
                         {field: [int(line[field])] * 5
                          for field in model.COUNTS})
        self.assertEqual(reference["minutesDraws"], [27.5] * 5)
        nx = model.score(line, weights)
        self.assertEqual(reference["scoreDraws"].tolist(), [nx] * 5)
        raw_fallback = mr._released_fallback_output(
            box_candidate, u2_case, reference, 5, u2_seed, weights,
            mr.PRIMARY_SCORING_VERSION, "2027-01-04",
            "component_candidate_unavailable")
        self.assertEqual(raw_fallback["coverage"]["boxLinePolicy"],
                         "coherent_whole_released_box_lines")
        self.assertEqual(raw_fallback["coverage"]["boxScoreDrawsSource"],
                         "released_box_simulator")
        self.assertIn("boxScoreDraws", raw_fallback)
        self.assertIn("minutesDraws", raw_fallback)
        self.assertEqual(raw_fallback["minutesDraws"], [27.5] * 5)
        for field in model.COUNTS:
            self.assertEqual(raw_fallback["boxScoreDraws"][field],
                             [int(line[field])] * 5)
        raw_validation = mr.validate_candidate_output(
            raw_fallback, u2_case, draw_count=5, scoring_weights=weights,
            expected_seed=u2_seed, allow_rescore=False)
        self.assertEqual(raw_validation["contractStatus"], "fallback")
        self.assertEqual(raw_validation["drawCount"], 5)
        self.assertEqual(raw_validation["scoreDraws"].tolist(), [nx] * 5)
        score_candidate = _ScoreComponentCandidate(
            output_kind="score_only", mode="unavailable")
        score_fallback = mr._released_fallback_output(
            score_candidate, u2_case, reference, 5, u2_seed, weights,
            mr.PRIMARY_SCORING_VERSION, "2027-01-04",
            "component_candidate_unavailable")
        self.assertEqual(score_fallback["coverage"]["boxLinePolicy"],
                         "score_only_no_boxes_or_minutes_invented")
        self.assertNotIn("boxScoreDraws", score_fallback)
        self.assertNotIn("minutesDraws", score_fallback)
        score_validation = mr.validate_candidate_output(
            score_fallback, u2_case, draw_count=5, scoring_weights=weights,
            expected_seed=u2_seed, allow_rescore=False)
        self.assertEqual(score_validation["contractStatus"], "fallback")
        self.assertEqual(score_validation["scoreDraws"].tolist(), [nx] * 5)
        # Replaying the score-only adapter against the box-capable provider
        # must not leak boxes or minutes into outputs/metrics.
        score_result = mr.run_replay(
            score_candidate, cases=copy.deepcopy(selected_cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=5, scoring_weights=weights, released_provider=provider,
            thresholds=[5.0, 10.0], bootstrap_replicates=3)
        self.assertEqual(score_result["caseCounts"]["fallbackScoredCases"], 2)
        self.assertEqual(
            score_result["releasedFallback"]["exactReferenceDistributionMatches"], 2)
        self.assertEqual(score_result["metrics"]["fallback"]["componentMetrics"], {})
        self.assertIsNone(score_result["metrics"]["fallback"]["minutesMetrics"])
        self.assertAlmostEqual(
            score_result["metrics"]["fallback"]["metrics"]["crps"],
            float(expected_crps), places=12)
        # Incomplete whole line from provider: fail closed, never synthesize
        # partial stat columns or zero draws.
        incomplete_provider = _BoxReleasedProvider(line=line, minutes=27.5)
        incomplete_provider.line.pop("tf")
        incomplete = mr.run_replay(
            box_candidate, cases=copy.deepcopy(selected_cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=5, scoring_weights=weights,
            released_provider=incomplete_provider, thresholds=[5.0, 10.0],
            bootstrap_replicates=3)
        self.assertEqual(incomplete["caseCounts"]["fallbackPredictionCases"], 0)
        self.assertEqual(incomplete["caseCounts"]["excludedPredictionCases"], 2)
        self.assertTrue(any(
            "released_provider_invalid_box_lines" in key
            for key in incomplete["excludedReasons"]))

    def test_components_fixture_missing_head_and_empirical_fallback_with_provider(self):
        package = mf.load_fixture_package(tc.FIXTURE_PATH)
        dataset = mf.build_fixture_dataset(package, "fixture_primary")
        base = dict(
            minutes_head=mc.FixtureMinutesHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=mc.donor_pool_from_fixture_package(package),
            evidence_kind="fixture_mock",
            training_cutoff=mc.FIXTURE_TRAINING_CUTOFF)
        replay_kwargs = dict(
            cases=copy.deepcopy(dataset["cases"]),
            outcomes=dataset["outcomes"],
            evaluation_split="fixture_validation", training_split="training",
            draw_count=6, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            scoring_version=mr.PRIMARY_SCORING_VERSION,
            league="fixture-league-primary", bootstrap_replicates=3,
            include_case_lists=True)
        excluded = mr.run_replay(
            mc.ComponentsCandidate(shooting_head=None, fallback_mode="exclude",
                                   **base), **replay_kwargs)
        excluded_counts = excluded["caseCounts"]
        self.assertEqual(excluded_counts["evaluationCases"], 15)
        self.assertEqual(excluded_counts["usablePredictionCases"], 1)
        self.assertEqual(excluded_counts["excludedPredictionCases"], 14)
        self.assertEqual(excluded_counts["fallbackPredictionCases"], 0)
        self.assertEqual(excluded_counts["usableScoredCases"], 1)
        self.assertEqual(excluded_counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(excluded_counts["releasedFallbackPredictionCases"], 0)
        self.assertEqual(
            excluded["excludedReasons"],
            {"shooting head unavailable|no_origin_valid_released_comparator:"
             "not_configured": 14})
        self.assertEqual(
            excluded["releasedFallback"]["failureReasons"],
            {"no_origin_valid_released_comparator:not_configured": 14})
        self.assertEqual(excluded["fallbackReasons"], {})
        self.assertEqual(excluded["metrics"]["fallback"]["cases"], 0)
        self.assertEqual(excluded["metrics"]["usable"]["cases"], 1)
        self.assertEqual(excluded["baselineReference"]["role"],
                         "recent_empirical_baseline_diagnostic")
        self.assertFalse(excluded["baselineReference"]["isReleasedComparator"])
        self.assertFalse(
            excluded["releasedFallback"]["releasedProviderConfigured"])
        # With the released comparator provider, the same missing-head cases
        # become exact released-model fallbacks (never fabricated zeros).
        provider = mpc.StubReleasedProvider(
            base_score=19.0, spread=9.0, seed_salt=4)
        with_provider = mr.run_replay(
            mc.ComponentsCandidate(shooting_head=None, fallback_mode="exclude",
                                   **base),
            released_provider=provider, **replay_kwargs)
        counts = with_provider["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 15)
        self.assertEqual(counts["usablePredictionCases"], 1)
        self.assertEqual(counts["fallbackPredictionCases"], 14)
        self.assertEqual(counts["excludedPredictionCases"], 0)
        self.assertEqual(counts["usableScoredCases"], 1)
        self.assertEqual(counts["fallbackScoredCases"], 11)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 14)
        self.assertEqual(counts["releasedFallbackScoredCases"], 11)
        self.assertEqual(counts["officialStatusZeroPredictionCases"], 1)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(counts["allEligibleScoredCases"], 12)
        self.assertEqual(counts["commonUsableScoredCases"], 0)
        self.assertEqual(with_provider["fallbackReasons"],
                         {"shooting head unavailable": 14})
        self.assertEqual(with_provider["fallbackSources"],
                         {"stub_released_simulator": 14})
        self.assertEqual(with_provider["fallbackVersions"],
                         {"stub-released-simulator-1": 14})
        self.assertEqual(with_provider["excludedReasons"], {})
        released = with_provider["releasedFallback"]
        self.assertEqual(released["cases"], 14)
        self.assertEqual(released["scoredCases"], 11)
        self.assertEqual(released["exactReferenceDistributionMatches"], 14)
        self.assertEqual(
            released["sourceVersionCounts"],
            {"stub_released_simulator@stub-released-simulator-1": 14})
        self.assertEqual(released["reasonCounts"],
                         {"shooting head unavailable": 14})
        self.assertEqual(released["failureReasons"], {})
        self.assertFalse(released["isProductionComparator"])
        self.assertEqual(with_provider["baselineReference"]["role"],
                         "released_comparator_provider")
        self.assertEqual(with_provider["baselineReference"]["providerKind"],
                         "fixture_stub")
        self.assertTrue(
            with_provider["baselineReference"]["isReleasedComparator"])
        self.assertFalse(
            with_provider["baselineReference"]
            ["isProductionEquivalentComparator"])
        fallback_statuses = [
            entry for entry in with_provider["casePredictionStatuses"]
            if entry["predictionStatus"] == "fallback"]
        dnp_fallbacks = [
            entry for entry in fallback_statuses
            if entry["scoringExcludedReason"]]
        self.assertEqual(len(dnp_fallbacks), 3)
        for entry in dnp_fallbacks:
            self.assertTrue(
                entry["scoringExcludedReason"].startswith("outcome_not_played:"))
            self.assertEqual(entry["usableDrawCount"], 6)
        first = fallback_statuses[0]
        self.assertTrue(first["releasedFallback"])
        self.assertEqual(first["forecastBasis"], "released_model_fallback")
        meta = first["fallbackMetadata"]
        self.assertEqual(meta["source"], "stub_released_simulator")
        self.assertEqual(meta["version"], "stub-released-simulator-1")
        self.assertEqual(meta["reason"], "shooting head unavailable")
        self.assertEqual(meta["usableDrawCount"], 6)
        self.assertEqual(meta["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        self.assertEqual(with_provider["metrics"]["fallback"]["cases"], 11)
        # Candidate-declared empirical donor fallback remains a genuine
        # fallback (never zero, never conflated with the released comparator).
        empirical = mr.run_replay(
            mc.ComponentsCandidate(shooting_head=None,
                                   fallback_mode="empirical_donor", **base),
            **replay_kwargs)
        empirical_counts = empirical["caseCounts"]
        self.assertEqual(empirical_counts["evaluationCases"], 15)
        self.assertEqual(empirical_counts["usablePredictionCases"], 1)
        self.assertEqual(empirical_counts["fallbackPredictionCases"], 14)
        self.assertEqual(empirical_counts["excludedPredictionCases"], 0)
        self.assertEqual(empirical_counts["usableScoredCases"], 1)
        self.assertEqual(empirical_counts["fallbackScoredCases"], 11)
        self.assertEqual(empirical_counts["releasedFallbackPredictionCases"], 0)
        self.assertEqual(empirical["fallbackReasons"],
                         {"all_empirical_donor_fallback": 14})
        self.assertEqual(empirical["fallbackSources"],
                         {"boosted_components_composer": 14})
        self.assertEqual(empirical["fallbackVersions"],
                         {mc.COMPOSER_VERSION: 14})
        self.assertEqual(empirical["excludedReasons"], {})
        self.assertEqual(empirical["releasedFallback"]["cases"], 0)
        self.assertEqual(empirical["metrics"]["fallback"]["cases"], 11)
        self.assertIsNotNone(
            empirical["metrics"]["fallback"]["componentMetrics"])
        self.assertTrue(empirical["metrics"]["fallback"]["componentMetrics"])
        self.assertIsNotNone(empirical["metrics"]["fallback"]["minutesMetrics"])
        empirical_entry = next(
            entry for entry in empirical["casePredictionStatuses"]
            if entry["predictionStatus"] == "fallback")
        self.assertFalse(empirical_entry["releasedFallback"])
        empirical_meta = empirical_entry["fallbackMetadata"]
        self.assertEqual(empirical_meta["source"], "boosted_components_composer")
        self.assertEqual(empirical_meta["version"], mc.COMPOSER_VERSION)
        self.assertEqual(empirical_meta["reason"],
                         "all_empirical_donor_fallback")
        self.assertEqual(empirical_meta["usableDrawCount"], 6)
        self.assertFalse(empirical_meta["delegatedToReleased"])
        self.assertTrue(empirical_meta["independentEvidence"])

    def test_forest_thin_support_and_unavailable_cases(self):
        candidate, donor_outcomes, donors = ff.build_synthetic_audit_candidate()
        first_col = candidate._selected_columns[0]
        second_col = candidate._selected_columns[1]
        thin_case = ff._audit_case(
            "forest_thin",
            feature_values={first_col: 10.0, second_col: 0.0},
            target_date="2026-02-01", player="pThin", team="T1",
            game="gThin")
        no_raw_case = ff._audit_case(
            "forest_no_raw",
            feature_values={first_col: 10.0, second_col: 10.0},
            target_date="2025-12-01",
            origin="2025-11-30T12:00:00+00:00",
            player="pNoRaw", team="T1", game="gNoRaw")
        for case in (thin_case, no_raw_case):
            case["split"] = "forest_eval"
        outcomes = dict(donor_outcomes)
        for case in (thin_case, no_raw_case):
            outcome = ff._audit_outcome(
                case["targetDate"], case["gameId"], case["playerId"],
                case["team"], 30.0,
                tr.fixed_box_line(pts=16, fgm=6, fga=12, fg3m=1, fg3a=3,
                                  ftm=3, fta=4, oreb=1, dreb=4, ast=3, stl=1,
                                  blk=1, tov=2, pf=2, tf=0, ff=0))
            self.assertEqual(outcome["outcomeId"], case["outcomeId"])
            outcomes[outcome["outcomeId"]] = outcome
        weights = dict(mr.PRIMARY_WEIGHTS)
        thin_sim = candidate.simulate_case(
            thin_case, draw_count=10, seed=int(thin_case["seed"]),
            scoring_weights=weights)
        self.assertEqual(thin_sim["status"], "fallback")
        self.assertEqual(thin_sim["reason"],
                         "thin_support_mixed_raw_simulator")
        self.assertEqual(thin_sim["drawCounts"], {"forest": 1, "raw": 9})
        self.assertEqual(thin_sim["output"]["coverage"]["status"], "fallback")
        self.assertEqual(len(thin_sim["output"]["boxScoreDraws"]["pts"]), 10)
        self.assertEqual(len(thin_sim["output"]["minutesDraws"]), 10)
        self.assertTrue(any(
            value != 0.0 for value in thin_sim["output"]["scoreDraws"]))
        no_raw_sim = candidate.simulate_case(
            no_raw_case, draw_count=10, seed=int(no_raw_case["seed"]),
            scoring_weights=weights)
        self.assertTrue(no_raw_sim["unavailable"])
        self.assertEqual(no_raw_sim["status"], "excluded")
        # Integration consumer-time validation rejects cases whose origin is
        # not strictly after the fit cutoff before donor selection.
        self.assertEqual(no_raw_sim["reason"], "fit_cutoff_not_before_origin")
        for key in ("scoreDraws", "boxScoreDraws", "minutesDraws"):
            self.assertNotIn(key, no_raw_sim["output"])
        replay_kwargs = dict(
            cases=copy.deepcopy([thin_case, no_raw_case]), outcomes=outcomes,
            evaluation_split="forest_eval", training_split="forest_training",
            draw_count=10, scoring_weights=weights, fit=False,
            thresholds=[5.0, 10.0], bootstrap_replicates=3,
            include_case_lists=True)
        no_provider = mr.run_replay(candidate, **replay_kwargs)
        counts = no_provider["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 2)
        self.assertEqual(counts["fallbackPredictionCases"], 1)
        self.assertEqual(counts["excludedPredictionCases"], 1)
        self.assertEqual(counts["fallbackScoredCases"], 1)
        self.assertEqual(counts["usableScoredCases"], 0)
        self.assertEqual(no_provider["fallbackReasons"],
                         {"thin_support_mixed_raw_simulator": 1})
        self.assertEqual(
            no_provider["excludedReasons"],
            {"fit_cutoff_not_before_origin|no_origin_valid_released_"
             "comparator:not_configured": 1})
        self.assertEqual(
            no_provider["releasedFallback"]["failureReasons"],
            {"no_origin_valid_released_comparator:not_configured": 1})
        fallback_metrics = no_provider["metrics"]["fallback"]
        self.assertEqual(fallback_metrics["cases"], 1)
        self.assertTrue(fallback_metrics["componentMetrics"])
        self.assertIsNotNone(fallback_metrics["minutesMetrics"])
        statuses = {entry["caseId"]: entry
                    for entry in no_provider["casePredictionStatuses"]}
        thin_entry = statuses[thin_case["caseId"]]
        self.assertEqual(thin_entry["predictionStatus"], "fallback")
        self.assertEqual(thin_entry["contractStatus"], "fallback")
        self.assertFalse(thin_entry["releasedFallback"])
        self.assertIn("thin_support_mixed_raw_simulator",
                      thin_entry["forecastBasis"])
        self.assertEqual(thin_entry["fallbackMetadata"]["usableDrawCount"], 10)
        self.assertFalse(thin_entry["fallbackMetadata"]["delegatedToReleased"])
        no_raw_entry = statuses[no_raw_case["caseId"]]
        self.assertEqual(no_raw_entry["predictionStatus"], "excluded")
        self.assertEqual(no_raw_entry["contractStatus"], "excluded")
        self.assertEqual(no_raw_entry["usableDrawCount"], 0)
        self.assertIn("fit_cutoff_not_before_origin",
                      no_raw_entry["reasons"])
        self.assertIn(
            "no_origin_valid_released_comparator:not_configured",
            no_raw_entry["reasons"])
        # With a released comparator provider, the unavailable raw-box case
        # becomes a released score-only fallback (no invented boxes/minutes)
        # while the candidate's genuine thin-support fallback is preserved.
        provider = mpc.StubReleasedProvider(
            base_score=17.0, spread=8.0, seed_salt=5)
        with_provider = mr.run_replay(
            candidate, released_provider=provider, **replay_kwargs)
        with_counts = with_provider["caseCounts"]
        # Under integration consumer-time validation the stale-origin case is
        # rejected at the candidate evidence boundary; a released fallback
        # output cannot launder an invalid fit cutoff, so it stays excluded.
        self.assertEqual(with_counts["fallbackPredictionCases"], 1)
        self.assertEqual(with_counts["excludedPredictionCases"], 1)
        self.assertEqual(with_counts["fallbackScoredCases"], 1)
        self.assertEqual(with_counts["releasedFallbackPredictionCases"], 0)
        self.assertEqual(with_counts["releasedFallbackScoredCases"], 0)
        self.assertEqual(
            with_provider["releasedFallback"]
            ["exactReferenceDistributionMatches"], 0)
        self.assertEqual(with_provider["fallbackReasons"], {
            "thin_support_mixed_raw_simulator": 1})
        self.assertEqual(
            with_provider["releasedFallback"]["failureReasons"],
            {"no_origin_valid_released_comparator:"
             "fallback_output_invalid_evidence:fit_cutoff_not_before_origin": 1})
        released_entry = {
            entry["caseId"]: entry
            for entry in with_provider["casePredictionStatuses"]}[
                no_raw_case["caseId"]]
        self.assertEqual(released_entry["predictionStatus"], "excluded")
        self.assertFalse(released_entry["releasedFallback"])
        self.assertEqual(with_provider["metrics"]["fallback"]["cases"], 1)

    def test_reference_roles_empirical_baseline_candidate_and_a17a_alignment(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        outcomes = {}
        training_cases = []
        for index, (day, pid, game, pts) in enumerate([
                ("2027-01-02", "p1", "g1", 10),
                ("2027-01-03", "p1", "g2", 20),
                ("2027-01-04", "p2", "g3", 30)]):
            line = tr.fixed_box_line(pts=pts)
            outcome = tr.make_outcome(day, pid, game, line=line, minutes=26.0)
            outcomes[outcome["outcomeId"]] = outcome
            case = tr.make_case(day, pid, game, split="training")
            case["split"] = "training"
            training_cases.append(case)
        baseline = mr.RecentEmpiricalBaseline(outcomes, scoring_weights=weights)
        case = tr.make_case("2027-01-10", "p1", "g1",
                            origin="2027-01-09T12:00:00+00:00")
        result = baseline.predict(case, 6, 123, weights)
        self.assertEqual(len(result["scoreDraws"]), 6)
        allowed = {model.score(tr.fixed_box_line(pts=10), weights),
                   model.score(tr.fixed_box_line(pts=20), weights)}
        self.assertTrue(set(float(value) for value in result["scoreDraws"]) <= allowed)
        self.assertEqual(result["provenance"]["source"], "player_recent_scores")
        self.assertEqual(result["provenance"]["historyOutcomes"], 2)
        self.assertEqual(result["provenance"]["strictDateCutoff"], "2027-01-09")
        self.assertEqual(result["coverage"]["status"], "usable")
        same_date = copy.deepcopy(case)
        same_date["origin"] = "2027-01-03T12:00:00+00:00"
        same_date["informationCutoff"] = same_date["origin"]
        same_date["knownDateBound"] = same_date["origin"]
        strict = baseline.predict(same_date, 6, 124, weights)
        self.assertEqual(strict["provenance"]["historyOutcomes"], 1)
        self.assertTrue(all(float(value) == model.score(
            tr.fixed_box_line(pts=10), weights)
            for value in strict["scoreDraws"]))
        none_bound = copy.deepcopy(case)
        none_bound["origin"] = "2027-01-02T12:00:00+00:00"
        none_bound["informationCutoff"] = none_bound["origin"]
        none_bound["knownDateBound"] = none_bound["origin"]
        self.assertIsNone(baseline.predict(none_bound, 6, 125, weights))
        league_case = tr.make_case("2027-01-05", "p2", "g3",
                                   origin="2027-01-04T12:00:00+00:00")
        league_case.pop("knownDateBound", None)
        league = baseline.predict(league_case, 6, 126, weights)
        self.assertEqual(league["provenance"]["source"],
                         "league_pool_fallback_scores")
        self.assertEqual(league["coverage"]["status"], "fallback")
        self.assertEqual(league["provenance"]["historyOutcomes"], 2)
        self.assertNotIn(model.score(tr.fixed_box_line(pts=30), weights),
            set(float(value) for value in league["scoreDraws"]))
        # EmpiricalBaselineCandidate: unavailable/no draws when unfitted or no
        # strictly earlier outcome; usable fitted distribution otherwise.
        candidate = mr.EmpiricalBaselineCandidate()
        unfitted = candidate.predict(case, 6, 9, weights)
        self.assertNotIn("scoreDraws", unfitted)
        self.assertNotIn("boxScoreDraws", unfitted)
        self.assertNotIn("minutesDraws", unfitted)
        self.assertEqual(unfitted["forecastBasis"],
                         "empirical_recent_scores_unavailable")
        self.assertEqual(unfitted["coverage"]["status"], "unavailable")
        self.assertEqual(unfitted["coverage"]["reason"], "not_fitted")
        self.assertEqual(unfitted["predictionOutcome"]["status"], "excluded")
        self.assertEqual(unfitted["predictionOutcome"]["rawStatus"], "unavailable")
        self.assertEqual(unfitted["predictionOutcome"]["usableDrawCount"], 0)
        unfitted_validation = mr.validate_candidate_output(
            unfitted, case, draw_count=6, scoring_weights=weights,
            expected_seed=9, allow_rescore=False)
        self.assertEqual(unfitted_validation["contractStatus"], "excluded")
        self.assertEqual(unfitted_validation["drawCount"], 0)
        self.assertIsNone(unfitted_validation["scoreDraws"])
        candidate.fit(training_cases, outcomes, scoring_weights=weights,
                      training_cutoff="2027-01-05")
        fitted = candidate.predict(case, 6, 9, weights)
        self.assertNotIn("boxScoreDraws", fitted)
        self.assertNotIn("minutesDraws", fitted)
        self.assertEqual(fitted["forecastBasis"], "empirical_recent_scores")
        self.assertEqual(fitted["coverage"]["status"], "usable")
        self.assertEqual(len(fitted["scoreDraws"]), 6)
        self.assertTrue(set(float(value) for value in fitted["scoreDraws"]) <= allowed)
        self.assertEqual(fitted["predictionOutcome"]["status"], "usable")
        self.assertEqual(fitted["predictionOutcome"]["usableDrawCount"], 6)
        fitted_validation = mr.validate_candidate_output(
            fitted, case, draw_count=6, scoring_weights=weights,
            expected_seed=9, allow_rescore=False)
        self.assertEqual(fitted_validation["contractStatus"], "usable")
        early_case = tr.make_case(
            "2027-01-01", "p1", "g1", origin="2026-12-31T12:00:00+00:00")
        early = candidate.predict(early_case, 6, 9, weights)
        self.assertNotIn("scoreDraws", early)
        self.assertEqual(early["coverage"]["reason"],
                         "fit_cutoff_not_before_origin")
        early_validation = mr.validate_candidate_output(
            early, early_case, draw_count=6, scoring_weights=weights,
            expected_seed=9, allow_rescore=False)
        self.assertEqual(early_validation["contractStatus"], "excluded")
        # Replay with the empirical adapter itself: early case has no
        # distribution and is excluded, never zero-filled or graded.
        eval_outcomes = dict(outcomes)
        for day, pid, game in [("2027-01-10", "p1", "g1"),
                               ("2027-01-01", "p1", "g9")]:
            line = tr.fixed_box_line(pts=15)
            outcome = tr.make_outcome(day, pid, game, line=line)
            eval_outcomes[outcome["outcomeId"]] = outcome
        future_case = tr.make_case(
            "2027-01-10", "p1", "g1", origin="2027-01-09T12:00:00+00:00",
            split="reserved_diagnostic")
        early_eval_case = tr.make_case(
            "2027-01-01", "p1", "g9", origin="2026-12-31T12:00:00+00:00",
            split="reserved_diagnostic")
        replay_result = mr.run_replay(
            mr.EmpiricalBaselineCandidate(),
            cases=training_cases + [future_case, early_eval_case],
            outcomes=eval_outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=6, scoring_weights=weights, thresholds=[5.0, 10.0],
            bootstrap_replicates=3, include_case_lists=True)
        self.assertEqual(replay_result["caseCounts"]["scoredPlayedCases"], 1)
        self.assertEqual(replay_result["caseCounts"]["usableScoredCases"], 1)
        self.assertEqual(
            replay_result["caseCounts"]["excludedPredictionCases"], 1)
        self.assertEqual(replay_result["metrics"]["usable"]["cases"], 1)
        self.assertIn(
            "fit_cutoff_not_before_origin|no_origin_valid_released_comparator:"
            "not_configured", replay_result["excludedReasons"])
        # A17a shared fixture alignment: scoring configuration identity and
        # played/nonappearance distinctions match the A04a contract.
        a17a = json.loads(
            (A17A_FIXTURE_DIR / "result_evidence_fixture.json").read_text(
                encoding="utf-8"))
        selected = copy.deepcopy(
            a17a["scoringConfigs"]["selected_real_sleeper"]["weights"])
        self.assertEqual(selected, dict(mr.PRIMARY_WEIGHTS))
        self.assertEqual(model.scoring_version(selected),
                         mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(model.scoring_version(selected),
                         "37f110a6426b573b")
        zero_discipline = a17a["scoringConfigs"]["selected_zero_discipline"]["weights"]
        self.assertNotEqual(model.scoring_version(zero_discipline),
                            mr.PRIMARY_SCORING_VERSION)
        alternate_minutes = a17a["scoringConfigs"]["alternate_minute_weighted"]["weights"]
        self.assertIn("min", alternate_minutes)
        self.assertNotEqual(model.scoring_version(alternate_minutes),
                            mr.PRIMARY_SCORING_VERSION)
        identity = mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION, selected)
        self.assertEqual(selected, dict(mr.PRIMARY_WEIGHTS))
        self.assertEqual(identity["scoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(
            identity["scoringWeightsSha256"],
            mpc.scoring_identity(mr.PRIMARY_SCORING_VERSION,
                                 mr.PRIMARY_WEIGHTS)["scoringWeightsSha256"])
        played_case = next(
            item for item in a17a["cases"]
            if item["caseId"] == "verified_played_with_discipline_nonzero_real_weights")
        record = played_case["record"]
        line = {field: record[field] for field in model.COUNTS}
        self.assertAlmostEqual(
            model.score(line, selected),
            played_case["expected"]["computedFpts"], places=6)
        dnp_case = next(
            item for item in a17a["cases"]
            if item["caseId"] == "documented_dnp_zero_minutes")
        self.assertEqual(dnp_case["expected"]["gradeAvailability"],
                         "excluded_verified_nonappearance")
        self.assertFalse(dnp_case["expected"]["authoritativeEligible"])
        dnp_outcome = tr.make_outcome(
            "2027-01-10", "pDnp", "gDnp", played=False, status="dnp")
        self.assertIsNone(mf.score_outcome(dnp_outcome, selected))

    def test_released_provider_a03b_fixture_contract_and_replay(self):
        signature_path = A03B_FIXTURE_DIR / "provider_signature.json"
        fixture_path = A03B_FIXTURE_DIR / "provider_fixture.json"
        signature_sha = hashlib.sha256(signature_path.read_bytes()).hexdigest()
        fixture_sha = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
        checksums = {}
        for line in (A03B_FIXTURE_DIR / "SHA256SUMS").read_text(
                encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split()
                checksums[name] = digest
        self.assertEqual(checksums["provider_signature.json"], signature_sha)
        self.assertEqual(checksums["provider_fixture.json"], fixture_sha)
        signature, fixture = _load_a03b_fixture()
        self.assertEqual(signature["fixtureFileSha256"], fixture_sha)
        self.assertEqual(signature["providerContractVersion"],
                         mpc.RELEASED_PROVIDER_CONTRACT_VERSION)
        self.assertEqual(fixture["contractVersion"],
                         mpc.RELEASED_PROVIDER_CONTRACT_VERSION)
        self.assertEqual(fixture["provider"]["providerKind"], "fixture_stub")
        self.assertFalse(fixture["authoritative"])
        self.assertFalse(fixture["productionEquivalent"])
        self.assertEqual(fixture["defaultScoringWeights"],
                         dict(mr.PRIMARY_WEIGHTS))
        self.assertEqual(fixture["defaultScoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(model.scoring_version(fixture["alternateScoringWeights"]),
                         fixture["alternateScoringVersion"])
        provider = _A03bFixtureProvider()
        descriptor = mpc.provider_descriptor(provider)
        self.assertTrue(mpc.is_released_provider(provider))
        self.assertTrue(mpc.is_published_released_provider(provider))
        self.assertEqual(descriptor["providerId"],
                         "fixture_released_comparator_stub")
        self.assertEqual(descriptor["providerVersion"],
                         "a03b-fixture-provider-1")
        self.assertEqual(descriptor["providerKind"], "fixture_stub")
        self.assertEqual(descriptor["interfaceVersion"],
                         "released-comparator-provider-1")
        self.assertFalse(descriptor["authoritative"])
        self.assertFalse(descriptor["productionEquivalent"])
        self.assertTrue(descriptor["isFixtureStub"])
        self.assertFalse(descriptor["originValidated"])
        self.assertTrue(set(mpc.RELEASED_PROVIDER_REQUIRED_CAPABILITIES)
                        <= set(descriptor["capabilities"]))
        self.assertTrue(provider.describe())
        self.assertTrue(provider.source_fit_manifest())
        weights = dict(mr.PRIMARY_WEIGHTS)
        complete_case = _fixture_case("complete")
        complete_record = fixture["cases"][complete_case["caseId"]]
        invoke_complete = mpc.invoke_released_provider(
            provider, complete_case, draw_count=8,
            seed=int(complete_case["seed"]), scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertTrue(invoke_complete["originValid"])
        self.assertEqual(invoke_complete["originValidationMode"],
                         "published_provider_output_identity")
        self.assertEqual(invoke_complete["source"],
                         "fixture_released_comparator_stub")
        self.assertEqual(invoke_complete["version"], "a03b-fixture-provider-1")
        self.assertEqual(invoke_complete["providerKind"], "fixture_stub")
        self.assertFalse(invoke_complete["authoritative"])
        self.assertFalse(invoke_complete["productionEquivalent"])
        self.assertEqual(invoke_complete["scoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(invoke_complete["scoreDraws"],
                         [float(value) for value in complete_record["scoreDraws"]])
        self.assertEqual(invoke_complete["boxScoreDraws"],
                         complete_record["boxScoreDraws"])
        self.assertEqual(invoke_complete["minutesDraws"],
                         [float(value) for value in complete_record["minutesDraws"]])
        self.assertEqual(invoke_complete["usableDrawCount"], 8)
        self.assertEqual(invoke_complete["coverage"]["status"], "usable")
        # Partial-discipline fixture record is honest fallback coverage, not
        # silently promoted to usable evidence.
        partial_case = _fixture_case("partial_discipline")
        invoke_partial = mpc.invoke_released_provider(
            provider, partial_case, draw_count=8,
            seed=int(partial_case["seed"]), scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(invoke_partial["coverage"]["status"], "fallback")
        self.assertEqual(invoke_partial["coverage"]["reason"],
                         "DISCIPLINE_PARTIALLY_VERIFIED")
        self.assertEqual(invoke_partial["configurationClassification"],
                         "fixture_stub_non_production")
        # Official zero fixture record validates as official zero, never as a
        # fallback zero distribution.
        official_case = _fixture_case("official_zero")
        official = mpc.invoke_released_provider(
            provider, official_case, draw_count=8,
            seed=int(official_case["seed"]), scoring_weights=weights,
            scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertTrue(official["officialStatusZero"])
        self.assertTrue(official["externalZeroOverride"])
        self.assertEqual(official["scoreDraws"], [0.0] * 8)
        self.assertIsNone(official["boxScoreDraws"])
        self.assertIsNone(official["minutesDraws"])
        official_reference = mr._released_reference_predict(
            provider, official_case, 8, int(official_case["seed"]), weights,
            mr.PRIMARY_SCORING_VERSION)
        self.assertTrue(official_reference["officialStatusZero"])
        with self.assertRaises(mpc.ReleasedProviderError) as context:
            mr._released_fallback_output(
                _ScoreComponentCandidate(), official_case,
                official_reference, 8, int(official_case["seed"]), weights,
                mr.PRIMARY_SCORING_VERSION, "2027-01-05",
                "segmented_unavailable")
        self.assertEqual(context.exception.code,
                         "released_provider_official_zero_not_fallback")
        # Unavailable fixture record yields explicit error code/reason.
        unavailable_case = _fixture_case("unavailable")
        with self.assertRaises(mpc.ReleasedProviderError) as context:
            mpc.invoke_released_provider(
                provider, unavailable_case, draw_count=8,
                seed=int(unavailable_case["seed"]), scoring_weights=weights,
                scoring_version=mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(context.exception.code, "NO_PLAYED_HISTORY")
        # Alternate scoring rescore uses the same complete lines.
        alternate_weights = dict(fixture["alternateScoringWeights"])
        alternate_version = fixture["alternateScoringVersion"]
        rescored = mpc.invoke_released_provider(
            provider, complete_case, draw_count=8,
            seed=int(complete_case["seed"]),
            scoring_weights=alternate_weights,
            scoring_version=alternate_version)
        self.assertEqual(rescored["scoringVersion"], alternate_version)
        self.assertEqual(rescored["boxScoreDraws"],
                         complete_record["boxScoreDraws"])
        expected_alternate = [
            model.score({field: int(complete_record["boxScoreDraws"][field][index])
                         for field in model.COUNTS}, alternate_weights)
            for index in range(8)]
        self.assertEqual(rescored["scoreDraws"], expected_alternate)
        self.assertNotEqual(rescored["scoreDraws"],
                            [float(value) for value in complete_record["scoreDraws"]])
        # Direct helper outputs: whole lines/minutes for raw-box candidates,
        # none for score-only candidates, exact reference draws in both.
        reference = mr._released_reference_predict(
            provider, complete_case, 8, int(complete_case["seed"]), weights,
            mr.PRIMARY_SCORING_VERSION)
        self.assertEqual(reference["source"], "fixture_released_comparator_stub")
        self.assertEqual(reference["version"], "a03b-fixture-provider-1")
        self.assertEqual(reference["providerKind"], "fixture_stub")
        self.assertFalse(reference["productionEquivalent"])
        self.assertFalse(reference["authoritative"])
        expected_reference_scores = [float(value)
                                     for value in complete_record["scoreDraws"]]
        self.assertEqual(reference["scoreDraws"].tolist(),
                         expected_reference_scores)
        self.assertEqual(reference["boxScoreDraws"],
                         {field: [int(value) for value in complete_record[
                             "boxScoreDraws"][field]]
                          for field in model.COUNTS})
        self.assertEqual(reference["minutesDraws"],
                         [float(value) for value in complete_record["minutesDraws"]])
        score_candidate = _ScoreComponentCandidate(
            mode="excluded", output_kind="score_only")
        score_fallback = mr._released_fallback_output(
            score_candidate, complete_case, reference, 8,
            int(complete_case["seed"]), weights, mr.PRIMARY_SCORING_VERSION,
            "2027-01-05", "segmented_unavailable")
        self.assertEqual(score_fallback["coverage"]["boxLinePolicy"],
                         "score_only_no_boxes_or_minutes_invented")
        self.assertNotIn("boxScoreDraws", score_fallback)
        self.assertNotIn("minutesDraws", score_fallback)
        score_validation = mr.validate_candidate_output(
            score_fallback, complete_case, draw_count=8,
            scoring_weights=weights, expected_seed=int(complete_case["seed"]),
            allow_rescore=False)
        self.assertEqual(score_validation["contractStatus"], "fallback")
        self.assertEqual(score_validation["scoreDraws"].tolist(),
                         expected_reference_scores)
        score_meta = score_fallback["predictionOutcome"]["fallbackMetadata"]
        self.assertEqual(score_meta["source"], "fixture_released_comparator_stub")
        self.assertEqual(score_meta["version"], "a03b-fixture-provider-1")
        self.assertEqual(score_meta["provenance"]["providerKind"],
                         "fixture_stub")
        self.assertFalse(score_meta["provenance"]["productionEquivalent"])
        raw_candidate = _ScoreComponentCandidate(
            mode="excluded", output_kind="rescoreable_box")
        raw_fallback = mr._released_fallback_output(
            raw_candidate, complete_case, reference, 8,
            int(complete_case["seed"]), weights, mr.PRIMARY_SCORING_VERSION,
            "2027-01-05", "segmented_unavailable")
        self.assertEqual(raw_fallback["coverage"]["boxLinePolicy"],
                         "coherent_whole_released_box_lines")
        self.assertEqual(raw_fallback["boxScoreDraws"],
                         complete_record["boxScoreDraws"])
        self.assertEqual(raw_fallback["minutesDraws"],
                         [float(value) for value in complete_record["minutesDraws"]])
        raw_validation = mr.validate_candidate_output(
            raw_fallback, complete_case, draw_count=8,
            scoring_weights=weights, expected_seed=int(complete_case["seed"]),
            allow_rescore=False)
        self.assertEqual(raw_validation["contractStatus"], "fallback")
        self.assertEqual(raw_validation["scoreDraws"].tolist(),
                         expected_reference_scores)
        # Replay the fixture provider with a raw-box candidate that lacks its
        # model head: complete/partial-discipline cases fall back exactly;
        # unavailable stays excluded with explicit reason; official Out stays
        # official_status_zero.
        replay_cases, replay_outcomes, replay_modes = [], {}, {}
        for role, pid in [("complete", "900002"),
                          ("partial_discipline", "900004"),
                          ("official_zero", "900005"),
                          ("unavailable", "999999")]:
            case = _fixture_case(role)
            replay_cases.append(case)
            replay_outcomes[case["outcomeId"]] = _fixture_outcome(case)
            if pid == "900002":
                replay_modes[pid] = "unavailable"
            elif pid == "900004":
                replay_modes[pid] = "excluded"
            elif pid == "999999":
                replay_modes[pid] = "unavailable"
        raw_replay_candidate = _SegmentedCandidate(
            replay_modes, draw_value=10.0)
        raw_replay_candidate.outputKind = "rescoreable_box"
        fixture_provider = _A03bFixtureProvider()
        replay_result = mr.run_replay(
            raw_replay_candidate, cases=copy.deepcopy(replay_cases),
            outcomes=replay_outcomes, evaluation_split="fixture_a03b_eval",
            training_split="training", draw_count=8,
            scoring_weights=weights, scoring_version=mr.PRIMARY_SCORING_VERSION,
            released_provider=fixture_provider, thresholds=[5.0, 10.0],
            bootstrap_replicates=3, include_case_lists=True, fit=False)
        counts = replay_result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 4)
        self.assertEqual(counts["usablePredictionCases"], 1)
        self.assertEqual(counts["fallbackPredictionCases"], 2)
        self.assertEqual(counts["excludedPredictionCases"], 1)
        self.assertEqual(counts["usableScoredCases"], 1)
        self.assertEqual(counts["fallbackScoredCases"], 2)
        self.assertEqual(counts["officialStatusZeroPredictionCases"], 1)
        self.assertEqual(counts["officialStatusZeroScoredCases"], 1)
        self.assertEqual(counts["scoredPlayedCases"], 3)
        self.assertEqual(counts["allEligibleScoredCases"], 3)
        self.assertEqual(counts["commonUsableScoredCases"], 0)
        self.assertEqual(
            replay_result["coverageContract"]["counts"]
            ["usableStrictScoredCases"], 0)
        self.assertEqual(counts["releasedFallbackPredictionCases"], 2)
        self.assertEqual(counts["releasedFallbackScoredCases"], 2)
        self.assertEqual(counts["eligiblePlayedCases"], 4)
        self.assertEqual(replay_result["fallbackReasons"],
                         {"segmented_unavailable": 2})
        self.assertEqual(replay_result["fallbackSources"],
                         {"fixture_released_comparator_stub": 2})
        self.assertEqual(replay_result["fallbackVersions"],
                         {"a03b-fixture-provider-1": 2})
        self.assertEqual(
            replay_result["excludedReasons"],
            {"segmented_unavailable|no_origin_valid_released_comparator:"
             "NO_PLAYED_HISTORY": 1})
        released = replay_result["releasedFallback"]
        self.assertEqual(released["cases"], 2)
        self.assertEqual(released["scoredCases"], 2)
        self.assertEqual(released["exactReferenceDistributionMatches"], 2)
        self.assertEqual(released["sourceVersionCounts"],
                         {"fixture_released_comparator_stub@"
                          "a03b-fixture-provider-1": 2})
        self.assertEqual(released["reasonCounts"],
                         {"segmented_unavailable": 2})
        self.assertEqual(
            released["failureReasons"],
            {"no_origin_valid_released_comparator:NO_PLAYED_HISTORY": 1})
        self.assertEqual(released["providerKind"], "fixture_stub")
        self.assertFalse(released["isProductionComparator"])
        self.assertFalse(released["productionEquivalent"])
        self.assertEqual(released["providerDescriptor"]["providerId"],
                         "fixture_released_comparator_stub")
        self.assertEqual(
            released["providerDescriptor"]["interfaceVersion"],
            "released-comparator-provider-1")
        self.assertTrue(set(mpc.RELEASED_PROVIDER_REQUIRED_CAPABILITIES)
                        <= set(released["providerDescriptor"]["capabilities"]))
        baseline_ref = replay_result["baselineReference"]
        self.assertEqual(baseline_ref["role"], "released_comparator_provider")
        self.assertTrue(baseline_ref["isReleasedComparator"])
        self.assertFalse(baseline_ref["isProductionEquivalentComparator"])
        self.assertEqual(baseline_ref["providerKind"], "fixture_stub")
        self.assertTrue(baseline_ref["isFixtureStub"])
        self.assertIn("fixture stub", baseline_ref["label"])
        self.assertIn("non-production", baseline_ref["label"])
        comparison = replay_result["baselineComparison"]
        self.assertEqual(comparison["commonScoredCases"], 3)
        self.assertEqual(comparison["baselineUnavailableScoredCases"], 0)
        self.assertTrue(comparison["referenceIsReleasedComparator"])
        self.assertEqual(comparison["referenceProviderKind"], "fixture_stub")
        self.assertFalse(comparison["referenceProductionEquivalent"])
        self.assertTrue(comparison["referenceIsFixtureStub"])
        self.assertFalse(comparison["referenceAuthoritative"])
        statuses = {entry["caseId"]: entry
                    for entry in replay_result["casePredictionStatuses"]}
        case_by_role = {role: _fixture_case(role)
                        for role in ("complete", "partial_discipline",
                                     "official_zero", "unavailable")}
        complete_entry = statuses[case_by_role["complete"]["caseId"]]
        partial_entry = statuses[case_by_role["partial_discipline"]["caseId"]]
        official_entry = statuses[case_by_role["official_zero"]["caseId"]]
        unavailable_entry = statuses[case_by_role["unavailable"]["caseId"]]
        for entry in (complete_entry, partial_entry):
            self.assertEqual(entry["predictionStatus"], "fallback")
            self.assertEqual(entry["contractStatus"], "fallback")
            self.assertEqual(entry["forecastBasis"], "released_model_fallback")
            self.assertTrue(entry["releasedFallback"])
            self.assertEqual(entry["usableDrawCount"], 8)
            meta = entry["fallbackMetadata"]
            self.assertEqual(meta["source"], "fixture_released_comparator_stub")
            self.assertEqual(meta["version"], "a03b-fixture-provider-1")
            self.assertEqual(meta["reason"], "segmented_unavailable")
            self.assertEqual(meta["usableDrawCount"], 8)
            self.assertEqual(meta["scoringVersion"], mr.PRIMARY_SCORING_VERSION)
            self.assertTrue(meta["delegatedToReleased"])
            self.assertFalse(meta["independentEvidence"])
            provenance = meta["provenance"]
            self.assertEqual(provenance["providerKind"], "fixture_stub")
            self.assertFalse(provenance["productionEquivalent"])
            self.assertFalse(provenance["authoritative"])
            self.assertEqual(provenance["configurationClassification"],
                             "fixture_stub_non_production")
            self.assertTrue(provenance["referenceSourceVersions"])
        self.assertEqual(complete_entry["fallbackMetadata"]["provenance"]
                         ["referenceCoverage"]["status"], "usable")
        self.assertEqual(partial_entry["fallbackMetadata"]["provenance"]
                         ["referenceCoverage"]["status"], "fallback")
        self.assertEqual(partial_entry["fallbackMetadata"]["provenance"]
                         ["referenceCoverage"]["reason"],
                         "DISCIPLINE_PARTIALLY_VERIFIED")
        self.assertEqual(official_entry["predictionStatus"], "usable")
        self.assertEqual(official_entry["contractStatus"], "official_status_zero")
        self.assertEqual(official_entry["forecastBasis"], "official_status_zero")
        self.assertTrue(official_entry["overrideApplied"])
        self.assertEqual(official_entry["usableDrawCount"], 8)
        self.assertEqual(unavailable_entry["predictionStatus"], "excluded")
        self.assertEqual(unavailable_entry["usableDrawCount"], 0)
        self.assertIn("NO_PLAYED_HISTORY", " ".join(unavailable_entry["reasons"]))
        fallback_metrics = replay_result["metrics"]["fallback"]
        self.assertEqual(fallback_metrics["cases"], 2)
        self.assertTrue(fallback_metrics["componentMetrics"])
        self.assertIsNotNone(fallback_metrics["minutesMetrics"])
        actual_crps = []
        for role in ("complete", "partial_discipline"):
            case = case_by_role[role]
            record = fixture["cases"][case["caseId"]]
            actual = mf.score_outcome(replay_outcomes[case["outcomeId"]], weights)
            metric = mr.case_score_metrics(
                np.asarray(record["scoreDraws"], dtype=float), actual,
                replay_result["thresholds"])
            actual_crps.append(metric["crps"])
        self.assertAlmostEqual(fallback_metrics["metrics"]["crps"],
                               float(np.mean(actual_crps)), places=9)


# ---------------------------------------------------------------------------
# Ensemble component/fallback contract and frozen weight accounting
def _component_prediction(*, output_kind="score_only", status="usable",
                          scoring_version=None, draws=None, boxes=None,
                          minutes=None, reason=None, fallback_metadata=None,
                          source="component_source", version="component-v1",
                          delegated_to_released=False,
                          training_cutoff="2027-01-05"):
    if scoring_version is None:
        scoring_version = mr.PRIMARY_SCORING_VERSION
    prediction = {
        "outputKind": output_kind,
        "status": status,
        "scoringVersion": scoring_version,
        "trainingCutoff": training_cutoff,
        "provenance": {"source": source, "version": version},
    }
    if status == "usable":
        prediction["coverage"] = {"status": "usable"}
    elif status == "fallback":
        prediction["coverage"] = {
            "status": "fallback", "reason": reason or "component_fallback"}
    elif status in ("excluded", "unavailable"):
        prediction["coverage"] = {
            "status": status, "reason": reason or "component_unavailable"}
    elif status == "official_status_zero":
        prediction["coverage"] = {
            "status": "official_status_zero",
            "reason": reason or "official_status_override"}
    if fallback_metadata is not None:
        prediction["coverage"]["fallback"] = copy.deepcopy(fallback_metadata)
        prediction["fallbackMetadata"] = copy.deepcopy(fallback_metadata)
        prediction["delegatedToReleased"] = bool(
            fallback_metadata.get("delegatedToReleased"))
    if delegated_to_released:
        prediction["delegatedToReleased"] = True
        prediction["provenance"]["delegatedToReleased"] = True
    if draws is not None:
        prediction["scoreDraws"] = [float(value) for value in draws]
    if boxes is not None:
        prediction["boxScoreDraws"] = {
            field: [int(value) for value in values]
            for field, values in boxes.items()}
    if minutes is not None:
        prediction["minutesDraws"] = [float(value) for value in minutes]
    return prediction


class EnsembleFallbackContractTest(unittest.TestCase):
    def test_validate_component_prediction_contract_cases(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        scoring_version = mr.PRIMARY_SCORING_VERSION
        usable = _component_prediction(draws=[1.0, 2.0, 3.0])
        info = me.validate_component_prediction(
            usable, target_scoring_version=scoring_version,
            scoring_weights=weights)
        self.assertEqual(info["contractStatus"], "usable")
        self.assertEqual(info["status"], "usable")
        self.assertTrue(info["available"])
        self.assertEqual(info["drawCount"], 3)
        self.assertFalse(info["rescored"])
        self.assertIsNone(info["boxFields"])
        self.assertIsNone(info["minutesDraws"])
        self.assertEqual(info["scoreDraws"].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(info["predictionOutcome"]["status"], "usable")
        self.assertIsNone(info["predictionOutcome"]["fallbackMetadata"])
        self.assertFalse(info["independence"]["delegatedToReleased"])
        self.assertTrue(info["independence"]["independentEvidence"])
        # Score-only components never carry boxes or minutes.
        boxes_present = _component_prediction(
            draws=[1.0, 2.0, 3.0],
            boxes={"pts": [1, 2, 3]})
        with self.assertRaisesRegex(ValueError,
                                    "must not carry boxScoreDraws"):
            me.validate_component_prediction(
                boxes_present, target_scoring_version=scoring_version,
                scoring_weights=weights)
        minutes_present = _component_prediction(
            draws=[1.0, 2.0, 3.0], minutes=[20.0, 21.0, 22.0])
        with self.assertRaisesRegex(ValueError, "must not invent minutesDraws"):
            me.validate_component_prediction(
                minutes_present, target_scoring_version=scoring_version,
                scoring_weights=weights)
        mismatched = _component_prediction(
            draws=[1.0, 2.0, 3.0],
            scoring_version=mr.ALTERNATE_SCORING_VERSION)
        with self.assertRaisesRegex(ValueError, "cannot rescore"):
            me.validate_component_prediction(
                mismatched, target_scoring_version=scoring_version,
                scoring_weights=weights)
        # Fallback: all-zero is rejected; a delegated genuine fallback records
        # source/version/reason/draw count/scoring identity and is not
        # independent evidence.
        meta = mpc.build_fallback_metadata(
            source="released_simulator_ref", version="released-1",
            reason="candidate_unavailable", usable_draw_count=3,
            scoring_version=scoring_version, scoring_weights=weights,
            delegated_to_released=True)
        zero_fallback = _component_prediction(
            status="fallback", draws=[0.0, 0.0, 0.0], reason="candidate_unavailable",
            fallback_metadata=meta, source="released_simulator_ref",
            version="released-1")
        with self.assertRaisesRegex(ValueError, "fabricated all-zero"):
            me.validate_component_prediction(
                zero_fallback, target_scoring_version=scoring_version,
                scoring_weights=weights)
        delegated_fallback = _component_prediction(
            status="fallback", draws=[5.0, 6.0, 7.0],
            reason="candidate_unavailable", fallback_metadata=meta,
            source="released_simulator_ref", version="released-1")
        fallback_info = me.validate_component_prediction(
            delegated_fallback, target_scoring_version=scoring_version,
            scoring_weights=weights)
        self.assertEqual(fallback_info["contractStatus"], "fallback")
        self.assertEqual(fallback_info["status"], "fallback")
        self.assertTrue(fallback_info["available"])
        self.assertEqual(fallback_info["drawCount"], 3)
        self.assertTrue(fallback_info["delegatedToReleased"])
        self.assertFalse(fallback_info["independentEvidence"])
        self.assertFalse(fallback_info["independence"]["independentEvidence"])
        self.assertTrue(fallback_info["independence"]["delegatedToReleased"])
        outcome = fallback_info["predictionOutcome"]
        self.assertEqual(outcome["status"], "fallback")
        self.assertEqual(outcome["usableDrawCount"], 3)
        self.assertEqual(outcome["fallbackMetadata"]["source"],
                         "released_simulator_ref")
        self.assertEqual(outcome["fallbackMetadata"]["version"], "released-1")
        self.assertEqual(outcome["fallbackMetadata"]["reason"],
                         "candidate_unavailable")
        self.assertTrue(outcome["fallbackMetadata"]["delegatedToReleased"])
        self.assertFalse(outcome["fallbackMetadata"]["independentEvidence"])
        self.assertEqual(
            outcome["fallbackMetadata"]["scoringWeightsSha256"],
            mpc.scoring_identity(scoring_version, weights)
            ["scoringWeightsSha256"])
        # Excluded/unavailable: structured reason, zero draws, never zeros.
        unavailable = _component_prediction(
            status="unavailable", reason="shooting_head_unavailable",
            draws=None)
        unavailable_info = me.validate_component_prediction(
            unavailable, target_scoring_version=scoring_version,
            scoring_weights=weights)
        self.assertFalse(unavailable_info["available"])
        self.assertEqual(unavailable_info["contractStatus"], "excluded")
        self.assertEqual(unavailable_info["reason"], "shooting_head_unavailable")
        self.assertEqual(unavailable_info["drawCount"], 0)
        self.assertIsNone(unavailable_info["scoreDraws"])
        self.assertIsNone(unavailable_info["predictionOutcome"]
                          ["fallbackMetadata"])
        self.assertEqual(unavailable_info["predictionOutcome"]["status"],
                         "excluded")
        self.assertEqual(unavailable_info["predictionOutcome"]["usableDrawCount"], 0)
        self.assertEqual(unavailable_info["predictionOutcome"]["rawStatus"],
                         "unavailable")
        excluded_with_draws = _component_prediction(
            status="excluded", reason="unavailable", draws=[1.0, 2.0])
        with self.assertRaisesRegex(
                ValueError, "must not carry predictive draws"):
            me.validate_component_prediction(
                excluded_with_draws, target_scoring_version=scoring_version,
                scoring_weights=weights)
        excluded_no_reason = {
            "outputKind": "score_only", "status": "excluded",
            "scoringVersion": scoring_version, "coverage": {"status": "excluded"}}
        with self.assertRaisesRegex(ValueError, "requires structured reason"):
            me.validate_component_prediction(
                excluded_no_reason, target_scoring_version=scoring_version,
                scoring_weights=weights)
        # Official zero is valid when explicit, zero and score-only.
        official = _component_prediction(
            status="official_status_zero", draws=[0.0, 0.0, 0.0],
            reason="official_status_override")
        official_info = me.validate_component_prediction(
            official, target_scoring_version=scoring_version,
            scoring_weights=weights)
        self.assertEqual(official_info["contractStatus"],
                         "official_status_zero")
        self.assertEqual(official_info["status"], "usable")
        self.assertTrue(official_info["available"])
        self.assertEqual(official_info["drawCount"], 3)
        self.assertEqual(official_info["scoreDraws"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(official_info["reason"], "official_status_override")
        self.assertTrue(official_info["predictionOutcome"]["officialStatusZero"])
        self.assertIsNone(official_info["predictionOutcome"]["fallbackMetadata"])
        official_nonzero = _component_prediction(
            status="official_status_zero", draws=[0.0, 1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "must be zero"):
            me.validate_component_prediction(
                official_nonzero, target_scoring_version=scoring_version,
                scoring_weights=weights)
        official_boxes = _component_prediction(
            status="official_status_zero", draws=[0.0, 0.0, 0.0],
            boxes={"pts": [0, 0, 0]})
        with self.assertRaisesRegex(
                ValueError, "must not carry boxScoreDraws"):
            me.validate_component_prediction(
                official_boxes, target_scoring_version=scoring_version,
                scoring_weights=weights)
        official_box_kind = _component_prediction(
            output_kind="rescoreable_box", status="official_status_zero",
            draws=[0.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "must be score_only"):
            me.validate_component_prediction(
                official_box_kind, target_scoring_version=scoring_version,
                scoring_weights=weights)
        # Rescoreable whole box lines: usable under matching scoring and
        # explicitly rescored under alternate weights without changing lines.
        line = tr.fixed_box_line(
            pts=18, fgm=7, fga=14, fg3m=2, fg3a=5, ftm=2, fta=2, oreb=2,
            dreb=5, ast=4, stl=1, blk=1, tov=2, pf=2, tf=0, ff=0)
        fields = {field: [int(line[field])] * 4 for field in model.COUNTS}
        primary_score = model.score(line, weights)
        box_prediction = _component_prediction(
            output_kind="rescoreable_box", scoring_version=scoring_version,
            draws=[primary_score] * 4, boxes=fields, minutes=[26.0] * 4,
            source="box_component", version="1")
        box_info = me.validate_component_prediction(
            box_prediction, target_scoring_version=scoring_version,
            scoring_weights=weights)
        self.assertEqual(box_info["contractStatus"], "usable")
        self.assertFalse(box_info["rescored"])
        self.assertEqual(box_info["drawCount"], 4)
        self.assertEqual(box_info["minutesDraws"].tolist(),
                         [26.0, 26.0, 26.0, 26.0])
        for field in model.COUNTS:
            self.assertEqual(box_info["boxFields"][field].tolist(),
                             [int(line[field])] * 4)
        self.assertTrue(np.allclose(box_info["scoreDraws"],
                                    [primary_score] * 4))
        alt_score = model.score(line, mr.ALTERNATE_WEIGHTS)
        rescore_info = me.validate_component_prediction(
            box_prediction, target_scoring_version=mr.ALTERNATE_SCORING_VERSION,
            scoring_weights=mr.ALTERNATE_WEIGHTS)
        self.assertTrue(rescore_info["rescored"])
        self.assertEqual(rescore_info["localScoringVersion"],
                         mr.PRIMARY_SCORING_VERSION)
        self.assertTrue(np.allclose(rescore_info["scoreDraws"],
                                    [alt_score] * 4))
        for field in model.COUNTS:
            self.assertEqual(rescore_info["boxFields"][field].tolist(),
                             [int(line[field])] * 4)
        bad_minutes = _component_prediction(
            output_kind="rescoreable_box", scoring_version=scoring_version,
            draws=[primary_score] * 4, boxes=fields, minutes=[26.0, 26.0],
            source="box_component", version="1")
        with self.assertRaisesRegex(ValueError, "align|length"):
            me.validate_component_prediction(
                bad_minutes, target_scoring_version=scoring_version,
                scoring_weights=weights)

    def test_sample_ensemble_score_only_box_rejection_and_delegated_fallback_weights(self):
        case = tr.make_case("2027-01-10", "p1", "g1")
        weights = dict(mr.PRIMARY_WEIGHTS)
        scoring_version = mr.PRIMARY_SCORING_VERSION
        meta = mpc.build_fallback_metadata(
            source="released_simulator_ref", version="released-1",
            reason="candidate_unavailable", usable_draw_count=4,
            scoring_version=scoring_version, scoring_weights=weights,
            delegated_to_released=True)
        direct = _component_prediction(
            draws=[8.0, 9.0, 10.0, 11.0], source="direct_component",
            version="direct-1")
        released_fb = _component_prediction(
            status="fallback", draws=[1.0, 2.0, 3.0, 4.0],
            reason="candidate_unavailable", fallback_metadata=meta,
            source="released_simulator_ref", version="released-1")
        # A score-only component cannot enter a rescoreable box mixture.
        with self.assertRaisesRegex(
                ValueError, "cannot enter rescoreable box ensemble"):
            me.sample_ensemble_case(
                case, {"direct": direct, "released_fb": released_fb},
                {"direct": 0.6, "released_fb": 0.4},
                ensemble_kind="rescoreable_box", scoring_weights=weights,
                scoring_version=scoring_version, draw_count=6, seed=11,
                training_cutoff="2027-01-05")
        choices = ["direct"] * 4 + ["released_fb"] * 4
        output = me.sample_ensemble_case(
            case, {"direct": direct, "released_fb": released_fb},
            {"direct": 0.6, "released_fb": 0.4},
            ensemble_kind="score_only", scoring_weights=weights,
            scoring_version=scoring_version, draw_count=8, seed=5,
            component_choices=choices, training_cutoff="2027-01-05")
        self.assertEqual(output["forecastBasis"], "ensemble_score_only")
        self.assertNotIn("boxScoreDraws", output)
        self.assertNotIn("minutesDraws", output)
        coverage = output["coverage"]
        self.assertEqual(coverage["status"], "fallback")
        self.assertEqual(coverage["reason"], "component_explicit_fallback")
        self.assertEqual(coverage["fallbackPolicy"], "renormalize")
        self.assertTrue(coverage["frozen"])
        self.assertFalse(coverage["frozenRenormalization"])
        self.assertFalse(coverage["renormalized"])
        self.assertEqual(coverage["configuredWeights"],
                         {"direct": 0.6, "released_fb": 0.4})
        self.assertEqual(coverage["effectiveWeights"],
                         {"direct": 0.6, "released_fb": 0.4})
        self.assertEqual(output["modelWeights"],
                         {"direct": 0.6, "released_fb": 0.4})
        self.assertEqual(output["effectiveWeights"],
                         {"direct": 0.6, "released_fb": 0.4})
        self.assertEqual(coverage["componentStatuses"],
                         {"direct": "usable", "released_fb": "fallback"})
        self.assertEqual(coverage["componentContractStatuses"],
                         {"direct": "usable", "released_fb": "fallback"})
        self.assertEqual(coverage["missingComponents"], [])
        self.assertEqual(coverage["fallbackComponents"], ["released_fb"])
        self.assertEqual(coverage["independentComponents"], ["direct"])
        self.assertEqual(coverage["delegatedComponents"], ["released_fb"])
        self.assertAlmostEqual(coverage["independentEffectiveWeight"], 0.6)
        self.assertAlmostEqual(coverage["delegatedEffectiveWeight"], 0.4)
        self.assertEqual(coverage["componentDrawCounts"],
                         {"direct": 4, "released_fb": 4})
        self.assertEqual(coverage["sampledComponentCounts"],
                         {"direct": 4, "released_fb": 4})
        self.assertEqual(coverage["componentChoiceMethod"],
                         "forced_component_choices")
        released_independence = coverage["componentIndependence"]["released_fb"]
        self.assertEqual(released_independence["status"], "fallback")
        self.assertTrue(released_independence["delegatedToReleased"])
        self.assertFalse(released_independence["independentEvidence"])
        self.assertEqual(released_independence["fallbackSource"],
                         "released_simulator_ref")
        self.assertEqual(released_independence["fallbackVersion"], "released-1")
        self.assertEqual(released_independence["fallbackReason"],
                         "candidate_unavailable")
        direct_independence = coverage["componentIndependence"]["direct"]
        self.assertFalse(direct_independence["delegatedToReleased"])
        self.assertTrue(direct_independence["independentEvidence"])
        draws = [float(value) for value in output["scoreDraws"]]
        self.assertEqual(len(draws), 8)
        self.assertEqual(sum(1 for value in draws if value in
                             {8.0, 9.0, 10.0, 11.0}), 4)
        self.assertEqual(sum(1 for value in draws if value in
                             {1.0, 2.0, 3.0, 4.0}), 4)
        fallback_meta = output["fallbackMetadata"]
        self.assertEqual(fallback_meta["source"], "part2-task8_ensemble")
        self.assertEqual(fallback_meta["version"], me.ENSEMBLE_VERSION)
        self.assertEqual(fallback_meta["reason"], "component_explicit_fallback")
        self.assertEqual(fallback_meta["usableDrawCount"], 8)
        self.assertEqual(fallback_meta["scoringVersion"], scoring_version)
        self.assertTrue(fallback_meta["delegatedToReleased"])
        self.assertFalse(fallback_meta["independentEvidence"])
        self.assertEqual(fallback_meta["provenance"]["effectiveWeights"],
                         {"direct": 0.6, "released_fb": 0.4})
        outcome = output["predictionOutcome"]
        self.assertEqual(outcome["status"], "fallback")
        self.assertEqual(outcome["usableDrawCount"], 8)
        self.assertTrue(outcome["delegatedToReleased"])
        self.assertEqual(outcome["fallbackMetadata"]["reason"],
                         "component_explicit_fallback")
        accounting = mpc.ensemble_accounting_from_output(output)
        self.assertEqual(accounting["configuredWeights"],
                         {"direct": 0.6, "released_fb": 0.4})
        self.assertEqual(accounting["effectiveWeights"],
                         {"direct": 0.6, "released_fb": 0.4})
        self.assertEqual(accounting["fallbackPolicy"], "renormalize")
        self.assertFalse(accounting["renormalized"])
        self.assertEqual(accounting["componentStatuses"],
                         {"direct": "usable", "released_fb": "fallback"})
        self.assertEqual(accounting["independentComponentIds"], ["direct"])
        self.assertEqual(accounting["nonIndependentComponentIds"],
                         ["released_fb"])
        self.assertTrue(accounting["effectiveWeightSumValid"])
        # Frozen renormalization when a configured component is missing while
        # a delegating fallback component remains effective.
        configured = {"direct": 0.5, "released_fb": 0.3, "forest": 0.2}
        renorm = me.sample_ensemble_case(
            case, {"direct": direct, "released_fb": released_fb}, configured,
            ensemble_kind="score_only", scoring_weights=weights,
            scoring_version=scoring_version, draw_count=8, seed=7,
            training_cutoff="2027-01-05")
        renorm_coverage = renorm["coverage"]
        self.assertEqual(renorm_coverage["status"], "fallback")
        self.assertEqual(renorm_coverage["reason"],
                         "missing_component_renormalized")
        self.assertTrue(renorm_coverage["renormalized"])
        self.assertTrue(renorm_coverage["frozenRenormalization"])
        self.assertEqual(renorm_coverage["configuredWeights"], configured)
        self.assertEqual(renorm_coverage["missingComponents"], ["forest"])
        self.assertEqual(renorm_coverage["fallbackComponents"],
                         ["released_fb"])
        self.assertEqual(renorm_coverage["componentChoiceMethod"],
                         "fixed_weights")
        self.assertAlmostEqual(
            renorm_coverage["effectiveWeights"]["direct"], 0.625)
        self.assertAlmostEqual(
            renorm_coverage["effectiveWeights"]["released_fb"], 0.375)
        self.assertAlmostEqual(renorm_coverage["independentEffectiveWeight"],
                               0.625)
        self.assertAlmostEqual(renorm_coverage["delegatedEffectiveWeight"],
                               0.375)
        expected = mpc.expected_effective_weights(
            configured, {"direct": True, "released_fb": True, "forest": False},
            {"direct": "usable", "released_fb": "fallback", "forest": "missing"},
            policy="renormalize")
        self.assertEqual(expected["effectiveWeights"],
                         renorm_coverage["effectiveWeights"])
        self.assertEqual(expected["reason"], "missing_component_renormalized")
        self.assertTrue(expected["renormalized"])
        self.assertTrue(expected["fallbackUsed"])
        renorm_draws = [float(value) for value in renorm["scoreDraws"]]
        self.assertEqual(len(renorm_draws), 8)
        self.assertTrue(all(value in {8.0, 9.0, 10.0, 11.0, 1.0, 2.0, 3.0, 4.0}
                            for value in renorm_draws))
        renorm_meta = renorm["fallbackMetadata"]
        self.assertEqual(renorm_meta["reason"],
                         "missing_component_renormalized")
        self.assertEqual(renorm_meta["usableDrawCount"], 8)
        self.assertTrue(renorm_meta["delegatedToReleased"])
        self.assertEqual(renorm_meta["provenance"]["configuredWeights"],
                         configured)
        self.assertAlmostEqual(
            renorm_meta["provenance"]["effectiveWeights"]["direct"], 0.625)
        self.assertAlmostEqual(
            renorm_meta["provenance"]["effectiveWeights"]["released_fb"], 0.375)
        self.assertTrue(renorm_meta["provenance"]["frozenRenormalization"])
        self.assertEqual(renorm["predictionOutcome"]["status"], "fallback")
        self.assertTrue(renorm["predictionOutcome"]["delegatedToReleased"])
        self.assertTrue(mpc.ensemble_accounting_from_output(renorm)
                        ["renormalized"])
        # Pure missing-component renormalization without a delegated fallback
        # is fallback but remains independent candidate evidence.
        pure = me.sample_ensemble_case(
            case, {"direct": direct}, {"direct": 0.6, "forest": 0.4},
            ensemble_kind="score_only", scoring_weights=weights,
            scoring_version=scoring_version, draw_count=6, seed=8,
            training_cutoff="2027-01-05")
        self.assertEqual(pure["coverage"]["status"], "fallback")
        self.assertEqual(pure["coverage"]["reason"],
                         "missing_component_renormalized")
        self.assertTrue(pure["coverage"]["frozenRenormalization"])
        self.assertEqual(pure["coverage"]["effectiveWeights"], {"direct": 1.0})
        self.assertEqual(pure["coverage"]["missingComponents"], ["forest"])
        self.assertFalse(pure["fallbackMetadata"]["delegatedToReleased"])
        self.assertTrue(pure["fallbackMetadata"]["independentEvidence"])
        self.assertTrue(all(float(value) in {8.0, 9.0, 10.0, 11.0}
                            for value in pure["scoreDraws"]))

    def test_baseline_fallback_policy_missing_baseline_and_official_override(self):
        case = tr.make_case("2027-01-10", "p1", "g1")
        weights = dict(mr.PRIMARY_WEIGHTS)
        scoring_version = mr.PRIMARY_SCORING_VERSION
        baseline_id = me.DEFAULT_BASELINE_COMPONENT
        self.assertEqual(baseline_id, "released_baseline")
        baseline_pred = _component_prediction(
            draws=[4.0, 5.0, 6.0, 7.0], source=baseline_id, version="rel-1")
        direct_pred = _component_prediction(
            draws=[8.0, 9.0, 10.0, 11.0], source="task2_direct_score",
            version="dir-1")
        configured = {baseline_id: 0.5, "task2_direct_score": 0.5}
        fallback = me.sample_ensemble_case(
            case, {baseline_id: baseline_pred}, configured,
            ensemble_kind="score_only", scoring_weights=weights,
            scoring_version=scoring_version, draw_count=6, seed=3,
            fallback_policy="baseline_fallback",
            training_cutoff="2027-01-05")
        coverage = fallback["coverage"]
        self.assertEqual(fallback["forecastBasis"], "ensemble_score_only")
        self.assertEqual(coverage["status"], "fallback")
        self.assertEqual(coverage["reason"],
                         "missing_component_baseline_fallback")
        self.assertEqual(coverage["fallbackPolicy"], "baseline_fallback")
        self.assertTrue(coverage["frozen"])
        self.assertFalse(coverage["renormalized"])
        self.assertFalse(coverage["frozenRenormalization"])
        self.assertEqual(coverage["configuredWeights"], configured)
        self.assertEqual(coverage["effectiveWeights"], {baseline_id: 1.0})
        self.assertEqual(coverage["missingComponents"], ["task2_direct_score"])
        self.assertEqual(coverage["fallbackComponents"], [])
        self.assertTrue(all(float(value) in {4.0, 5.0, 6.0, 7.0}
                            for value in fallback["scoreDraws"]))
        fallback_meta = fallback["fallbackMetadata"]
        self.assertEqual(fallback_meta["reason"],
                         "missing_component_baseline_fallback")
        self.assertEqual(fallback_meta["usableDrawCount"], 6)
        self.assertEqual(fallback_meta["provenance"]["fallbackPolicy"],
                         "baseline_fallback")
        self.assertFalse(fallback_meta["delegatedToReleased"])
        self.assertTrue(fallback_meta["independentEvidence"])
        self.assertEqual(fallback["predictionOutcome"]["status"], "fallback")
        self.assertEqual(fallback["predictionOutcome"]["fallbackMetadata"]
                         ["reason"], "missing_component_baseline_fallback")
        # Missing/unavailable baseline under baseline_fallback cannot produce
        # a distribution or invented zero draws.
        unavailable_baseline = _component_prediction(
            status="unavailable", reason="baseline_no_prior_scores",
            draws=None, source=baseline_id, version="rel-1")
        missing_baseline = me.sample_ensemble_case(
            case, {baseline_id: unavailable_baseline,
                   "task2_direct_score": direct_pred}, configured,
            ensemble_kind="score_only", scoring_weights=weights,
            scoring_version=scoring_version, draw_count=6, seed=3,
            fallback_policy="baseline_fallback",
            training_cutoff="2027-01-05")
        self.assertEqual(missing_baseline["forecastBasis"],
                         "ensemble_unavailable")
        self.assertFalse(missing_baseline["available"])
        self.assertIsNone(missing_baseline.get("scoreDraws"))
        self.assertIsNone(missing_baseline.get("boxScoreDraws"))
        self.assertNotIn("minutesDraws", missing_baseline)
        self.assertEqual(missing_baseline["coverage"]["status"], "excluded")
        self.assertEqual(missing_baseline["coverage"]["reason"],
                         "missing_component_and_baseline_unavailable")
        self.assertEqual(missing_baseline["coverage"]["effectiveWeights"], {})
        self.assertEqual(missing_baseline["coverage"]["configuredWeights"],
                         configured)
        self.assertEqual(missing_baseline["coverage"]["componentStatuses"],
                         {baseline_id: "excluded", "task2_direct_score": "usable"})
        self.assertEqual(missing_baseline["coverage"]["missingComponents"],
                         [baseline_id])
        outcome = missing_baseline["predictionOutcome"]
        self.assertEqual(outcome["status"], "excluded")
        self.assertEqual(outcome["rawStatus"], "unavailable")
        self.assertEqual(outcome["usableDrawCount"], 0)
        self.assertEqual(outcome["reason"],
                         "missing_component_and_baseline_unavailable")
        self.assertIsNone(outcome["fallbackMetadata"])
        self.assertIsNone(missing_baseline.get("fallbackMetadata"))
        # Official Out/Doubtful override applies before component validation
        # and emits valid explicit zero draws.
        for override_case in (
                tr.make_case("2027-01-10", "p1", "g1", override=True),
                {**copy.deepcopy(case), "officialZeroOverride": True}):
            override = me.sample_ensemble_case(
                override_case, {"direct": {"outputKind": "broken"}},
                {"direct": 1.0}, ensemble_kind="score_only",
                scoring_weights=weights, scoring_version=scoring_version,
                draw_count=5, seed=4, training_cutoff="2027-01-05")
            self.assertTrue(override["overrideApplied"])
            self.assertEqual(override["forecastBasis"], "official_status_zero")
            self.assertEqual(override["coverage"]["status"], "usable")
            self.assertEqual(override["coverage"]["reason"],
                             "official_status_override")
            self.assertTrue(override["coverage"]["overrideApplied"])
            self.assertEqual(override["coverage"]["normalizedStatus"],
                             "official_status_zero")
            self.assertEqual(override["coverage"]["usableDrawCount"], 5)
            self.assertEqual([float(value) for value in override["scoreDraws"]],
                             [0.0] * 5)
            self.assertNotIn("boxScoreDraws", override)
            self.assertNotIn("minutesDraws", override)
            self.assertEqual(override["provenance"]["source"],
                             "ensemble_official_status_override")
            self.assertEqual(override["provenance"]["overrideRule"],
                             "existing_out_or_doubtful_zero_rule")
            self.assertEqual(override["provenance"]["usableDrawCount"], 5)
            outcome = override["predictionOutcome"]
            self.assertEqual(outcome["status"], "official_status_zero")
            self.assertTrue(outcome["officialStatusZero"])
            self.assertEqual(outcome["usableDrawCount"], 5)
            self.assertEqual(outcome["reason"], "official_status_override")
            self.assertIsNone(outcome["fallbackMetadata"])
            self.assertFalse(outcome["delegatedToReleased"])
            mpc.validate_prediction_outcome(
                outcome, output=override, expected_draw_count=5)

    def test_rescoreable_box_ensemble_coherent_draws_minutes_and_score_only_view(self):
        case = tr.make_case("2027-01-10", "p1", "g1")
        weights = dict(mr.PRIMARY_WEIGHTS)
        scoring_version = mr.PRIMARY_SCORING_VERSION
        line_a = tr.fixed_box_line(
            pts=20, fgm=8, fga=15, fg3m=2, fg3a=4, ftm=2, fta=2, oreb=2,
            dreb=6, ast=5, stl=1, blk=1, tov=2, pf=2, tf=0, ff=0)
        line_b = tr.fixed_box_line(
            pts=6, fgm=2, fga=7, fg3m=1, fg3a=3, ftm=1, fta=2, oreb=1,
            dreb=3, ast=2, stl=0, blk=0, tov=1, pf=3, tf=1, ff=0)
        fields_a = {field: [int(line_a[field])] * 4 for field in model.COUNTS}
        fields_b = {field: [int(line_b[field])] * 4 for field in model.COUNTS}
        score_a = model.score(line_a, weights)
        score_b = model.score(line_b, weights)
        box_a = _component_prediction(
            output_kind="rescoreable_box", draws=[score_a] * 4,
            boxes=fields_a, minutes=[22.0] * 4, source="box_a", version="1")
        box_b = _component_prediction(
            output_kind="rescoreable_box", draws=[score_b] * 4,
            boxes=fields_b, minutes=[31.0] * 4, source="box_b", version="1")
        choices = ["box_a"] * 5 + ["box_b"] * 3
        output = me.sample_ensemble_case(
            case, {"box_a": box_a, "box_b": box_b},
            {"box_a": 0.5, "box_b": 0.5},
            ensemble_kind="rescoreable_box", scoring_weights=weights,
            scoring_version=scoring_version, draw_count=8, seed=9,
            component_choices=choices, training_cutoff="2027-01-05")
        self.assertEqual(output["forecastBasis"], "ensemble_rescoreable_box")
        self.assertEqual(output["coverage"]["status"], "usable")
        self.assertEqual(output["coverage"]["effectiveWeights"],
                         {"box_a": 0.5, "box_b": 0.5})
        self.assertEqual(output["coverage"]["componentStatuses"],
                         {"box_a": "usable", "box_b": "usable"})
        self.assertEqual(output["coverage"]["sampledComponentCounts"],
                         {"box_a": 5, "box_b": 3})
        for component_id in ("box_a", "box_b"):
            self.assertTrue(output["coverage"]["componentIndependence"]
                            [component_id]["independentEvidence"])
        boxes = output["boxScoreDraws"]
        minutes = [float(value) for value in output["minutesDraws"]]
        draws = [float(value) for value in output["scoreDraws"]]
        self.assertEqual(len(minutes), 8)
        self.assertEqual(len(draws), 8)
        for field in model.COUNTS:
            self.assertEqual(len(boxes[field]), 8)
        counts = {"box_a": 0, "box_b": 0}
        for index in range(8):
            line_values = {field: int(boxes[field][index])
                           for field in model.COUNTS}
            if minutes[index] == 22.0:
                expected_line = line_a
                counts["box_a"] += 1
            elif minutes[index] == 31.0:
                expected_line = line_b
                counts["box_b"] += 1
            else:
                self.fail(f"unexpected minutes {minutes[index]}")
            self.assertEqual(line_values,
                             {field: int(expected_line[field])
                              for field in model.COUNTS})
            self.assertAlmostEqual(
                draws[index], model.score(expected_line, weights), places=9)
        self.assertEqual(counts, {"box_a": 5, "box_b": 3})
        self.assertEqual(output["predictionOutcome"]["status"], "usable")
        self.assertEqual(output["predictionOutcome"]["usableDrawCount"], 8)
        self.assertIsNone(output["predictionOutcome"]["fallbackMetadata"])
        self.assertNotIn("fallbackMetadata", output)
        # Score-only ensemble may rescore a box component under the active
        # scoring configuration but never exposes boxes or minutes.
        alt_score = model.score(line_a, mr.ALTERNATE_WEIGHTS)
        box_alt = _component_prediction(
            output_kind="rescoreable_box",
            scoring_version=mr.ALTERNATE_SCORING_VERSION,
            draws=[alt_score] * 4, boxes=fields_a, minutes=[22.0] * 4,
            source="box_alt", version="1")
        direct = _component_prediction(
            draws=[90.0, 91.0, 92.0, 93.0], source="direct", version="1")
        score_choices = ["box_alt"] * 4 + ["direct"] * 4
        score_output = me.sample_ensemble_case(
            case, {"box_alt": box_alt, "direct": direct},
            {"box_alt": 0.5, "direct": 0.5}, ensemble_kind="score_only",
            scoring_weights=weights, scoring_version=scoring_version,
            draw_count=8, seed=13, component_choices=score_choices,
            training_cutoff="2027-01-05")
        self.assertEqual(score_output["forecastBasis"], "ensemble_score_only")
        self.assertNotIn("boxScoreDraws", score_output)
        self.assertNotIn("minutesDraws", score_output)
        rescoring = score_output["coverage"]["componentRescoring"]
        self.assertEqual(rescoring["ensembleKind"], "score_only")
        self.assertEqual(rescoring["scoringVersion"], scoring_version)
        self.assertEqual(rescoring["rescoredComponents"], ["box_alt"])
        self.assertEqual(rescoring["directScoreComponents"], ["direct"])
        self.assertFalse(rescoring["boxScoreDrawsExposed"])
        self.assertEqual(score_output["coverage"]["componentStatuses"],
                         {"box_alt": "usable", "direct": "usable"})
        score_draws = [float(value) for value in score_output["scoreDraws"]]
        expected_rescored = model.score(line_a, weights)
        self.assertNotEqual(expected_rescored, alt_score)
        self.assertEqual(sum(1 for value in score_draws
                             if abs(value - expected_rescored) < 1e-9), 4)
        self.assertEqual(sum(1 for value in score_draws
                             if value in {90.0, 91.0, 92.0, 93.0}), 4)
        self.assertEqual(score_output["predictionOutcome"]["status"], "usable")
        self.assertEqual(score_output["predictionOutcome"]["usableDrawCount"], 8)

    def test_case_decision_and_evaluate_block_fallback_accounting(self):
        weights = dict(mr.PRIMARY_WEIGHTS)
        scoring_version = mr.PRIMARY_SCORING_VERSION
        baseline_id = me.DEFAULT_BASELINE_COMPONENT
        direct_id = me.DEFAULT_COMPONENTS["direct"]
        self.assertEqual(baseline_id, "released_baseline")
        self.assertEqual(direct_id, "task2_direct_score")
        unavailable_prediction = {
            "outputKind": "score_only", "status": "unavailable",
            "scoringVersion": scoring_version,
            "coverage": {"status": "unavailable",
                         "reason": "component_unavailable"},
            "provenance": {"source": "component_source", "version": "1"},
        }
        fallback_meta = mpc.build_fallback_metadata(
            source="released_simulator_ref", version="released-1",
            reason="candidate_unavailable", usable_draw_count=4,
            scoring_version=scoring_version, scoring_weights=weights,
            delegated_to_released=True)
        direct_fallback_prediction = _component_prediction(
            output_kind="score_only", status="fallback",
            draws=[18.0, 19.0, 20.0, 21.0],
            scoring_version=scoring_version, reason="candidate_unavailable",
            fallback_metadata=fallback_meta, source="released_simulator_ref",
            version="released-1", training_cutoff="2027-01-01")
        common_identity = {
            "trainingCutoff": "2027-01-01", "leadBucket": "lead_0_48h"}
        baseline_rows = [
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g1", "playerId": "p1", "actual": 15.0,
             "scoreDraws": [10.0, 14.0, 18.0, 16.0],
             "roleBucket": "starter", "historyBucket": "established_20_plus",
             **common_identity},
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g2", "playerId": "p2", "actual": 12.0,
             "scoreDraws": [9.0, 11.0, 13.0, 15.0],
             "roleBucket": "bench", "historyBucket": "sparse_1_4",
             **common_identity},
            {"origin": "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-11",
             "gameId": "g3", "playerId": "p3", "actual": 20.0,
             "scoreDraws": [16.0, 18.0, 21.0, 23.0],
             "roleBucket": "starter", "historyBucket": "sparse_1_4",
             **common_identity},
            {"origin": "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-11",
             "gameId": "g4", "playerId": "p4", "actual": 9.0,
             "status": "excluded", "prediction": copy.deepcopy(
                 unavailable_prediction),
             "roleBucket": "bench", "historyBucket": "sparse_1_4",
             **common_identity},
        ]
        direct_rows = [
            {"origin": "2027-01-08T12:00:00+00:00", "targetDate": "2027-01-10",
             "gameId": "g1", "playerId": "p1", "actual": 15.0,
             "scoreDraws": [12.0, 15.0, 17.0, 13.0],
             "roleBucket": "starter", "historyBucket": "established_20_plus",
             **common_identity},
            {"origin": "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-11",
             "gameId": "g3", "playerId": "p3", "actual": 20.0,
             "status": "fallback",
             "prediction": copy.deepcopy(direct_fallback_prediction),
             "roleBucket": "starter", "historyBucket": "sparse_1_4",
             **common_identity},
            {"origin": "2027-01-09T12:00:00+00:00", "targetDate": "2027-01-11",
             "gameId": "g4", "playerId": "p4", "actual": 9.0,
             "status": "excluded", "prediction": copy.deepcopy(
                 unavailable_prediction),
             "roleBucket": "bench", "historyBucket": "sparse_1_4",
             **common_identity},
        ]
        baseline_bundle = me.make_synthetic_bundle(
            baseline_id, baseline_rows, scoring_weights=weights,
            scoring_version=scoring_version, component_version="baseline-1")
        direct_bundle = me.make_synthetic_bundle(
            direct_id, direct_rows, scoring_weights=weights,
            scoring_version=scoring_version, component_version="direct-1")
        cohort = me.build_cohort(
            [baseline_bundle, direct_bundle], scoring_weights=weights,
            scoring_version=scoring_version, ensemble_kind="score_only",
            baseline_component_id=baseline_id)
        self.assertEqual(cohort["counts"]["eligiblePlayedCases"], 4)
        self.assertEqual(cohort["counts"]["explicitFallbackCases"],
                         {direct_id: 1})
        cases_by_game = {case["gameId"]: case
                         for case in cohort["matchedCases"]} if "matchedCases" in cohort else {
            case["gameId"]: case for case in cohort["cases"]}
        configured = {baseline_id: 0.5, direct_id: 0.5}
        decision_g1 = me.case_decision(
            cases_by_game["g1"], configured, fallback_policy="renormalize",
            baseline_component_id=baseline_id)
        self.assertFalse(decision_g1["fallbackUsed"])
        self.assertEqual(decision_g1["status"], "usable")
        self.assertEqual(decision_g1["contractStatus"], "usable")
        self.assertEqual(decision_g1["reason"], None)
        self.assertEqual(decision_g1["effectiveWeights"], configured)
        decision_g2 = me.case_decision(
            cases_by_game["g2"], configured, fallback_policy="renormalize",
            baseline_component_id=baseline_id)
        self.assertTrue(decision_g2["fallbackUsed"])
        self.assertEqual(decision_g2["reason"],
                         "missing_component_renormalized")
        self.assertTrue(decision_g2["renormalized"])
        self.assertTrue(decision_g2["frozenRenormalization"])
        self.assertEqual(decision_g2["configuredWeights"], configured)
        self.assertEqual(decision_g2["effectiveWeights"], {baseline_id: 1.0})
        self.assertEqual(decision_g2["missingComponents"], [direct_id])
        self.assertEqual(decision_g2["status"], "fallback")
        self.assertEqual(decision_g2["contractStatus"], "fallback")
        decision_g3 = me.case_decision(
            cases_by_game["g3"], configured, fallback_policy="renormalize",
            baseline_component_id=baseline_id)
        self.assertTrue(decision_g3["fallbackUsed"])
        self.assertEqual(decision_g3["reason"], "component_explicit_fallback")
        self.assertEqual(decision_g3["effectiveWeights"], configured)
        self.assertEqual(decision_g3["fallbackComponents"], [direct_id])
        self.assertEqual(decision_g3["delegatedComponents"], [direct_id])
        self.assertEqual(decision_g3["independentComponents"], [baseline_id])
        self.assertAlmostEqual(decision_g3["delegatedEffectiveWeight"], 0.5)
        self.assertAlmostEqual(decision_g3["independentEffectiveWeight"], 0.5)
        self.assertTrue(decision_g3["componentIndependence"][direct_id]
                        ["delegatedToReleased"])
        self.assertFalse(decision_g3["componentIndependence"][direct_id]
                         ["independentEvidence"])
        self.assertTrue(decision_g3["componentIndependence"][baseline_id]
                        ["independentEvidence"])
        self.assertEqual(decision_g3["status"], "fallback")
        decision_g4 = me.case_decision(
            cases_by_game["g4"], configured, fallback_policy="renormalize",
            baseline_component_id=baseline_id)
        self.assertFalse(decision_g4["available"])
        self.assertTrue(decision_g4["fallbackUsed"])
        self.assertEqual(decision_g4["reason"], "no_component_available")
        self.assertEqual(decision_g4["effectiveWeights"], {})
        self.assertEqual(decision_g4["status"], "excluded")
        self.assertEqual(decision_g4["contractStatus"], "excluded")
        self.assertEqual(decision_g4["missingComponents"],
                         sorted([baseline_id, direct_id]))
        evaluation_common = me.evaluate_block(
            cohort["cases"], configured,
            component_ids=[baseline_id, direct_id],
            baseline_component_id=baseline_id, thresholds=(5.0, 10.0),
            fallback_policy="renormalize", cohort_kind="common_matched",
            bootstrap_replicates=5, min_distinct_outcomes=0, min_weeks=0,
            subgroup_min_outcomes=1, subgroup_min_weeks=1,
            block_name="common_matched_test")
        common_cohort = evaluation_common["cohort"]
        self.assertEqual(common_cohort["matchedEligibleCases"], 1)
        self.assertEqual(common_cohort["scoredCases"], 1)
        self.assertEqual(common_cohort["pairedScoredCases"], 1)
        self.assertEqual(common_cohort["excludedCases"], 0)
        self.assertEqual(common_cohort["fallbackCounts"], {})
        self.assertEqual(common_cohort["coverageStatusCounts"], {"usable": 1})
        self.assertEqual(common_cohort["componentEffectiveWeightCases"],
                         {baseline_id: 1, direct_id: 1})
        self.assertEqual(evaluation_common["fallbackAccounting"]
                         ["fallbackCases"], 0)
        self.assertEqual(evaluation_common["ensemble"]
                         ["allEligibleScoredCases"], 1)
        evaluation_all = me.evaluate_block(
            cohort["cases"], configured,
            component_ids=[baseline_id, direct_id],
            baseline_component_id=baseline_id, thresholds=(5.0, 10.0),
            fallback_policy="renormalize", cohort_kind="all_eligible",
            bootstrap_replicates=5, min_distinct_outcomes=0, min_weeks=0,
            subgroup_min_outcomes=1, subgroup_min_weeks=1,
            block_name="all_eligible_test")
        all_cohort = evaluation_all["cohort"]
        self.assertEqual(all_cohort["matchedEligibleCases"], 4)
        self.assertEqual(all_cohort["scoredCases"], 3)
        self.assertEqual(all_cohort["pairedScoredCases"], 3)
        self.assertEqual(all_cohort["excludedCases"], 1)
        self.assertEqual(all_cohort["excludedCaseIds"],
                         [cases_by_game["g4"]["caseId"]])
        self.assertEqual(all_cohort["coverageStatusCounts"],
                         {"usable": 1, "fallback": 2, "excluded": 1})
        self.assertEqual(all_cohort["fallbackCounts"], {
            "missing_component_renormalized": 1,
            "renormalized": 1,
            "component_explicit_fallback": 1,
        })
        self.assertEqual(all_cohort["componentEffectiveWeightCases"],
                         {baseline_id: 3, direct_id: 2})
        self.assertEqual(evaluation_all["ensemble"]
                         ["allEligibleScoredCases"], 3)
        accounting = evaluation_all["fallbackAccounting"]
        self.assertEqual(accounting["policy"], "renormalize")
        self.assertTrue(accounting["frozenWeights"])
        self.assertEqual(accounting["configuredWeights"], configured)
        self.assertEqual(accounting["componentEffectiveWeightCases"],
                         {baseline_id: 3, direct_id: 2})
        self.assertEqual(accounting["fallbackCases"], 2)
        self.assertEqual(accounting["excludedCases"], 1)
        self.assertEqual(accounting["renormalizedCases"], 1)
        self.assertEqual(accounting["baselineFallbackCases"], 0)
        self.assertEqual(accounting["explicitComponentFallbackCases"], 1)
        self.assertEqual(accounting["byReason"], {
            "missing_component_renormalized": 1,
            "renormalized": 1,
            "component_explicit_fallback": 1,
        })
        self.assertEqual(accounting["excludedFallbackReasons"],
                         {"no_component_available": 1})
        self.assertEqual(accounting["missingComponentCounts"],
                         {baseline_id: 1, direct_id: 2})
        self.assertEqual(accounting["componentDelegatedReleasedFallbackCases"],
                         {direct_id: 1})
        self.assertEqual(accounting["componentContractStatusCounts"], {
            f"{baseline_id}:usable": 3, f"{baseline_id}:excluded": 1,
            f"{direct_id}:usable": 1, f"{direct_id}:missing": 1,
            f"{direct_id}:fallback": 1, f"{direct_id}:excluded": 1,
        })
        self.assertEqual(accounting["componentIndependenceCounts"], {
            baseline_id: {"independentEvidence": 3,
                          "unavailable:excluded": 1},
            direct_id: {"independentEvidence": 1, "unavailable:missing": 1,
                        "delegatedReleasedFallback": 1,
                        "unavailable:excluded": 1},
        })
        self.assertEqual(accounting["predictionOutcomeContractVersion"],
                         mpc.CONTRACT_VERSION)
        strata = accounting["byStrata"]
        self.assertEqual(set(strata), {"roleBucket", "historyBucket",
                                       "leadBucket"})
        starter = strata["roleBucket"]["starter"]
        self.assertEqual(starter["evaluationCases"], 2)
        self.assertEqual(starter["scoredCases"], 2)
        self.assertEqual(starter["excludedCases"], 0)
        self.assertEqual(starter["fallbackCases"], 1)
        self.assertEqual(starter["coverageStatusCounts"],
                         {"usable": 1, "fallback": 1})
        self.assertEqual(starter["fallbackReasons"],
                         {"component_explicit_fallback": 1})
        self.assertEqual(starter["componentEffectiveWeightCases"],
                         {baseline_id: 2, direct_id: 2})
        self.assertEqual(starter["componentDelegatedReleasedFallbackCases"],
                         {direct_id: 1})
        bench = strata["roleBucket"]["bench"]
        self.assertEqual(bench["evaluationCases"], 2)
        self.assertEqual(bench["scoredCases"], 1)
        self.assertEqual(bench["excludedCases"], 1)
        self.assertEqual(bench["fallbackCases"], 1)
        self.assertEqual(bench["renormalizedCases"], 1)
        self.assertEqual(bench["coverageStatusCounts"],
                         {"fallback": 1, "excluded": 1})
        self.assertEqual(bench["fallbackReasons"], {
            "missing_component_renormalized": 1, "renormalized": 1})
        self.assertEqual(bench["excludedFallbackReasons"],
                         {"no_component_available": 1})
        self.assertEqual(bench["missingComponentCounts"],
                         {baseline_id: 1, direct_id: 2})
        sparse = strata["historyBucket"]["sparse_1_4"]
        self.assertEqual(sparse["evaluationCases"], 3)
        self.assertEqual(sparse["scoredCases"], 2)
        self.assertEqual(sparse["excludedCases"], 1)
        self.assertEqual(sparse["fallbackCases"], 2)
        self.assertEqual(sparse["explicitComponentFallbackCases"], 1)
        established = strata["historyBucket"]["established_20_plus"]
        self.assertEqual(established["evaluationCases"], 1)
        self.assertEqual(established["fallbackCases"], 0)
        lead = strata["leadBucket"]["lead_0_48h"]
        self.assertEqual(lead["evaluationCases"], 4)
        self.assertEqual(lead["scoredCases"], 3)
        self.assertEqual(lead["fallbackCases"], 2)
        subgroups = evaluation_all["subgroups"]["groups"]
        self.assertEqual(subgroups["roleBucket"]["starter"]["cases"], 2)
        self.assertEqual(subgroups["roleBucket"]["bench"]["cases"], 1)
        self.assertEqual(subgroups["historyBucket"]["sparse_1_4"]["cases"], 2)
        self.assertEqual(subgroups["historyBucket"]
                         ["established_20_plus"]["cases"], 1)
        self.assertEqual(subgroups["leadBucket"]["lead_0_48h"]["cases"], 3)
        # baseline_fallback policy: missing component delegates to available
        # baseline; reported frozen policy/effective weights and counts.
        evaluation_baseline = me.evaluate_block(
            cohort["cases"], configured,
            component_ids=[baseline_id, direct_id],
            baseline_component_id=baseline_id, thresholds=(5.0, 10.0),
            fallback_policy="baseline_fallback", cohort_kind="all_eligible",
            bootstrap_replicates=5, min_distinct_outcomes=0, min_weeks=0,
            subgroup_min_outcomes=1, subgroup_min_weeks=1,
            block_name="baseline_fallback_test")
        baseline_accounting = evaluation_baseline["fallbackAccounting"]
        self.assertEqual(baseline_accounting["policy"], "baseline_fallback")
        self.assertEqual(baseline_accounting["baselineFallbackCases"], 1)
        self.assertEqual(baseline_accounting["fallbackCases"], 2)
        self.assertEqual(baseline_accounting["excludedCases"], 1)
        self.assertEqual(baseline_accounting["renormalizedCases"], 0)
        self.assertEqual(baseline_accounting["explicitComponentFallbackCases"], 1)
        self.assertEqual(baseline_accounting["byReason"], {
            "missing_component_baseline_fallback": 1,
            "baseline_fallback": 1,
            "component_explicit_fallback": 1,
        })
        self.assertEqual(baseline_accounting["excludedFallbackReasons"],
                         {"missing_component_and_baseline_unavailable": 1})
        self.assertEqual(evaluation_baseline["cohort"]["fallbackCounts"], {
            "missing_component_baseline_fallback": 1,
            "baseline_fallback": 1,
            "component_explicit_fallback": 1,
        })
        baseline_bench = baseline_accounting["byStrata"]["roleBucket"]["bench"]
        self.assertEqual(baseline_bench["baselineFallbackCases"], 1)
        self.assertEqual(baseline_bench["fallbackCases"], 1)
        self.assertEqual(baseline_bench["excludedCases"], 1)
        self.assertEqual(baseline_bench["renormalizedCases"], 0)
        self.assertEqual(baseline_bench["excludedFallbackReasons"],
                         {"missing_component_and_baseline_unavailable": 1})
        self.assertEqual(evaluation_baseline["cohort"]["scoredCases"], 3)
        self.assertEqual(evaluation_baseline["cohort"]["excludedCases"], 1)

    def test_replay_ensemble_candidate_reports_strata_ensemble_accounting(self):
        cases, outcomes = [], {}
        for index, (day, pid, game) in enumerate([
                ("2027-01-02", "pt1", "gt1"),
                ("2027-01-03", "pt2", "gt2"),
                ("2027-01-04", "pt3", "gt3")]):
            case = tr.make_case(day, pid, game, split="training")
            cases.append(case)
            outcomes[case["outcomeId"]] = tr.make_outcome(
                day, pid, game, line=tr.fixed_box_line(pts=12 + index))
        starter = {"roleBucket": "starter",
                   "historyBucket": "established_20_plus",
                   "leadBucket": "lead_0_48h"}
        bench = {"roleBucket": "bench", "historyBucket": "sparse_1_4",
                 "leadBucket": "lead_0_48h"}
        eval_specs = [
            ("u1", "2027-01-10", "p1", "g1", starter),
            ("u2", "2027-01-11", "p2", "g2", starter),
            ("fb1", "2027-01-12", "p3", "g3", bench),
            ("fb2", "2027-01-13", "p3", "g4", bench),
        ]
        eval_cases = []
        for index, (label, day, pid, game, strata) in enumerate(eval_specs):
            case = tr.make_case(day, pid, game, split="reserved_diagnostic",
                                strata=strata)
            case["fixtureLabel"] = label
            cases.append(case)
            eval_cases.append(case)
            outcomes[case["outcomeId"]] = tr.make_outcome(
                day, pid, game, line=tr.fixed_box_line(pts=11 + index))
        result = mr.run_replay(
            _EnsembleCandidate(), cases=copy.deepcopy(cases), outcomes=outcomes,
            evaluation_split="reserved_diagnostic", training_split="training",
            draw_count=4, scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            thresholds=[5.0, 10.0], bootstrap_replicates=3,
            include_case_lists=True)
        counts = result["caseCounts"]
        self.assertEqual(counts["evaluationCases"], 4)
        self.assertEqual(counts["usablePredictionCases"], 2)
        self.assertEqual(counts["fallbackPredictionCases"], 2)
        self.assertEqual(counts["usableScoredCases"], 2)
        self.assertEqual(counts["fallbackScoredCases"], 2)
        self.assertEqual(counts["allEligibleScoredCases"], 4)
        self.assertEqual(counts["commonUsableScoredCases"], 2)
        self.assertEqual(result["metrics"]["usable"]["cases"], 2)
        self.assertEqual(result["metrics"]["fallback"]["cases"], 2)
        self.assertEqual(result["fallbackReasons"],
                         {"component_explicit_fallback": 2})
        self.assertEqual(result["fallbackSources"],
                         {"part2-task8_ensemble": 2})
        self.assertEqual(result["fallbackVersions"],
                         {me.ENSEMBLE_VERSION: 2})
        coverage = result["coverageContract"]
        self.assertEqual(coverage["counts"]["allEligibleScoredCases"], 4)
        self.assertEqual(coverage["counts"]["commonUsableScoredCases"], 2)
        stratum_role = coverage["strata"]["roleBucket"]
        starter_accounting = stratum_role["starter"]["ensembleAccounting"]
        self.assertEqual(starter_accounting["ensembleCases"], 2)
        self.assertEqual(starter_accounting["casesWithEffectiveWeights"], 2)
        self.assertEqual(starter_accounting["casesWithFallback"], 0)
        self.assertEqual(starter_accounting["casesRenormalized"], 0)
        self.assertEqual(starter_accounting["fallbackPolicyCounts"],
                         {"renormalize": 2})
        self.assertEqual(starter_accounting["componentStatusCounts"], {
            "direct": {"usable": 2}, "forest": {"usable": 2}})
        self.assertEqual(starter_accounting["componentIndependenceCounts"], {
            "direct": {"independent": 2},
            "forest": {"independent": 2}})
        self.assertEqual(starter_accounting["nonIndependentComponentIds"], [])
        self.assertTrue(starter_accounting["allEffectiveWeightSumsValid"])
        bench_accounting = stratum_role["bench"]["ensembleAccounting"]
        self.assertEqual(bench_accounting["ensembleCases"], 2)
        self.assertEqual(bench_accounting["casesWithFallback"], 2)
        self.assertEqual(bench_accounting["fallbackPolicyCounts"],
                         {"renormalize": 2})
        self.assertEqual(bench_accounting["componentStatusCounts"], {
            "direct": {"usable": 2}, "released_fb": {"fallback": 2}})
        self.assertEqual(bench_accounting["componentIndependenceCounts"], {
            "direct": {"independent": 2},
            "released_fb": {"nonIndependent": 2}})
        self.assertEqual(bench_accounting["nonIndependentComponentIds"],
                         ["released_fb"])
        self.assertEqual(
            coverage["strata"]["historyBucket"]["sparse_1_4"]
            ["ensembleAccounting"]["casesWithFallback"], 2)
        self.assertEqual(
            coverage["strata"]["historyBucket"]["established_20_plus"]
            ["ensembleAccounting"]["casesWithFallback"], 0)
        self.assertEqual(
            coverage["strata"]["leadBucket"]["lead_0_48h"]
            ["ensembleAccounting"]["ensembleCases"], 4)
        overall = coverage["ensembleAccounting"]
        self.assertEqual(overall["ensembleCases"], 4)
        self.assertEqual(overall["casesWithEffectiveWeights"], 4)
        self.assertEqual(overall["casesWithFallback"], 2)
        self.assertEqual(overall["casesRenormalized"], 0)
        self.assertEqual(overall["fallbackPolicyCounts"], {"renormalize": 4})
        self.assertEqual(overall["componentStatusCounts"], {
            "direct": {"usable": 4}, "forest": {"usable": 2},
            "released_fb": {"fallback": 2}})
        self.assertEqual(overall["nonIndependentComponentIds"], ["released_fb"])
        self.assertTrue(overall["allEffectiveWeightSumsValid"])
        statuses = {entry["caseId"]: entry
                    for entry in result["casePredictionStatuses"]}
        fallback_entry = statuses[eval_cases[2]["caseId"]]
        self.assertEqual(fallback_entry["predictionStatus"], "fallback")
        self.assertEqual(fallback_entry["contractStatus"], "fallback")
        self.assertFalse(fallback_entry["releasedFallback"])
        meta = fallback_entry["fallbackMetadata"]
        self.assertEqual(meta["source"], "part2-task8_ensemble")
        self.assertEqual(meta["version"], me.ENSEMBLE_VERSION)
        self.assertEqual(meta["reason"], "component_explicit_fallback")
        self.assertEqual(meta["usableDrawCount"], 4)
        self.assertTrue(meta["delegatedToReleased"])
        self.assertFalse(meta["independentEvidence"])
        usable_entry = statuses[eval_cases[0]["caseId"]]
        self.assertEqual(usable_entry["predictionStatus"], "usable")
        self.assertEqual(usable_entry["contractStatus"], "usable")
        self.assertIsNone(usable_entry["fallbackMetadata"])
