"""A03b production-equivalent comparator provider, export and gate tests."""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import replay_origin as replay
from . import service
from .model import VERSION, scoring_version
from .service import _save_appearances, _save_team_games, connect, pack
from .test_ml_replay import make_candidate
from .test_replay_origin import STANDARD_WEIGHTS, make_row


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "a03b"
FIXTURE_PATH = FIXTURE_DIR / "provider_fixture.json"
SIGNATURE_PATH = FIXTURE_DIR / "provider_signature.json"
FEATURE_FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" /
                        "part2_task1" / "feature_fixture.json")


def _fixture():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _signature():
    return json.loads(SIGNATURE_PATH.read_text(encoding="utf-8"))


def _fixture_cases(fixture):
    return [copy.deepcopy(fixture["caseTemplates"][case_id])
            for case_id in fixture["cases"]]


def _case_for_template(template, **overrides):
    case = copy.deepcopy(template)
    case.update(overrides)
    return case


def _model_rows(player="p1", team="DEN", opponent="LAL", n=16):
    rows = []
    for offset in range(n):
        day = (date(2026, 11, 1) + timedelta(days=offset * 2)).isoformat()
        row = make_row(day, player=player, team=team, opponent=opponent)
        row["disciplineVerified"] = True
        row["periodCounts"] = {
            stat: [0, int(row[stat]) // 2, int(row[stat]) - int(row[stat]) // 2,
                   0, 0]
            for stat in model.PERIOD_COUNTS
        }
        rows.append(row)
    return rows


def _uniform_calibration(weights, *, cdf=None, historical_weight=0.0,
                         count_stats=(), box_stats=()):
    return {
        "cdf": ([i / 20.0 for i in range(21)] if cdf is None else cdf),
        "historicalWeight": float(historical_weight),
        "countStats": list(count_stats),
        "boxScoreCountStats": list(box_stats),
        "modelVersion": VERSION,
    }


def _synthetic_production_db(path, *, player_id="12345", team_id="1610612743",
                             opponent_id="1610612747"):
    db = connect(Path(path))
    save_time = "2026-12-01T00:00:00+00:00"
    for offset in range(16):
        day = (date(2026, 11, 1) + timedelta(days=offset * 2)).isoformat()
        game = f"h{offset}"
        row = make_row(day, game=game, player=player_id, team=team_id,
                       opponent=opponent_id)
        _save_appearances(db, [row], save_time)
        team_rows = []
        for team, opponent, off in ((team_id, opponent_id, 114.0),
                                    (opponent_id, team_id, 112.0)):
            team_rows.append({
                "game": game, "date": day, "team": team, "opponent": opponent,
                "pace": 100.0, "off_rating": off, "def_rating": 108.0,
                "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                "opp_fta_per100": 20.0,
            })
        _save_team_games(db, team_rows, save_time)
    weights = {key: float(value) for key, value in STANDARD_WEIGHTS.items()}
    version = scoring_version(weights)
    origin = "2026-12-10T18:00:00+00:00"
    body = {
        "schemaVersion": 1, "modelVersion": VERSION, "scoringVersion": version,
        "issuedAt": origin, "leagueId": "L", "rosterId": "R",
        "leagueName": "Test", "username": "t", "scoringWeights": weights,
        "people": {}, "roster": [], "forecasts": {}, "results": {},
        "forms": {}, "sources": {}, "state": "partial", "currentWeek": 8,
        "dataThrough": "2026-12-05", "validation": None,
        "scheduleWeeksByDate": {}, "inputs": {},
    }
    db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
               ("L", "R", origin, service.pack(body)))
    db.commit()
    return db, {
        "team": team_id, "opponent": opponent_id,
        "league": "L", "season": "2026", "origin": origin,
        "scoringVersion": version, "weights": weights,
    }


def _production_case(context, *, case_id="case-1", player_id="12345", **extra):
    case = {
        "caseId": case_id, "outcomeId": f"outcome-{case_id}",
        "playerId": player_id, "gameId": "0022600902",
        "origin": context["origin"], "targetDate": "2026-12-11",
        "league": context["league"], "season": context["season"],
        "featureVersion": "pit-ml-features-1",
        "scoringWeights": dict(context["weights"]),
        "seed": 1234, "team": context["team"],
        "opponent": context["opponent"], "homeAway": 1.0,
        "coverage": {"statusOverride": False},
        "knownStatus": {"reported": False, "category": None, "override": False},
    }
    case.update(extra)
    return case


class ModelResearchExportTest(unittest.TestCase):
    def setUp(self):
        self.rows = _model_rows()
        self.weights = {**STANDARD_WEIGHTS, "tf": -0.5, "ff": -1.0}
        self.profile = model.make_profile(self.rows, "DEN", date(2026, 12, 10))
        self.game = {"id": "g1", "week": 8, "date": "2026-12-10",
                     "home": "DEN", "away": "LAL"}
        self.player = {"id": "p1", "team": "DEN"}
        self.injury = {"status": "unknown"}

    def test_research_export_is_opt_in_and_matches_normal_forecast(self):
        calibration = _uniform_calibration(self.weights)
        common = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=16, profile=self.profile, calibration=calibration, seed=1234)
        researched = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=16, profile=self.profile, calibration=calibration, seed=1234,
            research_export=True)
        self.assertNotIn("_research", common)
        self.assertIn("_research", researched)
        without_research = {key: value for key, value in researched.items()
                            if key != "_research"}
        self.assertEqual(replay.canonical_json_sha256(common),
                         replay.canonical_json_sha256(without_research))
        self.assertEqual(common["_draws"], researched["_draws"])
        self.assertEqual(common["_minutesDraws"], researched["_minutesDraws"])
        research = researched["_research"]
        self.assertEqual(research["contractVersion"], "released-score-lines-1")
        self.assertEqual(research["forecastBasis"], "assumes_playing")
        self.assertEqual(research["drawCount"], 16)
        self.assertEqual(research["seed"], 1234)
        self.assertEqual(research["modelVersion"], VERSION)
        self.assertEqual(research["scoringVersion"],
                         scoring_version(self.weights))
        self.assertEqual(research["scoreDraws"], researched["_draws"])
        self.assertEqual(len(research["scenarioIds"]), 16)
        self.assertEqual(len(set(research["scenarioIds"])), 16)
        self.assertTrue(all(
            item.startswith("p1|g1|2026-12-10|1234::draw::")
            for item in research["scenarioIds"]))

    def test_calibrated_lines_rescore_exactly_in_order_with_minutes(self):
        calibration = _uniform_calibration(self.weights)
        researched = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=24, profile=self.profile, calibration=calibration, seed=4321,
            research_export=True)
        research = researched["_research"]
        self.assertTrue(research["calibration"]["applied"])
        self.assertEqual(research["calibration"]["status"],
                         "held_out_rank_adjustment")
        self.assertIsNotNone(research["calibration"]["version"])
        indices = research["calibration"]["indices"]
        self.assertEqual(len(indices), 24)
        self.assertTrue(all(0 <= int(index) < 24 for index in indices))
        self.assertTrue(research["flags"]["calibrationApplied"])
        self.assertEqual(len(research["lines"]), 24)
        self.assertEqual(len(research["minutes"]), 24)
        self.assertEqual(research["minutes"], researched["_minutesDraws"])
        for index, line in enumerate(research["lines"]):
            self.assertEqual(set(line), set(model.COUNTS) | {"min"})
            self.assertAlmostEqual(line["min"], research["minutes"][index])
            self.assertEqual(model.score(line, self.weights),
                             research["scoreDraws"][index])
        self.assertEqual(
            replay.rescore_complete_lines(
                {field: [line[field] for line in research["lines"]]
                 for field in model.COUNTS},
                research["minutes"], self.weights),
            research["scoreDraws"])

    def test_uncalibrated_research_export_reports_no_calibration_version(self):
        researched = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=16, profile=self.profile, calibration=None, seed=1234,
            research_export=True)
        research = researched["_research"]
        self.assertEqual(research["calibration"],
                         {"status": "preliminary", "version": None,
                          "applied": False, "indices": None})
        self.assertFalse(research["flags"]["calibrationApplied"])
        self.assertEqual(research["flags"]["statsArm"], "shared_scored_draws")
        self.assertFalse(research["flags"]["statsArmDiffersFromScoreArm"])

    def test_standalone_stats_arm_is_not_substituted_for_score_arm(self):
        calibration = _uniform_calibration(
            self.weights, cdf=None, box_stats=("ast",))
        researched = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=16, profile=self.profile, calibration=calibration, seed=1234,
            research_export=True)
        research = researched["_research"]
        self.assertEqual(researched["quarterModeledStats"], ["ast"])
        self.assertEqual(researched["fantasyScoreQuarterModeledStats"], [])
        self.assertEqual(research["flags"]["statsArm"],
                         "standalone_quarter_arm")
        self.assertTrue(research["flags"]["statsArmDiffersFromScoreArm"])
        # Exported lines remain the exact scored distribution, not box_lines.
        for line, score in zip(research["lines"], research["scoreDraws"]):
            self.assertEqual(model.score(line, self.weights), score)

    def test_discipline_evidence_is_preserved_and_never_fabricated(self):
        calibration = _uniform_calibration(
            self.weights, cdf=None, historical_weight=1.0)
        all_verified = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=16, profile=self.profile, calibration=calibration, seed=1234,
            research_export=True)
        discipline = all_verified["_research"]["discipline"]
        self.assertTrue(discipline["requiredByScoring"])
        self.assertTrue(discipline["allVerified"])
        self.assertEqual(discipline["verifiedCount"], 16)
        self.assertEqual(discipline["perDraw"], [True] * 16)
        self.assertNotIn("DISCIPLINE_PARTIALLY_VERIFIED",
                         all_verified["reasonCodes"])

        mixed_profile = copy.deepcopy(self.profile)
        rows = [copy.deepcopy(row) for row in mixed_profile["rows"]]
        rows[0]["disciplineVerified"] = False
        mixed_profile["rows"] = rows
        mixed_profile["weights"] = np.zeros(len(rows), dtype=float)
        mixed_profile["weights"][0] = 1.0
        partial = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=8, profile=mixed_profile, calibration=calibration, seed=1234,
            research_export=True)
        discipline = partial["_research"]["discipline"]
        self.assertFalse(discipline["allVerified"])
        self.assertEqual(discipline["verifiedCount"], 0)
        self.assertEqual(discipline["unverifiedCount"], 8)
        self.assertEqual(discipline["missingCount"], 0)
        self.assertEqual(discipline["perDraw"], [False] * 8)
        self.assertIn("DISCIPLINE_PARTIALLY_VERIFIED", partial["reasonCodes"])

        fabricated_profile = copy.deepcopy(self.profile)
        for row in fabricated_profile["rows"]:
            row.pop("disciplineVerified", None)
        missing = model.forecast(
            self.player, self.game, self.rows, self.weights, self.injury,
            n=8, profile=fabricated_profile, calibration=calibration,
            seed=1234, research_export=True)
        discipline = missing["_research"]["discipline"]
        self.assertFalse(discipline["allVerified"])
        self.assertEqual(discipline["missingCount"], 8)
        self.assertEqual(discipline["perDraw"], [None] * 8)

    def test_official_status_zero_and_unavailable_emit_empty_research_lines(self):
        calibration = _uniform_calibration(self.weights)
        zero = model.forecast(
            self.player, self.game, self.rows, self.weights,
            {"status": "Doubtful"}, n=16, profile=self.profile,
            calibration=calibration, seed=1234,
            research_export={"caseId": "case-zero"})
        self.assertEqual(zero["forecastBasis"], "official_status_zero")
        research = zero["_research"]
        self.assertEqual(research["forecastBasis"], "official_status_zero")
        self.assertEqual(research["drawCount"], 0)
        self.assertEqual(research["lines"], [])
        self.assertEqual(research["scoreDraws"], [])
        self.assertEqual(research["scenarioIds"], [])
        self.assertEqual(research["statusOverride"], "doubtful")
        self.assertTrue(research["externalZeroOverride"])

        unavailable = model.forecast(
            self.player, self.game, [], self.weights, self.injury, n=16,
            profile=None, calibration=calibration, seed=1234,
            research_export=True)
        self.assertEqual(unavailable["forecastBasis"], "unavailable")
        research = unavailable["_research"]
        self.assertEqual(research["forecastBasis"], "unavailable")
        self.assertEqual(research["drawCount"], 0)
        self.assertEqual(research["lines"], [])
        self.assertEqual(research["scoreDraws"], [])
        self.assertEqual(research["scenarioIds"], [])
        self.assertEqual(research["unavailableReason"], "NO_PLAYED_HISTORY")


class ProviderInterfaceAndFixtureTest(unittest.TestCase):
    def setUp(self):
        self.fixture = _fixture()
        self.signature = _signature()
        self.weights = dict(self.fixture["defaultScoringWeights"])
        self.alternate = dict(self.fixture["alternateScoringWeights"])
        self.provider = replay.FixtureReleasedComparatorProvider(FIXTURE_PATH)

    def test_signature_fixture_checksums_and_interface_validation(self):
        raw = FIXTURE_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         self.signature["fixtureFileSha256"])
        self.assertEqual(replay.canonical_json_sha256(self.fixture),
                         self.signature["fixtureSha256"])
        sums = (FIXTURE_DIR / "SHA256SUMS").read_text(encoding="utf-8")
        lines = {line.split()[1]: line.split()[0]
                 for line in sums.strip().splitlines()}
        self.assertEqual(lines["provider_fixture.json"],
                         hashlib.sha256(raw).hexdigest())
        self.assertEqual(
            lines["provider_signature.json"],
            hashlib.sha256(SIGNATURE_PATH.read_bytes()).hexdigest())

        interface = replay.validate_provider_interface(self.provider)
        self.assertTrue(interface["valid"])
        self.assertEqual(interface["providerKind"], "fixture_stub")
        self.assertFalse(interface["authoritative"])
        self.assertFalse(interface["productionEquivalent"])
        self.assertEqual(interface["predictSignature"],
                         "(case, draw_count=320, seed=None, scoring_weights=None, metadata=None)")
        signature = replay.provider_interface_signature()
        self.assertEqual(signature["contractVersion"],
                         self.fixture["contractVersion"])
        self.assertEqual(signature["exportVersion"],
                         self.fixture["exportVersion"])
        self.assertEqual(signature["contractVersion"],
                         self.signature["providerContractVersion"])
        self.assertEqual(signature["configurationClasses"],
                         list(replay.COMPARATOR_CONFIGURATION_CLASSES))
        self.assertEqual(signature["responseRequiredFields"],
                         self.fixture["interfaceSignature"]["responseRequiredFields"])
        describe = self.provider.describe()
        self.assertEqual(describe["sourceFitManifestSha256"],
                         interface["sourceFitManifestSha256"])
        self.assertTrue(describe["stub"])
        self.assertFalse(describe["productionEquivalent"])

    def test_fixture_provider_cannot_claim_production_authority(self):
        tampered = copy.deepcopy(self.fixture)
        tampered["provider"]["providerKind"] = "production"
        with self.assertRaises(ValueError):
            replay.FixtureReleasedComparatorProvider(tampered)

        elevated = copy.deepcopy(self.fixture)
        case_id = next(iter(elevated["cases"]))
        elevated["provider"]["authoritative"] = True
        elevated["provider"]["productionEquivalent"] = True
        elevated["provider"]["capabilities"]["productionEquivalent"] = True
        elevated["cases"][case_id]["configuration"] = {
            "classification": "verified_production_reference",
            "authoritative": True, "productionEquivalent": True,
            "verifiedProduction": True, "diagnosticOnly": False,
        }
        provider = replay.FixtureReleasedComparatorProvider(elevated)
        self.assertFalse(provider.authoritative)
        self.assertFalse(provider.productionEquivalent)
        self.assertEqual(provider.providerKind, "fixture_stub")
        case = copy.deepcopy(elevated["caseTemplates"][case_id])
        output = provider.predict(
            case, draw_count=8, seed=case["seed"],
            scoring_weights=self.weights)
        self.assertEqual(output["configuration"]["classification"],
                         "fixture_stub_non_production")
        self.assertEqual(output["configuration"]["declaredClassification"],
                         "verified_production_reference")
        self.assertFalse(output["configuration"]["productionEquivalent"])
        validation = replay.validate_provider_output(
            output, case, provider=provider, expected_draw_count=8,
            expected_seed=case["seed"], scoring_weights=self.weights)
        self.assertTrue(validation["valid"])
        output["configuration"]["classification"] = "verified_production_reference"
        with self.assertRaises(ValueError):
            replay.validate_provider_output(output, case, provider=provider)

    def test_fixture_predict_rescoring_and_score_only_refusal(self):
        case = None
        for template in _fixture_cases(self.fixture):
            if template["caseId"] in self.fixture["scenarioCoverage"]["completeLines"]:
                case = template
                break
        self.assertIsNotNone(case)
        primary = self.provider.predict(
            case, draw_count=8, seed=case["seed"],
            scoring_weights=self.weights)
        alternative = self.provider.predict(
            case, draw_count=8, seed=case["seed"],
            scoring_weights=self.alternate)
        self.assertEqual(primary["scoringVersion"], scoring_version(self.weights))
        self.assertEqual(alternative["scoringVersion"],
                         scoring_version(self.alternate))
        self.assertTrue(alternative["provenance"]["rescoredToRequestedScoringWeights"])
        self.assertEqual(
            replay.rescore_complete_lines(
                alternative["boxScoreDraws"], alternative["minutesDraws"],
                self.alternate),
            alternative["scoreDraws"])
        self.assertNotEqual(primary["scoreDraws"], alternative["scoreDraws"])
        self.assertEqual(
            replay.rescore_complete_lines(
                primary["boxScoreDraws"], primary["minutesDraws"], self.weights),
            primary["scoreDraws"])

        score_only_fixture = copy.deepcopy(self.fixture)
        score_only_case = score_only_fixture["cases"][case["caseId"]]
        score_only_case.pop("boxScoreDraws", None)
        score_only_case.pop("minutesDraws", None)
        score_only_case["lineEvidence"] = {
            "lineDrawCount": 0,
            "note": "score-only fixture variant",
        }
        score_provider = replay.FixtureReleasedComparatorProvider(score_only_fixture)
        same = score_provider.predict(
            case, draw_count=8, seed=case["seed"],
            scoring_weights=self.weights)
        self.assertIsNone(same.get("boxScoreDraws"))
        self.assertIsNotNone(same["scoreDraws"])
        with self.assertRaises(ValueError):
            score_provider.predict(
                case, draw_count=8, seed=case["seed"],
                scoring_weights=self.alternate)

    def test_fixture_output_validation_rejects_missing_discipline_evidence(self):
        case = _fixture_cases(self.fixture)[0]
        output = self.provider.predict(
            case, draw_count=8, seed=case["seed"],
            scoring_weights=self.weights)
        broken = copy.deepcopy(output)
        broken["boxScoreDraws"]["pts"][0] += 100
        with self.assertRaises(ValueError):
            replay.validate_provider_output(
                broken, case, provider=self.provider,
                expected_draw_count=8, expected_seed=case["seed"],
                scoring_weights=self.weights)

        missing = copy.deepcopy(output)
        for key in ("contractVersion", "configuration", "provenance"):
            missing.pop(key)
        with self.assertRaises(ValueError):
            replay.validate_provider_output(missing, case)


class ComparatorExportAndCacheTest(unittest.TestCase):
    def setUp(self):
        self.fixture = _fixture()
        self.provider = replay.FixtureReleasedComparatorProvider(FIXTURE_PATH)
        self.cases = _fixture_cases(self.fixture)
        self.weights = dict(self.fixture["defaultScoringWeights"])
        self.alternate = dict(self.fixture["alternateScoringWeights"])
        self.primary_version = scoring_version(self.weights)
        self.alternate_version = scoring_version(self.alternate)
        self.export = replay.build_comparator_export(
            self.cases, self.provider, scoring_weights=self.weights,
            draw_count=8, alternate_scoring_weights=self.alternate)

    def test_shared_export_keys_complete_lines_and_coverage(self):
        export = self.export
        validation = replay.validate_comparator_export(export)
        self.assertTrue(validation["valid"])
        self.assertEqual(validation["caseCount"], 6)
        self.assertTrue(validation["fixtureStub"])
        self.assertEqual(export["scoringVersion"], self.primary_version)
        self.assertEqual(export["scoringWeights"], self.weights)
        self.assertEqual(export["drawCount"], 8)
        self.assertEqual(export["caseSet"], sorted(self.export["entries"]))
        self.assertEqual(export["caseSet"], sorted(
            case["caseId"] for case in self.cases))
        self.assertEqual(export["coverage"]["byStatus"],
                         {"usable": 4, "fallback": 1, "unavailable": 1})
        self.assertEqual(
            export["coverage"]["byConfigurationClass"],
            {"fixture_stub_non_production": 6})
        self.assertEqual(export["coverage"]["fixtureStubCases"], 6)
        self.assertEqual(export["coverage"]["productionEquivalentCases"], 0)
        self.assertFalse(export["coverage"]["productionComparatorAvailable"])
        self.assertEqual(export["caseOriginManifest"][
            self.cases[0]["caseId"]]["origin"], self.cases[0]["origin"])
        manifest = export["seedManifest"]
        self.assertEqual(set(manifest), set(export["caseSet"]))
        for case in self.cases:
            case_id = case["caseId"]
            entry = export["entries"][case_id]
            self.assertEqual(entry["seed"], case["seed"])
            self.assertEqual(entry["sourceFitManifestSha256"],
                             export["sourceFitManifestSha256"])
            self.assertEqual(
                entry["cacheKey"],
                replay.comparator_cache_key(
                    case, scoring_version=self.primary_version,
                    source_fit_manifest_sha256=export["sourceFitManifestSha256"],
                    seed_entry=manifest[case_id], draw_count=8))
        complete = [case_id for case_id in export["caseSet"]
                    if export["entries"][case_id]["coverageStatus"] in
                    {"usable", "fallback"}
                    and not export["entries"][case_id]["externalZeroOverride"]]
        self.assertEqual(len(complete), 4)
        for case_id in complete:
            entry = export["entries"][case_id]
            self.assertTrue(entry["rescoringAvailable"])
            self.assertEqual(len(entry["scoreDraws"]), 8)
            self.assertEqual(set(entry["boxScoreDraws"]), set(model.COUNTS))
            for values in entry["boxScoreDraws"].values():
                self.assertEqual(len(values), 8)
            self.assertEqual(len(entry["minutesDraws"]), 8)
            self.assertEqual(
                replay.rescore_complete_lines(
                    entry["boxScoreDraws"], entry["minutesDraws"], self.weights),
                entry["scoreDraws"])
            self.assertTrue(entry["rescoreVerification"]["exact"])
            self.assertEqual(entry["rescoreVerification"]["maxAbsDiff"], 0.0)
            self.assertFalse(entry["configuration"]["productionEquivalent"])
            self.assertFalse(entry["configuration"]["authoritative"])

        fallback_id = self.fixture["scenarioCoverage"]["partialDisciplineFallback"][0]
        fallback = export["entries"][fallback_id]
        self.assertEqual(fallback["coverageStatus"], "fallback")
        self.assertEqual(fallback["coverage"]["reason"],
                         "DISCIPLINE_PARTIALLY_VERIFIED")
        self.assertTrue(fallback["disciplinePartiallyVerified"])
        self.assertTrue(fallback["rescoringAvailable"])

        zero_id = self.fixture["scenarioCoverage"]["officialStatusZero"][0]
        zero = export["entries"][zero_id]
        self.assertEqual(zero["forecastBasis"], "official_status_zero")
        self.assertEqual(zero["scoreDraws"], [0.0] * 8)
        self.assertTrue(zero["externalZeroOverride"])
        self.assertIsNone(zero["boxScoreDraws"])
        self.assertIsNone(zero["minutesDraws"])
        self.assertEqual(zero["lineDrawCount"], 0)
        self.assertFalse(zero["rescoringAvailable"])
        self.assertEqual(len(zero["scenarioIds"]), 8)

        unavailable_id = self.fixture["scenarioCoverage"]["unavailable"][0]
        unavailable = export["entries"][unavailable_id]
        self.assertEqual(unavailable["coverageStatus"], "unavailable")
        self.assertEqual(unavailable["coverage"]["reason"],
                         "NO_PLAYED_HISTORY")
        self.assertIsNone(unavailable["scoreDraws"])
        self.assertIsNone(unavailable["boxScoreDraws"])
        self.assertEqual(unavailable["lineDrawCount"], 0)
        self.assertFalse(unavailable["rescoringAvailable"])
        self.assertEqual(unavailable["scenarioIds"], [])

    def test_alternate_scoring_weights_rescore_and_retained_views(self):
        export = self.export
        alt = export["alternateScoring"]
        self.assertEqual(alt["scoringVersion"], self.alternate_version)
        self.assertEqual(alt["sourceScoringVersion"], self.primary_version)
        self.assertTrue(alt["identicalCaseSet"])
        self.assertEqual(alt["byStatus"],
                         {"usable": 4, "fallback": 1, "unavailable": 1})
        self.assertEqual(alt["rescoredFromCompleteLinesCases"], 4)
        self.assertEqual(alt["externalZeroOverrideCases"], 1)
        self.assertEqual(alt["unavailableCases"], 1)
        for case_id in export["caseSet"]:
            entry = export["entries"][case_id]
            alt_entry = alt["entries"][case_id]
            if entry["externalZeroOverride"]:
                self.assertEqual(alt_entry["scoreDraws"], [0.0] * 8)
            elif entry["boxScoreDraws"] is not None:
                self.assertTrue(alt_entry["rescoredFromCompleteLines"])
                self.assertEqual(
                    alt_entry["scoreDraws"],
                    replay.rescore_complete_lines(
                        entry["boxScoreDraws"], entry["minutesDraws"],
                        self.alternate))
            else:
                self.assertIsNone(alt_entry["scoreDraws"])

        rescored = replay.rescore_comparator_export(export, self.alternate)
        self.assertEqual(rescored["scoringVersion"], self.alternate_version)
        self.assertEqual(rescored["byStatus"],
                         {"usable": 4, "fallback": 1, "unavailable": 1})
        self.assertEqual(rescored["sourceExportChecksum"], export["checksum"])
        self.assertEqual(rescored["rescoreVersion"],
                         "released-comparator-rescore-1")
        for case_id in export["caseSet"]:
            entry = export["entries"][case_id]
            rescored_entry = rescored["entries"][case_id]
            if entry["externalZeroOverride"]:
                self.assertEqual(rescored_entry["scoreDraws"], [0.0] * 8)
            elif entry["boxScoreDraws"] is not None:
                self.assertEqual(
                    rescored_entry["scoreDraws"],
                    replay.rescore_complete_lines(
                        entry["boxScoreDraws"], entry["minutesDraws"],
                        self.alternate))
            else:
                self.assertIsNone(rescored_entry["scoreDraws"])

        views = replay.build_comparator_views(export)
        self.assertEqual(set(views), {"scoreOnly", "rescoreable"})
        score_only = views["scoreOnly"]
        rescoreable = views["rescoreable"]
        self.assertEqual(score_only["view"], "score_only")
        self.assertEqual(rescoreable["view"], "rescoreable")
        self.assertEqual(score_only["caseSet"], export["caseSet"])
        self.assertEqual(rescoreable["caseSet"], export["caseSet"])
        for field in ("caseSetSha256", "caseOriginSha256", "scoringVersion",
                      "scoringWeightsSha256", "drawCount", "thresholdsSha256",
                      "seedManifestSha256", "sourceFitManifestSha256",
                      "coverage"):
            self.assertEqual(score_only[field], rescoreable[field])
            self.assertEqual(score_only[field], export[field])
        self.assertEqual(score_only["alternateScoring"]["scoringVersion"],
                         self.alternate_version)
        for case_id in export["caseSet"]:
            source = export["entries"][case_id]
            score_entry = score_only["entries"][case_id]
            line_entry = rescoreable["entries"][case_id]
            self.assertNotIn("boxScoreDraws", score_entry)
            self.assertNotIn("minutesDraws", score_entry)
            self.assertEqual(score_entry["scoreDraws"], source["scoreDraws"])
            self.assertFalse(score_entry["rescoringAvailable"])
            self.assertEqual(line_entry["scoreDraws"], source["scoreDraws"])
            if source["boxScoreDraws"] is not None:
                self.assertEqual(line_entry["boxScoreDraws"],
                                 source["boxScoreDraws"])
                self.assertEqual(line_entry["minutesDraws"],
                                 source["minutesDraws"])
                self.assertTrue(line_entry["rescoringAvailable"])
            else:
                self.assertIsNone(line_entry.get("boxScoreDraws"))
            self.assertEqual(
                score_only["alternateScoring"]["entries"][case_id]["scoreDraws"],
                export["alternateScoring"]["entries"][case_id]["scoreDraws"])

    def test_rescore_handles_negative_fractional_minutes_bonuses_and_ties(self):
        line_td = {
            "pts": 40, "fgm": 14, "fga": 28, "fg3m": 5, "fg3a": 12,
            "ftm": 7, "fta": 8, "oreb": 1, "dreb": 9, "ast": 10,
            "stl": 2, "blk": 1, "tov": 3, "pf": 2, "tf": 0, "ff": 0,
        }
        line_dd_negative = {
            "pts": 20, "fgm": 8, "fga": 18, "fg3m": 2, "fg3a": 6,
            "ftm": 2, "fta": 2, "oreb": 0, "dreb": 4, "ast": 10,
            "stl": 1, "blk": 0, "tov": 4, "pf": 3, "tf": 2, "ff": 3,
        }
        line_negative = {
            "pts": 0, "fgm": 0, "fga": 5, "fg3m": 0, "fg3a": 4,
            "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "ast": 0,
            "stl": 0, "blk": 0, "tov": 0, "pf": 0, "tf": 4, "ff": 4,
        }
        lines = [line_td, line_dd_negative, line_negative, line_td]
        minutes = [38.25, 21.5, 9.75, 38.25]
        weights = {
            "pts": 0.5, "ast": 0.75, "oreb": 0.7, "dreb": 0.5,
            "reb": 0.0, "stl": 1.5, "blk": 1.5, "to": -0.5, "tpm": 0.4,
            "tf": -0.5, "ff": -1.0, "fgmi": -0.2, "dd": 1.25,
            "td": 2.5, "bonus_pt_40p": 2.5, "bonus_pt_50p": 5.0,
            "bonus_ast_15p": 3.0, "bonus_reb_20p": 3.0, "min": 0.13,
        }
        fields = {field: [line[field] for line in lines]
                  for field in model.COUNTS}
        rescored = replay.rescore_complete_lines(fields, minutes, weights)
        expected = [model.score({**line, "min": minute}, weights)
                    for line, minute in zip(lines, minutes)]
        self.assertEqual(rescored, expected)
        # Exact tie from identical lines/minutes, negative score from
        # discipline weights, and fractional minutes change the score.
        self.assertEqual(rescored[0], rescored[3])
        self.assertLess(rescored[2], 0.0)
        without_minutes = {key: value for key, value in weights.items()
                           if key != "min"}
        self.assertNotEqual(
            rescored[0],
            replay.rescore_complete_lines(fields, minutes, without_minutes)[0])
        without_bonuses = {key: value for key, value in weights.items()
                           if key not in {"dd", "td", "min"}}
        self.assertNotEqual(
            rescored[0], model.score({**line_td, "min": 38.25},
                                     without_bonuses))
        self.assertNotEqual(
            rescored[1], model.score({**line_dd_negative, "min": 21.5},
                                     without_bonuses))
        # Also reject non-integer counts and missing required fields.
        broken = {key: list(values) for key, values in fields.items()}
        broken["pts"][0] = 40.5
        with self.assertRaises(ValueError):
            replay.rescore_complete_lines(broken, minutes, weights)
        missing = {key: value for key, value in fields.items() if key != "ast"}
        with self.assertRaises(ValueError):
            replay.rescore_complete_lines(missing, minutes, weights)

    def test_fixture_stub_never_passes_production_gate(self):
        gate = replay.comparator_gate_status(self.export)
        self.assertFalse(gate["pass"])
        self.assertEqual(gate["reasons"],
                         ["FIXTURE_STUB_NOT_PRODUCTION_COMPARATOR"])
        self.assertEqual(gate["eligibleCaseCount"], 0)
        self.assertEqual(gate["fixtureStubCases"], 6)
        self.assertEqual(gate["coverage"]["byStatus"],
                         {"usable": 4, "fallback": 1, "unavailable": 1})
        opt_in = replay.comparator_gate_status(
            self.export, require_production_reference=False,
            allow_historical_reference=False)
        self.assertFalse(opt_in["pass"])
        with self.assertRaises(replay.ComparatorGateError) as caught:
            replay.assert_comparator_gate(self.export)
        self.assertIn("FIXTURE_STUB_NOT_PRODUCTION_COMPARATOR",
                      caught.exception.reasons)
        self.assertEqual(caught.exception.coverage["byStatus"],
                         {"usable": 4, "fallback": 1, "unavailable": 1})

    def test_provider_error_becomes_explicit_unavailable_entry(self):
        missing = _case_for_template(
            self.cases[0], caseId="unknown-case-id", outcomeId="unknown-outcome",
            playerId="000000", gameId="0000000000")
        cases = [self.cases[0], missing]
        recorded = replay.build_comparator_export(
            cases, self.provider, scoring_weights=self.weights, draw_count=8,
            on_error="record")
        entry = recorded["entries"]["unknown-case-id"]
        self.assertEqual(entry["coverageStatus"], "unavailable")
        self.assertEqual(entry["configuration"]["classification"],
                         "provider_error_unavailable")
        self.assertIsNone(entry["scoreDraws"])
        self.assertIsNone(entry["boxScoreDraws"])
        self.assertFalse(entry["rescoringAvailable"])
        self.assertIn("provider has no case", entry["providerError"])
        self.assertEqual(recorded["coverage"]["unavailableCases"], 1)
        with self.assertRaises(ValueError):
            replay.build_comparator_export(
                [missing], self.provider, scoring_weights=self.weights,
                draw_count=8, on_error="raise")

    def test_cache_key_manifest_and_view_roundtrip(self):
        export = self.export
        case = self.cases[0]
        base = replay.comparator_cache_key(
            case, scoring_version=self.primary_version,
            source_fit_manifest_sha256=export["sourceFitManifestSha256"],
            seed_entry=export["seedManifest"][case["caseId"]], draw_count=8)
        self.assertNotEqual(base, replay.comparator_cache_key(
            case, scoring_version=self.alternate_version,
            source_fit_manifest_sha256=export["sourceFitManifestSha256"],
            seed_entry=export["seedManifest"][case["caseId"]], draw_count=8))
        self.assertNotEqual(base, replay.comparator_cache_key(
            case, scoring_version=self.primary_version,
            source_fit_manifest_sha256="different-fit",
            seed_entry=export["seedManifest"][case["caseId"]], draw_count=8))
        self.assertNotEqual(base, replay.comparator_cache_key(
            case, scoring_version=self.primary_version,
            source_fit_manifest_sha256=export["sourceFitManifestSha256"],
            seed_entry={"caseId": case["caseId"], "seed": 99,
                        "seedRule": "explicit_seed_manifest"}, draw_count=8))
        self.assertNotEqual(base, replay.comparator_cache_key(
            case, scoring_version=self.primary_version,
            source_fit_manifest_sha256=export["sourceFitManifestSha256"],
            seed_entry=export["seedManifest"][case["caseId"]], draw_count=16))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = replay.save_comparator_export(
                export, root / "export.json")
            loaded = replay.load_comparator_export(root / "export.json")
            self.assertEqual(loaded["checksum"], export["checksum"])
            self.assertEqual(saved["checksum"], export["checksum"])
            views = replay.build_comparator_views(export)
            for key, filename in (("scoreOnly", "score-only.json"),
                                  ("rescoreable", "rescoreable.json")):
                replay.save_comparator_view(views[key], root / filename)
                loaded_view = replay.load_comparator_view(root / filename)
                self.assertEqual(loaded_view["view"], views[key]["view"])
                self.assertEqual(loaded_view["sourceExportChecksum"],
                                 export["checksum"])
            tampered = copy.deepcopy(export)
            tampered["entries"][export["caseSet"][0]]["scoreDraws"][0] += 1.0
            with self.assertRaises(ValueError):
                replay.validate_comparator_export(tampered)
            sidecar = root / "export.json.sha256"
            sidecar.write_text("0" * 64 + "  export.json\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.load_comparator_export(root / "export.json")

            calls = []

            class CountingProvider(replay.FixtureReleasedComparatorProvider):
                def predict(self, case, *args, **kwargs):
                    calls.append(case["caseId"])
                    return super().predict(case, *args, **kwargs)

            provider = CountingProvider(FIXTURE_PATH)
            cache = replay.ComparatorExportCache(root / "cache")
            first = replay.build_or_load_comparator_export(
                cache, self.cases, provider, scoring_weights=self.weights,
                draw_count=8, alternate_scoring_weights=self.alternate)
            self.assertEqual(len(calls), 6)
            second = replay.build_or_load_comparator_export(
                cache, self.cases, provider, scoring_weights=self.weights,
                draw_count=8, alternate_scoring_weights=self.alternate)
            self.assertEqual(len(calls), 6)
            self.assertEqual(first["checksum"], second["checksum"])
            entries = cache.entries()
            self.assertEqual(list(entries), [first["cacheKey"]])
            manifest = entries[first["cacheKey"]]
            self.assertEqual(manifest["checksum"], first["checksum"])
            self.assertEqual(manifest["caseSetSha256"],
                             first["caseSetSha256"])
            self.assertEqual(set(manifest["views"]),
                             {"score_only", "rescoreable"})
            loaded_view = cache.load_view(first["cacheKey"], "score_only")
            self.assertEqual(loaded_view["sourceExportChecksum"],
                             first["checksum"])
            loaded_lines = cache.load_view(first["cacheKey"], "rescoreable")
            self.assertEqual(loaded_lines["caseSet"], first["caseSet"])
            with self.assertRaises(ValueError):
                cache.load_view(first["cacheKey"], "unknown_view")


class ProductionProviderTest(unittest.TestCase):
    def _historical_record(self, weights):
        version = scoring_version(weights)
        return {
            "key": f"validation:{version}:quarter-role-closing-5",
            "kind": "calibration",
            "modelVersion": "quarter-role-closing-5",
            "version": "quarter-role-closing-5",
            "scoringVersion": version,
            "fitCutoff": "2026-12-05",
            "availableAt": "2026-12-06T00:00:00+00:00",
            "legacy": True,
            "strictProspectiveFlag": False,
            "payload": {
                "cdf": [i / 20.0 for i in range(21)],
                "calibrated": True,
                "historicalWeight": 0.2,
                "through": "2026-12-05",
                "modelVersion": "quarter-role-closing-5",
                "scoringVersion": version,
            },
        }

    def test_historical_selection_rejects_ineligible_cutoff_and_labels_reference(self):
        weights = {key: float(value) for key, value in STANDARD_WEIGHTS.items()}
        record = self._historical_record(weights)
        selected = replay.select_historical_calibration_reference(
            [record], origin="2026-12-10T18:00:00+00:00",
            target_date="2026-12-11",
            scoring_version_value=scoring_version(weights),
            model_version=VERSION)
        self.assertTrue(selected["available"])
        self.assertEqual(
            selected["key"],
            f"validation:{scoring_version(weights)}:quarter-role-closing-5")
        self.assertTrue(selected["historicalReference"])
        self.assertFalse(selected["strictProspective"])
        self.assertIn("HISTORICAL_RELEASED_ARTIFACT_REFERENCE",
                      selected["approximationLabels"])
        self.assertIn(
            "HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5",
            selected["approximationLabels"])
        self.assertEqual(selected["record"]["key"], selected["key"])

        late = copy.deepcopy(record)
        late["fitCutoff"] = "2026-12-11"
        rejected = replay.select_historical_calibration_reference(
            [late], origin="2026-12-10T18:00:00+00:00",
            target_date="2026-12-11",
            scoring_version_value=scoring_version(weights),
            model_version=VERSION)
        self.assertFalse(rejected["available"])
        self.assertEqual(rejected["reason"],
                         "NO_ELIGIBLE_HISTORICAL_CALIBRATION_ARTIFACT")
        mismatch = copy.deepcopy(record)
        mismatch["scoringVersion"] = "other"
        wrong_scoring = replay.select_historical_calibration_reference(
            [mismatch], origin="2026-12-10T18:00:00+00:00",
            target_date="2026-12-11",
            scoring_version_value=scoring_version(weights),
            model_version=VERSION)
        self.assertFalse(wrong_scoring["available"])

    def test_configuration_classification_reports_context_honestly(self):
        base = {
            "calibration": {
                "_artifact": {
                    "key": "artifact:calibration:test",
                    "fitCutoff": "2026-12-05",
                    "availableAt": "2026-12-06T00:00:00+00:00",
                    "legacy": False, "strictProspective": True,
                    "approximationLabels": [],
                },
                "source": "archived_artifact", "calibrated": True,
                "cdf": [i / 20.0 for i in range(21)],
            },
            "strictProspective": True,
            "approximations": [], "unavailable": [], "ablations": [],
            "modelProvenance": {"hmm": {"fitMode": "archived_artifact"}},
            "scoring": {"pts": 1.0}, "scoringProvenance": {"source": "snapshot"},
            "hmm": {"version": "role-hmm-4"}, "closing": {"version": "c-1"},
            "teamHistory": {}, "appearanceRows": {}, "sources": {},
        }
        strict = replay.classify_released_configuration(
            base, trace={"calibration": {"artifactKey": "artifact:calibration:test"},
                         "role": "available", "closing": "available",
                         "injury": "unknown"},
            result={"calibrationStatus": "held_out_rank_adjustment"})
        self.assertEqual(strict["classification"],
                         "verified_production_reference")
        self.assertTrue(strict["verifiedProduction"])
        self.assertTrue(strict["productionEquivalent"])
        self.assertFalse(strict["diagnosticOnly"])
        self.assertIn("STRICT_ELIGIBLE_RELEASED_CONFIGURATION", strict["reasons"])
        self.assertTrue(strict["applied"]["calibration"])
        self.assertEqual(strict["applied"]["calibrationVersion"],
                         "artifact:calibration:test")
        self.assertTrue(strict["available"]["calibrationArtifact"])
        self.assertTrue(strict["available"]["roleHmm"])
        self.assertTrue(strict["available"]["closingModel"])
        self.assertEqual(strict["calibration"]["availableAt"],
                         "2026-12-06T00:00:00+00:00")

        uncalibrated_evidence = copy.deepcopy(base)
        uncalibrated_evidence["calibration"] = None
        uncalibrated = replay.classify_released_configuration(
            uncalibrated_evidence)
        self.assertEqual(uncalibrated["classification"],
                         "non_authoritative_uncalibrated_diagnostic")
        self.assertTrue(uncalibrated["diagnosticOnly"])
        self.assertFalse(uncalibrated["productionEquivalent"])
        self.assertFalse(uncalibrated["authoritative"])
        self.assertFalse(uncalibrated["applied"]["calibration"])
        self.assertTrue(uncalibrated["available"]["roleHmm"])
        self.assertIn("UNCALIBRATED_FALLBACK", uncalibrated["reasons"])

        ablated = copy.deepcopy(uncalibrated_evidence)
        ablated["ablations"] = ["calibration"]
        ablated_result = replay.classify_released_configuration(ablated)
        self.assertEqual(ablated_result["classification"],
                         "non_authoritative_uncalibrated_diagnostic")
        self.assertIn("CALIBRATION_ABLATED", ablated_result["reasons"])

        historical = copy.deepcopy(base)
        historical["calibration"]["source"] = "historical_released_artifact_reference"
        historical["calibration"]["historicalReference"] = True
        historical["calibration"]["_artifact"]["legacy"] = True
        historical["calibration"]["_artifact"]["strictProspective"] = False
        classified = replay.classify_released_configuration(
            historical, trace={"calibration": {"artifactKey": "validation:legacy"}})
        self.assertEqual(classified["classification"],
                         "historically_reconstructable_reference")
        self.assertTrue(classified["historicalReference"])
        self.assertTrue(classified["productionEquivalent"])
        self.assertFalse(classified["verifiedProduction"])
        self.assertIn("HISTORICAL_RECONSTRUCTABLE_REFERENCE",
                      classified["reasons"])

        approximated = copy.deepcopy(base)
        approximated["strictProspective"] = False
        approximated["approximations"] = ["HMM_PREFIX_FIT_LABEL"]
        approx_result = replay.classify_released_configuration(approximated)
        self.assertEqual(approx_result["classification"],
                         "historically_reconstructable_reference")
        self.assertIn("ELIGIBLE_RELEASED_ARTIFACT_WITH_APPROXIMATION_LABELS",
                      approx_result["reasons"])
        self.assertIn("INPUTS_HAVE_APPROXIMATION_OR_UNAVAILABLE_LABELS",
                      approx_result["reasons"])
        self.assertEqual(approx_result["approximationLabels"],
                         ["HMM_PREFIX_FIT_LABEL"])

    def test_uncalibrated_production_provider_is_diagnostic_and_gate_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, context = _synthetic_production_db(Path(tmp) / "prod.db")
            try:
                index = replay.EvidenceIndex(db)
                provider = replay.ReleasedProductionComparatorProvider(index)
                interface = replay.validate_provider_interface(provider)
                self.assertTrue(interface["valid"])
                self.assertEqual(interface["providerKind"], "production")
                self.assertTrue(interface["productionEquivalent"])
                manifest = provider.source_fit_manifest()
                self.assertEqual(manifest["sourceKind"], "evidence_index")
                self.assertEqual(manifest["policy"], "strict")
                self.assertEqual(manifest["sourceCounts"]["appearances"] if
                                 "appearances" in manifest["sourceCounts"] else
                                 manifest["sourceCounts"]["appearanceRecords"], 16)
                self.assertIn("artifactManifest", manifest)
                described = provider.describe()
                self.assertNotEqual(described["sourceFingerprint"], None)

                case = _production_case(context)
                output = provider.predict(
                    case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                replay.validate_provider_output(
                    output, case, provider=provider, expected_draw_count=16,
                    expected_seed=1234, scoring_weights=context["weights"])
                self.assertEqual(output["forecastBasis"], "assumes_playing")
                configuration = output["configuration"]
                self.assertEqual(configuration["classification"],
                                 "non_authoritative_uncalibrated_diagnostic")
                self.assertFalse(configuration["productionEquivalent"])
                self.assertTrue(configuration["diagnosticOnly"])
                self.assertFalse(configuration["applied"]["calibration"])
                self.assertIsNone(configuration["applied"]["calibrationVersion"])
                self.assertFalse(output["flags"]["calibrationApplied"])
                self.assertIsNone(output["flags"]["calibrationVersion"])
                self.assertEqual(len(output["boxScoreDraws"]), len(model.COUNTS))
                self.assertEqual(len(output["minutesDraws"]), 16)
                self.assertEqual(
                    replay.rescore_provider_output(output, context["weights"]),
                    output["scoreDraws"])
                self.assertEqual(
                    output["provenance"]["requestedScoringVersion"],
                    context["scoringVersion"])

                # Official Out/Doubtful external zero override only.
                out_case = _production_case(
                    context, case_id="case-out",
                    coverage={"statusOverride": True},
                    knownStatus={"reported": True, "category": "out",
                                 "override": True,
                                 "publishedAt": "2026-12-10T08:00:00+00:00"})
                out_output = provider.predict(
                    out_case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                self.assertEqual(out_output["forecastBasis"],
                                 "official_status_zero")
                self.assertEqual(out_output["scoreDraws"], [0.0] * 16)
                self.assertIsNone(out_output["boxScoreDraws"])
                self.assertIsNone(out_output["minutesDraws"])
                self.assertTrue(out_output["externalZeroOverride"])
                self.assertFalse(out_output["coverage"]["rescoringAvailable"])
                self.assertEqual(out_output["lineDrawCount"], 0)
                replay.validate_provider_output(
                    out_output, out_case, provider=provider,
                    expected_draw_count=16, expected_seed=1234,
                    scoring_weights=context["weights"])

                # A non-official status is never coerced into a zero override.
                questionable_case = _production_case(
                    context, case_id="case-questionable",
                    coverage={"statusOverride": True},
                    knownStatus={"reported": True, "category": "questionable",
                                 "override": False})
                questionable = provider.predict(
                    questionable_case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                self.assertNotEqual(questionable["forecastBasis"],
                                    "official_status_zero")
                self.assertFalse(questionable["externalZeroOverride"])
                self.assertIsNotNone(questionable["boxScoreDraws"])

                export = replay.build_comparator_export(
                    [case, out_case], provider,
                    scoring_weights=context["weights"], draw_count=16)
                self.assertTrue(replay.validate_comparator_export(export)["valid"])
                self.assertEqual(export["coverage"]["byStatus"],
                                 {"usable": 2})
                self.assertEqual(
                    export["coverage"]["nonAuthoritativeUncalibratedDiagnosticCases"],
                    2)
                self.assertEqual(export["coverage"]["externalZeroOverrideCases"], 1)
                self.assertEqual(export["entries"]["case-out"]["scoreDraws"],
                                 [0.0] * 16)
                self.assertEqual(
                    export["entries"]["case-1"]["configuration"]["classification"],
                    "non_authoritative_uncalibrated_diagnostic")
                gate = replay.comparator_gate_status(export)
                self.assertFalse(gate["pass"])
                self.assertIn("INSUFFICIENT_PRODUCTION_EQUIVALENT_CASES",
                              gate["reasons"])
                self.assertIn("NO_VERIFIED_PRODUCTION_COMPARATOR",
                              gate["reasons"])
                self.assertIn("PRODUCTION_PROVIDER_WITHOUT_ELIGIBLE_REFERENCE",
                              gate["reasons"])
                self.assertEqual(gate["eligibleCaseCount"], 0)
                self.assertEqual(gate["nonAuthoritativeUncalibratedDiagnosticCases"],
                                 2)
                with self.assertRaises(replay.ComparatorGateError):
                    replay.assert_comparator_gate(export)
            finally:
                db.close()

    def test_legacy_calibration_is_historical_reference_and_gate_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, context = _synthetic_production_db(Path(tmp) / "legacy.db")
            try:
                version = context["scoringVersion"]
                legacy_payload = {
                    "cdf": [i / 20.0 for i in range(21)],
                    "calibrated": True, "matchupEnabled": False,
                    "historicalWeight": 0.2, "countStats": [],
                    "boxScoreCountStats": [], "through": "2026-12-05",
                    "fitCutoff": "2026-12-05",
                    "availableAt": "2026-12-06T00:00:00+00:00",
                    "modelVersion": "quarter-role-closing-5",
                    "scoringVersion": version,
                }
                db.execute("INSERT OR REPLACE INTO inputs VALUES (?,?)",
                           (f"validation:{version}:quarter-role-closing-5",
                            pack(legacy_payload)))
                db.commit()
                index = replay.EvidenceIndex(db)
                provider = replay.ReleasedProductionComparatorProvider(index)
                case = _production_case(context)
                output = provider.predict(
                    case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                replay.validate_provider_output(
                    output, case, provider=provider, expected_draw_count=16,
                    expected_seed=1234, scoring_weights=context["weights"])
                configuration = output["configuration"]
                self.assertEqual(configuration["classification"],
                                 "historically_reconstructable_reference")
                self.assertTrue(configuration["productionEquivalent"])
                self.assertTrue(configuration["historicalReference"])
                self.assertFalse(configuration["verifiedProduction"])
                self.assertIn("HISTORICAL_RECONSTRUCTABLE_REFERENCE",
                              configuration["reasons"])
                labels = configuration["approximationLabels"]
                self.assertIn("HISTORICAL_RELEASED_ARTIFACT_REFERENCE", labels)
                self.assertIn(
                    "HISTORICAL_ARTIFACT_MODEL_VERSION_MISMATCH:quarter-role-closing-5",
                    labels)
                self.assertIn("LEGACY_UNVERSIONED_ARTIFACT", labels)
                self.assertTrue(configuration["applied"]["calibration"])
                self.assertTrue(output["flags"]["calibrationApplied"])
                self.assertIsNotNone(output["flags"]["calibrationVersion"])
                self.assertEqual(
                    replay.rescore_provider_output(output, context["weights"]),
                    output["scoreDraws"])

                export = replay.build_comparator_export(
                    [case], provider, scoring_weights=context["weights"],
                    draw_count=16)
                self.assertTrue(replay.validate_comparator_export(export)["valid"])
                self.assertEqual(
                    export["coverage"]["historicallyReconstructableReferenceCases"],
                    1)
                self.assertEqual(export["coverage"]["verifiedProductionReferenceCases"],
                                 0)
                gate = replay.comparator_gate_status(export)
                self.assertTrue(gate["pass"])
                self.assertEqual(gate["eligibleCaseIds"], ["case-1"])
                self.assertEqual(gate["reasons"], [])
                no_historical = replay.comparator_gate_status(
                    export, allow_historical_reference=False)
                self.assertFalse(no_historical["pass"])
                self.assertIn("NO_VERIFIED_PRODUCTION_COMPARATOR",
                              no_historical["reasons"])
                too_many = replay.comparator_gate_status(
                    export, min_eligible_cases=2)
                self.assertFalse(too_many["pass"])
                self.assertIn("INSUFFICIENT_PRODUCTION_EQUIVALENT_CASES",
                              too_many["reasons"])
                with self.assertRaises(replay.ComparatorGateError):
                    replay.assert_comparator_gate(
                        export, allow_historical_reference=False)
            finally:
                db.close()

    def test_strict_callable_evidence_is_verified_production_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            db, context = _synthetic_production_db(Path(tmp) / "strict.db")
            try:
                weights = context["weights"]
                origin = context["origin"]
                version = context["scoringVersion"]
                index = replay.EvidenceIndex(db)
                evidence = index.evidence(
                    origin, target_date="2026-12-11", policy="strict",
                    scoring_weights=weights,
                    scoring_provenance="strict_snapshot_test",
                    model_version=VERSION, scoring_version_value=version,
                    calibration_mode="artifact_then_uncalibrated",
                    include_team=True, include_role_events=True,
                    include_injuries=True, include_opportunity=False,
                    include_schedule=False, league="L", season="2026")
                replay.attach_production_models(index, evidence, fit_models=True)
                strict = copy.deepcopy(evidence)
                strict["calibration"] = {
                    "cdf": [i / 20.0 for i in range(21)],
                    "calibrated": True, "matchupEnabled": False,
                    "historicalWeight": 0.2, "countStats": [],
                    "boxScoreCountStats": [], "through": "2026-12-05",
                    "modelVersion": VERSION, "scoringVersion": version,
                    "_artifact": {
                        "key": "artifact:calibration:test",
                        "fitCutoff": "2026-12-05",
                        "availableAt": "2026-12-06T00:00:00+00:00",
                        "legacy": False, "strictProspective": True,
                        "approximationLabels": [],
                        "source": "archived_artifact",
                    },
                }
                strict["calibrationSelection"] = {
                    "available": True,
                    "key": "artifact:calibration:test",
                    "fitCutoff": "2026-12-05",
                    "availableAt": "2026-12-06T00:00:00+00:00",
                    "legacy": False, "strictProspective": True,
                    "approximationLabels": [],
                    "payload": strict["calibration"],
                }
                strict["approximations"] = []
                strict["unavailable"] = []
                strict["ablations"] = []
                strict["strictProspective"] = True
                for item in strict["modelProvenance"].values():
                    if isinstance(item, dict):
                        item.update({
                            "fitMode": "archived_artifact",
                            "strictProspective": True,
                            "legacy": False,
                            "approximationLabels": [],
                        })
                provider = replay.ReleasedProductionComparatorProvider(
                    lambda case: copy.deepcopy(strict))
                case = _production_case(context)
                output = provider.predict(
                    case, draw_count=16, seed=1234, scoring_weights=weights)
                replay.validate_provider_output(
                    output, case, provider=provider, expected_draw_count=16,
                    expected_seed=1234, scoring_weights=weights)
                configuration = output["configuration"]
                self.assertEqual(configuration["classification"],
                                 "verified_production_reference")
                self.assertTrue(configuration["verifiedProduction"])
                self.assertTrue(configuration["productionEquivalent"])
                self.assertFalse(configuration["historicalReference"])
                self.assertIn("STRICT_ELIGIBLE_RELEASED_CONFIGURATION",
                              configuration["reasons"])
                self.assertTrue(configuration["applied"]["calibration"])
                self.assertEqual(configuration["applied"]["calibrationVersion"],
                                 "artifact:calibration:test")
                self.assertTrue(output["flags"]["calibrationApplied"])
                self.assertIsNotNone(output["flags"]["calibrationVersion"])
                export = replay.build_comparator_export(
                    [case], provider, scoring_weights=weights, draw_count=16)
                self.assertTrue(replay.validate_comparator_export(export)["valid"])
                self.assertEqual(
                    export["coverage"]["verifiedProductionReferenceCases"], 1)
                self.assertEqual(export["coverage"]["productionEquivalentCases"], 1)
                self.assertTrue(export["coverage"]["productionComparatorAvailable"])
                gate = replay.comparator_gate_status(export)
                self.assertTrue(gate["pass"])
                self.assertEqual(gate["eligibleCaseCount"], 1)
                self.assertEqual(
                    gate["verifiedProductionReferenceCases"], 1)
                self.assertEqual(export["entries"]["case-1"][
                    "configuration"]["classification"],
                    "verified_production_reference")
            finally:
                db.close()

    def test_production_provider_path_read_only_source_and_explicit_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prod.db"
            db, context = _synthetic_production_db(path)
            db.close()
            provider = replay.ReleasedProductionComparatorProvider(
                path, scoring_mode="explicit")
            try:
                interface = replay.validate_provider_interface(provider)
                self.assertTrue(interface["valid"])
                manifest = provider.source_fit_manifest()
                self.assertEqual(manifest["sourceKind"], "sqlite_read_only")
                self.assertEqual(manifest["scoringMode"], "explicit")
                case = _production_case(context)
                output = provider.predict(
                    case, draw_count=16, seed=1234,
                    scoring_weights=context["weights"])
                self.assertEqual(output["provenance"]["requestedScoringVersion"],
                                 context["scoringVersion"])
                self.assertEqual(output["provenance"][
                    "requestedScoringVersionMatched"], True)
                self.assertEqual(output["configuration"]["available"]["scoringSource"],
                                 "provider_explicit_scoring_weights")
            finally:
                provider.close()


class MLReplayIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = mf.load_fixture_package(FEATURE_FIXTURE_PATH)
        cls.dataset = mf.build_fixture_dataset(
            cls.package, "fixture_primary", origins_per_outcome=1)
        cls.fixture = _fixture()
        cls.provider = replay.FixtureReleasedComparatorProvider(FIXTURE_PATH)

    def test_fixture_provider_in_replay_is_labelled_and_gate_fails(self):
        result = mr.run_replay(
            make_candidate("direct"), cases=self.dataset["cases"],
            outcomes=self.dataset["outcomes"], draw_count=8,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            evaluation_split="fixture_validation",
            training_split="fixture_training", fit=False,
            baseline_predictor=self.provider, bootstrap_replicates=20,
            include_case_lists=True)
        identity = result["baselineIdentity"]
        self.assertEqual(identity["kind"], "fixture_released_comparator_stub")
        self.assertEqual(identity["providerKind"], "fixture_stub")
        self.assertFalse(identity["authoritative"])
        self.assertFalse(identity["productionEquivalent"])
        self.assertFalse(identity["verifiedProductionComparator"])
        self.assertTrue(identity["diagnosticOnly"])
        self.assertEqual(result["baselineComparison"]["commonScoredCases"], 4)
        self.assertEqual(result["baselineComparison"]["baselineKind"],
                         "fixture_released_comparator_stub")
        self.assertFalse(result["baselineComparison"]["productionComparator"])
        coverage = result["baselineCoverage"]
        self.assertEqual(coverage["byStatus"], {"usable": 4})
        self.assertEqual(coverage["overrideScoredCases"], 1)
        self.assertEqual(coverage["providerCaseCounts"], {"fixture_stub": 3})
        self.assertEqual(coverage["fixtureStubScoredCases"], 3)
        self.assertEqual(
            coverage["byConfigurationClass"],
            {"fixture_released_comparator_stub": 1,
             "fixture_stub_non_production": 3})
        self.assertEqual(coverage["rescoringAvailableScoredCases"], 3)
        self.assertEqual(coverage["rescoredWithMinutesScoredCases"], 3)
        gate = result["baselineGate"]
        self.assertFalse(gate["pass"])
        self.assertIn("FIXTURE_STUB_PROVIDER_IS_NOT_PRODUCTION_COMPARATOR",
                      gate["reasons"])
        self.assertIn("INSUFFICIENT_PRODUCTION_EQUIVALENT_SCORED_CASES",
                      gate["reasons"])

        with self.assertRaises(replay.ComparatorGateError) as caught:
            mr.run_replay(
                make_candidate("direct"), cases=self.dataset["cases"],
                outcomes=self.dataset["outcomes"], draw_count=8,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                evaluation_split="fixture_validation",
                training_split="fixture_training", fit=False,
                baseline_predictor=self.provider, bootstrap_replicates=20,
                require_production_comparator=True)
        self.assertIn("FIXTURE_STUB_PROVIDER_IS_NOT_PRODUCTION_COMPARATOR",
                      caught.exception.reasons)
        self.assertIn("baselineCoverage", caught.exception.coverage)
        self.assertEqual(caught.exception.coverage["baselineIdentity"]["kind"],
                         "fixture_released_comparator_stub")

    def test_default_recent_scores_baseline_is_diagnostic_only(self):
        result = mr.run_replay(
            make_candidate("direct"), cases=self.dataset["cases"],
            outcomes=self.dataset["outcomes"], draw_count=8,
            scoring_weights=dict(mr.PRIMARY_WEIGHTS),
            evaluation_split="fixture_validation",
            training_split="fixture_training", fit=False,
            bootstrap_replicates=20)
        identity = result["baselineIdentity"]
        self.assertEqual(identity["kind"], mr.EMPIRICAL_BASELINE_KIND)
        self.assertTrue(identity["empiricalRecentScoresBaseline"])
        self.assertTrue(identity["diagnosticOnly"])
        self.assertFalse(identity["productionEquivalent"])
        self.assertFalse(identity["authoritative"])
        self.assertFalse(identity["verifiedProductionComparator"])
        self.assertEqual(result["baselineComparison"]["baselineKind"],
                         mr.EMPIRICAL_BASELINE_KIND)
        self.assertEqual(result["baselineComparison"]["commonScoredCases"], 3)
        self.assertFalse(result["baselineComparison"]["productionComparator"])
        self.assertEqual(result["caseCounts"]["baselineUnavailableScoredCases"], 1)
        coverage = result["baselineCoverage"]
        self.assertEqual(
            coverage["empiricalRecentScoresDiagnosticScoredCases"], 2)
        self.assertEqual(coverage["byStatus"], {"fallback": 2, "usable": 1})
        self.assertEqual(coverage["byConfigurationClass"],
                         {mr.EMPIRICAL_BASELINE_KIND: 3})
        self.assertEqual(coverage["overrideScoredCases"], 1)
        gate = result["baselineGate"]
        self.assertFalse(gate["pass"])
        self.assertIn("EMPIRICAL_RECENT_SCORES_BASELINE_IS_DIAGNOSTIC_ONLY",
                      gate["reasons"])
        self.assertIn("INSUFFICIENT_PRODUCTION_EQUIVALENT_SCORED_CASES",
                      gate["reasons"])
        with self.assertRaises(replay.ComparatorGateError):
            mr.run_replay(
                make_candidate("direct"), cases=self.dataset["cases"],
                outcomes=self.dataset["outcomes"], draw_count=8,
                scoring_weights=dict(mr.PRIMARY_WEIGHTS),
                evaluation_split="fixture_validation",
                training_split="fixture_training", fit=False,
                bootstrap_replicates=20,
                require_production_comparator=True)

    def test_baseline_rescoring_includes_minutes_and_rejects_score_only_mismatch(self):
        template = None
        for case in _fixture_cases(self.fixture):
            if case["caseId"] in self.fixture["scenarioCoverage"]["completeLines"]:
                template = case
                break
        self.assertIsNotNone(template)
        weights = {
            **self.fixture["defaultScoringWeights"],
            "min": 0.25,
        }
        baseline = mr._baseline_predict(
            self.provider, template, 8, int(template["seed"]), weights)
        self.assertTrue(baseline["rescoringAvailable"])
        self.assertTrue(baseline["rescoredWithMinutes"])
        expected = replay.rescore_provider_output(
            self.provider.predict(
                template, draw_count=8, seed=int(template["seed"]),
                scoring_weights=weights),
            weights)
        self.assertEqual(list(baseline["scoreDraws"]), expected)
        no_minutes = {key: value for key, value in weights.items()
                      if key != "min"}
        without_minutes = replay.rescore_provider_output(
            self.provider.predict(
                template, draw_count=8, seed=int(template["seed"]),
                scoring_weights=no_minutes),
            no_minutes)
        self.assertNotEqual(list(baseline["scoreDraws"]), without_minutes)

        score_only = replay.provider_output_from_fixture_record(
            template, box_score_draws=None, minutes_draws=None,
            score_draws=[10.0] * 8, scoring_weights=no_minutes)
        score_only["scoringVersion"] = scoring_version(weights)
        score_only["configuration"]["classification"] = "fixture_stub_non_production"
        score_only["seed"] = int(template["seed"])
        score_only["drawCount"] = 8
        score_only["scenarioIds"] = [f"x::{i}" for i in range(8)]
        score_only["coverage"] = {"status": "usable"}
        score_only["boxScoreDraws"] = None
        score_only["minutesDraws"] = None
        with self.assertRaises(ValueError):
            mr._baseline_predict(
                lambda case, **kwargs: score_only, template, 8,
                int(template["seed"]), no_minutes)

    def test_fixture_alternate_weights_provider_enters_replay_scoring(self):
        alternate = dict(mr.ALTERNATE_WEIGHTS)
        result = mr.run_replay(
            make_candidate("direct"), cases=self.dataset["cases"],
            outcomes=self.dataset["outcomes"], draw_count=8,
            scoring_weights=alternate,
            evaluation_split="fixture_validation",
            training_split="fixture_training", fit=False,
            baseline_predictor=self.provider, bootstrap_replicates=20)
        self.assertEqual(result["scoringVersion"],
                         model.scoring_version(alternate))
        self.assertEqual(result["scoringWeights"], alternate)
        self.assertEqual(result["baselineComparison"]["commonScoredCases"], 4)
        self.assertEqual(result["baselineCoverage"]["byStatus"],
                         {"usable": 4})
        self.assertEqual(result["baselineCoverage"]["overrideScoredCases"], 1)
        self.assertFalse(result["baselineGate"]["pass"])


if __name__ == "__main__":
    unittest.main()
