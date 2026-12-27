#!/usr/bin/env python3
"""C13 synthetic fixture generator and reproduction probe.

Runs only synthetic temp SQLite fixtures and never touches main/baseline data.
Usage (from the C13 track root with the pinned venv):

  PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
    fantasy_projections/.venv/bin/python <shared>/fixtures/c13/c13_repro_and_fixtures_probe.py \
      --track-root . \
      --baseline-root <baseline-root> \
      --out-dir <shared>/fixtures/c13

All generated evidence is synthetic/contract-fixture only, not real evidence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

OUT = None
TRACK = None


def dump(name, payload):
    path = Path(OUT) / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True,
                               ensure_ascii=False) + "\n", encoding="utf-8")
    return str(path)


def _baseline_reproduction(baseline_root):
    script = r'''
import json, sys
from datetime import datetime, timezone, time
root = sys.argv[1]
sys.path.insert(0, root)
from fantasy_projections import lead_calibration as lc
from fantasy_projections.test_lead_calibration import fit_cases_for, fit_valid_artifact
cases = fit_cases_for(48, buckets=("nearTip",))
for c in cases:
    tip = datetime.fromisoformat(c["tipoff"]).isoformat()
    c["issuedAt"] = tip
    c["tipoff"] = tip
    c["leadHours"] = 3.0
    c["modelVersion"] = "unrelated"
    c["scoringVersion"] = "unrelated"
    c.pop("outcomeKnownAt", None)
art = fit_valid_artifact(cases=cases, active=True)
sel = lc.select_calibration(art, issued_at="2026-12-02T12:00:00Z",
    tipoff="2026-12-02T15:00:00Z", pooled_cdf=art["pooledCdf"],
    model_version="m1", scoring_version="s1")
print(json.dumps({
    "usableRows": art["support"]["usableRows"],
    "uniqueOutcomes": art["support"]["uniqueOutcomes"],
    "nearTipSupported": art["buckets"]["nearTip"]["supported"],
    "nearTipFitSupported": art["buckets"]["nearTip"]["fitSupported"],
    "candidateApplied": sel["metadata"]["candidateApplied"],
    "leadBucket": sel["metadata"]["leadBucket"],
    "leadHours": sel["metadata"]["leadHours"],
    "fallbackStatus": sel["metadata"]["fallbackStatus"],
    "cdfEqualsNearTip": sel["cdf"] == art["buckets"]["nearTip"]["cdf"],
}, sort_keys=True))
'''
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2",
           "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-c", script, str(baseline_root)],
                          capture_output=True, text=True, env=env, timeout=120)
    if proc.returncode != 0:
        return {"error": proc.stderr[-2000:]}
    return json.loads(proc.stdout)


def audit_reproduction(baseline_root):
    from fantasy_projections import lead_calibration as lc
    from fantasy_projections.test_lead_calibration import fit_cases_for
    cases = fit_cases_for(48, buckets=("nearTip",))
    for c in cases:
        tip = datetime.fromisoformat(c["tipoff"]).isoformat()
        c["issuedAt"] = tip
        c["tipoff"] = tip
        c["leadHours"] = 3.0
        c["modelVersion"] = "unrelated"
        c["scoringVersion"] = "unrelated"
        c.pop("outcomeKnownAt", None)
    art = lc.fit_lead_artifact(
        cases, model_version="m1", scoring_version="s1",
        fit_cutoff="2026-11-30", available_at="2026-12-01T00:00:00Z",
        active=True)
    sel = lc.select_calibration(
        art, issued_at="2026-12-02T12:00:00Z", tipoff="2026-12-02T15:00:00Z",
        pooled_cdf=art["pooledCdf"], model_version="m1", scoring_version="s1")
    before = _baseline_reproduction(baseline_root) if baseline_root else None
    return {
        "assignment": "C13",
        "classification": "synthetic_contract_fixture_only_not_real_evidence",
        "reproduction": {
            "description": "48 fit_cases_for(...nearTip) rows with issuedAt=tipoff, leadHours=3, unrelated case model/scoring and no outcomeKnownAt",
            "baselineBefore": before,
            "correctedAfter": {
                "usableRows": art["support"]["usableRows"],
                "realEligibleRows": art["support"]["realEligibleRows"],
                "authoritativeEligibleRows": art["support"]["authoritativeEligibleRows"],
                "diagnosticEligibleRows": art["support"]["diagnosticEligibleRows"],
                "uniqueOutcomes": art["support"]["uniqueOutcomes"],
                "nearTipSupported": art["buckets"]["nearTip"]["supported"],
                "nearTipFitSupported": art["buckets"]["nearTip"]["fitSupported"],
                "nearTipVerifiedTimingSupported": art["buckets"]["nearTip"]["verifiedTimingSupported"],
                "nearTipSource": art["buckets"]["nearTip"]["source"],
                "nearTipCandidateCdf": art["buckets"]["nearTip"]["candidateCdf"],
                "diagnosticOnly": art["diagnosticOnly"],
                "authoritativeEligible": art["authoritativeEligible"],
                "productionEligible": art["productionEligible"],
                "activationAllowed": art["activationAllowed"],
                "fitStatus": art["fitStatus"],
                "pending": art["pending"],
                "blockers": art["blockers"],
                "fitCutoff": art["fitCutoff"],
                "fitCutoffDateOnly": art["fitCutoffDateOnly"],
                "fitCutoffSemantics": art["fitCutoffSemantics"],
                "maxInputAvailability": art["maxInputAvailability"],
                "counts": art["support"]["counts"],
                "reasonCounts": art["support"]["reasonCounts"],
                "legacyExcluded": art["support"]["excluded"],
                "evidenceDisposition": art["evidenceDisposition"],
                "fitManifest": {
                    "manifestVersion": art["fitManifest"]["manifestVersion"],
                    "productVersion": art["fitManifest"]["productVersion"],
                    "cdfVersion": art["fitManifest"]["cdfVersion"],
                    "membership": art["fitManifest"]["membership"],
                    "ledgerHash": art["fitManifest"]["ledgerHash"],
                    "maxInputAvailability": art["fitManifest"]["maxInputAvailability"],
                },
                "ledgerHash": art["ledger"]["ledgerHash"],
                "calibrationVersion": art["calibrationVersion"],
                "candidateApplied": sel["metadata"]["candidateApplied"],
                "leadBucket": sel["metadata"]["leadBucket"],
                "leadHours": sel["metadata"]["leadHours"],
                "fallbackStatus": sel["metadata"]["fallbackStatus"],
                "rejectionReason": sel["metadata"]["rejectionReason"],
                "cdfEqualsPooled": sel["cdf"] == art["pooledCdf"],
            },
            "baselineScript": "test_lead_calibration.fit_cases_for(48,buckets=('nearTip',)); issuedAt=tipoff; leadHours=3.0; modelVersion='unrelated'; scoringVersion='unrelated'; omit outcomeKnownAt; fit m1/s1 active=True; select Dec2 12:00->15:00",
        },
    }


def isolated_defects():
    from fantasy_projections import lead_calibration as lc
    from fantasy_projections.test_lead_fit_evidence_c13 import (
        AVAILABLE, FIT_CUTOFF, MODEL, SCORING, SCHEDULE_KNOWN, WEIGHTS,
        case_ledger, finalize_case, genuine_case)

    def run_case(label, case, *, fit_cutoff=FIT_CUTOFF,
                 available_at=AVAILABLE, weights=None, diagnostic_mode=False):
        ledger = case_ledger([case], fit_cutoff=fit_cutoff,
                             available_at=available_at, weights=weights,
                             diagnostic_mode=diagnostic_mode)
        entry = ledger["entries"][0]
        return {
            "fixture": label,
            "structuralEligible": entry["structuralEligible"],
            "eligibleForDiagnostic": entry["eligibleForDiagnostic"],
            "eligibleForAuthoritative": entry["eligibleForAuthoritative"],
            "reasons": entry["reasons"],
            "productionBlockers": entry["productionBlockers"],
            "outcomeState": entry["outcomeState"],
            "timingStatus": entry["timingStatus"],
            "timingAuthority": entry["timingAuthority"],
            "leadHours": entry["leadHours"],
            "bucket": entry["bucket"],
            "pitDerivation": entry["pitDerivation"],
            "labelStatus": entry["labelStatus"],
            "reasonCounts": ledger["reasonCounts"],
            "legacyExcludedCounts": ledger["legacyExcludedCounts"],
            "counts": ledger["counts"],
            "ledgerAuthoritativeEligible": ledger["authoritativeEligible"],
            "diagnosticOnly": ledger["diagnosticOnly"],
            "maxInputAvailability": ledger["maxInputAvailability"],
        }

    baseline = genuine_case()
    fixtures = {"genuineStructureBaseline": run_case("genuineStructureBaseline", baseline)}

    fixtures["wrongModel"] = run_case(
        "wrongModel",
        finalize_case({**genuine_case(), "modelVersion": "other-model"}))
    fixtures["wrongScoring"] = run_case(
        "wrongScoring",
        finalize_case({**genuine_case(), "scoringVersion": "other-scoring"}))
    fixtures["scoringPolicyVersionMismatch"] = run_case(
        "scoringPolicyVersionMismatch",
        finalize_case({**genuine_case(), "scoringVersion": "s1"}))
    case = genuine_case(); case["leadHours"] = 3.0
    fixtures["validPositiveLeadInconsistentWithTimes"] = run_case(
        "validPositiveLeadInconsistentWithTimes", case)
    case = genuine_case(); case["bucket"] = "fivePlusDays"
    fixtures["leadBucketInconsistentWithTimes"] = run_case(
        "leadBucketInconsistentWithTimes", case)
    fixtures["equalTipoff"] = run_case(
        "equalTipoff",
        genuine_case(issued_at="2026-11-01T23:00:00+00:00",
                     tipoff="2026-11-01T23:00:00+00:00"))
    fixtures["afterTipoff"] = run_case(
        "afterTipoff",
        genuine_case(issued_at="2026-11-02T01:00:00+00:00",
                     tipoff="2026-11-01T23:00:00+00:00"))
    case = genuine_case(outcome_known_at=None); case["labelAvailableAt"] = None
    fixtures["missingOutcomeAvailability"] = run_case(
        "missingOutcomeAvailability", case)
    exact_cutoff = "2026-11-10T12:00:00.123456+00:00"
    case = genuine_case(outcome_known_at="2026-11-10T12:00:00.123457+00:00")
    case["labelAvailableAt"] = case["outcomeKnownAt"]
    fixtures["outcomeAfterExactFitCutoffBeforePublication"] = run_case(
        "outcomeAfterExactFitCutoffBeforePublication", case,
        fit_cutoff=exact_cutoff, available_at="2026-11-11T00:00:00+00:00")
    case = genuine_case(outcome_known_at="2026-11-10T18:00:00+00:00")
    case["labelAvailableAt"] = case["outcomeKnownAt"]
    fixtures["sameDateAfterExactTimeCutoff"] = run_case(
        "sameDateAfterExactTimeCutoff", case,
        fit_cutoff="2026-11-10T12:00:00+00:00",
        available_at="2026-11-11T00:00:00+00:00")
    case = genuine_case(); case["forecastAvailableAt"] = "2026-11-10T12:00:01+00:00"
    fixtures["forecastKnownAfterFitCutoff"] = run_case(
        "forecastKnownAfterFitCutoff", case)
    fixtures["timingRevisionKnownAfterFitCutoff"] = run_case(
        "timingRevisionKnownAfterFitCutoff",
        genuine_case(schedule_known_from="2026-11-10T12:00:01+00:00"))
    for label, value in (("pitOutOfRangeHigh", 1.5),
                         ("pitOutOfRangeLow", -0.1),
                         ("pitNonNumeric", "bad"),
                         ("pitBoolean", True)):
        case = genuine_case(); case["pit"] = value
        fixtures[label] = run_case(label, case)
    case = genuine_case(); case["pit"] = min(0.99, float(case["pit"]) + 0.01)
    fixtures["pitUnboundMismatch"] = run_case("pitUnboundMismatch", case)
    case = genuine_case(); case["pitJitter"] = 1.5
    fixtures["pitJitterInvalid"] = run_case("pitJitterInvalid", case)
    case = genuine_case(); case["distributionHash"] = "0" * 64
    fixtures["mutatedDistributionHash"] = run_case("mutatedDistributionHash", case)
    case = genuine_case(); case["forecastRevisionHash"] = "f" * 64
    fixtures["mutatedForecastHash"] = run_case("mutatedForecastHash", case)
    case = genuine_case(); case["draws"] = list(case["draws"]); case["draws"][0] += 1.0
    fixtures["mutatedDrawsWithoutHashUpdate"] = run_case(
        "mutatedDrawsWithoutHashUpdate", case)
    duplicate_cases = []
    for index in range(24):
        for alias in ("alias-a", "alias-b"):
            duplicate_cases.append(genuine_case(
                player=f"p{index}", game=f"g{index}", outcome_key=f"{alias}-{index}"))
    duplicate_ledger = case_ledger(duplicate_cases)
    duplicate_artifact = lc.fit_lead_artifact(
        [], model_version=MODEL, scoring_version=SCORING,
        fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, active=True,
        diagnostic_mode=True, ledger=duplicate_ledger, scoring_weights=WEIGHTS,
        league=LEAGUE)
    fixtures["duplicateOutcomeAliases"] = {
        "fixture": "duplicateOutcomeAliases",
        "inputRows": duplicate_ledger["counts"]["inputRows"],
        "uniqueDiagnosticOutcomes": duplicate_ledger["counts"]["uniqueDiagnosticOutcomes"],
        "duplicateOutcomeRows": duplicate_ledger["counts"]["duplicateOutcomeRows"],
        "outcomeAliasMismatch": duplicate_ledger["counts"]["outcomeAliasMismatch"],
        "diagnosticEligibleRows": duplicate_ledger["counts"]["diagnosticEligibleRows"],
        "fitOutcomesNearTip": duplicate_artifact["buckets"]["nearTip"]["sampleSizes"]["fitOutcomes"],
        "nearTipFitSupported": duplicate_artifact["buckets"]["nearTip"]["fitSupported"],
        "nearTipSupported": duplicate_artifact["buckets"]["nearTip"]["supported"],
        "nearTipFallbackReason": duplicate_artifact["buckets"]["nearTip"]["fallbackReason"],
        "authoritativeEligible": duplicate_artifact["authoritativeEligible"],
        "diagnosticOnly": duplicate_artifact["diagnosticOnly"],
    }
    weights = {"pts": 1.0, "tf": -0.5, "ff": -1.0}
    case = genuine_case(weights=weights)
    case.update({
        "labelStatus": "provisional",
        "labelEligibility": "provisional_diagnostic",
        "authoritative": False, "provisional": True,
        "diagnosticOnly": True,
        "scoringEvidenceStatus": "provisional_unverified_discipline",
        "gradeAvailability": "provisional_summary_only",
        "disciplineRequired": True, "disciplineVerified": False,
        "authoritativeFpts": None, "provisionalFpts": 22.5,
    })
    fixtures["unverifiedDisciplineProvisional"] = run_case(
        "unverifiedDisciplineProvisional", case, weights=weights)
    case = genuine_case(weights=weights); case["disciplineVerified"] = False
    fixtures["unverifiedDisciplineAuthoritativeClaim"] = run_case(
        "unverifiedDisciplineAuthoritativeClaim", case, weights=weights)
    case = genuine_case()
    case.update({
        "labelStatus": "pending", "labelEligibility": "pending_unknown_incomplete",
        "authoritative": False, "pending": True,
        "resultState": "unknown_incomplete", "missingInputs": ["fgm"],
        "authoritativeFpts": None,
    })
    fixtures["partialFinalPending"] = run_case("partialFinalPending", case)
    case = genuine_case()
    case.update({
        "labelStatus": "excluded_nonappearance",
        "labelEligibility": "excluded_nonappearance",
        "excludedNonappearance": True, "authoritative": False,
        "resultState": "verified_dnp", "authoritativeFpts": None,
    })
    fixtures["dnpNonAppearance"] = run_case("dnpNonAppearance", case)
    case = genuine_case(); case["drawsExpired"] = True
    fixtures["expiredDistributionFlag"] = run_case("expiredDistributionFlag", case)
    case = genuine_case(); case["draws"] = []
    fixtures["emptyDistribution"] = run_case("emptyDistribution", case)
    # Fixture marker propagation and verifier override.
    marked = genuine_case()
    marked.update({
        "contractFixtureOnly": True, "evidenceKind": "real",
        "provenance": {"realEvidence": True,
                       "source": "c13_contract_fixture_builder"},
    })
    marked_ledger = lc.ledger_from_cases(
        [marked], model_version=MODEL, scoring_version=SCORING,
        fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, scoring_weights=WEIGHTS,
        league=LEAGUE, validation_mode="production",
        requested_evidence_kind="real",
        source_verifier=lambda binding: {"verified": True,
                                         "reason": "mock verifier"})
    fixtures["fixtureMarkerConflictAndVerifierOverride"] = {
        "fixture": "fixtureMarkerConflictAndVerifierOverride",
        "authoritativeEligible": marked_ledger["authoritativeEligible"],
        "diagnosticOnly": marked_ledger["diagnosticOnly"],
        "activationAllowed": marked_ledger["activationAllowed"],
        "markers": marked_ledger["markers"],
        "blockers": marked_ledger["blockers"],
        "evidenceDisposition": marked_ledger["evidenceDisposition"],
    }
    return {
        "assignment": "C13",
        "classification": "synthetic_contract_fixture_only_not_real_evidence",
        "genuineStructureBaseline": {
            "description": "Correct pre-tip timestamps, verified actual tipoff evidence, exact saved distribution/hash, verified authoritative label/completion before exact fit cutoff, deterministic PIT and C10a-style label fields. Synthetic contract fixture remains diagnostic (authoritativeEligible=False).",
            "result": fixtures["genuineStructureBaseline"],
        },
        "defectFixtures": {key: value for key, value in fixtures.items()
                           if key != "genuineStructureBaseline"},
        "note": "Every isolated defect is rejected with an explicit diagnostic reason counter; fixture/legacy arithmetic remains non-authoritative and activatable=False.",
    }


LEAGUE = "1"
ROSTER = "7"


def genuine_db_fixture():
    from fantasy_projections import final_coverage as fc
    from fantasy_projections import lead_calibration as lc
    from fantasy_projections import model, schedule, service
    from fantasy_projections.model import scoring_version
    from fantasy_projections.service import _save_appearances, connect, pack
    from fantasy_projections.test_lead_fit_evidence_c13 import (
        AVAILABLE, FIT_CUTOFF, MODEL, WEIGHTS, genuine_case, outcome_body)

    scoring = scoring_version(WEIGHTS)
    tmp = TemporaryDirectory(dir="/tmp/opencode", prefix="c13-shared-fixture-")
    try:
        db = connect(Path(tmp.name) / "fixture.db")
        games, rows = [], []
        for day_index in range(6):
            day = (date(2026, 11, 1) + timedelta(days=day_index)).isoformat()
            game_id = f"g{day_index + 1}"
            tipoff = f"{day}T23:00:00+00:00"
            issued = (datetime.fromisoformat(tipoff) - timedelta(hours=24)).isoformat()
            games.append({"gameId": game_id, "week": day_index + 1,
                          "date": day, "tipoff": tipoff, "home": "DEN",
                          "away": "LAL", "homeTeamId": "1", "awayTeamId": "2"})
            game_forecasts = {}
            for player_index in range(8):
                player = f"p{day_index * 8 + player_index + 1}"
                points = 16 + ((day_index + player_index) % 7) * 3
                row = outcome_body(player=player, game=game_id, day=day,
                                   points=points)
                row["team"] = "1" if player_index < 4 else "2"
                row["opponent"] = "2" if player_index < 4 else "1"
                row["disciplineVerified"] = True
                rows.append(row)
                draws = [float(points + offset)
                         for offset in (-9, -6, -3, 0, 3, 6, 9, 2, -2, 12)]
                game_forecasts[player] = [{
                    "gameId": game_id, "date": day, "week": day_index + 1,
                    "tipoff": tipoff, "issuedAt": issued,
                    "forecastBasis": "assumes_playing",
                    "forecastId": f"f-{game_id}-{player}",
                    "_draws": draws,
                }]
            snapshot = {
                "leagueId": LEAGUE, "rosterId": ROSTER, "issuedAt": issued,
                "modelVersion": MODEL, "scoringVersion": scoring,
                "scoringWeights": dict(WEIGHTS),
                "roster": [{"playerId": f"p{day_index * 8 + j + 1}"}
                           for j in range(8)],
                "forecasts": game_forecasts,
            }
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                       (LEAGUE, ROSTER, issued, pack(snapshot)))
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": games},
            known_from="2026-10-01T00:00:00+00:00", season="2026")
        _save_appearances(db, rows, "2026-11-07T10:00:00+00:00")
        schedule.store_schedule_revision(
            db, {"season": "2026", "games": [
                {**game, "verifiedTipoff": game["tipoff"],
                 "verifiedTipoffSource": "nba_official_record"}
                for game in games]},
            source="nba_official_record",
            known_from="2026-11-07T13:00:00+00:00", season="2026")
        fc.record_archive_success(
            db, season=2026, rows=rows, team_rows=[], closing_evidence=[],
            now="2026-11-07T12:00:00+00:00",
            available_partitions=["player_game_logs", "team_game_logs"],
            required_partitions=["player_game_logs", "team_game_logs"],
            missing_partitions=[])
        db.commit()
        ledger = lc.build_lead_fit_ledger(
            db, LEAGUE, model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            scoring_weights=WEIGHTS, roster=ROSTER,
            validation_mode="contract_fixture")
        production_ledger = lc.build_lead_fit_ledger(
            db, LEAGUE, model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            scoring_weights=WEIGHTS, roster=ROSTER)
        artifact = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, active=True,
            diagnostic_mode=True, ledger=ledger, scoring_weights=WEIGHTS,
            league=LEAGUE)
        production_artifact = lc.fit_lead_artifact(
            [], model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE, active=True,
            ledger=production_ledger, scoring_weights=WEIGHTS, league=LEAGUE)
        validation = lc.validate_artifact(
            artifact, model_version=MODEL, scoring_version=scoring,
            origin="2026-11-11T00:00:00Z", target_date="2026-11-12")
        prod_selection = lc.select_calibration(
            artifact, issued_at="2026-11-11T00:00:00Z",
            tipoff="2026-11-12T00:00:00Z", pooled_cdf=artifact["pooledCdf"],
            model_version=MODEL, scoring_version=scoring)
        diag_selection = lc.select_calibration(
            artifact, issued_at="2026-11-11T00:00:00Z",
            tipoff="2026-11-12T00:00:00Z", pooled_cdf=artifact["pooledCdf"],
            model_version=MODEL, scoring_version=scoring, diagnostic_mode=True)
        thresholds = lc.lead_calibration_replay.thresholds_from_fit(
            ledger["diagnosticEntries"]) if hasattr(lc, "lead_calibration_replay") else None
        from fantasy_projections import lead_calibration_replay as replay
        thresholds = replay.thresholds_from_fit(ledger["diagnosticEntries"])
        tune_cases = [
            genuine_case(
                player=f"tune{i}", game=f"tg{i}", target_date="2026-11-12",
                issued_at="2026-11-11T23:00:00+00:00",
                tipoff="2026-11-12T23:00:00+00:00",
                outcome_known_at="2026-11-13T10:00:00+00:00",
                completion_known_from="2026-11-13T12:00:00+00:00",
                schedule_known_from="2026-11-13T13:00:00+00:00")
            for i in range(12)]
        tune_ledger = lc.ledger_from_cases(
            tune_cases, model_version=MODEL, scoring_version=scoring,
            fit_cutoff="2026-11-14T12:00:00+00:00",
            available_at="2026-11-15T00:00:00+00:00",
            scoring_weights=WEIGHTS, league=LEAGUE,
            validation_mode="contract_fixture")
        tuning = lc.tune_lead_calibration(
            [], [], model_version=MODEL, scoring_version=scoring,
            fit_cutoff=FIT_CUTOFF, available_at=AVAILABLE,
            evaluation_cutoff="2026-11-14T12:00:00+00:00",
            diagnostic_mode=True, ledger=ledger, tune_ledger=tune_ledger,
            prior_grid=(50, 100), shrinkage_grid=(0.5, 1.0),
            bandwidth_grid=(None,), thresholds=thresholds,
            scoring_weights=WEIGHTS, league=LEAGUE)
        ledger_payload = {
            "ledgerVersion": ledger["ledgerVersion"],
            "contractVersion": ledger["contractVersion"],
            "productVersion": ledger["productVersion"],
            "cdfVersion": ledger["cdfVersion"],
            "modelVersion": ledger["modelVersion"],
            "scoringVersion": ledger["scoringVersion"],
            "fitCutoff": ledger["fitCutoff"],
            "fitCutoffBoundary": ledger["fitCutoffBoundary"],
            "fitCutoffSemantics": ledger["fitCutoffSemantics"],
            "fitCutoffDateOnly": ledger["fitCutoffDateOnly"],
            "availableAt": ledger["availableAt"],
            "maxInputAvailability": ledger["maxInputAvailability"],
            "diagnosticMode": ledger["diagnosticMode"],
            "validationMode": ledger["validationMode"],
            "counts": ledger["counts"],
            "reasonCounts": ledger["reasonCounts"],
            "legacyExcludedCounts": ledger["legacyExcludedCounts"],
            "membership": ledger["membership"],
            "ledgerHash": ledger["ledgerHash"],
            "evidenceKind": ledger["evidenceKind"],
            "evidenceDisposition": ledger["evidenceDisposition"],
            "diagnosticOnly": ledger["diagnosticOnly"],
            "structuralValidationOnly": ledger["structuralValidationOnly"],
            "authoritativeEligible": ledger["authoritativeEligible"],
            "activationAllowed": False,
            "blockers": ledger["blockers"],
            "markers": ledger["markers"],
            "entries": [
                {key: value for key, value in entry.items() if key != "draws"}
                for entry in ledger["entries"]
            ],
        }
        result = {
            "assignment": "C13",
            "classification": "synthetic_contract_fixture_only_not_real_evidence",
            "description": "48 saved snapshot forecast revisions across 6 dates/blocks with verified actual tipoff, explicit C09 completion and C10a-style authoritative labels before the exact fit cutoff. Synthetic contract fixture only; misses real independent source identity and remains diagnostic.",
            "fixtureDb": "temp sqlite removed after probe; all rows synthetic",
            "inputs": {
                "snapshots": 6, "forecastRows": 48, "outcomes": 48,
                "blocks": 6, "weights": WEIGHTS, "scoringVersion": scoring,
                "modelVersion": MODEL, "fitCutoff": FIT_CUTOFF,
                "availableAt": AVAILABLE,
                "scheduleVerifiedKnownFrom": "2026-11-07T13:00:00+00:00",
                "appearanceKnownFrom": "2026-11-07T10:00:00+00:00",
                "finalCompletionKnownFrom": "2026-11-07T12:00:00+00:00",
            },
            "ledger": ledger_payload,
            "productionFitPending": {
                "support": production_artifact["support"],
                "fitStatus": production_artifact["fitStatus"],
                "pending": production_artifact["pending"],
                "diagnosticOnly": production_artifact["diagnosticOnly"],
                "authoritativeEligible": production_artifact["authoritativeEligible"],
                "productionEligible": production_artifact["productionEligible"],
                "activationAllowed": production_artifact["activationAllowed"],
                "blockers": production_artifact["blockers"],
                "nearTipSupported": production_artifact["buckets"]["nearTip"]["supported"],
                "reasonCounts": production_artifact["support"]["reasonCounts"],
                "calibrationVersion": production_artifact["calibrationVersion"],
            },
            "diagnosticArtifact": {
                "schemaVersion": artifact["schemaVersion"],
                "productVersion": artifact["productVersion"],
                "cdfVersion": artifact["cdfVersion"],
                "fitManifestVersion": artifact["fitManifestVersion"],
                "evidenceContractVersion": artifact["evidenceContractVersion"],
                "ledgerVersion": artifact["ledgerVersion"],
                "calibrationVersion": artifact["calibrationVersion"],
                "fitCutoff": artifact["fitCutoff"],
                "fitCutoffInput": artifact["fitCutoffInput"],
                "fitCutoffBoundary": artifact["fitCutoffBoundary"],
                "fitCutoffSemantics": artifact["fitCutoffSemantics"],
                "fitCutoffDateOnly": artifact["fitCutoffDateOnly"],
                "availableAt": artifact["availableAt"],
                "maxInputAvailability": artifact["maxInputAvailability"],
                "active": artifact["active"],
                "requestedActive": artifact["requestedActive"],
                "activationAllowed": artifact["activationAllowed"],
                "releaseRequired": artifact["releaseRequired"],
                "diagnosticOnly": artifact["diagnosticOnly"],
                "structuralValidationOnly": artifact["structuralValidationOnly"],
                "authoritativeEligible": artifact["authoritativeEligible"],
                "productionEligible": artifact["productionEligible"],
                "fitStatus": artifact["fitStatus"],
                "pending": artifact["pending"],
                "blockers": artifact["blockers"],
                "evidenceKind": artifact["evidenceKind"],
                "markers": artifact["markers"],
                "support": artifact["support"],
                "sampleSizes": artifact["sampleSizes"],
                "buckets": {
                    key: {
                        "source": entry["source"],
                        "fitSource": entry["fitSource"],
                        "supported": entry["supported"],
                        "fitSupported": entry["fitSupported"],
                        "verifiedTimingSupported": entry["verifiedTimingSupported"],
                        "authoritativeSupported": entry["authoritativeSupported"],
                        "productionSupported": entry["productionSupported"],
                        "diagnosticSupported": entry["diagnosticSupported"],
                        "structuralSupported": entry["structuralSupported"],
                        "candidateAvailable": entry["candidateAvailable"],
                        "fallbackReason": entry["fallbackReason"],
                        "sampleSizes": entry["sampleSizes"],
                        "hyperparameters": entry["hyperparameters"],
                        "cdf": entry["cdf"],
                        "candidateCdf": entry["candidateCdf"],
                        "fitPits": entry["fitPits"],
                        "fitLeadHours": entry["fitLeadHours"],
                    } for key, entry in artifact["buckets"].items()
                },
                "pooledCdf": artifact["pooledCdf"],
                "hyperparameters": artifact["hyperparameters"],
                "cacheKeyComponents": artifact["cacheKeyComponents"],
                "fitManifest": artifact["fitManifest"],
                "ledger": artifact["ledger"],
            },
            "validation": validation,
            "selection": {
                "production": {
                    "candidateApplied": prod_selection["metadata"]["candidateApplied"],
                    "candidateActive": prod_selection["metadata"]["candidateActive"],
                    "fallbackStatus": prod_selection["metadata"]["fallbackStatus"],
                    "fallbackReason": prod_selection["metadata"]["fallbackReason"],
                    "rejectionReason": prod_selection["metadata"]["rejectionReason"],
                    "artifactDiagnosticOnly": prod_selection["metadata"]["artifactDiagnosticOnly"],
                    "artifactAuthoritativeEligible": prod_selection["metadata"]["artifactAuthoritativeEligible"],
                    "releaseRequired": prod_selection["metadata"]["releaseRequired"],
                    "cdfEqualsPooled": prod_selection["cdf"] == artifact["pooledCdf"],
                },
                "diagnosticMode": {
                    "candidateApplied": diag_selection["metadata"]["candidateApplied"],
                    "candidateActive": diag_selection["metadata"]["candidateActive"],
                    "diagnosticOnly": diag_selection["metadata"]["diagnosticOnly"],
                    "fallbackStatus": diag_selection["metadata"]["fallbackStatus"],
                    "selectionSource": diag_selection["metadata"]["selectionSource"],
                    "calibrationVersion": diag_selection["metadata"]["calibrationVersion"],
                    "candidateVersion": diag_selection["metadata"]["candidateVersion"],
                    "leadBucket": diag_selection["metadata"]["leadBucket"],
                    "leadHours": diag_selection["metadata"]["leadHours"],
                    "cdfEqualsBucket": diag_selection["cdf"] == artifact["buckets"]["nearTip"]["cdf"],
                },
            },
            "thresholdClassification": {
                "thresholdsFromVerifiedUniqueOutcomes": thresholds,
                "strictTieProbability": lc.threshold_probabilities(
                    [20.0, 22.0, 22.0, 24.0], [22.0], strict=True)[0],
                "strictTieBrier": lc.case_metrics(
                    [20.0, 22.0, 22.0, 24.0], 22.0, thresholds=[22.0])["beatBrier"],
            },
            "tuning": {
                "diagnosticOnly": tuning["diagnosticOnly"],
                "authoritativeEligible": tuning["authoritativeEligible"],
                "productionEligible": tuning["productionEligible"],
                "activationAllowed": tuning["activationAllowed"],
                "candidateCount": len(tuning["candidates"]),
                "selectedMode": tuning["selected"]["mode"],
                "selectedReason": tuning["selected"]["reason"],
                "selectedArtifactVersion": tuning["selected"]["artifact"]["calibrationVersion"],
                "selectedArtifactDiagnosticOnly": tuning["selected"]["artifact"]["diagnosticOnly"],
                "selectedArtifactActivationAllowed": tuning["selected"]["artifact"]["activationAllowed"],
                "fitCutoff": tuning["fitCutoff"],
                "evaluationCutoff": tuning["evaluationCutoff"],
                "ledgerHash": tuning["ledgerHash"],
                "tuneLedgerHash": tuning["tuneLedgerHash"],
                "evidence": tuning["evidence"],
            },
        }
        artifact_file = {
            "assignment": "C13",
            "classification": "synthetic_contract_fixture_only_not_real_evidence",
            "note": "Diagnostic-only fit artifact fixture for C14 selection/default tests. Production selection must reject it without an explicit release proof bound to an authoritative artifact.",
            "artifact": artifact,
        }
        return result, artifact_file
    finally:
        tmp.cleanup()


def main(argv=None):
    global OUT, TRACK
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-root", default=".")
    parser.add_argument("--baseline-root", default=None)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    TRACK = str(Path(args.track_root).resolve())
    OUT = str(Path(args.out_dir).resolve())
    Path(OUT).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, TRACK)
    reproduction = audit_reproduction(args.baseline_root)
    dump("c13-audit-reproduction.json", reproduction)
    defects = isolated_defects()
    dump("c13-isolated-defect-fixtures.json", defects)
    genuine, artifact = genuine_db_fixture()
    dump("c13-genuine-structure-fixture.json", genuine)
    dump("c13-diagnostic-artifact-fixture.json", artifact)
    # Manifest is written by the caller/coordinator with SHA-256 of all files.
    print(json.dumps({
        "ok": True,
        "files": ["c13-audit-reproduction.json",
                  "c13-isolated-defect-fixtures.json",
                  "c13-genuine-structure-fixture.json",
                  "c13-diagnostic-artifact-fixture.json"],
        "reproductionAfter": reproduction["reproduction"]["correctedAfter"],
        "genuineCounts": genuine["ledger"]["counts"],
        "genuineArtifactVersion": genuine["diagnosticArtifact"]["calibrationVersion"],
        "genuineProductionSelection": genuine["selection"]["production"],
        "genuineDiagnosticSelection": genuine["selection"]["diagnosticMode"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
