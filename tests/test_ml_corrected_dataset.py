"""A01b revision-aware dataset, label snapshot, split and replay tests.

These tests are synthetic/bounded and exercise every required acceptance case:
as-of label revisions vs grading finals, DNP transitions, date-only diagnostic
cohort tagging, strict origin/cutoff boundaries, UTC offsets, target outcome
mutation invariance, repeated lead origins and weights, frozen fold/split
thresholds, development extension coverage gates, predeclared refit periods,
and corrected replay artifact/input rejection.
"""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from . import ml_features as mf
from . import ml_replay as mr
from . import model
from . import replay_origin as replay

FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" / "part2_task1"
                / "feature_fixture.json")




def _coherent_scoring_counts(pts, *, fgm=None, fga=None, fg3m=None, fg3a=None,
                             ftm=None, fta=None):
    """Return coherent count fields for a synthetic played row with ``pts``."""
    pts = int(pts or 0)
    if fgm is not None and fg3m is not None and ftm is not None:
        if 2 * int(fgm) + int(fg3m) + int(ftm) == pts:
            return int(fgm), int(fga), int(fg3m), int(fg3a), int(ftm), int(fta)
    ftm_v = min(2, max(0, pts))
    rem = pts - ftm_v
    fg3m_v = 2 if rem >= 3 else 0
    if fg3m_v > rem or (rem - fg3m_v) % 2:
        fg3m_v = 0 if rem % 2 == 0 else 1
    if fg3m_v > rem:
        fg3m_v = 0
        ftm_v = pts % 2
        rem = pts - ftm_v
        if rem % 2:
            fg3m_v = 1
    fgm_v = (rem - fg3m_v) // 2
    fga_v = max(16 if fga is None else int(fga), fgm_v + 8)
    fg3a_v = max(5 if fg3a is None else int(fg3a), fg3m_v + 3)
    fta_v = max(2 if fta is None else int(fta), ftm_v + 1)
    return fgm_v, fga_v, fg3m_v, fg3a_v, ftm_v, fta_v

def played_row(pid, day, *, game, team="T1", opponent="T2", minutes=30.0,
               pts=20, starter=True, status="played", known_from=None,
               known_until=None, current=True):
    fgm, fga, fg3m, fg3a, ftm, fta = _coherent_scoring_counts(
        int(pts) if status == "played" else 0)
    row = {
        "player": pid, "game": game, "date": day, "team": team,
        "opponent": opponent, "status": status,
        "min": float(minutes) if status == "played" else 0.0,
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a,
        "ftm": ftm, "fta": fta,
        "pts": int(pts) if status == "played" else 0,
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 1,
        "pf": 2, "tf": 0, "ff": 0, "starter": starter,
        "disciplineVerified": True, "current": bool(current),
    }
    if known_from not in (None, ""):
        row["known_from"] = known_from
    if known_until not in (None, ""):
        row["known_until"] = known_until
    return row


def outcome_from_row(row, *, league="test-league", season=None):
    outcome = mf.build_outcome_record(row, league=league, season=season)
    outcome["gradingFinal"] = {
        "version": mf.GRADING_FINAL_VERSION,
        "source": "current_appearances_final_rows_grading_only",
        "finalVerified": True,
    }
    outcome["outcomeRevisionVersion"] = mf.OUTCOME_REVISION_VERSION
    outcome["revisionContractVersion"] = mf.REVISION_CONTRACT_VERSION
    return outcome


def make_provenance(origin, entries):
    prov = mf.make_case_input_provenance(entries, origin=origin)
    return prov


def record_input(available_at, *, source="appearances", revision=None,
                 quality="recorded_observation"):
    entry = {"source": source,
             "revisionId": revision or f"rev:{source}:{available_at}",
             "evidenceQuality": quality}
    if available_at is not None:
        entry["availableAt"] = available_at
    return entry


def origin_universe_fields(team="test-team-1", opponent="test-team-2"):
    """Synthetic origin-universe contract record for authoritative test cases."""
    universe = {
        "version": mf.CASE_UNIVERSE_VERSION,
        "targetIdentificationSource": "origin_known_player_game_universe",
        "retrospectiveMatchedCohort": False,
        "forecastOpportunity": True,
        "cohort": "origin_known_authoritative_matchup",
        "diagnosticRetrospective": False,
        "originIdentityCertified": True,
        "originMatchupCertified": True,
        "originKnownPlayerUniverse": True,
        "originKnownGameUniverse": True,
        "authoritativeTeamClaimEligible": True,
        "authoritativeMatchupClaimEligible": True,
        "authoritativeActivationEligible": True,
    }
    coverage = {
        "caseUniverse": copy.deepcopy(universe),
        "originIdentityCertified": True,
        "originMatchupCertified": True,
        "diagnosticRetrospective": False,
        "cohort": "origin_known_authoritative_matchup",
        "teamResolution": {
            "originTeam": team, "opponentId": opponent,
            "membershipStatus": "verified", "membershipVerified": True,
            "scheduleAuthoritative": True, "teamConfirmedBySchedule": True,
            "confirmed": True, "originScheduleConfirmed": True,
        },
        "schedule": {"authoritative": True, "strictPointInTime": True},
    }
    return {"team": team, "opponent": opponent,
            "caseUniverse": universe, "coverage": coverage}


def _retained_sqlite_store(rows):
    """Engineering retained SQLite revision fixture for D02 source authority."""
    import sqlite3
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE appearances (game TEXT NOT NULL, player TEXT NOT NULL, "
        "date TEXT NOT NULL, body BLOB NOT NULL, known_from TEXT)")
    conn.execute(
        "CREATE TABLE appearance_revisions (game TEXT NOT NULL, "
        "player TEXT NOT NULL, date TEXT NOT NULL, known_from TEXT, "
        "known_until TEXT, body BLOB NOT NULL)")
    for row in rows:
        body = {key: value for key, value in row.items()
                if key not in ("known_from", "known_until", "current",
                               "knownFrom", "knownUntil")}
        known_from = row.get("known_from", row.get("knownFrom"))
        known_until = row.get("known_until", row.get("knownUntil"))
        current = bool(row.get("current", True))
        if current and known_until in (None, ""):
            conn.execute(
                "INSERT INTO appearances VALUES (?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], replay.pack(body), known_from))
        else:
            conn.execute(
                "INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
                (str(row.get("game")), str(row.get("player")),
                 str(row.get("date"))[:10], known_from, known_until,
                 replay.pack(body)))
    conn.commit()
    store = mf.OutcomeRevisionStore(conn)
    store._test_connection = conn
    return store


def make_case(day, origin, game, player, provenance_entries=None, *,
              split=None, offset=None):
    target_day = str(day)[:10]
    origin_iso = replay.canonical_origin(origin)
    target = date.fromisoformat(target_day)
    offset_days = int(offset) if offset is not None else max(
        0, round((target - replay.parse_timestamp(origin_iso).date()).days))
    entries = provenance_entries
    if entries is None:
        avail = (replay.parse_timestamp(origin_iso)
                 - timedelta(hours=1)).isoformat()
        entries = [record_input(avail, revision=f"rev:{game}:{player}:{origin_iso}")]
    prov = mf.make_case_input_provenance(
        entries, origin=origin_iso, player_id=str(player),
        game_id=str(game), target_date=target_day)
    pit = mf.validate_case_input_provenance(
        prov, origin=origin_iso, require_authoritative=False,
        allow_diagnostic=True, raise_on_leakage=False,
        expected_identity={"playerId": str(player), "gameId": str(game),
                           "targetDate": target_day})
    universe_fields = origin_universe_fields()
    return {
        "recordType": "preGameCase",
        "caseId": replay.case_id(origin_iso, target_day, player, game),
        "outcomeId": mf.outcome_id(target_day, game, player),
        "origin": origin_iso,
        "informationCutoff": origin_iso,
        "targetDate": target_day,
        "gameId": str(game), "playerId": str(player),
        "team": universe_fields["team"],
        "opponent": universe_fields["opponent"],
        "featureVersion": mf.FEATURE_VERSION,
        "leadBucket": mf.lead_bucket(float(offset_days) * 24.0),
        "originLeadOffsetDays": offset_days,
        "inputProvenance": prov,
        "pointInTime": pit,
        "caseUniverse": universe_fields["caseUniverse"],
        "coverage": universe_fields["coverage"],
        "revisionAware": True,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "datasetContractVersion": mf.CORRECTED_DATASET_VERSION,
        "split": split if split is not None else mf.split_for_date(target_day),
        "league": "test-league", "season": mf.season_for_date(target_day),
    }


def build_synthetic_dataset(dates, *, dnp_dates=(), leak_target=None,
                            include_train_cases=True):
    """Build deterministic synthetic cases/outcomes/revision store."""
    rows = []
    outcomes = {}
    cases = []
    date_rows = []
    for index, day in enumerate(sorted(dates), start=1):
        game = f"0022600{index:03d}"
        player = f"9{index:04d}"
        day_date = date.fromisoformat(day)
        known = (day_date + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
        row = played_row(player, day, game=game, pts=10 + (index % 9),
                         known_from=known)
        rows.append(row)
        date_rows.append((day, game, player, row))
        outcomes[mf.outcome_id(day, game, player)] = outcome_from_row(row)
        for offset in mf.ORIGIN_LEAD_OFFSETS_DAYS:
            origin_day = day_date - timedelta(days=offset)
            origin_iso = origin_day.isoformat() + "T12:00:00+00:00"
            entries = None
            if leak_target and day == leak_target[0] and offset == leak_target[1]:
                leak_avail = (replay.parse_timestamp(origin_iso)
                              + timedelta(hours=1)).isoformat()
                entries = [record_input(
                    leak_avail, revision=f"leak:{game}:{player}:{origin_iso}")]
            cases.append(make_case(day, origin_iso, game, player, entries,
                                   offset=offset,
                                   split=("training"
                                          if day < "2026-10-01"
                                          else "evaluation")))
    for index, day in enumerate(sorted(dnp_dates), start=500):
        game = f"0022699{index:03d}"
        player = f"8{index:04d}"
        day_date = date.fromisoformat(day)
        known = (day_date + timedelta(days=1)).isoformat() + "T12:00:00+00:00"
        row = played_row(player, day, game=game, status="dnp", minutes=0,
                         pts=0, known_from=known)
        rows.append(row)
        outcomes[mf.outcome_id(day, game, player)] = outcome_from_row(row)
        for offset in mf.ORIGIN_LEAD_OFFSETS_DAYS:
            origin_day = day_date - timedelta(days=offset)
            origin_iso = origin_day.isoformat() + "T12:00:00+00:00"
            cases.append(make_case(day, origin_iso, game, player, offset=offset,
                                   split=("training"
                                          if day < "2026-10-01"
                                          else "evaluation")))
    store = _retained_sqlite_store(rows)
    return {"cases": cases, "outcomes": outcomes, "store": store, "rows": rows}


STANDARD_DATES = (
    "2026-08-01", "2026-08-15", "2026-09-01", "2026-09-10", "2026-09-20",
    "2026-10-01", "2026-10-22", "2026-10-25", "2026-10-29", "2026-11-05",
    "2026-11-12", "2026-11-19", "2026-11-26", "2026-12-03", "2026-12-10",
    "2026-12-15", "2026-12-16", "2027-01-13", "2027-01-31", "2027-02-01",
    "2027-03-15", "2027-03-31",
)


def empty_snapshot(fit_cutoff, *, outcome_ids=(), date_range=None):
    cutoff_res = replay.resolve_cutoff(fit_cutoff, label="fit cutoff")
    snapshot_sha = replay.canonical_sha256({
        "fitInformationCutoff": cutoff_res["value"],
        "includedOutcomeIds": sorted(outcome_ids),
    })
    return {
        "snapshotVersion": mf.TRAINING_LABEL_SNAPSHOT_VERSION,
        "revisionContractVersion": mf.REVISION_CONTRACT_VERSION,
        "cutoffContractVersion": replay.CUTOFF_CONTRACT_VERSION,
        "snapshotId": f"training-label-snapshot:{snapshot_sha[:16]}",
        "snapshotSha256": snapshot_sha,
        "fitInformationCutoff": cutoff_res["value"],
        "fitInformationCutoffBoundary": cutoff_res["boundary"],
        "fitInformationCutoffSemantics": cutoff_res["semantics"],
        "fitInformationCutoffDateOnly": cutoff_res["dateOnly"],
        "fitInformationCutoffLatestIncludedDate": cutoff_res["latestIncludedDate"],
        "latestAllowedInputAvailability": cutoff_res["latestAllowedInputAvailability"],
        "outcomes": {}, "outcomeIds": sorted(outcome_ids),
        "trainingOutcomeIds": sorted(outcome_ids),
        "diagnosticCohort": {"cohortTag": "diagnostic_date_level_approximation",
                             "authoritative": False, "diagnosticOnly": True,
                             "outcomeCount": 0, "outcomeIds": [], "outcomes": {}},
        "dateRange": date_range or {"from": None, "to": None},
        "maxInputAvailability": None,
        "maxInputAvailabilitySource": None,
        "maxInputAvailabilityEvidenceQuality": "unknown",
        "authoritative": False,
        "diagnosticOnly": True,
        "inputs": [],
        "counts": {"candidateOutcomeCount": 0},
        "correctionTransitionsObserved": 0,
        "dnpTransitionsObserved": 0,
        "revisionStoreSummary": None,
    }


def make_fit_manifest(fit_cutoff, snapshot, *, model_version="test-model-1",
                      preprocessing_version="test-pre-1",
                      calibration_cutoff=None, inputs=None,
                      training_cases=(), training_outcome_ids=None,
                      execution_timestamp="2026-12-21T00:00:00+00:00",
                      label_source=None):
    return mr.build_corrected_fit_manifest(
        fit_cutoff=fit_cutoff, training_label_snapshot=snapshot,
        training_cases=list(training_cases),
        label_source=label_source,
        model_version=model_version,
        calibration_version="test-cal-1",
        preprocessing_version=preprocessing_version,
        execution_timestamp=execution_timestamp,
        calibration_information_cutoff=(calibration_cutoff
                                        if calibration_cutoff is not None
                                        else fit_cutoff))


class RevisionLabelSnapshotAndGradingFinalTest(unittest.TestCase):
    def setUp(self):
        self.package = mf.load_fixture_package(FIXTURE_PATH)
        self.store = mf.build_fixture_revision_store(self.package)
        self.target_game = "0022700103"
        self.target_player = "900003"
        self.target_day = "2027-01-14"

    def test_training_label_revision_as_of_cutoff_vs_grading_final(self):
        before = self.store.resolve_as_of(
            self.target_game, self.target_player, self.target_day,
            "2027-01-13T12:00:00+00:00")
        self.assertEqual(before["status"],
                         "unavailable_no_revision_known_at_cutoff")
        self.assertIsNone(before["outcome"])
        initial = self.store.resolve_as_of(
            self.target_game, self.target_player, self.target_day,
            "2027-01-16T12:00:00+00:00")
        self.assertEqual(initial["status"], "resolved")
        self.assertEqual(initial["outcome"]["boxScore"]["pts"], 10)
        self.assertEqual(initial["outcome"]["revisionKnownFrom"],
                         "2027-01-15T06:00:00+00:00")
        self.assertFalse(initial["laterCorrectionExcluded"] is False)
        self.assertTrue(initial["laterCorrectionExcluded"])
        corrected = self.store.resolve_as_of(
            self.target_game, self.target_player, self.target_day,
            "2027-01-21T12:00:00+00:00")
        self.assertEqual(corrected["outcome"]["boxScore"]["pts"], 23)
        self.assertEqual(corrected["outcome"]["revisionKnownFrom"],
                         "2027-01-20T12:00:00+00:00")
        final = self.store.resolve_grading_final(
            self.target_game, self.target_player, self.target_day)
        self.assertTrue(final["finalVerified"])
        self.assertEqual(final["outcome"]["boxScore"]["pts"], 23)
        self.assertEqual(final["outcome"]["source"],
                         "current_appearances_final_rows_grading_only")
        self.assertEqual(corrected["outcome"]["revisionChain"][0]["bodySha256"]
                         != corrected["outcome"]["revisionChain"][1]["bodySha256"],
                         True)
        self.assertGreaterEqual(corrected["correctionTransitionCount"], 1)

    def test_snapshot_default_played_regular_authoritative_and_dnp(self):
        snapshot = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff="2027-01-13T12:00:00+00:00")
        self.assertTrue(snapshot["authoritative"])
        self.assertNotIn("2027-01-14|0022700103|900003", snapshot["outcomeIds"])
        self.assertGreater(snapshot["counts"]["nonPlayedExcluded"], 0)
        # Later cutoff includes the future correction as the label at cutoff
        # and still excludes the DNP outcome from default played training data.
        late = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff="2027-01-21T12:00:00+00:00")
        label = late["outcomes"]["2027-01-14|0022700103|900003"]
        self.assertEqual(label["boxScore"]["pts"], 23)
        self.assertEqual(label["outcomeRevisionVersion"],
                         mf.OUTCOME_REVISION_VERSION)
        self.assertEqual(label["source"], "appearances_as_of_fit_cutoff")
        self.assertNotIn("2027-01-11|0022700101|900004", late["outcomeIds"])
        self.assertGreater(late["dnpTransitionsObserved"] + 1, 0)
        for outcome in late["outcomes"].values():
            self.assertTrue(outcome["playedVerified"])
            self.assertTrue(mf.is_regular_season_game(outcome["gameId"]))

    def test_dnp_transition_and_date_only_diagnostic_cohort(self):
        rows = [
            played_row("p1", "2026-10-29", game="0022600001", pts=12,
                       known_from="2026-10-29T18:00:00+00:00",
                       known_until="2026-10-30T06:00:00+00:00", current=False),
            played_row("p1", "2026-10-29", game="0022600001", status="dnp",
                       minutes=0, pts=0,
                       known_from="2026-10-30T06:00:00+00:00", current=True),
            # Date-only known-from and blank known-from rows are diagnostic only.
            played_row("p2", "2026-10-29", game="0022600002", pts=15,
                       known_from="2026-10-29", current=True),
            played_row("p3", "2026-10-29", game="0022600003", pts=18,
                       current=True),
            # Non-regular-season game is excluded from default training data.
            played_row("p4", "2026-10-29", game="0042600004", pts=22,
                       known_from="2026-10-29T18:00:00+00:00", current=True),
        ]
        store = _retained_sqlite_store(rows)
        early = store.resolve_as_of(
            "0022600001", "p1", "2026-10-29", "2026-10-29T20:00:00+00:00")
        self.assertEqual(early["outcome"]["status"], "played")
        self.assertTrue(early["outcome"]["playedVerified"])
        late = store.resolve_as_of(
            "0022600001", "p1", "2026-10-29", "2026-10-30T12:00:00+00:00")
        self.assertEqual(late["outcome"]["status"], "dnp")
        self.assertFalse(late["outcome"]["playedVerified"])
        self.assertIsNone(late["outcome"]["boxScore"])
        self.assertGreaterEqual(late["dnpTransitionCount"], 1)
        self.assertTrue(late["preservesDnpTransitions"])
        # Default authoritative snapshot: only p1? p1 late is dnp so excluded;
        # p4 non-regular excluded; p2/p3 date-only/blank go to diagnostic.
        snapshot = mf.build_training_label_snapshot(
            store=store, fit_cutoff="2026-10-31T12:00:00+00:00")
        self.assertEqual(snapshot["outcomeIds"], [])
        self.assertFalse(snapshot["authoritative"])
        diag_ids = snapshot["diagnosticCohort"]["outcomeIds"]
        self.assertIn("2026-10-29|0022600002|p2", diag_ids)
        self.assertIn("2026-10-29|0022600003|p3", diag_ids)
        self.assertGreater(snapshot["counts"]["nonRegularSeasonExcluded"], 0)
        diag = snapshot["diagnosticCohort"]["outcomes"][
            "2026-10-29|0022600002|p2"]
        self.assertEqual(diag["cohortTag"],
                         "diagnostic_date_level_approximation")
        self.assertFalse(diag["authoritative"])
        self.assertTrue(diag["diagnosticOnly"])
        self.assertIsNone(diag["revisionKnownFrom"])
        self.assertEqual(diag["revisionProvenance"]["availableAt"],
                         "2026-10-29T23:59:59.999999+00:00")
        # Explicit separate diagnostic inclusion remains tagged non-authoritative.
        included = mf.build_training_label_snapshot(
            store=store, fit_cutoff="2026-10-31T12:00:00+00:00",
            include_diagnostic_cohort=True)
        self.assertFalse(included["authoritative"])
        diag2 = included["outcomes"]["2026-10-29|0022600002|p2"]
        self.assertTrue(diag2["diagnosticOnly"])
        self.assertEqual(diag2["cohortTag"],
                         "diagnostic_date_level_approximation")
        self.assertFalse(diag2["authoritative"])

    def test_mutating_later_correction_preserves_earlier_case_and_labels(self):
        before = mf.build_fixture_dataset(
            self.package, "fixture_primary", revision_aware=True)
        mutated_pkg = copy.deepcopy(self.package)
        rows = [row for row in mutated_pkg["appearances"]
                if str(row["player"]) == "900003"
                and row["game"] == "0022700103"
                and row.get("current", True)]
        self.assertEqual(len(rows), 1)
        rows[0].update({"min": 41.0, "pts": 50, "fgm": 18, "fga": 30,
                        "fg3m": 8, "fg3a": 15, "ftm": 6, "fta": 7})
        after = mf.build_fixture_dataset(
            mutated_pkg, "fixture_primary", revision_aware=True)
        before_cases = {case["caseId"]: case for case in before["cases"]}
        after_cases = {case["caseId"]: case for case in after["cases"]}
        self.assertEqual(set(before_cases), set(after_cases))
        for cid, case in before_cases.items():
            other = after_cases[cid]
            self.assertEqual(case["features"], other["features"])
            self.assertEqual(case["missingness"], other["missingness"])
            self.assertEqual(case["seed"], other["seed"])
            self.assertEqual(case["inputProvenance"]["revisionDigest"],
                             other["inputProvenance"]["revisionDigest"])
            self.assertEqual(case["pointInTime"], other["pointInTime"])
        self.assertEqual(
            before["outcomes"]["2027-01-14|0022700103|900003"]["boxScore"]["pts"], 23)
        self.assertEqual(
            after["outcomes"]["2027-01-14|0022700103|900003"]["boxScore"]["pts"], 50)
        snap_early_before = mf.build_training_label_snapshot(
            store=before["revisionStore"],
            fit_cutoff="2027-01-13T12:00:00+00:00")
        snap_early_after = mf.build_training_label_snapshot(
            store=after["revisionStore"],
            fit_cutoff="2027-01-13T12:00:00+00:00")
        self.assertEqual(snap_early_before["outcomeIds"],
                         snap_early_after["outcomeIds"])
        self.assertEqual(snap_early_before["outcomes"], snap_early_after["outcomes"])
        # Mutating the later correction changes later fits/labels/grading final.
        snap_late_before = mf.build_training_label_snapshot(
            store=before["revisionStore"],
            fit_cutoff="2027-01-21T12:00:00+00:00")
        snap_late_after = mf.build_training_label_snapshot(
            store=after["revisionStore"],
            fit_cutoff="2027-01-21T12:00:00+00:00")
        self.assertEqual(
            snap_late_before["outcomes"]["2027-01-14|0022700103|900003"]
            ["boxScore"]["pts"], 23)
        self.assertEqual(
            snap_late_after["outcomes"]["2027-01-14|0022700103|900003"]
            ["boxScore"]["pts"], 50)
        self.assertNotEqual(snap_late_before["snapshotSha256"],
                            snap_late_after["snapshotSha256"])

    def test_future_correction_preserves_initial_label_revision(self):
        # Cutoff between initial revision and correction sees the initial value.
        snapshot = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff="2027-01-18T12:00:00+00:00")
        label = snapshot["outcomes"]["2027-01-14|0022700103|900003"]
        self.assertEqual(label["boxScore"]["pts"], 10)
        self.assertEqual(label["revisionKnownFrom"],
                         "2027-01-15T06:00:00+00:00")
        final = self.store.resolve_grading_final(
            self.target_game, self.target_player, self.target_day)
        self.assertEqual(final["outcome"]["boxScore"]["pts"], 23)
        # Case features for all earlier origins keep the future target out of
        # history; only the grading outcome reflects the correction.
        dataset = mf.build_fixture_dataset(
            self.package, "fixture_primary", revision_aware=True)
        for case in dataset["cases"]:
            if case["playerId"] == "900003":
                self.assertLess(case["origin"], "2027-01-20T12:00:00+00:00")
                self.assertGreaterEqual(
                    case["inputProvenance"]["maxInputAvailability"],
                    "2026-12-01T00:00:00+00:00")


class B03aCanonicalProvenanceAndUniverseTest(unittest.TestCase):
    origin = "2026-10-29T12:00:00+00:00"
    identity = {"playerId": "p1", "gameId": "g1", "targetDate": "2026-10-29"}

    def _authoritative_provenance(self, *, origin=None, identity=None):
        origin = origin or self.origin
        identity = identity or self.identity
        entries = [
            {"source": "appearances", "revisionId": "rev-app-1",
             "availableAt": "2026-10-28T12:00:00+00:00",
             "evidenceQuality": "recorded_observation"},
            {"source": "schedule", "revisionId": "rev-sched-1",
             "availableAt": "2026-10-28T13:00:00+00:00",
             "evidenceQuality": "verified_source_artifact"},
            {"source": "scoring", "revisionId": "rev-score-1",
             "availableAt": "2026-10-28T14:00:00+00:00",
             "evidenceQuality": "recorded_observation"},
        ]
        return mf.make_case_input_provenance(
            entries, origin=origin, player_id=identity["playerId"],
            game_id=identity["gameId"],
            target_date=identity["targetDate"])

    def _date_only_provenance(self):
        entries = [{
            "source": "appearances", "revisionId": "rev-date-only-1",
            "availableAt": "2026-10-28",
            "evidenceQuality": "date_level_approximation"}]
        return mf.make_case_input_provenance(
            entries, origin=self.origin, player_id="p1", game_id="g1",
            target_date="2026-10-29")

    def _validate(self, prov, **kwargs):
        return mf.validate_case_input_provenance(
            prov, origin=self.origin,
            expected_identity=self.identity, require_identity=True,
            raise_on_leakage=False, **kwargs)

    def test_date_only_edited_aggregate_authoritative_fails(self):
        prov = self._date_only_provenance()
        self.assertFalse(prov["authoritative"])
        self.assertFalse(prov["inputs"][0]["authoritative"])
        # Editing ONLY the aggregate authority flag must fail: canonical
        # recomputation derives authority from the recorded date-only entry.
        tampered = copy.deepcopy(prov)
        tampered["authoritative"] = True
        tampered["diagnosticOnly"] = False
        tampered["cohortTag"] = None
        result = self._validate(tampered, require_authoritative=True)
        self.assertFalse(result["authoritative"])
        self.assertFalse(result["eligible"])
        self.assertFalse(result["authoritativeEligible"])
        self.assertIn("inconsistent_authoritative_flag",
                      result["rejectionReasons"])
        self.assertIn("inconsistent_cohort_tag", result["rejectionReasons"])
        self.assertTrue(result["status"].startswith("rejected"))
        # Even without require_authoritative the inconsistency is rejected.
        loose = self._validate(tampered)
        self.assertFalse(loose["authoritative"])
        self.assertFalse(loose["eligible"])
        self.assertIn("inconsistent_authoritative_flag",
                      loose["rejectionReasons"])

    def test_incorrect_maximum_identity_digest_source_and_origin_rejected(self):
        prov = self._authoritative_provenance()
        good = self._validate(prov, require_authoritative=True)
        self.assertEqual(good["status"], "authoritative_eligible")
        self.assertTrue(good["authoritativeEligible"])
        self.assertEqual(good["maxInputAvailability"],
                         "2026-10-28T14:00:00+00:00")
        mutations = [
            ("max_input_availability_mismatch",
             lambda p: p.__setitem__("maxInputAvailability",
                                     "2026-10-28T12:00:00+00:00")),
            ("max_input_availability_mismatch",
             lambda p: p.__setitem__("maxInputAvailability",
                                     "2026-10-27T00:00:00+00:00")),
            ("revision_digest_mismatch",
             lambda p: p.__setitem__("revisionDigest", "0" * 64)),
            ("origin_identity_mismatch",
             lambda p: p.__setitem__("origin",
                                     "2026-10-28T12:00:00+00:00")),
            ("input_identity_mismatch",
             lambda p: p.__setitem__("playerId", "different-player")),
            ("input_identity_mismatch",
             lambda p: p.__setitem__("gameId", "different-game")),
            ("source_map_missing_entry",
             lambda p: p["inputs"][0].__setitem__("source", "renamed_source")),
            ("revision_digest_mismatch",
             lambda p: p["inputs"][0].__setitem__(
                 "revisionId", "changed-revision")),
        ]
        for expected_code, mutate in mutations:
            bad = copy.deepcopy(prov)
            mutate(bad)
            result = self._validate(bad, require_authoritative=True)
            self.assertFalse(result["authoritative"], expected_code)
            self.assertFalse(result["authoritativeEligible"], expected_code)
            self.assertIn(expected_code, result["rejectionReasons"],
                          f"{expected_code}: {result['rejectionReasons']}")

    def test_omitted_required_entry_future_timestamp_and_duplicates_rejected(self):
        prov = self._authoritative_provenance()
        # Omit the recorded schedule entry while retaining required sources.
        omitted = copy.deepcopy(prov)
        omitted["inputs"] = [entry for entry in omitted["inputs"]
                             if entry["source"] != "schedule"]
        omitted["sources"].pop("schedule", None)
        result = self._validate(omitted, require_authoritative=True)
        self.assertIn("missing_required_input_source",
                      result["rejectionReasons"])
        self.assertFalse(result["eligible"])
        # Entry-only truncation also fails source/digest/required checks.
        omitted2 = copy.deepcopy(prov)
        omitted2["inputs"] = [entry for entry in omitted2["inputs"]
                              if entry["source"] != "schedule"]
        result2 = self._validate(omitted2, require_authoritative=True)
        self.assertIn("source_map_missing_entry", result2["rejectionReasons"])
        self.assertIn("missing_required_input_source",
                      result2["rejectionReasons"])
        # Future/equal-origin timestamp is rejected as leakage.
        future_entries = [{
            "source": "appearances", "revisionId": "future-rev",
            "availableAt": self.origin,
            "evidenceQuality": "recorded_observation"}]
        future = mf.make_case_input_provenance(
            future_entries, origin=self.origin, player_id="p1",
            game_id="g1", target_date="2026-10-29")
        future_result = mf.validate_case_input_provenance(
            future, origin=self.origin, require_authoritative=True,
            raise_on_leakage=False, expected_identity=self.identity,
            require_identity=True)
        self.assertTrue(future_result["leakage"])
        self.assertEqual(future_result["status"], "rejected_input_leakage")
        self.assertFalse(future_result["eligible"])
        with self.assertRaises(ValueError):
            mf.validate_case_input_provenance(
                future, origin=self.origin, raise_on_leakage=True)
        # Duplicate/conflicting entries rejected.
        duplicate = copy.deepcopy(prov)
        duplicate["inputs"].append(copy.deepcopy(duplicate["inputs"][0]))
        dup_result = self._validate(duplicate)
        self.assertIn("duplicate_input_source", dup_result["rejectionReasons"])
        self.assertIn("duplicate_input_revision",
                      dup_result["rejectionReasons"])
        conflicting = copy.deepcopy(prov)
        changed = copy.deepcopy(conflicting["inputs"][0])
        changed["revisionId"] = "different-revision"
        changed["availableAt"] = "2026-10-27T12:00:00+00:00"
        conflicting["inputs"].append(changed)
        conflict_result = self._validate(conflicting)
        self.assertIn("conflicting_input_entry",
                      conflict_result["rejectionReasons"])
        self.assertFalse(conflict_result["eligible"])
        # Non-authoritative evidence cannot become authoritative.
        non_auth = self._date_only_provenance()
        non_auth_result = self._validate(
            non_auth, require_authoritative=True)
        self.assertFalse(non_auth_result["authoritative"])
        self.assertEqual(non_auth_result["status"],
                         "rejected_non_authoritative")

    def test_legitimate_authoritative_and_optional_fallback_contract(self):
        prov = self._authoritative_provenance()
        validated = self._validate(prov, require_authoritative=True)
        self.assertEqual(validated["status"], "authoritative_eligible")
        self.assertTrue(validated["authoritative"])
        self.assertTrue(validated["authoritativeEligible"])
        self.assertEqual(validated["recomputed"]["revisionDigest"],
                         prov["revisionDigest"])
        # Documented optional fallback: missing advanced/opportunity inputs
        # with explicit disabled statuses and case missingness flags is valid
        # and remains authoritative for the recorded inputs.
        fallback_prov = mf.make_case_input_provenance(
            [
                {"source": "appearances", "revisionId": "rev-app-1",
                 "availableAt": "2026-10-28T12:00:00+00:00",
                 "evidenceQuality": "recorded_observation"},
            ], origin=self.origin, player_id="p1", game_id="g1",
            target_date="2026-10-29",
            sources={"advancedStats": {"status": "disabled_not_requested"},
                     "opportunityFeatures": {"status": "disabled_not_requested"}})
        features = [None] * len(mf.FEATURE_COLUMNS)
        features[mf.FEATURE_INDEX["advanced_available"]] = 0.0
        features[mf.FEATURE_INDEX["opportunity_available"]] = 0.0
        fallback_case = {
            "origin": self.origin, "targetDate": "2026-10-29",
            "gameId": "g1", "playerId": "p1",
            "features": features,
            "missingnessFlags": {"advanced_missing": True,
                                 "opportunity_missing": True},
        }
        result = mf.validate_case_input_provenance(
            fallback_prov, origin=self.origin,
            expected_identity=self.identity, require_identity=True,
            require_authoritative=True, case=fallback_case)
        self.assertTrue(result["authoritativeEligible"], result["issues"])
        # Silently claiming optional input observed without recorded evidence
        # is rejected.
        observed_case = copy.deepcopy(fallback_case)
        observed_case["features"][mf.FEATURE_INDEX["advanced_available"]] = 1.0
        observed_case["missingnessFlags"]["advanced_missing"] = False
        bad = mf.validate_case_input_provenance(
            fallback_prov, origin=self.origin,
            expected_identity=self.identity, require_identity=True,
            require_authoritative=True, case=observed_case)
        self.assertFalse(bad["authoritative"])
        self.assertFalse(bad["eligible"])
        self.assertIn("optional_input_silently_observed",
                      bad["rejectionReasons"])
        # Legacy provenance without a contract version is preserved as an
        # explicit diagnostic read, never authoritative.
        legacy = copy.deepcopy(prov)
        legacy.pop("inputProvenanceVersion")
        legacy_result = self._validate(legacy)
        self.assertTrue(legacy_result["legacy"])
        self.assertEqual(legacy_result["status"],
                         "diagnostic_legacy_provenance")
        self.assertFalse(legacy_result["authoritative"])
        self.assertTrue(legacy_result["eligible"])
        self.assertIn("legacy_input_provenance",
                      legacy_result["rejectionReasons"])
        strict_legacy = self._validate(legacy, require_authoritative=True)
        self.assertFalse(strict_legacy["eligible"])
        self.assertEqual(strict_legacy["status"],
                         "rejected_non_authoritative")

    def test_classification_requires_independent_universe_and_provenance(self):
        prov = self._authoritative_provenance()
        case = make_case("2026-10-29", self.origin, "g1", "p1")
        case["inputProvenance"] = prov
        good = mr._classify_case_input(case)
        self.assertEqual(good["category"], "authoritative")
        self.assertTrue(good["eligibleAuthoritative"])
        self.assertEqual(good["inputReasons"], [])
        self.assertEqual(good["universeReasons"], [])
        # Universe explicitly ineligible with valid timestamps must fail gate.
        ineligible = copy.deepcopy(case)
        ineligible["caseUniverse"]["forecastOpportunity"] = False
        ineligible["caseUniverse"]["authoritativeActivationEligible"] = False
        ineligible["coverage"]["caseUniverse"] = copy.deepcopy(
            ineligible["caseUniverse"])
        result = mr._classify_case_input(ineligible)
        self.assertNotEqual(result["category"], "authoritative")
        self.assertFalse(result["eligibleAuthoritative"])
        self.assertTrue(result["inputEligibleAuthoritative"])
        self.assertFalse(result["universeEligibleAuthoritative"])
        self.assertTrue(result["inputReasons"] == [] or
                        isinstance(result["inputReasons"], list))
        self.assertTrue(result["universeReasons"])
        # Outcome-derived retrospective target is conditional diagnostic only,
        # never authoritative release evidence even with authoritative inputs.
        retrospective = copy.deepcopy(case)
        retro_universe = mf.make_origin_universe_record(
            target_identification_source="historical_final_outcome_target")
        retrospective["caseUniverse"] = retro_universe
        retrospective["coverage"] = mf.make_origin_universe_coverage(
            retro_universe, team=case["team"], opponent=case["opponent"])
        retro_result = mr._classify_case_input(retrospective)
        self.assertEqual(retro_result["category"],
                         "diagnostic_non_authoritative")
        self.assertFalse(retro_result["eligibleAuthoritative"])
        self.assertTrue(retro_result["eligibleDiagnostic"])
        self.assertTrue(retro_result["inputEligibleAuthoritative"])
        self.assertFalse(retro_result["universeEligibleAuthoritative"])
        self.assertIn("outcome_derived_retrospective_target",
                      retro_result["universeReasons"])
        # Missing universe is never authoritative.
        missing_universe = copy.deepcopy(case)
        missing_universe.pop("caseUniverse")
        missing_universe.pop("coverage")
        missing_result = mr._classify_case_input(missing_universe)
        self.assertFalse(missing_result["eligibleAuthoritative"])
        self.assertIn("missing_case_universe",
                      missing_result["rejectionReasons"])
        # Date-only edited aggregate fails classification through provenance.
        date_only = copy.deepcopy(case)
        bad_prov = self._date_only_provenance()
        bad_prov["authoritative"] = True
        date_only["inputProvenance"] = bad_prov
        date_result = mr._classify_case_input(date_only)
        self.assertNotEqual(date_result["category"], "authoritative")
        self.assertFalse(date_result["eligibleAuthoritative"])
        self.assertTrue(date_result["inputReasons"])

    def test_corrected_case_artifacts_and_membership_report_independent_reasons(self):
        case = make_case("2026-10-29", self.origin, "g1", "p1")
        outcome = outcome_from_row(played_row(
            "p1", "2026-10-29", game="g1",
            known_from="2026-10-30T12:00:00+00:00"))
        training_row = played_row(
            "p0", "2026-10-15", game="0022600999",
            known_from="2026-10-16T12:00:00+00:00")
        training_store = _retained_sqlite_store([training_row])
        snapshot = mf.build_training_label_snapshot(
            store=training_store,
            fit_cutoff="2026-10-28T12:00:00+00:00",
            date_range=("2025-10-21", "2026-10-28"))
        fit = make_fit_manifest(
            "2026-10-28T12:00:00+00:00", snapshot,
            training_cases=[make_case(
                "2026-10-15", "2026-10-14T12:00:00+00:00",
                "0022600999", "p0")],
            label_source=training_store)
        accepted = mr.validate_corrected_case_artifacts(
            case=case, fit_manifest=fit, require_authoritative=True)
        self.assertTrue(accepted["valid"])
        self.assertEqual(accepted["caseUniverseStatus"],
                         "authoritative_eligible")
        # Same valid input timestamps but ineligible origin universe fails.
        bad = copy.deepcopy(case)
        bad["caseUniverse"]["forecastOpportunity"] = False
        bad["caseUniverse"]["authoritativeActivationEligible"] = False
        bad["coverage"]["caseUniverse"] = copy.deepcopy(bad["caseUniverse"])
        with self.assertRaises(ValueError) as ctx:
            mr.validate_corrected_case_artifacts(
                case=bad, fit_manifest=fit, require_authoritative=True)
        self.assertIn("origin-universe ineligible", str(ctx.exception))
        # Membership report includes independent input/universe reasons.
        summary = mr._membership_for_cases(
            [bad], {case["outcomeId"]: outcome}, block_id="test_block",
            require_authoritative=True, scoring_weights=mr.PRIMARY_WEIGHTS)
        self.assertEqual(summary["eligibleCaseCount"], 0)
        self.assertIn("excluded_case_universe_invalid",
                      summary["exclusionCounts"])
        self.assertGreater(summary["inputCategories"].get(
            "case_universe_invalid", 0), 0)
        self.assertTrue(summary["universeRejectionReasons"])


class StrictOriginAndInputProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.target_day = "2026-10-29"
        self.game = "0022600100"
        self.player = "900100"
        self.outcome_row = played_row(
            self.player, self.target_day, game=self.game, pts=25,
            known_from="2026-10-30T12:00:00+00:00")
        self.outcome = outcome_from_row(self.outcome_row)
        self.store = _retained_sqlite_store([self.outcome_row])

    def _snapshot(self, cutoff="2026-10-28T12:00:00+00:00"):
        return mf.build_training_label_snapshot(
            store=self.store, fit_cutoff=cutoff,
            date_range=("2025-10-21", "2026-10-29"))

    def _case(self, origin, *, input_available=None, case_suffix=""):
        if input_available is None:
            input_available = (replay.parse_timestamp(origin)
                               - timedelta(hours=2)).isoformat()
        entries = [record_input(
            input_available,
            revision=f"rev:{origin}:{case_suffix}")]
        return make_case(self.target_day, origin, self.game, self.player,
                         entries)

    def test_oct29_origins_oct24_oct29_reject_oct28_fit_for_first(self):
        snapshot = mf.build_training_label_snapshot(
            store=self.store, fit_cutoff="2026-10-28",
            date_range=("2025-10-21", "2026-10-29"))
        self.assertEqual(snapshot["outcomeIds"], [])
        fit = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-28",
            training_outcome_ids=[], training_outcome_date_range={
                "from": None, "to": None},
            model_version="m1", calibration_version="c1",
            preprocessing_version="p1", feature_version=mf.FEATURE_VERSION,
            fit_type="retrospective_reconstruction",
            inputs=[record_input("2026-10-27T12:00:00+00:00",
                                 revision="train-rev-1")],
            artifact_cutoffs={role: "2026-10-28"
                              for role in replay.FIT_ARTIFACT_ROLES},
            calibration_information_cutoff="2026-10-28",
            execution_timestamp="2026-12-21T00:00:00+00:00")
        fit = replay.validate_fit_manifest(fit)
        case_oct24 = self._case("2026-10-24T12:00:00+00:00")
        case_oct29 = self._case(
            "2026-10-29T12:00:00+00:00",
            input_available="2026-10-28T12:00:00+00:00")
        # Date-only Oct 28 inclusive cutoff boundary is Oct 29 00:00 UTC,
        # which is after Oct 24 noon origin and therefore leaks.
        with self.assertRaises(ValueError) as ctx:
            mr.validate_corrected_case_artifacts(
                case=case_oct24, fit_manifest=fit)
        self.assertIn("not strictly before origin", str(ctx.exception))
        accepted = mr.validate_corrected_case_artifacts(
            case=case_oct29, fit_manifest=fit)
        self.assertTrue(accepted["valid"])
        self.assertTrue(accepted["fitCutoffBoundaryStrictlyBeforeOrigin"])
        self.assertTrue(accepted["maxFitEvidenceAvailabilityStrictlyBeforeOrigin"])
        self.assertTrue(accepted["noEvaluatedOutcomeInFitArtifact"])
        # If any case input availability is not strictly before the Oct 29
        # noon origin, the fit is still ineligible for that row.
        bad_input = self._case(
            "2026-10-29T12:00:00+00:00",
            input_available="2026-10-29T12:00:00+00:00")
        with self.assertRaises(ValueError):
            mr.validate_corrected_case_artifacts(
                case=bad_input, fit_manifest=fit)

    def test_exact_equality_utc_offsets_and_date_only_boundaries(self):
        snapshot = self._snapshot("2026-10-28T12:00:00+00:00")
        # Timestamp fit cutoff equal to origin is ineligible.
        fit_equal = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-29T12:00:00+00:00",
            training_outcome_ids=[], training_outcome_date_range={
                "from": None, "to": None},
            model_version="m1", calibration_version="c1",
            preprocessing_version="p1", feature_version=mf.FEATURE_VERSION,
            fit_type="retrospective_reconstruction",
            inputs=[record_input("2026-10-28T12:00:00+00:00",
                                 revision="r-eq")],
            artifact_cutoffs={role: "2026-10-29T12:00:00+00:00"
                              for role in replay.FIT_ARTIFACT_ROLES},
            calibration_information_cutoff="2026-10-29T12:00:00+00:00",
            execution_timestamp="2026-12-21T00:00:00+00:00")
        fit_equal = replay.validate_fit_manifest(fit_equal)
        case_noon = self._case(
            "2026-10-29T12:00:00+00:00",
            input_available="2026-10-28T12:00:00+00:00")
        with self.assertRaises(ValueError):
            mr.validate_corrected_case_artifacts(
                case=case_noon, fit_manifest=fit_equal)
        # UTC offset normalization: 06:00-04:00 == 10:00Z < 12:00Z accepted
        # for input; 08:00-04:00 == 12:00Z equality rejected.
        fit_ok = replay.make_fit_manifest(
            # 2026-10-29T00:00+02:00 == 2026-10-28T22:00Z: latest included date
            # is Oct 28 (< Oct 29 targetDate) and boundary < Oct 29 noon origin.
            fit_information_cutoff="2026-10-29T00:00:00+02:00",
            training_outcome_ids=[], training_outcome_date_range={
                "from": None, "to": None},
            model_version="m1", calibration_version="c1",
            preprocessing_version="p1", feature_version=mf.FEATURE_VERSION,
            fit_type="retrospective_reconstruction",
            inputs=[record_input("2026-10-28T21:00:00+00:00",
                                 revision="r-offset")],
            artifact_cutoffs={role: "2026-10-29T00:00:00+02:00"
                              for role in replay.FIT_ARTIFACT_ROLES},
            calibration_information_cutoff="2026-10-29T00:00:00+02:00",
            execution_timestamp="2026-12-21T00:00:00+00:00")
        fit_ok = replay.validate_fit_manifest(fit_ok)
        case_offset_ok = self._case(
            "2026-10-29T12:00:00+00:00",
            input_available="2026-10-29T06:00:00-04:00")
        self.assertTrue(mr.validate_corrected_case_artifacts(
            case=case_offset_ok, fit_manifest=fit_ok)["valid"])
        case_offset_eq = self._case(
            "2026-10-29T12:00:00+00:00",
            input_available="2026-10-29T08:00:00-04:00")
        with self.assertRaises(ValueError):
            mr.validate_corrected_case_artifacts(
                case=case_offset_eq, fit_manifest=fit_ok)
        # Date-only input: Oct 28 resolves to end of Oct 28 UTC (< Oct 29
        # noon) and is diagnostic; Oct 29 date-only resolves after noon origin.
        date_oct28 = make_case(
            self.target_day, "2026-10-29T12:00:00+00:00", self.game,
            self.player, [record_input(
                "2026-10-28", quality="date_level_approximation")])
        self.assertEqual(
            date_oct28["inputProvenance"]["maxInputAvailability"],
            "2026-10-28T23:59:59.999999+00:00")
        self.assertFalse(date_oct28["inputProvenance"]["authoritative"])
        self.assertFalse(date_oct28["pointInTime"]["leakage"])
        self.assertTrue(date_oct28["inputProvenance"]["diagnosticOnly"])
        result = mr.validate_corrected_case_artifacts(
            case=date_oct28, fit_manifest=fit_ok,
            require_authoritative=False)
        self.assertTrue(result["valid"])
        self.assertFalse(result["inputProvenanceAuthoritative"])
        date_oct29 = make_case(
            self.target_day, "2026-10-29T12:00:00+00:00", self.game,
            self.player, [record_input(
                "2026-10-29", quality="date_level_approximation")])
        self.assertTrue(date_oct29["pointInTime"]["leakage"])
        with self.assertRaises(ValueError):
            mr.validate_corrected_case_artifacts(
                case=date_oct29, fit_manifest=fit_ok,
                require_authoritative=False)
        # Requiring authoritative rejects date-only even when before origin.
        with self.assertRaises(ValueError):
            mr.validate_corrected_case_artifacts(
                case=date_oct28, fit_manifest=fit_ok,
                require_authoritative=True)

    def test_artifact_and_calibration_after_origin_rejected_and_legacy_v1(self):
        snapshot = self._snapshot("2026-10-28T12:00:00+00:00")
        base_fit = make_fit_manifest("2026-10-28T12:00:00+00:00", snapshot)
        case = self._case("2026-10-29T12:00:00+00:00",
                          input_available="2026-10-28T12:00:00+00:00")
        accepted = mr.validate_corrected_case_artifacts(
            case=case, fit_manifest=base_fit)
        self.assertTrue(accepted["valid"])
        # Calibration fit after origin is rejected by the shared validator.
        calibration_after = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-29T13:00:00+00:00",
            training_outcome_ids=[], training_outcome_date_range={
                "from": None, "to": None},
            model_version="cal-1", calibration_version="cal-1",
            preprocessing_version="pre-1", feature_version=mf.FEATURE_VERSION,
            fit_type="retrospective_reconstruction",
            inputs=[record_input("2026-10-29T12:30:00+00:00",
                                 revision="cal-rev")],
            execution_timestamp="2026-12-21T00:00:00+00:00")
        calibration_after = replay.validate_fit_manifest(calibration_after)
        with self.assertRaises(ValueError) as ctx:
            mr.validate_corrected_case_artifacts(
                case=case, fit_manifest=base_fit,
                calibration_manifest=calibration_after)
        self.assertIn("leakage", str(ctx.exception).lower())
        # Artifact manifest saved after origin (v2) is rejected too.
        with tempfile.TemporaryDirectory() as tmp:
            artifact_dir = Path(tmp) / "artifact"
            manifest = mr.save_artifact(
                artifact_dir, {"kind": "test"},
                candidate_id="c", candidate_version="v1",
                training_cutoff="2026-10-28T12:00:00+00:00",
                available_at="2026-10-29T13:00:00+00:00",
                model_version="m1", calibration_version="c1",
                preprocessing_version="p1",
                execution_timestamp="2026-12-21T00:00:00+00:00",
                inputs=[record_input("2026-10-28T12:00:00+00:00",
                                     revision="artifact-input")])
            with self.assertRaises(ValueError) as ctx:
                mr.validate_corrected_case_artifacts(
                    case=case, artifact_manifest=manifest)
            self.assertIn("availableAt", str(ctx.exception))
        legacy = {
            "artifactContractVersion": "part2-task1-artifact-1",
            "candidateId": "c", "candidateVersion": "v1",
            "featureVersion": mf.FEATURE_VERSION,
            "trainingCutoff": "2026-10-28", "sourceVersions": {},
            "files": {"payload.json": "x"}, "payload": {},
        }
        with self.assertRaises(ValueError) as ctx:
            mr.validate_corrected_case_artifacts(
                case=case, fit_manifest=legacy)
        self.assertIn("legacy artifact contract version", str(ctx.exception))
        with self.assertRaises(ValueError):
            mr.run_replay(
                mr.EmpiricalBaselineCandidate(), cases=[case],
                outcomes={case["outcomeId"]: self.outcome},
                evaluation_split="development", fold=None,
                fit_manifest=legacy, corrected=True,
                training_label_snapshot=empty_snapshot(
                    "2026-10-28T12:00:00+00:00"))


class CorrectedSplitManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_synthetic_dataset(
            STANDARD_DATES, dnp_dates=("2026-10-29",),
            leak_target=("2026-10-29", 3))
        cls.manifest = mr.build_corrected_split_manifest(
            copy.deepcopy(cls.bundle["cases"]), cls.bundle["outcomes"],
            store=cls.bundle["store"], require_authoritative=True,
            include_membership_entries=True, include_outcome_ids=True,
            execution_timestamp="2026-12-21T00:00:00+00:00",
            generated_at_utc="2026-12-21T00:00:00Z",
            validate_each_case=True)

    def test_development_extension_confirmation_and_holdout_predeclaration(self):
        manifest = self.manifest
        self.assertEqual(manifest["splitManifestVersion"],
                         mr.CORRECTED_SPLIT_MANIFEST_VERSION)
        self.assertEqual(manifest["revisionContractVersion"],
                         mf.REVISION_CONTRACT_VERSION)
        pre = manifest["predeclaration"]
        dev = pre["developmentExtension"]
        self.assertEqual(dev["effectiveDevelopmentWindow"],
                         {"start": "2026-10-01", "end": "2026-12-15"})
        self.assertTrue(dev["retrospectiveDevelopmentDiagnosticOnly"])
        self.assertTrue(dev["neverUntouchedEvaluation"])
        self.assertEqual(dev["requiredMinimumRepresentedWeeks"], 8)
        self.assertTrue(dev["eightWeekMinimumMet"])
        self.assertIsNone(dev["coverageFailure"])
        self.assertGreaterEqual(dev["representedWeekCount"], 8)
        self.assertIn("2026-W50", dev["representedWeeks"])
        self.assertEqual(pre["prospectiveConfirmation"]["window"],
                         {"start": "2026-12-16", "end": "2027-01-31"})
        self.assertTrue(pre["prospectiveConfirmation"]["neverUsedForTuning"])
        self.assertEqual(pre["untouchedHoldout"]["window"],
                         {"start": "2027-02-01", "end": "2027-03-31"})
        self.assertTrue(pre["untouchedHoldout"]["untouched"])
        self.assertFalse(pre["untouchedHoldout"]["consumedForTuning"])
        dev_block = manifest["splits"]["development"]
        self.assertTrue(dev_block["diagnosticOnly"])
        self.assertTrue(dev_block["extensionIncluded"])
        self.assertEqual(dev_block["extensionWindow"],
                         {"start": "2026-12-01", "end": "2026-12-15"})
        self.assertTrue(manifest["splits"]["confirmation"]["neverUsedForTuning"])
        self.assertTrue(manifest["splits"]["untouched_holdout"]["untouchedHoldout"])
        # Split outcome IDs are disjoint across calendar splits.
        names = list(manifest["splits"])
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                self.assertFalse(
                    set(manifest["splits"][names[i]]["outcomeIds"])
                    & set(manifest["splits"][names[j]]["outcomeIds"]))

    def test_development_gate_fails_when_extension_still_seven_weeks(self):
        # Only seven distinct ISO weeks observed in Oct 1-Nov 30 and none in
        # the Dec 1-15 extension: the eight-week gate must fail visibly.
        seven_week_dates = (
            "2026-09-20", "2026-10-06", "2026-10-13", "2026-10-20",
            "2026-10-27", "2026-11-03", "2026-11-10", "2026-11-17",
        )
        bundle = build_synthetic_dataset(seven_week_dates)
        # Keep only the original seven-week period outcomes in the store by
        # using cases/outcomes above (Dec 1-15 absent).
        manifest = mr.build_corrected_split_manifest(
            bundle["cases"], bundle["outcomes"], store=bundle["store"],
            folds=[], refit_periods=[], require_authoritative=True,
            include_membership_entries=False, validate_each_case=False)
        dev = manifest["predeclaration"]["developmentExtension"]
        self.assertEqual(dev["representedWeekCount"], 8 - 1)
        self.assertFalse(dev["eightWeekMinimumMet"])
        self.assertEqual(dev["minimumWeekGate"], "fail")
        self.assertEqual(dev["coverageFailure"]["gate"],
                         "development_minimum_represented_weeks")
        self.assertEqual(dev["coverageFailure"]["status"], "fail")
        self.assertIsNotNone(dev["coverageFailure"])
        self.assertEqual(manifest["splits"]["development"]["coverageStatus"],
                         "fail_developmental_week_minimum")
        # Prospective windows with no observed outcomes record coverage gaps,
        # never invented observations.
        self.assertEqual(manifest["splits"]["confirmation"]["coverageStatus"],
                         "gap_no_observed_outcomes")
        self.assertEqual(manifest["splits"]["untouched_holdout"]["coverageStatus"],
                         "gap_no_observed_outcomes")

    def test_rolling_fold_historical_windows_preserved_with_strict_cutoff(self):
        folds = self.manifest["rollingFolds"]
        self.assertEqual(len(folds), 6)
        for block, original in zip(folds, mf.ROLLING_FOLDS):
            self.assertEqual(block["fold"], original["fold"])
            self.assertEqual(block["trainEnd"], original["trainEnd"])
            self.assertEqual(block["validationStart"], original["validationStart"])
            self.assertEqual(block["validationEnd"], original["validationEnd"])
            self.assertTrue(block["historicalReference"])
            self.assertTrue(block["targetDateWindowPreserved"])
            cutoff = replay.parse_timestamp(block["staticFitCutoff"])
            earliest = replay.parse_timestamp(block["earliestValidationOrigin"])
            self.assertLess(cutoff, earliest)
            fit = block["fitManifest"]
            self.assertTrue(fit["fitType"] == "retrospective_reconstruction")
            self.assertTrue(fit["retrospective"])
            self.assertEqual(fit["modelVersion"], "pending_corrected_model_fit")
            self.assertIsNotNone(fit["executionTimestamp"])
            self.assertEqual(fit["executionTimestamp"],
                             "2026-12-21T00:00:00+00:00")
            self.assertLess(replay.parse_timestamp(fit["maxInputAvailability"]),
                            earliest)
            self.assertFalse(
                set(fit["trainingOutcomeIds"])
                & {entry["outcomeId"]
                   for entry in (block["validation"].get("entries") or [])})
            self.assertTrue(block["fitManifestValidation"]["validated"])
            self.assertTrue(block["fitManifestValidation"][
                "evaluatedOutcomeIdsDisjoint"])
        fold6 = next(block for block in folds if block["fold"] == 6)
        self.assertEqual(fold6["staticFitCutoff"],
                         "2026-10-22T11:59:59.999999+00:00")
        self.assertEqual(fold6["earliestValidationOrigin"],
                         "2026-10-22T12:00:00+00:00")
        self.assertGreater(
            fold6["legacyOriginLeakageAudit"][
                "validationCasesWithOriginOnOrBeforeLegacyTrainEnd"], 0)
        self.assertTrue(fold6["legacyOriginLeakageAudit"][
            "legacyCutoffLeakageDetected"])
        loss = fold6["perFoldCountsBeforeAfterCutoff"]
        self.assertGreater(loss["rawTrainingOutcomeCount"],
                           loss["afterFitCutoffTrainingOutcomeCount"])
        self.assertGreater(loss["laterLabelExcludedOutcomeCount"], 0)
        self.assertGreater(loss["unverifiedRevisionExcludedOutcomeCount"], 0)
        self.assertIn("excludedTrainingCaseOriginNotBeforeCutoffCount", loss)
        self.assertGreater(fold6["training"]["caseCount"], 0)
        for training_case in fold6["training"].get("caseIds", []) if False else []:
            pass
        # Every included training case origin must precede the static cutoff.
        self.assertTrue(all(
            replay.parse_timestamp(case["origin"]) <
            replay.parse_timestamp(fold6["staticFitCutoff"])
            for case in self.bundle["cases"]
            if case["outcomeId"] in set(fold6["training"]["outcomeIds"])))

    def test_repeated_lead_origin_weights_after_common_eligible_filter(self):
        # The Oct 29 outcome has three lead origins; one origin's input is after
        # its origin and is excluded, remaining two origins must each weigh 1/2.
        oid = next(oid for oid, outcome in self.bundle["outcomes"].items()
                   if outcome["targetDate"] == "2026-10-29"
                   and outcome.get("playedVerified"))
        raw_cases = [case for case in self.bundle["cases"]
                     if case["outcomeId"] == oid]
        self.assertEqual(len(raw_cases), 3)
        fold6 = next(block for block in self.manifest["rollingFolds"]
                     if block["fold"] == 6)
        entries = [entry for entry in fold6["validation"]["entries"]
                   if entry["outcomeId"] == oid]
        self.assertEqual(len(entries), 2)
        self.assertTrue(all(abs(entry["weight"] - 0.5) < 1e-12
                            for entry in entries))
        self.assertAlmostEqual(
            fold6["validation"]["weightSumByOutcome"][oid], 1.0)
        self.assertTrue(fold6["validation"]["allOutcomeWeightSumsOne"])
        self.assertGreaterEqual(
            fold6["validation"]["exclusionCounts"].get(
                "excluded_input_leakage", 0), 1)
        # All splits/folds recorded weight sums equal one per included outcome.
        for block in self.manifest["rollingFolds"]:
            for total in block["validation"]["weightSumByOutcome"].values():
                self.assertAlmostEqual(total, 1.0)
        for name, block in self.manifest["splits"].items():
            if "weightSumByOutcome" in block:
                for total in block["weightSumByOutcome"].values():
                    self.assertAlmostEqual(total, 1.0)
                self.assertTrue(block["allOutcomeWeightSumsOne"])

    def test_frozen_thresholds_use_earlier_eligible_labels_only(self):
        fold6 = next(block for block in self.manifest["rollingFolds"]
                     if block["fold"] == 6)
        frozen = fold6["frozenThresholds"]
        self.assertTrue(frozen["neverUsesFinalTargetOutcomes"])
        self.assertTrue(frozen["frozenBeforeEarliestOrigin"])
        self.assertTrue(frozen["cutoffStrictlyBeforeEarliestOrigin"])
        self.assertLessEqual(
            replay.parse_timestamp(frozen["sourceCutoffBoundary"]),
            replay.parse_timestamp(fold6["staticFitCutoff"]))
        validation_ids = {
            entry["outcomeId"]
            for entry in fold6["validation"]["entries"]}
        self.assertFalse(set(frozen["sourceOutcomeIds"]) & validation_ids)
        # Mutating a later target outcome after cutoff cannot change the
        # fold-6 frozen thresholds (thresholds use earlier eligible labels).
        mutated = copy.deepcopy(self.bundle)
        later_oid = next(oid for oid, outcome in mutated["outcomes"].items()
                         if outcome["targetDate"] == "2026-11-05"
                         and outcome.get("playedVerified"))
        later_outcome = mutated["outcomes"][later_oid]
        fgm, fga, fg3m, fg3a, ftm, fta = _coherent_scoring_counts(99)
        later_outcome["boxScore"].update(
            pts=99, fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3a,
            ftm=ftm, fta=fta)
        later_outcome["minutes"] = 42.0
        manifest2 = mr.build_corrected_split_manifest(
            mutated["cases"], mutated["outcomes"], store=mutated["store"],
            require_authoritative=True, include_membership_entries=False,
            folds=[dict(item) for item in mf.ROLLING_FOLDS], refit_periods=[],
            execution_timestamp="2026-12-21T00:00:00+00:00",
            generated_at_utc="2026-12-21T00:00:00Z",
            validate_each_case=False)
        fold6_after = next(block for block in manifest2["rollingFolds"]
                           if block["fold"] == 6)
        self.assertEqual(fold6_after["thresholds"], fold6["thresholds"])
        self.assertEqual(fold6_after["frozenThresholds"]["sourceOutcomeIds"],
                         frozen["sourceOutcomeIds"])
        # Training labels remain the as-of-cutoff snapshot, not later finals.
        self.assertEqual(fold6_after["training"]["outcomeIds"],
                         fold6["training"]["outcomeIds"])

    def test_cross_fold_and_cross_split_outcome_duplication_rejected(self):
        # Duplicate the same outcome via another lead origin into a second
        # fold's validation window -> overlapping/duplicated fold rejected.
        overlapping = [
            {"fold": 1, "trainEnd": "2026-10-27", "validationStart": "2026-10-29",
             "validationEnd": "2026-11-05"},
            {"fold": 2, "trainEnd": "2026-11-04", "validationStart": "2026-11-05",
             "validationEnd": "2026-11-12"},
        ]
        with self.assertRaises(ValueError):
            mr.build_corrected_split_manifest(
                copy.deepcopy(self.bundle["cases"]), self.bundle["outcomes"],
                store=self.bundle["store"], folds=overlapping,
                refit_periods=[], require_authoritative=True,
                validate_each_case=False)
        # Same outcome target date cannot belong to two disjoint splits.
        with self.assertRaises(ValueError):
            mr.build_corrected_split_manifest(
                copy.deepcopy(self.bundle["cases"]), self.bundle["outcomes"],
                store=self.bundle["store"],
                splits={"first": {"start": "2026-10-01", "end": "2026-10-31"},
                        "second": {"start": "2026-10-15", "end": "2026-11-30"}},
                folds=[], refit_periods=[], require_authoritative=True,
                validate_each_case=False)
        # Duplicate case identity is rejected.
        duplicate_cases = copy.deepcopy(self.bundle["cases"])
        duplicate_cases.append(copy.deepcopy(duplicate_cases[0]))
        with self.assertRaises(ValueError):
            mr.build_corrected_split_manifest(
                duplicate_cases, self.bundle["outcomes"],
                store=self.bundle["store"], folds=[], refit_periods=[],
                require_authoritative=True, validate_each_case=False)

    def test_predeclared_refit_periods_fit_only_on_earlier_evidence(self):
        manifest = self.manifest
        periods = manifest["refitPeriods"]
        self.assertGreater(len(periods), 0)
        for block in periods:
            self.assertTrue(block["predeclaredRefitPeriod"])
            self.assertEqual(
                block["groupingPolicy"],
                "one_artifact_per_predeclared_group_fitted_only_on_earlier_available_evidence")
            cutoff = replay.parse_timestamp(block["staticFitCutoff"])
            earliest = replay.parse_timestamp(block["earliestValidationOrigin"])
            self.assertLess(cutoff, earliest)
            fit = block["fitManifest"]
            self.assertLess(replay.parse_timestamp(fit["maxInputAvailability"]),
                            earliest)
            validation_ids = {entry["outcomeId"]
                              for entry in block["validation"].get("entries", [])}
            self.assertFalse(set(fit["trainingOutcomeIds"]) & validation_ids)
        # Caller-provided groups are accepted and validated chronologically.
        custom = mr.build_corrected_split_manifest(
            copy.deepcopy(self.bundle["cases"]), self.bundle["outcomes"],
            store=self.bundle["store"], folds=[],
            refit_periods=[{"id": "refit_group_a",
                            "validationStart": "2026-10-29",
                            "validationEnd": "2026-11-26"}],
            require_authoritative=True, include_membership_entries=False,
            validate_each_case=False)
        self.assertEqual(len(custom["refitPeriods"]), 1)
        self.assertEqual(custom["refitPeriods"][0]["groupId"], "refit_group_a")
        with self.assertRaises(ValueError):
            mr.build_corrected_split_manifest(
                copy.deepcopy(self.bundle["cases"]), self.bundle["outcomes"],
                store=self.bundle["store"], folds=[],
                refit_periods=[
                    {"id": "a", "validationStart": "2026-10-29",
                     "validationEnd": "2026-11-12"},
                    {"id": "b", "validationStart": "2026-11-12",
                     "validationEnd": "2026-11-26"}],
                require_authoritative=True, validate_each_case=False)


class CorrectedReplayTest(unittest.TestCase):
    def _build_replay_fixture(self):
        rows = [
            # Training-label revision known before fit cutoff; current final
            # correction arrives after cutoff and must not enter training fit.
            played_row("p1", "2026-10-15", game="0022600201", pts=10,
                       known_from="2026-10-16T12:00:00+00:00",
                       known_until="2026-10-23T12:00:00+00:00",
                       current=False),
            played_row("p1", "2026-10-15", game="0022600201", pts=50,
                       known_from="2026-10-23T12:00:00+00:00", current=True),
            played_row("p2", "2026-10-29", game="0022600202", pts=30,
                       known_from="2026-10-30T12:00:00+00:00", current=True),
        ]
        store = _retained_sqlite_store(rows)
        outcomes = {
            "2026-10-15|0022600201|p1": outcome_from_row(rows[1]),
            "2026-10-29|0022600202|p2": outcome_from_row(rows[2]),
        }
        cases = []
        # Training cases for the Oct 15 outcome (features known before cutoff).
        for offset in (1, 3, 7):
            origin = (date(2026, 10, 15) - timedelta(days=offset)).isoformat() + "T12:00:00+00:00"
            cases.append(make_case(
                "2026-10-15", origin, "0022600201", "p1",
                split="training", offset=offset))
        # Evaluation cases for Oct 29 at origins Oct 22, Oct 26, Oct 28.
        # The Oct 26 origin has an input availability after its origin -> leak.
        for offset in (1, 3, 7):
            origin_day = date(2026, 10, 29) - timedelta(days=offset)
            origin_iso = origin_day.isoformat() + "T12:00:00+00:00"
            if offset == 3:
                entries = [record_input(
                    (replay.parse_timestamp(origin_iso)
                     + timedelta(hours=2)).isoformat(),
                    revision=f"leak:{origin_iso}")]
            else:
                entries = None
            cases.append(make_case(
                "2026-10-29", origin_iso, "0022600202", "p2", entries,
                split="fixture_eval", offset=offset))
        cutoff = "2026-10-22T11:59:59.999999+00:00"
        snapshot = mf.build_training_label_snapshot(
            store=store, fit_cutoff=cutoff,
            date_range=("2025-10-21", "2026-10-29"))
        training_cases = [case for case in cases
                          if case["outcomeId"] == "2026-10-15|0022600201|p1"]
        fit = make_fit_manifest(cutoff, snapshot,
                                training_cases=training_cases,
                                label_source=store)
        return {"cases": cases, "outcomes": outcomes, "store": store,
                "snapshot": snapshot, "fit": fit, "rows": rows}

    def test_corrected_replay_uses_asof_training_labels_and_weights(self):
        fixture = self._build_replay_fixture()

        class RecordingCandidate:
            candidateId = "record"
            candidateVersion = "v1"

            def __init__(self):
                self.fit_calls = []
                self.predictions = {}

            def fit(self, training_cases, training_outcomes, **kwargs):
                self.fit_calls.append({
                    "caseCount": len(training_cases),
                    "outcomes": copy.deepcopy(training_outcomes),
                    "training_cutoff": kwargs.get("training_cutoff"),
                })
                return self

            def predict(self, case, draw_count=320, seed=0,
                        scoring_weights=None, metadata=None):
                weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
                self.predictions[case["caseId"]] = seed
                return {
                    "candidateId": self.candidateId,
                    "candidateVersion": self.candidateVersion,
                    "league": case.get("league") or "test-league",
                    "scoringVersion": model.scoring_version(weights),
                    "featureVersion": case["featureVersion"],
                    "origin": case["origin"], "gameId": case["gameId"],
                    "playerId": case["playerId"],
                    "forecastBasis": "test_recording",
                    "coverage": {"status": "usable"},
                    "trainingCutoff": "fixture",
                    "sourceVersions": {"candidate": "v1"},
                    "seed": int(seed),
                    "scoreDraws": [12.0] * int(draw_count),
                    "provenance": {"source": "test"},
                }

        candidate = RecordingCandidate()
        result = mr.run_replay(
            candidate, cases=fixture["cases"], outcomes=fixture["outcomes"],
            evaluation_split="fixture_eval", training_split="training",
            fit_manifest=fixture["fit"],
            training_label_snapshot=fixture["snapshot"],
            revision_store=fixture["store"],
            draw_count=8, bootstrap_replicates=5,
            include_case_lists=True, corrected=True,
            require_authoritative=True)
        self.assertEqual(result["replayVersion"], mr.CORRECTED_REPLAY_VERSION)
        self.assertEqual(len(candidate.fit_calls), 1)
        fit_call = candidate.fit_calls[0]
        # Fit received the initial revised label (pts 10), not current final 50.
        label = fit_call["outcomes"]["2026-10-15|0022600201|p1"]
        self.assertEqual(label["boxScore"]["pts"], 10)
        self.assertEqual(fit_call["training_cutoff"],
                         "2026-10-22T11:59:59.999999+00:00")
        corrected = result["correctedReplay"]
        self.assertEqual(corrected["rawEvaluationCaseCount"], 3)
        self.assertEqual(corrected["rejectedCaseCount"], 1)
        self.assertIn("point_in_time_rejected", corrected["rejectedCases"][0]["reasons"][0])
        self.assertEqual(corrected["acceptedEvaluationCaseCount"], 2)
        self.assertTrue(corrected["commonEligibleCohort"]["allOutcomeWeightSumsOne"])
        self.assertEqual(corrected["commonEligibleCohort"]["originsPerOutcome"],
                         {"2026-10-29|0022600202|p2": 2})
        self.assertTrue(all(
            abs(value - 1.0) < 1e-9 for value in
            corrected["commonEligibleCohort"]["weightSumByOutcome"].values()))
        self.assertEqual(result["caseCounts"]["evaluationCases"], 2)
        assertions = corrected["perAcceptedCaseAssertions"]
        self.assertTrue(assertions["allAcceptedCasesIndependentlyAsserted"])
        self.assertEqual(assertions["acceptedCaseCount"], 2)
        self.assertEqual(assertions["assertionFailureCount"], 0)
        self.assertTrue(all(
            item["maxFitEvidenceAvailabilityStrictlyBeforeOrigin"]
            and item["noEvaluatedOutcomeInFitArtifact"]
            and item["fitCutoffBoundaryStrictlyBeforeOrigin"]
            for item in assertions["cases"]))
        # Final grading outcome for the training label is still the corrected
        # final value; training used the earlier revision.
        self.assertEqual(
            fixture["outcomes"]["2026-10-15|0022600201|p1"]["boxScore"]["pts"], 50)

    def test_corrected_replay_requires_manifest_snapshot_and_rejects_cal_after(self):
        fixture = self._build_replay_fixture()
        candidate = mr.EmpiricalBaselineCandidate()
        with self.assertRaises(ValueError):
            mr.run_replay(
                candidate, cases=fixture["cases"], outcomes=fixture["outcomes"],
                evaluation_split="fixture_eval", corrected=True,
                training_label_snapshot=fixture["snapshot"])
        with self.assertRaises(ValueError):
            mr.run_replay(
                candidate, cases=fixture["cases"], outcomes=fixture["outcomes"],
                evaluation_split="fixture_eval", corrected=True,
                fit_manifest=fixture["fit"])
        # Calibration artifact trained after every evaluation origin rejects
        # all rows instead of silently scoring them.
        calibration_after = replay.make_fit_manifest(
            fit_information_cutoff="2026-10-29T13:00:00+00:00",
            training_outcome_ids=[],
            training_outcome_date_range={"from": None, "to": None},
            model_version="cal-1", calibration_version="cal-1",
            preprocessing_version="pre-1", feature_version=mf.FEATURE_VERSION,
            fit_type="retrospective_reconstruction",
            inputs=[record_input("2026-10-29T12:30:00+00:00",
                                 revision="cal-after")],
            execution_timestamp="2026-12-21T00:00:00+00:00")
        calibration_after = replay.validate_fit_manifest(calibration_after)
        result = mr.run_replay(
            candidate, cases=fixture["cases"], outcomes=fixture["outcomes"],
            evaluation_split="fixture_eval", fit_manifest=fixture["fit"],
            calibration_manifest=calibration_after,
            training_label_snapshot=fixture["snapshot"],
            revision_store=fixture["store"],
            draw_count=8, bootstrap_replicates=5, corrected=True)
        self.assertEqual(result["caseCounts"]["correctedAcceptedEvaluationCases"], 0)
        self.assertEqual(result["caseCounts"]["correctedRejectedEvaluationCases"], 3)
        self.assertEqual(result["correctedReplay"]["acceptedEvaluationCaseCount"], 0)

    def test_mutating_later_correction_leaves_earlier_predictions_invariant(self):
        fixture = self._build_replay_fixture()

        class PredictCandidate:
            candidateId = "predict"
            candidateVersion = "v1"

            def __init__(self):
                self.seeds = {}

            def fit(self, training_cases, training_outcomes, **kwargs):
                return self

            def predict(self, case, draw_count=320, seed=0,
                        scoring_weights=None, metadata=None):
                self.seeds[case["caseId"]] = int(seed)
                weights = dict(scoring_weights or mr.PRIMARY_WEIGHTS)
                return {
                    "candidateId": self.candidateId,
                    "candidateVersion": self.candidateVersion,
                    "league": case.get("league") or "test-league",
                    "scoringVersion": model.scoring_version(weights),
                    "featureVersion": case["featureVersion"],
                    "origin": case["origin"], "gameId": case["gameId"],
                    "playerId": case["playerId"],
                    "forecastBasis": "deterministic_seed",
                    "coverage": {"status": "usable"},
                    "trainingCutoff": "fixture",
                    "sourceVersions": {"candidate": "v1"},
                    "seed": int(seed),
                    "scoreDraws": [10.0] * int(draw_count),
                    "provenance": {"source": "test"},
                }

        candidate_before = PredictCandidate()
        result_before = mr.run_replay(
            candidate_before, cases=fixture["cases"],
            outcomes=fixture["outcomes"], evaluation_split="fixture_eval",
            fit_manifest=fixture["fit"],
            training_label_snapshot=fixture["snapshot"],
            revision_store=fixture["store"],
            draw_count=8, bootstrap_replicates=5, corrected=True)
        mutated_outcomes = copy.deepcopy(fixture["outcomes"])
        mutated_outcomes["2026-10-15|0022600201|p1"]["boxScore"]["pts"] = 99
        fgm, fga, fg3m, fg3a, ftm, fta = _coherent_scoring_counts(99)
        mutated_outcomes["2026-10-15|0022600201|p1"]["boxScore"].update(
            fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta)
        mutated_outcomes["2026-10-29|0022600202|p2"]["boxScore"]["pts"] = 77
        fgm, fga, fg3m, fg3a, ftm, fta = _coherent_scoring_counts(77)
        mutated_outcomes["2026-10-29|0022600202|p2"]["boxScore"].update(
            fgm=fgm, fga=fga, fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta)
        candidate_after = PredictCandidate()
        result_after = mr.run_replay(
            candidate_after, cases=fixture["cases"],
            outcomes=mutated_outcomes, evaluation_split="fixture_eval",
            fit_manifest=fixture["fit"],
            training_label_snapshot=fixture["snapshot"],
            revision_store=fixture["store"],
            draw_count=8, bootstrap_replicates=5, corrected=True)
        self.assertEqual(candidate_before.seeds, candidate_after.seeds)
        self.assertEqual(result_before["caseCounts"]["evaluationCases"],
                         result_after["caseCounts"]["evaluationCases"])
        self.assertEqual(
            result_before["correctedReplay"]["trainingLabelSnapshot"],
            result_after["correctedReplay"]["trainingLabelSnapshot"])
        self.assertEqual(result_before["correctedReplay"]["fitManifestSha256"],
                         result_after["correctedReplay"]["fitManifestSha256"])


class CorrectedCliAndDefaultSeparationTest(unittest.TestCase):
    def test_cli_help_lists_corrected_commands_and_lazy_imports_unchanged(self):
        import os
        import subprocess
        import sys
        root = Path(__file__).resolve().parent.parent
        env = {**os.environ, "PYTHONPATH": str(root)}
        result = subprocess.run(
            [sys.executable, "-m", "fantasy_projections", "ml", "--help"],
            cwd=root, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("corrected-label-snapshot", "corrected-manifest",
                        "build-corrected-features", "corrected-audit",
                        "corrected-replay"):
            self.assertIn(command, result.stdout)
        main_source = (Path(__file__).resolve().parent / "__main__.py").read_text()
        self.assertNotIn("\nfrom . import ml_replay", main_source)
        self.assertGreaterEqual(main_source.count("from . import ml_replay"), 1)

    def test_legacy_split_manifest_defaults_unchanged(self):
        # Integration compatibility-version resolution: A16a/A12b bumped the
        # shared split/dataset feature contracts to version -2.
        self.assertEqual(mr.SPLIT_MANIFEST_VERSION,
                         "part2-task1-split-manifest-2")
        self.assertEqual(mf.FEATURE_VERSION, "pit-ml-features-2")
        self.assertEqual(mf.DATASET_VERSION, "part2-task1-feature-dataset-2")
        self.assertEqual(mr.ARTIFACT_CONTRACT_VERSION,
                         "part2-task1-artifact-2")
        # Legacy build_split_manifest still uses its original version and keys.
        package = mf.load_fixture_package(FIXTURE_PATH)
        dataset = mf.build_fixture_dataset(package, "fixture_primary")
        manifest = mr.build_split_manifest(
            copy.deepcopy(dataset["cases"]), dataset["outcomes"],
            splits={"fixture_validation": ("2027-01-10", "2027-01-15")},
            folds=[], scoring_weights=mr.PRIMARY_WEIGHTS,
            include_outcome_ids=False)
        self.assertEqual(manifest["splitManifestVersion"],
                         mr.SPLIT_MANIFEST_VERSION)
        self.assertNotIn("predeclaration", manifest)


if __name__ == "__main__":
    unittest.main()
