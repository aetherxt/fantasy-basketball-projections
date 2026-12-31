"""Build the Part I.4 grading fixture from the synthetic capture fixture.

The forecast store / universe / capture manifest are copied from
``model/fixtures/prospective-2027/capture`` (produced by Part I.3).  This
script adds the separate final-label package (from the fixture label hints),
origin-known cohort flags, one role-trigger episode with follow-up labels for
the I.2 episode adapter, and ``expected.json`` with independently counted
denominators for the grader tests.

Run from the project root:
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
      model/fixtures/prospective-2027/grading/build_fixture.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import prospective_contract as pc  # noqa: E402

HERE = Path(__file__).resolve().parent
CAPTURE = HERE.parent / "capture"
GAME = "0022600478"
SEASON = "2027"
SCORING = "37f110a6426b573b"
TIPOFF = "2026-12-31T20:00:00Z"
SCHED_REV = "sched-fixture-20261230"
REVISION = "fixture-rev-1"
KNOWN = "2026-12-31T23:10:00Z"
PLAYED_REASON = "verified_played_final"

# (player, minutes, stats) -- canonical complete counts, FPTS rescored exactly.
PLAYED = {
    "900001": (32.0, dict(pts=18, fgm=7, fga=15, fg3m=2, fg3a=6, ftm=2, fta=2,
                          oreb=1, dreb=4, ast=4, stl=1, blk=0, tov=2, pf=2,
                          tf=0, ff=0)),
    "900003": (24.0, dict(pts=12, fgm=5, fga=10, fg3m=1, fg3a=3, ftm=1, fta=2,
                          oreb=0, dreb=3, ast=2, stl=0, blk=1, tov=1, pf=1,
                          tf=0, ff=0)),
    "900006": (28.0, dict(pts=15, fgm=6, fga=13, fg3m=2, fg3a=5, ftm=1, fta=1,
                          oreb=1, dreb=3, ast=3, stl=1, blk=0, tov=2, pf=2,
                          tf=0, ff=0)),
    "900007": (30.0, dict(pts=20, fgm=8, fga=16, fg3m=3, fg3a=7, ftm=1, fta=2,
                          oreb=0, dreb=5, ast=5, stl=0, blk=0, tov=2, pf=3,
                          tf=0, ff=0)),
    "900008": (22.0, dict(pts=10, fgm=4, fga=9, fg3m=1, fg3a=4, ftm=1, fta=1,
                          oreb=1, dreb=2, ast=2, stl=1, blk=0, tov=1, pf=1,
                          tf=0, ff=0)),
}
# Follow-up appearances for player 900001 (episode persistence labels only;
# not part of the captured H24 universe).
FOLLOWUP = [
    ("0022600500", "2027-01-02", "2027-01-03T00:00:00Z", 34.0,
     dict(pts=19, fgm=7, fga=15, fg3m=2, fg3a=6, ftm=3, fta=4, oreb=1, dreb=4,
          ast=4, stl=1, blk=0, tov=2, pf=2, tf=0, ff=0)),
    ("0022600501", "2027-01-03", "2027-01-04T00:00:00Z", 33.0,
     dict(pts=17, fgm=6, fga=14, fg3m=2, fg3a=5, ftm=3, fta=4, oreb=1, dreb=5,
          ast=4, stl=0, blk=0, tov=2, pf=2, tf=0, ff=0)),
    ("0022600502", "2027-01-04", "2027-01-05T00:00:00Z", 31.0,
     dict(pts=16, fgm=6, fga=13, fg3m=1, fg3a=5, ftm=3, fta=4, oreb=0, dreb=4,
          ast=3, stl=1, blk=0, tov=2, pf=2, tf=0, ff=0)),
]


def _label(player, state, *, minutes=None, box=None, target_date="2026-12-31",
           game=GAME, tipoff=TIPOFF, identity="original", known=KNOWN,
           evidence=None, reason=None):
    payload = pc.build_final_label(
        season=SEASON, gameId=game, playerId=player,
        targetDate=target_date, outcomeState=state,
        reason=reason or (PLAYED_REASON if state == "verified_played"
                          else {"verified_dnp": pc.REASON_VERIFIED_DNP,
                                "pending": "pending_final",
                                "missing": "missing_final",
                                "unverified": "unverified_final"}[state]),
        revisionId=REVISION, verifiedTipoffUtc=tipoff,
        scheduleRevision=SCHED_REV, scheduleIdentity=identity,
        finalEvidenceIds=evidence or [f"ev:final:{game}:{player}"],
        minutes=minutes, boxScore=box, fpts=None, knownFrom=known,
        provenance={
            "source": "synthetic_grading_fixture",
            "note": "fixture final label assembled from capture fixture hints",
            "tipoffStatus": ("final_verified" if state in (
                "verified_played", "verified_dnp") else
                "scheduled_origin_known" if state == "pending"
                else "unverified"),
        },
    )
    return payload


def build():
    store = HERE / "store"
    if store.exists():
        shutil.rmtree(store)
    store.mkdir(parents=True)
    for name in ("manifest.json", "forecast-records.jsonl", "append-log.jsonl"):
        shutil.copy2(CAPTURE / "store" / name, store / name)
    shutil.copy2(CAPTURE / "universe.jsonl", HERE / "universe.jsonl")
    capture_manifest = json.loads(
        (CAPTURE / "capture-manifest.json").read_text(encoding="utf-8"))
    capture_manifest["source"] = "synthetic_grading_fixture"
    capture_manifest["note"] = (
        "capture fixture exported by Part I.3; copied into the grading "
        "fixture for the Part I.4 dry-run")
    (HERE / "capture-manifest.json").write_text(
        json.dumps(capture_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    labels = []
    for player in ("900001", "900002", "900003", "900004", "900005",
                   "900006", "900007", "900008"):
        if player in PLAYED:
            minutes, box = PLAYED[player]
            identity = "revised" if player == "900007" else "original"
            tipoff = "2026-12-31T21:30:00Z" if player == "900007" else TIPOFF
            labels.append(_label(player, "verified_played", minutes=minutes,
                                 box=box, identity=identity, tipoff=tipoff))
        elif player == "900002":
            labels.append(_label(player, "verified_dnp"))
        elif player == "900004":
            labels.append(_label(player, "pending", tipoff=None))
        elif player == "900005":
            labels.append(_label(player, "missing", tipoff=None))
        else:
            raise AssertionError(player)
    for game, target_date, tipoff, minutes, box in FOLLOWUP:
        labels.append(_label(
            "900001", "verified_played", minutes=minutes, box=box,
            target_date=target_date, game=game, tipoff=tipoff,
            known="2027-01-05T12:00:00Z",
            evidence=[f"ev:final:{game}:900001"]))
    labels.sort(key=lambda row: row["playerGameKey"])
    labels_dir = HERE / "final-labels"
    labels_dir.mkdir(exist_ok=True)
    import hashlib
    labels_bytes = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in labels).encode()
    (labels_dir / "final-labels.jsonl").write_bytes(labels_bytes)
    labels_sha = hashlib.sha256(labels_bytes).hexdigest()
    evidence = []
    seen = set()
    for row in labels:
        for ev in row["finalEvidenceIds"]:
            if (ev, row["playerGameKey"]) not in seen:
                seen.add((ev, row["playerGameKey"]))
                evidence.append({"evidenceId": ev,
                                 "playerGameKey": row["playerGameKey"]})
    manifest = {
        "packageVersion": pc.FINAL_PACKAGE_VERSION,
        "contractVersion": pc.CONTRACT_VERSION,
        "generatedAtUtc": "2026-12-31T23:30:00Z",
        "protocol": {"id": "prospective-grading-fixture",
                     "version": 1, "part": "I.4",
                     "status": "draft", "frozenAtUtc": None},
        "scoring": pc.scoring_block(),
        "sourceHashes": {"synthetic:grading-fixture":
                         labels_sha},
        "finalEvidence": evidence,
        "labelRevisionIds": [REVISION],
        "labelsSha256": labels_sha,
        "labelCount": len(labels),
    }
    (labels_dir / "final-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    cohorts = {}
    for player in ("900001", "900002", "900003", "900004", "900005",
                   "900006", "900007", "900008"):
        pg = f"{SEASON}|{GAME}|{player}"
        is_debut = player == "900003"
        is_role = player == "900001"
        cohorts[pg] = {
            "priorPlayed": 0 if is_debut else (8 if is_role else 20),
            "bioAvailable": True,
            "firstSeasonYear": 2026 if is_debut else 2020,
            "trueRookie": is_debut,
            "debut": is_debut,
            "debutOrNoPriorPlayed": is_debut,
            "firstAppearances": False,
            "injuryReturn": False,
            "roleExpansion": is_role,
            "roleContraction": False,
            "stableRole": not is_role,
            "controls": {"oneGameSpike": False, "hotShootingTrigger": False,
                         "overtimeTrigger": False,
                         "teammateAbsenceOpening": False},
            "oneGameSpike": False, "hotShootingTrigger": False,
            "overtimeTrigger": False, "teammateAbsenceOpening": False,
        }
    (HERE / "cohorts.json").write_text(
        json.dumps(cohorts, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    episodes = {
        "note": "one origin-known role-expansion trigger for player 900001; "
                "follow-up outcomes for 2026-12-31 and 2027-01-02..04 are in "
                "final-labels.jsonl",
        "episodes": [{
            "episodeKey": "role|900001|2026-12-29|0022600460|expansion",
            "eventType": "roleExpansion",
            "cohort": "roleExpansion",
            "playerId": "900001",
            "triggerDate": "2026-12-29",
            "triggerGameId": "0022600460",
            "direction": "expansion",
            "triggerTypes": ["minutes_jump_up"],
            "triggerVerified": True,
            "triggerKnownAt": "2026-12-30T14:16:22Z",
            "trailingMinutesMean": 20.0,
            "trailingOpportunityMean": 12.0,
            "trailingFptsMean": 18.0,
            "season": SEASON,
            "block": "all",
        }],
    }
    (HERE / "episodes.json").write_text(
        json.dumps(episodes, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    expected = {
        "note": "independently counted denominators for the synthetic grading "
                "fixture; no DB and no capture run involved",
        "fullEligibleDistinctOutcomes": 8,
        "primaryEligibleDistinctOutcomes": 7,
        # Cohort-level exclusions from the primary score: revised game
        # identity.  The late-issuance case stays in the primary eligible
        # cohort with its arm records excluded ("excluded") and is absent from
        # matched performance.
        "excludedFromPrimary": {
            "excluded_revised_game_identity": 1,
        },
        "excludedPlayerGames": [f"{SEASON}|{GAME}|900007"],
        "armRecordExclusions": {
            "excluded_late_issuance": 1,
        },
        "outcomeStatesFullEligible": {
            "verified_played": 5, "verified_dnp": 1, "pending": 1,
            "missing": 1, "unverified": 0},
        "outcomeStatesPrimaryEligible": {
            "verified_played": 4, "verified_dnp": 1, "pending": 1,
            "missing": 1, "unverified": 0},
        # Full eligible cohort coverage keeps each arm's raw publication
        # category; cohort-level exclusions (revised identity) are reported in
        # excludedFromPrimary and do not rewrite the arm's issuance.  The
        # late-issuance pair is excluded at the record level ("excluded").
        "coverageFullEligible": {
            "released_baseline": {
                "issued": 4, "fallback": 1, "official_zero": 1,
                "diagnostic": 0, "abstained": 1, "error": 0, "missing": 0,
                "excluded": 1},
            "recent_workload": {
                "issued": 5, "fallback": 0, "official_zero": 1,
                "diagnostic": 0, "abstained": 0, "error": 0, "missing": 1,
                "excluded": 1},
        },
        # Primary eligible cohort = full cohort minus revised-identity /
        # unverified-tipoff cases (900007 only).  The late-issuance case
        # (900006) stays in the cohort with its arm records excluded.
        "coveragePrimaryEligible": {
            "released_baseline": {
                "issued": 3, "fallback": 1, "official_zero": 1,
                "diagnostic": 0, "abstained": 1, "error": 0, "missing": 0,
                "excluded": 1},
            "recent_workload": {
                "issued": 4, "fallback": 0, "official_zero": 1,
                "diagnostic": 0, "abstained": 0, "error": 0, "missing": 1,
                "excluded": 1},
        },
        "coveragePrimaryBucketsByPlayer": {
            "released_baseline": {
                "900001": "issued", "900002": "official_zero",
                "900003": "abstained", "900004": "fallback",
                "900005": "issued", "900006": "excluded",
                "900008": "issued"},
            "recent_workload": {
                "900001": "issued", "900002": "official_zero",
                "900003": "issued", "900004": "issued",
                "900005": "issued", "900006": "excluded",
                "900008": "missing"},
        },
        "matchedPairs": 1,
        "matchedPairPlayerGames": [f"{SEASON}|{GAME}|900001"],
        "releaseEligiblePairs": 0,
        "standaloneVerifiedPlayedCases": {
            "released_baseline": 2,
            "recent_workload": 2,
        },
        "standalonePlayerGames": {
            "released_baseline": [f"{SEASON}|{GAME}|900001",
                                  f"{SEASON}|{GAME}|900008"],
            "recent_workload": [f"{SEASON}|{GAME}|900001",
                                f"{SEASON}|{GAME}|900003"],
        },
        "officialZeroPolicy": {
            "released_baseline": {"officialZeroCases": 1,
                                  "onVerifiedDnp": 1,
                                  "onVerifiedPlayed": 0},
            "recent_workload": {"officialZeroCases": 1,
                                "onVerifiedDnp": 1, "onVerifiedPlayed": 0},
        },
        "releaseConclusion": "invalid_comparator",
        "episodeCount": 1,
    }
    (HERE / "expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "labels": len(labels), "labelsSha256": labels_sha,
        "universe": str(HERE / "universe.jsonl"),
        "storeManifest": str(store / "manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    build()
