"""Build the deterministic synthetic successor (protocol v2) H24 fixture.

The fixture is entirely synthetic and data-free: no database, no live capture
store and no real player data are read.  It exercises the successor protocol
surface end to end for the Fix 4 dry-run and tests:

* two captured H24 slots in the v2 study window
  (``H24@2027-01-01T18:00:00Z`` game 0022600492 and
  ``H24@2027-01-02T00:00:00Z`` game 0022600493), using the Fix 1 evidence
  contract: records carry origin-known issue evidence only, and the distinct
  publication commit time lives on the capture-manifest slot
  (``actualCommitUtc`` / ``publishedAtUtc`` / ``publication.actualCommitUtc`` /
  ``timing.actualCommitUtc``);
* a label-derived missed H24 slot inside the v2 window
  (``H24@2027-01-01T22:00:00Z``, game 0022600494) with two label-derived
  cases; the labels are the only evidence for that slot, and the missed slot
  is reported separately from capture-conditional coverage denominators;
* fit-cutoff release denials under the v2 rolling rule: a baseline cutoff at
  the record origin (``fit_cutoff_not_before_record_origin``), a baseline
  cutoff below the baseline floor (``fit_cutoff_before_declared_floor``), and
  a record-level commit time that crosses the publication window
  (``publication_commit_outside_origin_window``);
* baseline component fallbacks and component statuses in
  ``provenance.fitComponents`` (closing/role/matchup applied and unavailable
  counts, ``DISCIPLINE_PARTIALLY_VERIFIED`` and ``GAME_TOTALS_FALLBACK``),
  plus one baseline abstention that is not covered and not zero-filled;
* follow-up labels outside the v2 window and for a captured game, which must
  not be counted as additional missed slots.

The records carry serving/non-diagnostic provenance and a production-equivalent
baseline calibration classification so the same fixture can be rebuilt in a
temporary directory under a *frozen* v2 protocol to exercise release-eligible
pairs; the checked-in fixture is built under the draft v2 protocol and is
labelled a dry-run fixture (``notRealEvidence``).

Run from the project root::

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        model/fixtures/prospective-2027/successor/build_fixture.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402
from model import prospective_protocol as pp  # noqa: E402

HERE = Path(__file__).resolve().parent
SEASON = "2027"
REVISION = "successor-fixture-rev-1"
SCHED = "sched-2026-310cc487147829e0"
BASELINE_FIT = "2026-12-31T00:00:00Z"      # slot A baseline prefix fit
BASELINE_FIT_B = "2027-01-01T00:00:00Z"    # slot B baseline prefix fit
CANDIDATE_FIT = "2026-12-09T12:00:00Z"     # pinned Task 2 artifact cutoff
BASELINE_CAL_FIT = "2026-12-15T00:00:00Z"
DRAFT_PROTOCOL_PATH = (
    "implementation/prospective-2027/protocol/protocol.v2-draft.json")

SLOT_A = {
    "gameId": "0022600492",
    "origin": "2027-01-01T18:00:00Z",
    "tipoff": "2027-01-02T18:00:00Z",
    "target": "2027-01-02",
    "issue": "2027-01-01T18:01:12Z",
    "commit": "2027-01-01T18:01:14Z",
    "consumed": "2027-01-01T17:58:00Z",
    "scheduleKnownFrom": "2027-01-01T12:00:00Z",
    "knownDateBound": "2026-12-31",
    "baselineFit": BASELINE_FIT,
}
SLOT_B = {
    "gameId": "0022600493",
    "origin": "2027-01-02T00:00:00Z",
    "tipoff": "2027-01-03T00:00:00Z",
    "target": "2027-01-03",
    "issue": "2027-01-02T00:00:58Z",
    "commit": "2027-01-02T00:01:00Z",
    "consumed": "2027-01-01T23:58:00Z",
    "scheduleKnownFrom": "2027-01-01T18:00:00Z",
    "knownDateBound": "2027-01-01",
    "baselineFit": BASELINE_FIT_B,
}
MISSED_GAME = "0022600494"
MISSED_TIPOFF = "2027-01-02T22:00:00Z"       # H24 origin 2027-01-01T22:00:00Z
MISSED_TARGET = "2027-01-02"
OUTSIDE_FOLLOWUP = {
    "gameId": "0022600500",
    "tipoff": "2027-01-01T20:00:00Z",        # H24 origin 2026-12-31T20:00:00Z
    "target": "2027-01-01",
}
CAPTURED_FOLLOWUP = {
    "gameId": "0022600493",
    "tipoff": "2027-01-03T00:00:00Z",        # H24 origin 2027-01-02T00:00:00Z
    "target": "2027-01-03",
}

# Canonical complete boxes (FPTS is resolved exactly by the contract scorer).
BOX_A = dict(pts=18, fgm=7, fga=15, fg3m=2, fg3a=6, ftm=2, fta=2, oreb=1,
             dreb=4, ast=4, stl=1, blk=0, tov=2, pf=2, tf=0, ff=0)
BOX_B = dict(pts=12, fgm=5, fga=10, fg3m=1, fg3a=3, ftm=1, fta=2, oreb=0,
             dreb=3, ast=2, stl=0, blk=1, tov=1, pf=1, tf=0, ff=0)
BOX_C = dict(pts=15, fgm=6, fga=13, fg3m=2, fg3a=5, ftm=1, fta=1, oreb=1,
             dreb=3, ast=3, stl=1, blk=0, tov=2, pf=2, tf=0, ff=0)

# Per-case spec.  ``outcome`` is verified_played / verified_dnp / pending;
# ``box``/``minutes`` populate verified_played labels.
CASES = {
    "960001": {
        "slot": "A", "outcome": "verified_played", "box": BOX_A,
        "minutes": 32.0, "baseline": "issued", "candidate": "issued",
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 24.0, "baseline_minutes": 31.0,
        "candidate_fpts": 25.0, "candidate_minutes": 32.0,
    },
    "960002": {
        "slot": "A", "outcome": "verified_played", "box": BOX_B,
        "minutes": 24.0, "baseline": "fallback", "candidate": "issued",
        "fallback_reason": "DISCIPLINE_PARTIALLY_VERIFIED",
        "closing": "unavailable_no_closing_windows", "role": "applied",
        "matchup": "applied",
        "baseline_fpts": 17.0, "baseline_minutes": 25.0,
        "candidate_fpts": 19.0, "candidate_minutes": 27.0,
        "roleExpansion": True,
    },
    "960003": {
        "slot": "A", "outcome": "verified_dnp", "baseline": "fallback",
        "candidate": "issued",
        "fallback_reason": "GAME_TOTALS_FALLBACK",
        "closing": "applied", "role": "unavailable_no_valid_minutes",
        "matchup": "applied",
        "baseline_fpts": 11.0, "baseline_minutes": 18.0,
        "candidate_fpts": 12.0, "candidate_minutes": 19.0,
    },
    "960004": {
        "slot": "A", "outcome": "pending", "baseline": "issued",
        "candidate": "issued",
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 21.0, "baseline_minutes": 29.0,
        "candidate_fpts": 22.0, "candidate_minutes": 30.0,
    },
    "960005": {
        "slot": "A", "outcome": "verified_played", "box": BOX_C,
        "minutes": 27.0, "baseline": "abstained",
        "abstain_reason": "abstained_no_personal_history",
        "candidate": "issued",
        "closing": "unavailable_no_closing_windows",
        "role": "unavailable_no_valid_minutes", "matchup": "applied",
        "candidate_fpts": 18.0, "candidate_minutes": 28.0,
        "debut": True,
    },
    "960006": {
        "slot": "A", "outcome": "verified_played", "box": BOX_A,
        "minutes": 33.0, "baseline": "fallback", "candidate": "issued",
        "fallback_reason": "DISCIPLINE_PARTIALLY_VERIFIED",
        "closing": "unavailable_no_closing_windows", "role": "applied",
        "matchup": "applied",
        "baseline_fpts": 26.0, "baseline_minutes": 34.0,
        "candidate_fpts": 27.0, "candidate_minutes": 33.0,
    },
    "960007": {
        "slot": "A", "outcome": "verified_played", "box": BOX_B,
        "minutes": 25.0, "baseline": "issued", "candidate": "issued",
        "baseline_fit": SLOT_A["origin"],       # == origin: denied
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 18.0, "baseline_minutes": 26.0,
        "candidate_fpts": 20.0, "candidate_minutes": 27.0,
    },
    "960009": {
        "slot": "A", "outcome": "verified_played", "box": BOX_A,
        "minutes": 31.0, "baseline": "issued", "candidate": "issued",
        # Record-level commit evidence crosses the +/-30 min window; the
        # other slot A records rely on the slot-level commit time.
        "record_commit": "2027-01-01T18:35:00Z",
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 23.0, "baseline_minutes": 30.0,
        "candidate_fpts": 24.0, "candidate_minutes": 31.0,
    },
    "960011": {
        "slot": "B", "outcome": "verified_played", "box": BOX_C,
        "minutes": 28.0, "baseline": "issued", "candidate": "issued",
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 22.0, "baseline_minutes": 29.0,
        "candidate_fpts": 23.0, "candidate_minutes": 29.0,
    },
    "960012": {
        "slot": "B", "outcome": "verified_played", "box": BOX_A,
        "minutes": 34.0, "baseline": "fallback", "candidate": "issued",
        "fallback_reason": "DISCIPLINE_PARTIALLY_VERIFIED",
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 27.0, "baseline_minutes": 35.0,
        "candidate_fpts": 28.0, "candidate_minutes": 34.0,
    },
    "960013": {
        "slot": "B", "outcome": "verified_played", "box": BOX_B,
        "minutes": 23.0, "baseline": "issued", "candidate": "issued",
        # Below the baseline rolling floor 2026-12-15T00:00:00Z: denied.
        "baseline_fit": "2026-12-14T23:59:59Z",
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 16.0, "baseline_minutes": 24.0,
        "candidate_fpts": 18.0, "candidate_minutes": 25.0,
    },
    "960014": {
        "slot": "B", "outcome": "pending", "baseline": "issued",
        "candidate": "issued",
        "closing": "applied", "role": "applied", "matchup": "applied",
        "baseline_fpts": 20.0, "baseline_minutes": 28.0,
        "candidate_fpts": 21.0, "candidate_minutes": 29.0,
    },
}
CASE_ORDER = list(CASES)
DRAW_COUNT = pc.DRAW_COUNT


def _draws(value):
    return [float(value)] * DRAW_COUNT


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _protocol_block(protocol, protocol_sha256, protocol_path, status):
    header = protocol["protocol"]
    return {
        "id": header["id"],
        "version": header["version"],
        "part": header.get("part"),
        "name": header.get("name"),
        "status": status,
        "frozenAtUtc": header.get("frozenAtUtc"),
        "sha256": protocol_sha256,
        "rulesSha256": protocol.get("rulesSha256"),
        "path": protocol_path,
    }


def _case(slot, player):
    return pc.build_case(
        season=SEASON, gameId=slot["gameId"], playerId=player,
        slotName="H24", scheduledOriginUtc=slot["origin"],
        scheduledTipoffUtc=slot["tipoff"], targetDate=slot["target"])


def _universe_row(case):
    return {
        "caseKey": case["caseKey"],
        "season": case["season"],
        "gameId": case["gameId"],
        "playerId": case["playerId"],
        "league": case["league"],
        "scoringRevision": case["scoringRevision"],
        "slotName": case["slotName"],
        "scheduledOriginUtc": case["scheduledOriginUtc"],
        "scheduledTipoffUtc": case.get("scheduledTipoffUtc"),
        "targetDate": case.get("targetDate"),
        "originSlot": case["originSlot"],
        "scheduleRevision": SCHED,
    }


def _publication(issue, *, commit=None):
    payload = {
        "actualIssueUtc": issue,
        "wallClockUtc": issue,
        "withinPublicationWindow": True,
        "beforeVerifiedTipoff": True,
        "lateIssuance": False,
        "clockMode": "live",
        "diagnosticCapture": False,
        "auditedTimingOverride": False,
    }
    if commit is not None:
        payload["actualCommitUtc"] = commit
    return payload


def _baseline_provenance(spec, slot, issue, *, record_commit=None):
    statuses = {
        "closingStatus": spec["closing"],
        "roleStatus": spec["role"],
        "matchupStatus": spec["matchup"],
    }
    publication = _publication(issue, commit=record_commit)
    return {
        "kind": "serving",
        "source": (
            "synthetic successor fixture: released_baseline production-"
            "equivalent reference (not a real serving output)"),
        "modelVersion": "quarter-role-closing-6",
        "calibration": {
            "applied": True,
            "classification": "historically_reconstructable_reference",
            "source": "successor_fixture_reference",
            "version": "quarter-role-closing-5",
            "fitCutoffUtc": BASELINE_CAL_FIT,
            "diagnosticOnly": False,
            "approximations": [],
        },
        "consumedEvidence": {
            "originSlot": f"H24@{slot['origin']}",
            "knownDateBound": slot["knownDateBound"],
            "scheduleRevision": SCHED,
            "scheduleKnownFrom": slot["scheduleKnownFrom"],
            "snapshotRevision": "successor-fixture-snapshot-1",
            "snapshotIssuedAt": slot["consumed"],
            "injuryReplayDigest": "successor-fixture-injury-1",
            "injurySelectedAvailability": "origin_known",
            "scoringVersion": pc.SCORING_REVISION,
            "databaseSha256": "f" * 64,
            "evidenceIds": [
                f"successor-fixture:schedule:{SCHED}",
                "successor-fixture:snapshot:successor-fixture-snapshot-1",
            ],
            "publication": publication,
        },
        "configuration": {
            "classification": "historically_reconstructable_reference",
            "productionEquivalent": True,
            "diagnosticOnly": False,
            "applied": statuses,
            "approximations": [],
        },
        "fitComponents": {
            "calibrationArtifact": {
                "applied": True,
                "version": "quarter-role-closing-5",
                "fitCutoff": BASELINE_CAL_FIT,
                "source": "successor_fixture_reference",
            },
            "prefixFits": {
                "fitMode": "retrospective_prefix_fit",
                "knownDateBound": slot["knownDateBound"],
                "effectiveFitCutoffUtc": spec.get(
                    "baseline_fit", slot["baselineFit"]),
                "modelProvenance": {
                    "archivedArtifactCutoff": "2026-12-30",
                    "availableAt": "2026-12-30T14:16:22Z",
                },
            },
            "role": spec["role"],
            "matchup": spec["matchup"],
            "closing": spec["closing"],
            "injury": "not_applicable",
        },
        "originKnown": {
            "officialStatus": None,
            "officialRuleApplied": False,
            "source": "synthetic successor fixture",
        },
        "caseSeed": 20270101,
        "drawCount": DRAW_COUNT,
        "universeVersion": "origin-universe-1",
        "fixture": "successor-v2-synthetic",
        "note": "Synthetic successor fixture row; not a real serving output and "
                "not real evidence.",
    }


def _candidate_provenance(spec, slot, issue):
    publication = _publication(issue)
    return {
        "kind": "serving",
        "source": (
            "synthetic successor fixture: pinned recent_workload reference "
            "(not a real serving output)"),
        "modelVersion": "recent-workload-ref-1",
        "calibration": {
            "applied": False,
            "reason": "pinned Task 2 recent-workload artifact, uncalibrated",
            "source": "successor_fixture_reference",
            "fitCutoffUtc": CANDIDATE_FIT,
            "diagnosticOnly": False,
        },
        "consumedEvidence": {
            "originSlot": f"H24@{slot['origin']}",
            "knownDateBound": slot["knownDateBound"],
            "scheduleRevision": SCHED,
            "scheduleKnownFrom": slot["scheduleKnownFrom"],
            "snapshotRevision": "successor-fixture-snapshot-1",
            "snapshotIssuedAt": slot["consumed"],
            "injuryReplayDigest": "successor-fixture-injury-1",
            "injurySelectedAvailability": "origin_known",
            "scoringVersion": pc.SCORING_REVISION,
            "databaseSha256": "f" * 64,
            "evidenceIds": [
                f"successor-fixture:schedule:{SCHED}",
                "successor-fixture:snapshot:successor-fixture-snapshot-1",
            ],
            "publication": publication,
        },
        "fitComponents": {
            "recent": {
                "artifactVersion": "recent-workload-ref-1",
                "priorFitCutoffUtc": CANDIDATE_FIT,
                "tuningSha256": "a" * 64,
                "recentParamsSha256": "b" * 64,
                "refit": False,
            },
            "fallback": {
                "priorSource": "retained Task 2 prior pool",
                "rowsUsed": 12,
                "leaguePoolFallback": False,
            },
        },
        "originKnown": {
            "officialStatus": None,
            "officialRuleApplied": False,
            "source": "synthetic successor fixture",
        },
        "caseSeed": 20270102,
        "drawCount": DRAW_COUNT,
        "universeVersion": "origin-universe-1",
        "fixture": "successor-v2-synthetic",
        "note": "Synthetic successor fixture row; not a real serving output and "
                "not real evidence.",
    }


def _store_manifest(protocol, protocol_block, *, protocol_path,
                    fixture_label):
    slot_b = dict(SLOT_B)
    source_hashes = {
        "successor-fixture:schedule": _sha256_bytes(
            ("schedule:" + SCHED).encode("utf-8")),
        "successor-fixture:snapshot": _sha256_bytes(
            b"successor-fixture-snapshot-1"),
        "successor-fixture:artifacts": _sha256_bytes(
            b"successor-fixture-artifacts"),
    }
    return pc.build_manifest(
        protocol=protocol_block,
        representation={
            "version": "aligned-draws-1",
            "drawCount": DRAW_COUNT,
            "drawIds": f"0..{DRAW_COUNT - 1}",
            "fields": ["minutes", "fpts"],
            "alignedAcrossArms": True,
            "pairedSeeds": True,
            "caseSeedPolicy": "deterministic synthetic per-case seed",
        },
        scoring=pc.scoring_block(),
        candidateArtifacts={
            "released_baseline": {
                "version": "quarter-role-closing-6",
                "sha256": "1" * 64,
            },
            "recent_workload": {
                "version": "recent-workload-ref-1",
                "sha256": "2" * 64,
            },
        },
        sourceHashes=source_hashes,
        fitHashes={
            "released_baseline": {
                "sha256": "3" * 64,
                "cutoffUtc": slot_b["baselineFit"],
                "calibrationArtifactFitCutoff": BASELINE_CAL_FIT,
                "policy": "rolling per-origin v2 fitCutoffPolicy: calibrated "
                          "artifact 2026-12-15T00:00:00Z + prefix fits at the "
                          "origin's known-date bound; effective cutoff recorded "
                          "per record",
            },
            "recent_workload": {
                "sha256": "4" * 64,
                "cutoffUtc": CANDIDATE_FIT,
                "priorFitCutoffUtc": CANDIDATE_FIT,
                "policy": "pinned Task 2 recent-workload artifact fit cutoff "
                          "2026-12-09T12:00:00Z; no prospective refit",
            },
        },
        originPolicy={
            "primarySlot": "H24",
            "slotOffsetHours": 24.0,
            "publicationToleranceMinutes": 30.0,
            "requirePublicationBeforeTipoff": True,
            "secondarySlots": ["H3", "H48"],
            "originRule": "scheduled origin = origin-known tipoff - 24 h",
        },
        cutoffPolicy={
            "fitCutoffPolicy": {
                "mode": "rolling",
                "floorUtc": pp.FIT_CUTOFF_FLOOR_UTC,
                "perArmFloorUtc": {
                    "released_baseline": pp.BASELINE_FIT_FLOOR_UTC,
                    "recent_workload": pp.FIT_CUTOFF_FLOOR_UTC,
                },
                "rule": "per-record fitCutoffUtc strictly before its own "
                        "scheduled origin, at/above the arm floor, not after "
                        "issue/commit",
            },
            "fitCutoff": "rolling per-origin v2 fitCutoffPolicy (floor "
                         "2026-12-09T12:00:00Z; baseline floor "
                         "2026-12-15T00:00:00Z); see protocol.fitCutoffPolicy",
            "consumedSourceCutoff": "min(scheduled origin, observed-at of the "
                                    "consistent DB snapshot); never after the "
                                    "origin slot",
            "lateCorrections": "retain original forecasts; never retro-edit "
                               "records",
        },
        seed={
            "bootstrapSeed": pc.BOOTSTRAP_SEED,
            "bootstrapReplicates": pc.BOOTSTRAP_REPLICATES,
            "caseSeedPolicy": "deterministic synthetic per-case seed",
            "pairedAcrossArms": True,
            "drawIds": f"0..{DRAW_COUNT - 1}",
        },
        eligibility={
            "season": SEASON,
            "seasonType": "regular",
            "league": pc.PRIMARY_LEAGUE,
            "scoringRevision": pc.SCORING_REVISION,
            "universeRule": "synthetic origin-known H24 universe for the fixed "
                            "successor dry-run fixture",
            "independentOfArmForecast": True,
        },
        labels={"finalLabelPackage": "separate (grader input)",
                "producer": "model.fixtures.prospective-2027.successor",
                "diagnosticOnly": False},
        extra={
            "storeVersion": pp.SUCCESSOR_STORE_VERSION,
            "fixture": {"label": fixture_label,
                        "syntheticOnly": True, "notRealEvidence": True,
                        "protocolPath": protocol_path},
        },
    )


def _build_records(manifest, cases_by_player, protocol):
    records = []
    for player in CASE_ORDER:
        spec = CASES[player]
        slot = SLOT_A if spec["slot"] == "A" else SLOT_B
        case = cases_by_player[player]
        issue = slot["issue"]
        evidence_ids = [
            f"successor-fixture:schedule:{SCHED}",
            "successor-fixture:snapshot:successor-fixture-snapshot-1",
        ]
        # Baseline arm.
        base_fit = spec.get("baseline_fit", slot["baselineFit"])
        base_status = spec["baseline"]
        baseline_result = None
        baseline_reason = None
        fallback = None
        if base_status in ("issued", "fallback"):
            baseline_result = {
                "drawIds": list(range(DRAW_COUNT)),
                "minutes": _draws(spec["baseline_minutes"]),
                "fpts": _draws(spec["baseline_fpts"]),
            }
            if base_status == "fallback":
                baseline_reason = spec["fallback_reason"]
                fallback = {
                    "reason": spec["fallback_reason"],
                    "source": "released_baseline_component_fallback",
                    "version": "quarter-role-closing-6",
                }
        elif base_status == "abstained":
            baseline_reason = spec["abstain_reason"]
        baseline_prov = _baseline_provenance(
            spec, slot, issue,
            record_commit=spec.get("record_commit"))
        records.append(pc.build_forecast_record(
            manifest=manifest, case=case, arm="released_baseline",
            forecastRevision=1, actualIssueUtc=issue,
            verifiedTipoffUtc=slot["tipoff"], scheduleRevision=SCHED,
            fitCutoffUtc=base_fit, consumedSourceCutoffUtc=slot["consumed"],
            evidenceIds=evidence_ids + [
                "successor-fixture:artifact:released_baseline"],
            provenance=baseline_prov, status=base_status,
            reason=baseline_reason, result=baseline_result,
            fallback=fallback))
        # Candidate arm (issued for every synthetic case).
        candidate_prov = _candidate_provenance(spec, slot, issue)
        candidate_result = {
            "drawIds": list(range(DRAW_COUNT)),
            "minutes": _draws(spec["candidate_minutes"]),
            "fpts": _draws(spec["candidate_fpts"]),
        }
        records.append(pc.build_forecast_record(
            manifest=manifest, case=case, arm="recent_workload",
            forecastRevision=1, actualIssueUtc=issue,
            verifiedTipoffUtc=slot["tipoff"], scheduleRevision=SCHED,
            fitCutoffUtc=CANDIDATE_FIT,
            consumedSourceCutoffUtc=slot["consumed"],
            evidenceIds=evidence_ids + [
                "successor-fixture:artifact:recent_workload"],
            provenance=candidate_prov, status="issued",
            reason=None, result=candidate_result))
    records.sort(key=lambda record: (
        record["case"]["scheduledOriginUtc"],
        record["case"]["gameId"], record["case"]["playerId"],
        record["arm"]))
    return records


def _label(player, *, game, tipoff, target, state, box=None, minutes=None,
           known="2027-01-03T23:10:00Z", pending_tipoff=False):
    evidence = ([f"ev:final:{game}:{player}"]
                if state in ("verified_played", "verified_dnp")
                else [f"ev:coverage:{game}:{player}:pending"])
    return pc.build_final_label(
        season=SEASON, gameId=game, playerId=player, targetDate=target,
        outcomeState=state,
        reason=(pc.REASON_VERIFIED_PLAYED if state == "verified_played"
                else pc.REASON_VERIFIED_DNP if state == "verified_dnp"
                else "pending_final"),
        revisionId=REVISION,
        verifiedTipoffUtc=(tipoff if state in ("verified_played",
                                               "verified_dnp")
                           else (tipoff if pending_tipoff else None)),
        scheduleRevision=SCHED, scheduleIdentity="original",
        finalEvidenceIds=evidence, minutes=minutes,
        boxScore=box, fpts=None, knownFrom=known,
        provenance={
            "source": "synthetic_successor_fixture",
            "note": "synthetic final label for the successor v2 dry-run "
                    "fixture; not real data",
            "tipoffStatus": ("final_verified" if state in (
                "verified_played", "verified_dnp") else
                "scheduled_origin_known"),
        })


def _build_labels():
    labels = []
    for player in CASE_ORDER:
        spec = CASES[player]
        slot = SLOT_A if spec["slot"] == "A" else SLOT_B
        known = ("2027-01-03T23:10:00Z" if spec["slot"] == "A"
                 else "2027-01-04T23:10:00Z")
        if spec["outcome"] == "verified_played":
            labels.append(_label(
                player, game=slot["gameId"], tipoff=slot["tipoff"],
                target=slot["target"], state="verified_played",
                box=spec["box"], minutes=spec["minutes"], known=known))
        elif spec["outcome"] == "verified_dnp":
            labels.append(_label(
                player, game=slot["gameId"], tipoff=slot["tipoff"],
                target=slot["target"], state="verified_dnp", known=known))
        else:
            labels.append(_label(
                player, game=slot["gameId"], tipoff=slot["tipoff"],
                target=slot["target"], state="pending",
                known="2027-01-02T19:00:00Z" if spec["slot"] == "A"
                else "2027-01-03T01:00:00Z"))
    # Follow-up label for a captured game (must not become a missed slot).
    labels.append(_label(
        "960001", game=CAPTURED_FOLLOWUP["gameId"],
        tipoff=CAPTURED_FOLLOWUP["tipoff"], target=CAPTURED_FOLLOWUP["target"],
        state="verified_played", box=BOX_C, minutes=30.0,
        known="2027-01-04T23:10:00Z"))
    # Follow-up label before the v2 study start (predecessor-gap region; must
    # not be counted as a v2 missed slot).
    labels.append(_label(
        "960001", game=OUTSIDE_FOLLOWUP["gameId"],
        tipoff=OUTSIDE_FOLLOWUP["tipoff"],
        target=OUTSIDE_FOLLOWUP["target"], state="verified_played",
        box=BOX_A, minutes=31.0, known="2027-01-02T23:10:00Z"))
    # Missed-slot evidence: two labels for an uncaptured H24 game in the v2
    # window (origin 2027-01-01T22:00:00Z).  One verified played, one pending
    # with a scheduled origin-known tipoff.
    labels.append(_label(
        "960101", game=MISSED_GAME, tipoff=MISSED_TIPOFF,
        target=MISSED_TARGET, state="verified_played", box=BOX_B,
        minutes=26.0, known="2027-01-03T23:10:00Z"))
    labels.append(_label(
        "960102", game=MISSED_GAME, tipoff=MISSED_TIPOFF,
        target=MISSED_TARGET, state="pending", known="2027-01-02T19:00:00Z",
        pending_tipoff=True))
    labels.sort(key=lambda row: row["playerGameKey"])
    return labels


def _build_cohorts():
    cohorts = {}
    for player in CASE_ORDER:
        spec = CASES[player]
        slot = SLOT_A if spec["slot"] == "A" else SLOT_B
        pg = pc.player_game_key(SEASON, slot["gameId"], player)
        is_debut = bool(spec.get("debut"))
        is_role = bool(spec.get("roleExpansion"))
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
            "controls": {
                "oneGameSpike": False, "hotShootingTrigger": False,
                "overtimeTrigger": False, "teammateAbsenceOpening": False,
            },
            "oneGameSpike": False, "hotShootingTrigger": False,
            "overtimeTrigger": False, "teammateAbsenceOpening": False,
        }
    return cohorts


def build_package(output_dir, *, protocol=None, protocol_sha256=None,
                  protocol_path=None, protocol_status=None,
                  fixture_label="successor-v2-dry-run-fixture",
                  write_expected=True, write_readme=True,
                  write_checksums=True, record_mutator=None):
    """Write the successor fixture package to ``output_dir``; return expected.

    ``protocol`` defaults to the draft v2 protocol.  Pass a frozen v2
    protocol plus its on-disk sha256 to build the same synthetic package in a
    temporary directory for frozen-release assertions.  ``record_mutator``
    (tests only) receives each built record and may return a modified copy;
    its content hash is recomputed before the store append.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    protocol = protocol or pp.build_protocol(version=2)
    status = protocol_status or protocol["protocol"]["status"]
    header = protocol["protocol"]
    frozen_at = header.get("frozenAtUtc")
    if frozen_at:
        protocol_block = {
            "id": header["id"], "version": header["version"],
            "part": header.get("part"), "name": header.get("name"),
            "status": "frozen", "frozenAtUtc": frozen_at,
            "sha256": protocol_sha256,
            "rulesSha256": protocol["rulesSha256"],
            "path": protocol_path,
        }
    else:
        protocol_block = _protocol_block(
            protocol, protocol_sha256, protocol_path or DRAFT_PROTOCOL_PATH,
            status)

    cases_by_player = {}
    for player in CASE_ORDER:
        slot = SLOT_A if CASES[player]["slot"] == "A" else SLOT_B
        cases_by_player[player] = _case(slot, player)
    cases = [cases_by_player[player] for player in CASE_ORDER]
    rows = [_universe_row(case) for case in cases]

    manifest = _store_manifest(
        protocol, protocol_block, protocol_path=protocol_path or
        DRAFT_PROTOCOL_PATH, fixture_label=fixture_label)
    records = _build_records(manifest, cases_by_player, protocol)
    if record_mutator is not None:
        mutated_records = []
        for record in records:
            updated = record_mutator(record)
            if updated is None:
                updated = record
            else:
                updated = dict(updated)
                updated["contentSha256"] = pc.forecast_content_sha256(updated)
            mutated_records.append(updated)
        records = mutated_records
    store = output / "store"
    if store.exists():
        for child in store.iterdir():
            if child.is_file():
                child.unlink()
    pc.append_forecast_records(
        store, records, manifest=manifest, now=SLOT_A["issue"])

    # Universe export.
    universe_path = output / "universe.jsonl"
    universe_bytes = "".join(
        json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
    universe_path.write_bytes(universe_bytes)
    rows_by_slot = {}
    for row in rows:
        rows_by_slot.setdefault(row["originSlot"], []).append(row)
    records_by_slot = {}
    for record in records:
        records_by_slot.setdefault(
            record["case"]["originSlot"], []).append(record)
    store_manifest_disk = json.loads(
        (store / "manifest.json").read_text(encoding="utf-8"))
    records_sha = _sha256_bytes((store / "forecast-records.jsonl").read_bytes())
    universe_sha = _sha256_bytes(universe_bytes)

    from model import pretip_grade as g  # local import: builder helper only
    slots = []
    for slot in (SLOT_A, SLOT_B):
        origin_slot = f"H24@{slot['origin']}"
        slot_rows = sorted(rows_by_slot[origin_slot],
                           key=lambda row: (row["gameId"], row["playerId"]))
        slot_records = records_by_slot[origin_slot]
        case_keys = sorted(row["caseKey"] for row in slot_rows)
        status_counts = {}
        for arm in ("released_baseline", "recent_workload"):
            arm_counts = {}
            for record in slot_records:
                if record["arm"] != arm:
                    continue
                arm_counts[record["status"]] = arm_counts.get(
                    record["status"], 0) + 1
            status_counts[arm] = dict(sorted(arm_counts.items()))
        slots.append({
            "slotName": "H24",
            "offsetHours": 24.0,
            "scheduledOriginUtc": slot["origin"],
            "originSlot": origin_slot,
            "scheduledTipoffUtc": slot["tipoff"],
            "targetDate": slot["target"],
            "targetDates": [slot["target"]],
            "scheduleRevision": SCHED,
            "scheduleKnownFrom": slot["scheduleKnownFrom"],
            "gameIds": sorted({row["gameId"] for row in slot_rows}),
            "games": [{
                "gameId": slot["gameId"],
                "scheduledTipoffUtc": slot["tipoff"],
                "targetDate": slot["target"],
                "eligiblePlayerCount": len(slot_rows),
            }],
            "excludedGames": [],
            "eligiblePlayers": sorted({row["playerId"] for row in slot_rows}),
            "eligibleCaseCount": len(slot_rows),
            "caseKeys": case_keys,
            "caseKeysSha256": g._case_keys_sha(case_keys),
            "universeRowsSha256": g._canonical_slot_universe_sha(slot_rows),
            "universeRowCount": len(slot_rows),
            "universeVersion": "origin-universe-1",
            "actualIssueUtc": slot["issue"],
            "publishedAtUtc": slot["commit"],
            "actualCommitUtc": slot["commit"],
            "consumedSourceCutoffUtc": slot["consumed"],
            "timing": {
                "actualIssueUtc": slot["issue"],
                "actualCommitUtc": slot["commit"],
                "clockMode": "live",
                "issueSource": "wall_clock",
                "commitEvidence": "capture-manifest.slot.actualCommitUtc",
            },
            "publication": {
                "withinWindow": True,
                "beforeTipoff": True,
                "lateIssuance": False,
                "toleranceMinutes": 30.0,
                "wallClockUtc": slot["issue"],
                "actualCommitUtc": slot["commit"],
                "committedAtUtc": slot["commit"],
                "clockMode": "live",
                "diagnosticCapture": False,
                "auditedTimingOverride": False,
            },
            "records": {"count": len(slot_records),
                        "recordsSha256": records_sha},
            "storeRecordsSha256": records_sha,
            "statusCounts": status_counts,
            "source": {"kind": "synthetic_successor_fixture",
                       "syntheticOnly": True, "notRealEvidence": True},
        })
    capture_manifest = {
        "schemaVersion": "prospective-2027-capture-manifest-1",
        "generatedAtUtc": SLOT_A["issue"],
        "updatedAtUtc": SLOT_B["commit"],
        "producer": "model.fixtures.prospective-2027.successor.build_fixture",
        "fixture": True,
        "syntheticOnly": True,
        "notRealEvidence": True,
        "storeDir": str(output / "store"),
        "storeManifestSha256": pc.manifest_sha256(store_manifest_disk),
        "protocol": protocol_block,
        "protocolSha256": protocol_sha256 if frozen_at else None,
        "arms": ["released_baseline", "recent_workload"],
        "drawCount": DRAW_COUNT,
        "scoringRevision": pc.SCORING_REVISION,
        "universe": {
            "path": str(universe_path),
            "sha256": universe_sha,
            "rowCount": len(rows),
        },
        "slots": slots,
        "capturePolicy": {
            "schemaVersion": "prospective-2027-capture-manifest-1",
            "actualIssueUtc": "real wall-clock UTC at publication (synthetic "
                              "fixed clock in this fixture)",
            "commitEvidence": "distinct publication commit time on the "
                              "capture-manifest slot: actualCommitUtc / "
                              "publishedAtUtc / publication.actualCommitUtc / "
                              "timing.actualCommitUtc; forecast records carry "
                              "origin-known issue evidence only",
            "universeRule": "origin-known schedule x roster snapshot; "
                            "independent of arm forecastability",
        },
        "source": {"kind": "synthetic_successor_fixture",
                   "syntheticOnly": True, "notRealEvidence": True},
    }
    (output / "capture-manifest.json").write_text(
        json.dumps(capture_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    # Final-label package.
    labels = _build_labels()
    labels_bytes = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in labels).encode("utf-8")
    labels_dir = output / "final-labels"
    labels_dir.mkdir(exist_ok=True)
    (labels_dir / "final-labels.jsonl").write_bytes(labels_bytes)
    labels_sha = _sha256_bytes(labels_bytes)
    evidence = []
    seen = set()
    for row in labels:
        for evidence_id in row["finalEvidenceIds"]:
            pair = (evidence_id, row["playerGameKey"])
            if pair in seen:
                continue
            seen.add(pair)
            evidence.append({"evidenceId": evidence_id,
                             "playerGameKey": row["playerGameKey"]})
    label_manifest = {
        "packageVersion": pc.FINAL_PACKAGE_VERSION,
        "contractVersion": pc.CONTRACT_VERSION,
        "generatedAtUtc": "2027-01-04T23:30:00Z",
        "protocol": {
            "id": header["id"], "version": header["version"],
            "part": header.get("part"), "name": header.get("name"),
            "status": status, "frozenAtUtc": frozen_at,
            "rulesSha256": protocol["rulesSha256"],
            "sha256": protocol_sha256 if frozen_at else None,
        },
        "scoring": pc.scoring_block(),
        "sourceHashes": {"synthetic:successor-fixture": labels_sha},
        "finalEvidence": evidence,
        "labelRevisionIds": [REVISION],
        "labelsSha256": labels_sha,
        "labelCount": len(labels),
        "fixture": True,
        "syntheticOnly": True,
        "notRealEvidence": True,
    }
    (labels_dir / "final-manifest.json").write_text(
        json.dumps(label_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    cohorts = _build_cohorts()
    (output / "cohorts.json").write_text(
        json.dumps(cohorts, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    expected = _expected(
        protocol=protocol, records=records, capture_manifest=capture_manifest,
        label_manifest=label_manifest)
    if write_expected:
        (output / "expected.json").write_text(
            json.dumps(expected, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    if write_readme:
        (output / "README.md").write_text(_README, encoding="utf-8")
    if write_checksums:
        _write_checksums(output)
    return expected


def _expected(*, protocol, records, capture_manifest, label_manifest):
    slot_origins = sorted(entry["scheduledOriginUtc"]
                          for entry in capture_manifest["slots"])
    iso_weeks = sorted({
        pe.iso_week(SLOT_A["target"] if CASES[player]["slot"] == "A"
                    else SLOT_B["target"]) for player in CASE_ORDER})
    return {
        "fixture": "successor-v2-two-slot",
        "protocolVersion": protocol["protocol"]["version"],
        "protocolRulesSha256": protocol["rulesSha256"],
        "firstEligibleSlotUtc": protocol["firstEligibleSlotUtc"],
        "capturedSlots": [f"H24@{origin}" for origin in slot_origins],
        "fullEligibleDistinctOutcomes": 12,
        "primaryEligibleDistinctOutcomes": 12,
        "isoWeeks": iso_weeks,
        "outcomeStates": {
            "verified_played": 9, "verified_dnp": 1, "pending": 2,
            "missing": 0, "unverified": 0,
        },
        "coverageFullEligible": {
            "released_baseline": {
                "issued": 7, "fallback": 4, "official_zero": 0,
                "diagnostic": 0, "abstained": 1, "error": 0, "missing": 0,
                "excluded": 0,
            },
            "recent_workload": {
                "issued": 12, "fallback": 0, "official_zero": 0,
                "diagnostic": 0, "abstained": 0, "error": 0, "missing": 0,
                "excluded": 0,
            },
        },
        "coveragePrimaryEligible": {
            "released_baseline": {
                "issued": 7, "fallback": 4, "official_zero": 0,
                "diagnostic": 0, "abstained": 1, "error": 0, "missing": 0,
                "excluded": 0,
            },
            "recent_workload": {
                "issued": 12, "fallback": 0, "official_zero": 0,
                "diagnostic": 0, "abstained": 0, "error": 0, "missing": 0,
                "excluded": 0,
            },
        },
        "releaseEligibleCategories": {
            "released_baseline": {
                "issued": 7, "fallback": 3, "official_zero": 0,
                "diagnostic": 0, "abstained": 0, "error": 0, "missing": 0,
                "excluded": 0,
            },
            "recent_workload": {
                "issued": 12, "fallback": 0, "official_zero": 0,
                "diagnostic": 0, "abstained": 0, "error": 0, "missing": 0,
                "excluded": 0,
            },
        },
        "fallbackReasons": {
            "released_baseline": {
                "DISCIPLINE_PARTIALLY_VERIFIED": 3,
                "GAME_TOTALS_FALLBACK": 1,
            },
            "recent_workload": {},
        },
        "matchedPairs": 8,
        "explicitPairs": 8,
        "draftReleaseEligiblePairs": 0,
        "frozenReleaseEligiblePairs": 5,
        "frozenReleaseExplicitPairs": 5,
        "releaseDenialCases": {
            "960007": {
                "arm": "released_baseline",
                "reason": "fit_cutoff_not_before_record_origin",
                "originSlot": f"H24@{SLOT_A['origin']}",
            },
            "960009": {
                "arm": "released_baseline",
                "reason": "publication_commit_outside_origin_window",
                "originSlot": f"H24@{SLOT_A['origin']}",
            },
            "960013": {
                "arm": "released_baseline",
                "reason": "fit_cutoff_before_declared_floor",
                "originSlot": f"H24@{SLOT_B['origin']}",
            },
        },
        "baselineComponentFallbacks": {
            "fallbackCount": 4,
            "fallbackReasons": {
                "DISCIPLINE_PARTIALLY_VERIFIED": 3,
                "GAME_TOTALS_FALLBACK": 1,
            },
            "abstainedCount": 1,
            "abstentionReasons": {"abstained_no_personal_history": 1},
            "components": {
                "closing": {"applied": 9, "unavailable": 3},
                "role": {"applied": 10, "unavailable": 2},
                "matchup": {"applied": 12, "unavailable": 0},
            },
        },
        "coverageAccountancy": {
            "capturedSlots": 2,
            "capturedEligibleCases": 12,
            "missedSlots": 1,
            "missedSlotOrigins": ["2027-01-01T22:00:00Z"],
            "labelDerivedMissedSlots": 1,
            "labelDerivedMissedCasesLowerBound": 2,
            "missedSlotsEnterCoverageDenominators": False,
            "predecessorGap": {
                "slotsListed": 10,
                "capturedSlots": 1,
                "uncapturedSlots": 9,
                "v1EligibleCasesThrough2026-12-31T02:00:00Z": 354,
                "v1UncapturedCasesThrough2026-12-31T02:00:00Z": 306,
                "uncapturedCasesKnown": 350,
            },
        },
        "labelCount": label_manifest["labelCount"],
        "baselineRecords": 12,
        "candidateRecords": 12,
        "recordCount": len(records),
    }


_README = """# Successor (protocol v2) synthetic H24 fixture

Deterministic, entirely synthetic dry-run fixture for the Part I Fix 4
successor protocol (`protocol.version=2`, `firstEligibleSlotUtc=2027-01-01T18:00:00Z`).
No database, capture store or real player data is read; the footer marks the
fixture `syntheticOnly`/`notRealEvidence` and it can never qualify a model for
release.

Contents:

- `store/` — synthetic two-slot forecast store (24 records / 12 cases, both
  arms).  Records carry the Fix 1 origin-known issue evidence contract and
  serving/non-diagnostic provenance; the distinct publication commit time is
  on the capture-manifest slot (`actualCommitUtc` / `publishedAtUtc` /
  `publication.actualCommitUtc` / `timing.actualCommitUtc`).
- `universe.jsonl`, `capture-manifest.json` — 12 universe rows over two
  captured H24 slots in the v2 study window:
  `H24@2027-01-01T18:00:00Z` (game `0022600492`, target `2027-01-02`, 8 cases)
  and `H24@2027-01-02T00:00:00Z` (game `0022600493`, target `2027-01-03`,
  4 cases).
- `final-labels/` — separate final-label package (16 labels): 9 verified
  played outcomes, 1 verified DNP, 2 pending captured targets, 1 follow-up on a
  captured game (not a missed slot), 1 follow-up before the v2 study start
  (predecessor-gap region, not a v2 missed slot), and 2 labels for the
  uncaptured game `0022600494` (tipoff `2027-01-02T22:00:00Z`, H24 origin
  `2027-01-01T22:00:00Z`) that derive one missed H24 slot inside the v2
  window.
- `cohorts.json` — origin-known cohort flags for the 12 cases (one debut
  `960005`, one role expansion `960002`, stable role otherwise).
- `expected.json` — independently counted denominators and expectations,
  including draft vs frozen release pair counts, the three release-denial
  cases and the missed-slot/accountancy counts.
- `build_fixture.py` — deterministic builder.  Re-run from the project root:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \\
  model/fixtures/prospective-2027/successor/build_fixture.py
```

The builder also accepts a frozen v2 protocol + on-disk sha256
(`build_package(tmp, protocol=frozen, protocol_sha256=..., protocol_path=...)`)
so tests can rebuild the same synthetic package in a temporary directory for
release-eligibility assertions.

Release semantics exercised:

- Under the **draft** v2 protocol dry-run: 8 diagnostic matched pairs and 0
  release-eligible pairs (`protocol_not_frozen` global reason); fit/timing
  denial reasons are still attached to the three bad baseline records.
- Under a **frozen** v2 protocol: 8 diagnostic matched pairs and 5
  release-eligible pairs; the three baseline records stay release-denied:
  - `960007`: `fitCutoffUtc` equals the record origin
    (`fit_cutoff_not_before_record_origin`);
  - `960009`: record-level commit evidence `2027-01-01T18:35:00Z` crosses the
    +/-30 min publication window (`publication_commit_outside_origin_window`);
  - `960013`: baseline `fitCutoffUtc=2026-12-14T23:59:59Z` is below the
    baseline rolling floor `2026-12-15T00:00:00Z`
    (`fit_cutoff_before_declared_floor`).
- Baseline component fallbacks: 4 fallback rows (`DISCIPLINE_PARTIALLY_VERIFIED`
  3, `GAME_TOTALS_FALLBACK` 1) and 1 abstention (`abstained_no_personal_history`,
  not covered, not zero-filled); component statuses: closing 9 applied / 3
  unavailable, role 10 / 2, matchup 12 / 0.
- Missed slots: 1 label-derived missed slot in the v2 window
  (`H24@2027-01-01T22:00:00Z`, 2 label-derived cases lower bound), reported
  separately from the capture-conditional coverage denominators (12 captured
  cases); the protocol's declared predecessor gap (10 slots, 9 uncaptured,
  306/354 v1-eligible cases through 2026-12-31T02:00:00Z, 23:00Z v1 first
  pair captured) is reported as historical gap evidence only.

Dry-run command:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \\
  -m model.pretip_grade grade \\
  --fixture model/fixtures/prospective-2027/successor \\
  --protocol implementation/prospective-2027/protocol/protocol.v2-draft.json \\
  --out-root data/eval/prospective-2027/grading/dry-run-v2
```
"""


def _write_checksums(directory):
    directory = Path(directory)
    entries = sorted(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
        and "__pycache__" not in path.parts
        and not path.name.endswith(".pyc")
        and not path.name.startswith("."))
    lines = []
    for relative in entries:
        digest = _sha256_bytes((directory / relative).read_bytes())
        lines.append(f"{digest}  {relative}")
    (directory / "SHA256SUMS").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    target = Path(argv[0]) if argv else HERE
    expected = build_package(
        target, protocol=pp.build_protocol(version=2),
        protocol_path=DRAFT_PROTOCOL_PATH)
    print(json.dumps({
        "fixture": str(target),
        "recordCount": expected["recordCount"],
        "matchedPairs": expected["matchedPairs"],
        "frozenReleaseEligiblePairs": expected["frozenReleaseEligiblePairs"],
        "missedSlots": expected["coverageAccountancy"]["missedSlots"],
        "baselineFallbacks": expected["baselineComponentFallbacks"][
            "fallbackCount"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
