"""Regression tests for the Part I.4 prospective H24 grader and protocol.

Covers: protocol build/validate/freeze ordering; the versioned grading fixture
(pair + candidate-only debut denominators, official zero, fallback, pending,
missing, late issuance, revised identity); strict threshold ties; DNP vs
pending vs missing; latest common eligible origin; secondary lead windows
outside primary aggregates; corrected-final regrade idempotency; invalid
comparator / diagnostic arm exclusion; no final-label leakage into forecasts;
duplicate replay; and DB verified-final ingestion (including as-of corrected
finals and schedule revisions) on a synthetic SQLite snapshot.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sqlite3
import tempfile
import unittest
import copy
import contextlib
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "grading"
CAPTURE_FIXTURE = ROOT / "model" / "fixtures" / "prospective-2027" / "capture"

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import pretip_grade as g  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_protocol as pp  # noqa: E402

SEASON = "2027"
GAME = "0022600478"
TIPOFF = "2026-12-31T20:00:00Z"
ORIGIN = "2026-12-30T20:00:00Z"
SCHED = "sched-fixture-20261230"
T0 = "2026-12-30T14:16:00+00:00"

# Canonical complete boxes with exact FPTS values (closed-form verified).
ZERO_BOX = dict(pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0, oreb=0,
                dreb=0, ast=0, stl=0, blk=0, tov=0, pf=1, tf=0, ff=0)
TIE_10_6_BOX = dict(pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0, oreb=3,
                    dreb=0, ast=0, stl=3, blk=3, tov=1, pf=1, tf=0, ff=0)
TIE_16_5_BOX = dict(pts=0, fgm=0, fga=0, fg3m=0, fg3a=0, ftm=0, fta=0, oreb=0,
                    dreb=6, ast=6, stl=3, blk=3, tov=0, pf=1, tf=0, ff=0)
NORMAL_BOX = dict(pts=14, fgm=5, fga=11, fg3m=2, fg3a=5, ftm=2, fta=2, oreb=1,
                  dreb=4, ast=3, stl=1, blk=0, tov=2, pf=2, tf=0, ff=0)


def _origin_for(tipoff, *, hours=24.0):
    return pc.iso_utc(pc.parse_utc(tipoff) - timedelta(hours=hours))


def _case(player, *, game=GAME, tipoff=TIPOFF, slot="H24", origin=None,
          target="2026-12-31", hours=24.0):
    if origin is None:
        origin = _origin_for(tipoff, hours=hours)
    return pc.build_case(
        season=SEASON, gameId=game, playerId=player, slotName=slot,
        scheduledOriginUtc=origin, scheduledTipoffUtc=tipoff,
        targetDate=target)


def _draws(value, n=pc.DRAW_COUNT):
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)] * n


def _calibration(arm, *, classification=None, applied=None, diagnostic_only=None,
                 reason=None):
    if arm == "released_baseline":
        payload = {"applied": True,
                   "classification": classification or
                   "historically_reconstructable_reference",
                   "source": "test-serving-reference"}
    else:
        if classification is None:
            payload = {"applied": False,
                       "reason": reason or "pinned Task 2 artifact, "
                                           "uncalibrated"}
        else:
            payload = {"applied": True, "classification": classification,
                       "source": "test-serving-reference"}
    if diagnostic_only is not None:
        payload["diagnosticOnly"] = diagnostic_only
    return payload


def _provenance(arm, *, kind="serving", classification=None, applied=None,
                diagnostic_only=None, diagnostic=None, reason=None):
    payload = {
        "kind": kind,
        "source": "test-fixture",
        "modelVersion": ("quarter-role-closing-6"
                         if arm == "released_baseline"
                         else "recent-workload-ref-1"),
        "calibration": _calibration(
            arm, classification=classification, applied=applied,
            diagnostic_only=diagnostic_only, reason=reason),
        "consumedEvidence": {
            "evidenceIds": ["ev:test:schedule", "ev:test:roster"],
            "cutoffs": {"schedule": "origin"},
        },
    }
    if diagnostic is not None:
        payload["diagnostic"] = diagnostic
    return payload


def _manifest(*, protocol=None):
    protocol = protocol or {"id": pp.PROTOCOL_ID, "version": 1,
                            "status": "draft"}
    return pc.build_manifest(
        protocol=protocol,
        candidateArtifacts={
            "released_baseline": {"version": "quarter-role-closing-6"},
            "recent_workload": {"version": "recent-workload-ref-1"},
            "diagnostic_arm": {"version": "diagnostic-ref-1"},
        },
        sourceHashes={"test:source": "a" * 64},
        fitHashes={
            "released_baseline": {"sha256": "b" * 64,
                                  "cutoffUtc": "2026-12-16T00:00:00Z"},
            "recent_workload": {"sha256": "c" * 64,
                                "cutoffUtc": "2026-12-09T12:00:00Z"},
        },
        originPolicy={
            "primarySlot": "H24", "slotOffsetHours": 24,
            "publicationToleranceMinutes": 30,
            "requirePublicationBeforeTipoff": True,
            "secondarySlots": ["H3", "H48"],
        },
        cutoffPolicy={
            "fitCutoff": "strictly before the first origin",
            "consumedSourceCutoff": "not after the scheduled origin slot",
            "lateCorrections": "retain original forecasts",
        })


def _write_universe(path, cases):
    rows = []
    for case in cases:
        rows.append({
            "caseKey": case["caseKey"], "season": case["season"],
            "gameId": case["gameId"], "playerId": case["playerId"],
            "league": case["league"],
            "scoringRevision": case["scoringRevision"],
            "slotName": case["slotName"],
            "scheduledOriginUtc": case["scheduledOriginUtc"],
            "scheduledTipoffUtc": case.get("scheduledTipoffUtc"),
            "targetDate": case.get("targetDate"),
            "originSlot": case["originSlot"],
            "scheduleRevision": SCHED,
        })
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _build_store(root, cases, specs, *, protocol=None):
    store = Path(root) / "store"
    store.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(protocol=protocol)
    records = []
    for spec in specs:
        case = spec["case"]
        arm = spec["arm"]
        origin = pc.parse_utc(case["scheduledOriginUtc"])
        issue = spec.get("issue") or pc.iso_utc(origin + timedelta(minutes=5))
        status = spec.get("status", "issued")
        reason = spec.get("reason")
        result = None
        if status in ("issued", "fallback"):
            result = {
                "drawIds": list(range(pc.DRAW_COUNT)),
                "minutes": _draws(spec.get("minutes", 20.0)),
                "fpts": _draws(spec.get("fpts", 10.0)),
            }
        elif status == "official_status_zero":
            reason = reason or pc.REASON_OFFICIAL_ZERO
            result = {
                "drawIds": list(range(pc.DRAW_COUNT)),
                "minutes": [0.0] * pc.DRAW_COUNT,
                "fpts": [0.0] * pc.DRAW_COUNT,
            }
        elif status in ("abstained", "error"):
            reason = reason or ("abstained_no_personal_history"
                                if status == "abstained"
                                else "provider_error")
        elif status == "diagnostic":
            result = {
                "drawIds": list(range(pc.DRAW_COUNT)),
                "minutes": _draws(spec.get("minutes", 20.0)),
                "fpts": _draws(spec.get("fpts", 10.0)),
            }
        provenance = spec.get("provenance")
        if provenance is None:
            provenance = _provenance(
                arm, kind=spec.get("kind", "serving"),
                classification=spec.get("classification"),
                diagnostic_only=spec.get("diagnosticOnly"),
                diagnostic=spec.get("diagnostic"))
        else:
            provenance = copy.deepcopy(provenance)
        consumed = provenance.get("consumedEvidence")
        if isinstance(consumed, dict):
            publication = dict(consumed.get("publication") or {})
            commit = spec.get("commit") or pc.iso_utc(
                pc.parse_utc(issue) + timedelta(seconds=1))
            tipoff = spec.get("tipoff", case.get(
                "scheduledTipoffUtc") or TIPOFF)
            publication.update({
                "actualIssueUtc": issue,
                "actualCommitUtc": commit,
                "withinPublicationWindow": pc.within_publication_window(
                    issue, case["scheduledOriginUtc"]),
                "beforeVerifiedTipoff": pc.parse_utc(issue) <
                pc.parse_utc(tipoff),
                "lateIssuance": pc.parse_utc(issue) >= pc.parse_utc(tipoff),
            })
            publication.update(spec.get("publication") or {})
            consumed["publication"] = publication
            provenance["consumedEvidence"] = consumed
        extra = {}
        if spec.get("late"):
            extra["lateIssuance"] = True
        record = pc.build_forecast_record(
            manifest=manifest, case=case, arm=arm,
            forecastRevision=spec.get("revision", 1),
            actualIssueUtc=issue,
            verifiedTipoffUtc=spec.get("tipoff", case.get(
                "scheduledTipoffUtc") or TIPOFF),
            scheduleRevision=spec.get("scheduleRevision", SCHED),
            fitCutoffUtc=spec.get("fitCutoff", "2026-12-16T00:00:00Z"),
            consumedSourceCutoffUtc=spec.get(
                "consumed", pc.iso_utc(origin - timedelta(minutes=2))),
            evidenceIds=spec.get("evidenceIds",
                                 ["ev:test:schedule", "ev:test:roster"]),
            provenance=provenance, status=status, reason=reason,
            result=result, fallback=spec.get("fallback"),
            diagnostic=spec.get("diagnostic"), extra=extra or None)
        records.append(record)
    pc.append_forecast_records(store, records, manifest=manifest)
    return store, manifest


def _build_labels(root, specs, *, directory=None):
    labels_dir = Path(directory or (Path(root) / "final-labels"))
    labels_dir.mkdir(parents=True, exist_ok=True)
    labels = []
    for spec in specs:
        state = spec.get("state", "verified_played")
        game = spec.get("game", GAME)
        player = spec["player"]
        target = spec.get("target", "2026-12-31")
        tipoff = spec.get("tipoff", TIPOFF)
        identity = spec.get("identity", "original")
        minutes = spec.get("minutes")
        box = spec.get("box")
        if state == "verified_played" and box is None:
            box = ZERO_BOX
            minutes = 0.0 if minutes is None else minutes
        if state == "verified_played" and minutes is None:
            minutes = 20.0
        reason = spec.get("reason")
        if reason is None:
            reason = {
                "verified_played": pc.REASON_VERIFIED_PLAYED,
                "verified_dnp": pc.REASON_VERIFIED_DNP,
                "pending": "pending_final",
                "missing": "missing_final",
                "unverified": "unverified_final",
            }[state]
        evidence = spec.get("evidence")
        if evidence is None:
            evidence = ([f"ev:coverage:{game}:{player}:{state}"]
                        if state in ("pending", "missing", "unverified")
                        else [f"ev:final:{game}:{player}"])
        provenance = spec.get("provenance") or {
            "source": "test-final-label",
            "tipoffStatus": ("final_verified" if state in (
                "verified_played", "verified_dnp") else
                "scheduled_origin_known" if state == "pending"
                else "unverified"),
        }
        labels.append(pc.build_final_label(
            season=SEASON, gameId=game, playerId=player, targetDate=target,
            outcomeState=state, reason=reason,
            revisionId=spec.get("revision", "rev-1"),
            verifiedTipoffUtc=(None if state in ("pending", "missing",
                                                 "unverified") else tipoff),
            scheduleRevision=spec.get("scheduleRevision", SCHED),
            scheduleIdentity=identity, finalEvidenceIds=evidence,
            minutes=minutes if state == "verified_played" else None,
            boxScore=box if state == "verified_played" else None,
            fpts=spec.get("fpts"),
            knownFrom=spec.get("known", "2026-12-31T23:10:00Z"),
            provenance=provenance))
    labels.sort(key=lambda row: row["playerGameKey"])
    labels_bytes = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in labels).encode("utf-8")
    labels_path = labels_dir / "final-labels.jsonl"
    labels_path.write_bytes(labels_bytes)
    labels_sha = hashlib.sha256(labels_bytes).hexdigest()
    evidence_index = []
    seen = set()
    for row in labels:
        for evidence_id in row["finalEvidenceIds"]:
            if (evidence_id, row["playerGameKey"]) not in seen:
                seen.add((evidence_id, row["playerGameKey"]))
                evidence_index.append({"evidenceId": evidence_id,
                                       "playerGameKey": row["playerGameKey"]})
    manifest = {
        "packageVersion": pc.FINAL_PACKAGE_VERSION,
        "contractVersion": pc.CONTRACT_VERSION,
        "generatedAtUtc": "2026-12-31T23:30:00Z",
        "protocol": {"id": pp.PROTOCOL_ID, "version": 1, "part": "I.4",
                     "status": "draft", "frozenAtUtc": None},
        "scoring": pc.scoring_block(),
        "sourceHashes": {"test:labels": labels_sha},
        "finalEvidence": evidence_index,
        "labelRevisionIds": sorted({row["revisionId"] for row in labels}),
        "labelsSha256": labels_sha,
    }
    (labels_dir / "final-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return labels_dir


def _grade(root, *, cases, store_dir, labels_dir, protocol=None, cohorts=None,
           episodes=None, universe_cases=None, write=True, force=False):
    protocol = protocol or pp.build_protocol()
    universe = Path(root) / "universe.jsonl"
    if not universe.exists():
        _write_universe(universe, universe_cases or cases)
    capture = g.load_capture_inputs(
        store_dir, universe_path=universe,
        capture_manifest_path=None)
    label_package = g.load_final_package(labels_dir)
    scorecard = g.run_grade(
        protocol=protocol, capture_inputs=capture,
        label_package=label_package, cohorts=cohorts, episodes=episodes)
    scorecard["gradeKey"] = g._grade_key(
        protocol, capture, label_package, cohorts)
    if not write:
        return {"scorecard": scorecard, "capture": capture,
                "labelPackage": label_package}
    result = g.write_grade(scorecard, grading_root=Path(root) / "grades",
                           command={"argv": ["test"]}, force=force)
    return result


def _frozen_protocol_file(root, *, now="2026-12-30T19:30:00Z", mutate=None):
    """Build and write a validated frozen protocol artifact for release tests."""
    draft = pp.build_protocol()
    if mutate is not None:
        mutate(draft)
        draft["rulesSha256"] = pp.rules_sha256(draft)
    frozen = pp.freeze_protocol(
        draft,
        dry_run={
            "rulesSha256": draft["rulesSha256"],
            "command": "model.pretip_grade grade --fixture",
            "scorecardSha256": "a" * 64,
            "testResult": "model.test_pretip_grade OK",
            "fixtureStoreSha256": "b" * 64,
            "captureStoreAtFreeze": {
                "present": False, "h24RecordCount": 0,
                "earliestH24IssueUtc": None},
        },
        source_hashes={"model/pretip_grade.py": "c" * 64},
        contract_hashes={"model/prospective_contract.py": "d" * 64},
        fixture_hashes={"model/fixtures/prospective-2027/grading/store/"
                        "forecast-records.jsonl": "e" * 64},
        first_eligible_publication_utc=None,
        now=now)
    path = Path(root) / "protocol.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pp.protocol_file_bytes(frozen))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, frozen, sha


def _protocol_manifest_block(protocol, protocol_sha, path="protocol.json"):
    header = protocol["protocol"]
    return {
        "id": header.get("id"), "version": header.get("version"),
        "status": header.get("status"),
        "frozenAtUtc": header.get("frozenAtUtc"),
        "sha256": protocol_sha,
        "rulesSha256": protocol.get("rulesSha256"),
        "name": header.get("name"), "part": header.get("part"),
        "path": path,
    }


def _build_release_package(root, *, cases, label_specs, record_specs,
                           protocol_path, protocol, protocol_sha,
                           slot_mutate=None, capture_mutate=None,
                           include_capture_manifest=True):
    """Build a complete frozen-protocol capture package for a release check."""
    package = Path(root) / "package"
    package.mkdir(parents=True, exist_ok=True)
    protocol_block = _protocol_manifest_block(
        protocol, protocol_sha, str(Path(protocol_path).name))
    store, manifest = _build_store(package, cases, record_specs,
                                   protocol=protocol_block)
    labels_dir = _build_labels(package, label_specs)
    universe = package / "universe.jsonl"
    _write_universe(universe, cases)
    rows = [json.loads(line) for line in
            universe.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [json.loads(line) for line in (
        store / "forecast-records.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
    store_manifest_disk = json.loads(
        (store / "manifest.json").read_text(encoding="utf-8"))
    records_sha = hashlib.sha256(
        (store / "forecast-records.jsonl").read_bytes()).hexdigest()
    universe_sha = hashlib.sha256(universe.read_bytes()).hexdigest()
    slots = []
    for origin_slot in sorted({row["originSlot"] for row in rows}):
        slot_rows = sorted(
            [row for row in rows if row["originSlot"] == origin_slot],
            key=lambda row: (row.get("gameId"), row.get("playerId")))
        slot_records = [record for record in records
                        if record["case"]["originSlot"] == origin_slot]
        issue_values = sorted({record["actualIssueUtc"]
                               for record in slot_records})
        issue = issue_values[0] if len(issue_values) == 1 else (
            issue_values[-1] if issue_values else None)
        commit_values = sorted({
            g._record_commit_evidence(record)[0] for record in slot_records
            if g._record_commit_evidence(record)[0]})
        commit = commit_values[0] if len(commit_values) == 1 else (
            commit_values[-1] if commit_values else None)
        origin = slot_rows[0]["scheduledOriginUtc"]
        tipoffs = sorted({row.get("scheduledTipoffUtc")
                          for row in slot_rows if row.get("scheduledTipoffUtc")})
        tipoff = tipoffs[0] if len(tipoffs) == 1 else None
        case_keys = sorted(row["caseKey"] for row in slot_rows)
        target_dates = sorted({row.get("targetDate") for row in slot_rows
                               if row.get("targetDate")})
        try:
            issue_dt = pc.parse_utc(issue) if issue else None
            origin_dt = pc.parse_utc(origin)
            computed_window = bool(
                issue_dt is not None and abs(
                    (issue_dt - origin_dt).total_seconds()) / 60.0 <= 30.0)
            computed_before = bool(issue_dt is not None and tipoffs and all(
                issue_dt < pc.parse_utc(item) for item in tipoffs))
        except Exception:  # noqa: BLE001
            computed_window = computed_before = False
        entry = {
            "slotName": slot_rows[0]["slotName"],
            "scheduledOriginUtc": origin,
            "originSlot": origin_slot,
            "offsetHours": 24.0,
            "scheduledTipoffUtc": tipoff,
            "targetDate": target_dates[0] if len(target_dates) == 1 else None,
            "targetDates": target_dates,
            "scheduleRevision": slot_rows[0].get("scheduleRevision", SCHED),
            "scheduleKnownFrom": "2026-12-30T19:55:00Z",
            "gameIds": sorted({row["gameId"] for row in slot_rows}),
            "games": [{
                "gameId": game_id,
                "scheduledTipoffUtc": next(
                    (row.get("scheduledTipoffUtc") for row in slot_rows
                     if row["gameId"] == game_id), tipoff),
                "targetDate": next(
                    (row.get("targetDate") for row in slot_rows
                     if row["gameId"] == game_id),
                    target_dates[0] if len(target_dates) == 1 else None),
                "eligiblePlayerCount": sum(
                    1 for row in slot_rows if row["gameId"] == game_id),
            } for game_id in sorted({row["gameId"] for row in slot_rows})],
            "excludedGames": [],
            "eligiblePlayers": sorted({row["playerId"] for row in slot_rows}),
            "eligibleCaseCount": len(slot_rows),
            "caseKeys": case_keys,
            "caseKeysSha256": g._case_keys_sha(case_keys),
            "actualIssueUtc": issue,
            "publishedAtUtc": commit,
            "actualCommitUtc": commit,
            "consumedSourceCutoffUtc": "2026-12-30T19:58:00Z",
            "publication": {
                "withinWindow": computed_window,
                "beforeTipoff": computed_before,
                "lateIssuance": not computed_before,
                "toleranceMinutes": 30.0,
                "wallClockUtc": issue,
            },
            "records": {"count": len(slot_records),
                        "recordsSha256": records_sha},
            "storeRecordsSha256": records_sha,
            "universeRowCount": len(slot_rows),
            "universeRowsSha256": g._canonical_slot_universe_sha(slot_rows),
            "universeVersion": "origin-universe-1",
            "statusCounts": {},
            "source": {"kind": "test_frozen_package"},
        }
        if slot_mutate is not None:
            slot_mutate(entry, slot_rows, slot_records)
        slots.append(entry)
    capture_manifest = {
        "schemaVersion": "prospective-2027-capture-manifest-1",
        "storeDir": str(store),
        "storeManifestSha256": pc.manifest_sha256(store_manifest_disk),
        "protocol": protocol_block,
        "protocolSha256": protocol_sha,
        "arms": ["released_baseline", "recent_workload"],
        "drawCount": pc.DRAW_COUNT,
        "scoringRevision": pc.SCORING_REVISION,
        "universe": {
            "path": str(universe),
            "sha256": universe_sha,
            "rowCount": len(rows),
        },
        "slots": slots,
        "source": {"kind": "test_frozen_package"},
    }
    if capture_mutate is not None:
        capture_mutate(capture_manifest, {
            "store": store, "universe": universe, "rows": rows,
            "records": records, "storeManifest": store_manifest_disk,
        })
    capture_manifest_path = package / "capture-manifest.json"
    if include_capture_manifest:
        capture_manifest_path.write_text(
            json.dumps(capture_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
    return {
        "root": package,
        "store": store,
        "universe": universe,
        "captureManifest": capture_manifest_path,
        "captureManifestPayload": capture_manifest,
        "labels": labels_dir,
        "protocol": protocol,
        "protocolSha256": protocol_sha,
        "protocolPath": Path(protocol_path),
        "manifest": manifest,
        "manifestSha256": pc.manifest_sha256(store_manifest_disk),
        "records": records,
        "rows": rows,
    }


def _grade_release_package(package, *, protocol=None, protocol_sha256=None,
                           capture_manifest_path="__default__",
                           universe_path="__default__"):
    protocol = protocol or package["protocol"]
    protocol_sha256 = protocol_sha256 or package["protocolSha256"]
    universe_path = (package["universe"] if universe_path == "__default__"
                     else universe_path)
    capture_manifest_path = (
        package["captureManifest"]
        if capture_manifest_path == "__default__" else capture_manifest_path)
    capture_inputs = g.load_capture_inputs(
        package["store"], universe_path=universe_path,
        capture_manifest_path=capture_manifest_path)
    label_package = g.load_final_package(package["labels"])
    return g.run_grade(
        protocol=protocol, capture_inputs=capture_inputs,
        label_package=label_package, protocol_sha256=protocol_sha256)


def _primary_games(scorecard, arm):
    return scorecard["coverage"]["primaryEligible"]["perArm"][arm]


def _player_games(*players):
    return [f"{SEASON}|{GAME}|{player}" for player in players]


# ===========================================================================
# Protocol
# ===========================================================================


class ProtocolTests(unittest.TestCase):
    def test_draft_validates_and_rules_hash_is_content_addressed(self):
        protocol = pp.build_protocol()
        self.assertEqual(pp.validate_protocol(protocol), [])
        self.assertEqual(protocol["protocol"]["status"], "draft")
        self.assertIsNone(protocol["protocol"]["frozenAtUtc"])
        self.assertEqual(protocol["rulesSha256"], pp.rules_sha256(protocol))
        again = pp.build_protocol()
        self.assertEqual(protocol["rulesSha256"], again["rulesSha256"])
        changed = json.loads(json.dumps(protocol))
        changed["metrics"]["thresholds"] = [10.6, 16.5, 19.95, 22.5]
        self.assertTrue(any("thresholds" in e for e in
                            pp.validate_protocol(changed)))
        changed = json.loads(json.dumps(protocol))
        changed["metrics"]["strictThresholdRule"] = "FPTS >= threshold"
        self.assertTrue(any("strictThresholdRule" in e for e in
                            pp.validate_protocol(changed)))
        changed = json.loads(json.dumps(protocol))
        changed["gates"]["activationAllowed"] = True
        self.assertTrue(any("activationAllowed" in e for e in
                            pp.validate_protocol(changed)))
        # Any rule edit changes rulesSha256; the envelope does not.
        changed = json.loads(json.dumps(protocol))
        changed["h24"]["publicationToleranceMinutes"] = 60.0
        self.assertNotEqual(pp.rules_sha256(changed), protocol["rulesSha256"])
        self.assertTrue(any("publicationToleranceMinutes" in e for e in
                            pp.validate_protocol(changed)))

    def test_freeze_requires_dry_run_and_precedes_publication(self):
        draft = pp.build_protocol()
        good_dry = {
            "rulesSha256": draft["rulesSha256"],
            "command": "grade --fixture",
            "scorecardSha256": "d" * 64,
            "testResult": "tests ok",
            "fixtureStoreSha256": "e" * 64,
            "runAtUtc": "2026-12-30T19:20:00Z",
            "captureStoreAtFreeze": {"present": False, "h24RecordCount": 0,
                                     "earliestH24IssueUtc": None},
        }
        hashes = {"s": "f" * 64}
        with self.assertRaises(ValueError):
            pp.freeze_protocol(
                draft, dry_run={k: v for k, v in good_dry.items()
                                if k != "testResult"},
                source_hashes=hashes, contract_hashes=hashes,
                fixture_hashes=hashes, now="2026-12-30T19:25:00Z")
        with self.assertRaises(ValueError):
            pp.freeze_protocol(
                draft, dry_run={**good_dry, "rulesSha256": "0" * 64},
                source_hashes=hashes, contract_hashes=hashes,
                fixture_hashes=hashes, now="2026-12-30T19:25:00Z")
        # Freeze before the first eligible slot with no publication: valid.
        frozen = pp.freeze_protocol(
            draft, dry_run=good_dry, source_hashes=hashes,
            contract_hashes=hashes, fixture_hashes=hashes,
            first_eligible_publication_utc=None,
            now="2026-12-30T19:25:00Z")
        self.assertEqual(frozen["protocol"]["status"], "frozen")
        self.assertEqual(frozen["protocol"]["frozenAtUtc"],
                         "2026-12-30T19:25:00Z")
        self.assertEqual(pp.validate_protocol(frozen), [])
        self.assertEqual(frozen["rulesSha256"], draft["rulesSha256"])
        # A publication before the freeze time is rejected.
        with self.assertRaises(ValueError):
            pp.freeze_protocol(
                draft, dry_run={**good_dry,
                                "captureStoreAtFreeze": {
                                    "present": True, "h24RecordCount": 2,
                                    "earliestH24IssueUtc":
                                        "2026-12-30T19:20:00Z"}},
                source_hashes=hashes, contract_hashes=hashes,
                fixture_hashes=hashes,
                first_eligible_publication_utc="2026-12-30T19:20:00Z",
                now="2026-12-30T19:25:00Z")
        # Freeze before a later publication (after first slot) is valid.
        later = pp.freeze_protocol(
            draft, dry_run={**good_dry,
                            "captureStoreAtFreeze": {
                                "present": True, "h24RecordCount": 2,
                                "earliestH24IssueUtc":
                                    "2026-12-30T23:01:30Z"}},
            source_hashes=hashes, contract_hashes=hashes,
            fixture_hashes=hashes,
            first_eligible_publication_utc="2026-12-30T23:01:30Z",
            now="2026-12-30T21:10:00Z")
        self.assertEqual(later["freeze"]["firstEligiblePublicationUtc"],
                         "2026-12-30T23:01:30Z")
        # Frozen after the first slot with no capture-store evidence: invalid.
        with self.assertRaises(ValueError):
            pp.freeze_protocol(
                draft, dry_run={k: v for k, v in good_dry.items()
                                if k != "captureStoreAtFreeze"},
                source_hashes=hashes, contract_hashes=hashes,
                fixture_hashes=hashes, first_eligible_publication_utc=None,
                now="2026-12-30T21:10:00Z")

    def test_write_protocol_artifacts_and_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            protocol = pp.build_protocol()
            result = pp.write_protocol(protocol, tmp)
            path = Path(tmp) / "protocol.json"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(result["protocolSha256"], digest)
            self.assertEqual(
                (Path(tmp) / "protocol.sha256").read_text().split()[0], digest)
            manifest = json.loads(
                (Path(tmp) / "manifest.json").read_text())
            self.assertEqual(manifest["protocolSha256"], digest)
            self.assertEqual(manifest["rulesSha256"], protocol["rulesSha256"])
            loaded = pp.load_protocol(path)
            self.assertEqual(loaded["rulesSha256"], protocol["rulesSha256"])


# ===========================================================================
# Fixture grade (independently expected denominators)
# ===========================================================================


class FixtureGradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.grading_root = Path(cls.tmp.name) / "grading"
        cls.expected = json.loads(
            (FIXTURE / "expected.json").read_text(encoding="utf-8"))
        cls.draft_path = Path(cls.tmp.name) / "protocol-draft.json"
        cls.draft_path.write_bytes(pp.protocol_file_bytes(pp.build_protocol()))
        cls.result = g.grade_fixture(
            FIXTURE, protocol_path=cls.draft_path,
            grading_root=cls.grading_root,
            command={"argv": ["test", "grade", "--fixture"]})
        cls.scorecard = cls.result["scorecard"]
        cls.draft_sha = hashlib.sha256(cls.draft_path.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_protocol_status_and_fixture_evidence(self):
        study = self.scorecard["study"]
        self.assertEqual(study["protocolStatus"], "draft")
        self.assertEqual(study["protocolSha256"], self.draft_sha)
        self.assertEqual(study["protocolRulesSha256"],
                         pp.build_protocol()["rulesSha256"])
        self.assertFalse(study["releaseEligible"])
        self.assertEqual(study["releaseConclusion"],
                         self.expected["releaseConclusion"])
        self.assertFalse(self.scorecard["gates"]["activationAllowed"])
        self.assertEqual(self.scorecard["leakage"]["findings"], [])
        self.assertEqual(self.scorecard["inputs"]["universe"]["rowCount"], 8)

    def test_full_and_primary_eligible_denominators(self):
        cohort = self.scorecard["cohort"]
        self.assertEqual(cohort["fullEligible"]["distinctOutcomes"],
                         self.expected["fullEligibleDistinctOutcomes"])
        self.assertEqual(cohort["primaryEligible"]["distinctOutcomes"],
                         self.expected["primaryEligibleDistinctOutcomes"])
        self.assertEqual(
            cohort["fullEligible"]["outcomeStates"],
            self.expected["outcomeStatesFullEligible"])
        self.assertEqual(
            cohort["primaryEligible"]["outcomeStates"],
            self.expected["outcomeStatesPrimaryEligible"])
        self.assertEqual(cohort["excluded"]["byReason"],
                         self.expected["excludedFromPrimary"])
        self.assertEqual(sorted(row["playerGameKey"]
                                for row in cohort["excluded"]["cases"]),
                         sorted(self.expected["excludedPlayerGames"]))
        # The late-issuance pair is an arm-record exclusion inside the primary
        # cohort, not a cohort-level exclusion.
        primary = self.scorecard["coverage"]["primaryEligible"]["perArm"]
        for arm in ("released_baseline", "recent_workload"):
            self.assertEqual(primary[arm]["absenceReasons"].get(
                "excluded_late_issuance"), 1)
        self.assertEqual(cohort["outsideCohort"]["count"], 0)
        self.assertEqual(cohort["secondaryWindows"]["caseCount"], 0)

    def test_coverage_full_and_primary_by_arm(self):
        expected = self.expected
        for basis, key in (("fullEligible", "coverageFullEligible"),
                           ("primaryEligible", "coveragePrimaryEligible")):
            block = self.scorecard["coverage"][basis]
            self.assertEqual(block["eligibleCases"],
                             expected["fullEligibleDistinctOutcomes"]
                             if basis == "fullEligible" else
                             expected["primaryEligibleDistinctOutcomes"])
            for arm in ("released_baseline", "recent_workload"):
                self.assertEqual(block["perArm"][arm]["categories"],
                                 expected[key][arm], (basis, arm))
        # Per-player bucket selection at the H24 primary origin.
        for arm, expected_bucket in \
                expected["coveragePrimaryBucketsByPlayer"].items():
            for pg, bucket in expected_bucket.items():
                selected = self.scorecard["coverage"]["primaryEligible"][
                    "perArm"][arm]
                self.assertIn(bucket, selected["categories"])
        # Candidate-only debut: baseline abstained, candidate issued.
        primary = self.scorecard["coverage"]["primaryEligible"]["perArm"]
        self.assertEqual(primary["released_baseline"]["absenceReasons"],
                         {"abstained_no_personal_history": 1,
                          "excluded_late_issuance": 1})
        self.assertEqual(primary["recent_workload"]["absenceReasons"],
                         {"missing_forecast": 1,
                          "excluded_late_issuance": 1})
        self.assertEqual(primary["released_baseline"]["fallbackReasons"],
                         {"DISCIPLINE_PARTIALLY_VERIFIED": 1})

    def test_matched_pairs_and_standalone_denominators(self):
        matched = self.scorecard["matched"]
        self.assertEqual(matched["pairs"], self.expected["matchedPairs"])
        self.assertEqual(matched["explicitPairs"],
                         self.expected["matchedPairs"])
        self.assertEqual(matched["pairCounts"]["cases"],
                         self.expected["matchedPairs"])
        self.assertEqual(matched["releaseEligiblePairs"],
                         self.expected["releaseEligiblePairs"])
        self.assertFalse(matched["releaseEligible"])
        self.assertTrue(matched["counterfactualOfficialZeroPolicy"][
            "released_baseline"]["excludedFromMatchedConditionalAccuracy"])
        for arm in ("released_baseline", "recent_workload"):
            standalone = matched["standalone"][arm]
            self.assertEqual(
                standalone["counts"]["cases"],
                self.expected["standaloneVerifiedPlayedCases"][arm], arm)
            expected_cases = len(self.expected["standalonePlayerGames"][arm])
            self.assertEqual(standalone["counts"]["cases"], expected_cases)
            self.assertEqual(standalone["counts"]["distinctOutcomes"],
                             expected_cases)
        # Candidate-only debut is in candidate standalone, not in baseline's.
        self.assertEqual(matched["standalone"]["recent_workload"]["counts"][
            "cases"], 2)
        self.assertEqual(matched["standalone"]["released_baseline"]["counts"][
            "cases"], 2)
        # Official-zero policy table: one DNP, zero on played.
        policy = matched["counterfactualOfficialZeroPolicy"]
        for arm in ("released_baseline", "recent_workload"):
            self.assertEqual(policy[arm]["officialZeroCases"], 1)
            self.assertEqual(policy[arm]["onVerifiedDnp"], 1)
            self.assertEqual(policy[arm]["onVerifiedPlayed"], 0)
            self.assertEqual(policy[arm]["policyErrorRateOnVerifiedPlayed"],
                             0.0)

    def test_episode_endpoint_and_sustained_stratum(self):
        episodes = self.scorecard["episodes"]
        self.assertEqual(episodes["status"], "ok")
        self.assertEqual(episodes["episodeCount"], 1)
        # The I.2 module builds the eligible targets from the episode roster:
        # one H24 target (the 12/31 case) is eligible, one alert row per arm.
        self.assertEqual(episodes["targetCount"], 1)
        self.assertEqual(episodes["alertRosterRows"], 2)
        self.assertEqual(episodes["alertStatusCounts"], {"alert": 2})
        # 900001's forecast medians (baseline 24.0, candidate 27.54) are both
        # >= trailing 20.0 + 3.0 minutes, so both arms alert on the target.
        self.assertEqual(episodes["alertCount"], 2)
        self.assertEqual(
            episodes["metrics"]["followup"]["followupEpisodes"], 1)
        self.assertEqual(
            episodes["metrics"]["followup"]["followupCensoredEpisodes"], 0)
        self.assertEqual(
            episodes["metrics"]["followup"]["followupObservedDistribution"],
            {"0": 0, "1": 0, "2": 0, "3": 0, "4": 1, "5": 0})
        role_block = episodes["metrics"]["byBlock"]["roleExpansion"]
        self.assertEqual(role_block["episodes"]["episodes"], 1)
        for arm in ("released_baseline", "recent_workload"):
            payload = role_block["arms"][arm]
            self.assertEqual(payload["alerts"]["alerts"], 1)
            self.assertEqual(payload["forecastCoverage"]["eligibleTargetRows"],
                             1)
            self.assertEqual(payload["forecastCoverage"]["usableTargetRows"],
                             1)
        strata = self.scorecard["strata"]["byStratum"]
        self.assertTrue(strata["sustainedExpansion"]["eligibleCases"] >= 1)
        self.assertEqual(strata["sustainedExpansion"]["matchedPairs"], 1)
        self.assertEqual(strata["debut"]["eligibleCases"], 1)
        self.assertFalse(strata["debut"]["sampleMinimum"]["met"])
        self.assertEqual(strata["debut"]["status"], "descriptive")
        self.assertEqual(strata["roleExpansion"]["eligibleCases"], 1)
        self.assertIn("oneGameSpike", strata)

    def test_gate_checks_and_comparator_invalid_for_fixture(self):
        gates = self.scorecard["gates"]
        self.assertFalse(gates["comparator"]["valid"])
        self.assertFalse(gates["releaseEligible"])
        self.assertEqual(gates["releaseConclusion"], "invalid_comparator")
        self.assertEqual(gates["checks"]["validComparatorAndProvenance"][
            "status"], "fail")
        self.assertTrue(any("provenance_not_serving:fixture" in reason
                            for reason in gates["comparator"]["reasons"]))
        self.assertIn("headlineSampleMinimum", gates["checks"])
        self.assertEqual(gates["checks"]["episodeEndpoint"]["status"],
                         "descriptive")

    def test_duplicate_replay_is_idempotent(self):
        store = FIXTURE / "store"
        before = (store / "forecast-records.jsonl").read_bytes()
        manifest = json.loads((store / "manifest.json").read_text())
        records = [json.loads(line) for line in before.decode().splitlines()
                   if line.strip()]
        # Replaying the same rows through the append path writes nothing.
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "store"
            shutil.copytree(store, copy)
            replay = pc.append_forecast_records(copy, records,
                                                manifest=manifest)
            self.assertEqual(replay["appended"], 0)
            self.assertEqual(replay["replayed"], len(records))
            self.assertEqual((copy / "forecast-records.jsonl").read_bytes(),
                             before)
        # Regrading the same fixture/labels returns the stored manifest.
        again = g.grade_fixture(
            FIXTURE, protocol_path=self.draft_path,
            grading_root=self.grading_root,
            command={"argv": ["test", "grade", "--fixture"]})
        self.assertTrue(again["replayed"])
        self.assertEqual(again["contentSha256"], self.result["contentSha256"])
        self.assertEqual(again["gradeKey"], self.result["gradeKey"])
        self.assertEqual(
            (Path(again["gradeDir"]) / "scorecard.json").read_bytes(),
            (Path(self.result["gradeDir"]) / "scorecard.json").read_bytes())


# ===========================================================================
# Synthetic store/label scenarios
# ===========================================================================


class SyntheticGradeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protocol = pp.build_protocol()

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, cases, label_specs, record_specs, **kwargs):
        store, _ = _build_store(self.root, cases, record_specs)
        labels_dir = _build_labels(self.root, label_specs)
        return _grade(self.root, cases=cases, store_dir=store,
                      labels_dir=labels_dir, protocol=self.protocol, **kwargs)

    def test_strict_threshold_ties(self):
        case1 = _case("920001")
        case2 = _case("920002")
        specs = []
        for arm, fpts, minutes in (("released_baseline", 10.6, 30.0),
                                   ("recent_workload", 11.0, 25.0)):
            specs.append({"case": case1, "arm": arm, "fpts": fpts,
                          "minutes": minutes})
        for arm, fpts, minutes in (("released_baseline", 16.5, 30.0),
                                   ("recent_workload", 16.5, 30.0)):
            specs.append({"case": case2, "arm": arm, "fpts": fpts,
                          "minutes": minutes})
        labels = [
            {"player": "920001", "box": TIE_10_6_BOX, "minutes": 30.0},
            {"player": "920002", "box": TIE_16_5_BOX, "minutes": 30.0},
        ]
        result = self._run([case1, case2], labels, specs)
        matched = result["scorecard"]["matched"]
        self.assertEqual(matched["pairs"], 2)
        metrics = matched["releaseArmMetrics"] or matched["armMetrics"]
        # baseline: draws equal the actual FPTS on both cases -> CRPS 0 and
        # strict Brier 0 (actual == 10.6 and == 16.5 are NOT > threshold).
        self.assertAlmostEqual(metrics["released_baseline"]["fptsCrps"], 0.0)
        self.assertAlmostEqual(metrics["released_baseline"]["meanBrier"], 0.0)
        # candidate: 11.0 vs actual 10.6 (>10.6 prob 1, outcome 0 -> Brier 1
        # at 10.6, mean over 4 thresholds = 0.25 for case 1) and 16.5 vs
        # actual 16.5 (prob 0, outcome 0 -> Brier 0).  Mean across the two
        # cases is 0.125.  If the rule were >=, the case-1 outcome at 10.6
        # would be 1 and candidate meanBrier would be 0 instead of 0.125.
        self.assertAlmostEqual(metrics["recent_workload"]["fptsCrps"], 0.2)
        self.assertAlmostEqual(
            metrics["recent_workload"]["meanBrier"], 0.125)
        # 50% interval coverage: case 1 candidate draws 11.0 vs actual 10.6
        # (miss), case 2 draws 16.5 vs actual 16.5 (hit) -> 0.5 mean.
        self.assertAlmostEqual(
            metrics["recent_workload"]["fptsCoverage50"], 0.5)
        self.assertAlmostEqual(
            metrics["recent_workload"]["minutesCoverage50"], 0.5)
        self.assertAlmostEqual(
            metrics["released_baseline"]["minutesCoverage50"], 1.0)

    def test_dnp_pending_missing_are_distinct_and_not_zero_filled(self):
        cases = [_case("921001"), _case("921002"), _case("921003")]
        specs = []
        for case in cases:
            for arm in ("released_baseline", "recent_workload"):
                specs.append({"case": case, "arm": arm, "fpts": 10.0,
                              "minutes": 20.0})
        labels = [
            {"player": "921001", "state": "verified_dnp"},
            {"player": "921002", "state": "pending"},
        ]
        result = self._run(cases, labels, specs)
        scorecard = result["scorecard"]
        cohort = scorecard["cohort"]
        self.assertEqual(cohort["fullEligible"]["distinctOutcomes"], 3)
        self.assertEqual(cohort["primaryEligible"]["distinctOutcomes"], 3)
        self.assertEqual(cohort["fullEligible"]["outcomeStates"],
                         {"verified_played": 0, "verified_dnp": 1,
                          "pending": 1, "missing": 1, "unverified": 0})
        self.assertEqual(cohort["excluded"]["count"], 0)
        self.assertEqual(scorecard["matched"]["pairs"], 0)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 0)
        for arm in ("released_baseline", "recent_workload"):
            self.assertEqual(scorecard["matched"]["standalone"][arm]["counts"][
                "cases"], 0)
            per_arm = scorecard["coverage"]["primaryEligible"]["perArm"][arm]
            self.assertEqual(per_arm["categories"]["issued"], 3)
            self.assertEqual(per_arm["usableRate"], 1.0)
            self.assertEqual(per_arm["coveredRate"], 1.0)
            by_state = per_arm["categoriesByOutcomeState"]
            self.assertEqual(by_state["verified_dnp"]["issued"], 1)
            self.assertEqual(by_state["pending"]["issued"], 1)
            self.assertEqual(by_state["missing"]["issued"], 1)

    def test_candidate_only_debut_denominators(self):
        case = _case("922001")
        specs = [
            {"case": case, "arm": "released_baseline", "status": "abstained",
             "reason": pc.REASON_ABSTAINED_NO_HISTORY},
            {"case": case, "arm": "recent_workload", "fpts": 14.0,
             "minutes": 26.0},
        ]
        labels = [{"player": "922001", "box": NORMAL_BOX, "minutes": 26.0}]
        cohorts = {f"{SEASON}|{GAME}|922001": {
            "debut": True, "firstAppearances": False, "injuryReturn": False,
            "roleExpansion": False, "roleContraction": False,
            "stableRole": True, "oneGameSpike": False,
            "hotShootingTrigger": False, "overtimeTrigger": False,
            "teammateAbsenceOpening": False}}
        result = self._run([case], labels, specs, cohorts=cohorts)
        scorecard = result["scorecard"]
        self.assertEqual(scorecard["cohort"]["fullEligible"][
            "distinctOutcomes"], 1)
        self.assertEqual(scorecard["cohort"]["primaryEligible"][
            "distinctOutcomes"], 1)
        self.assertEqual(scorecard["matched"]["pairs"], 0)
        self.assertEqual(scorecard["matched"]["standalone"][
            "released_baseline"]["counts"]["cases"], 0)
        self.assertEqual(scorecard["matched"]["standalone"][
            "recent_workload"]["counts"]["cases"], 1)
        primary = scorecard["coverage"]["primaryEligible"]["perArm"]
        self.assertEqual(primary["released_baseline"]["categories"]["abstained"],
                         1)
        self.assertEqual(primary["released_baseline"]["usableRate"], 0.0)
        self.assertEqual(primary["recent_workload"]["categories"]["issued"], 1)
        self.assertEqual(primary["recent_workload"]["usableRate"], 1.0)
        focal = scorecard["strata"]["focalCoverage"]["debut"]
        self.assertEqual(focal["eligibleCases"], 1)
        self.assertFalse(focal["sampleMinimumMet"])
        self.assertEqual(focal["candidateUsableRate"], 1.0)
        self.assertEqual(focal["baselineUsableRate"], 0.0)

    def test_official_zero_policy_separate_from_conditional_accuracy(self):
        case_dnp = _case("923001")
        case_played = _case("923002")
        specs = []
        for case in (case_dnp, case_played):
            for arm in ("released_baseline", "recent_workload"):
                specs.append({"case": case, "arm": arm,
                              "status": "official_status_zero"})
        labels = [
            {"player": "923001", "state": "verified_dnp"},
            {"player": "923002", "box": ZERO_BOX, "minutes": 5.0},
        ]
        result = self._run([case_dnp, case_played], labels, specs)
        scorecard = result["scorecard"]
        self.assertEqual(scorecard["matched"]["pairs"], 0)
        for arm in ("released_baseline", "recent_workload"):
            policy = scorecard["matched"]["counterfactualOfficialZeroPolicy"][
                arm]
            self.assertEqual(policy["officialZeroCases"], 2)
            self.assertEqual(policy["onVerifiedDnp"], 1)
            self.assertEqual(policy["onVerifiedPlayed"], 1)
            self.assertAlmostEqual(policy["policyErrorRateOnVerifiedPlayed"],
                                   0.5)
            self.assertEqual(policy["meanActualFptsOnVerifiedPlayed"], 0.0)
            per_arm = scorecard["coverage"]["primaryEligible"]["perArm"][arm]
            self.assertEqual(per_arm["categories"]["official_zero"], 2)
            self.assertEqual(per_arm["usableRate"], 0.0)
            # Covered: policy zeros cover the cases; usable is reported
            # separately and is zero.
            self.assertEqual(per_arm["coveredRate"], 1.0)

    def test_h24_eligibility_late_window_secondary_and_window_rules(self):
        good = _case("924001")
        late = _case("924002")
        window = _case("924003")
        non_h24 = _case("924004", origin="2026-12-31T08:00:00Z")
        secondary = _case("924005", tipoff=TIPOFF, slot="H3",
                          origin=_origin_for(TIPOFF, hours=3.0))
        after_stop = _case("924006", game="0022600900",
                           tipoff="2027-04-13T00:00:00Z",
                           target="2027-04-12")
        non_regular = _case("924007", game="0032600001")
        early = _case("924008", tipoff="2026-12-30T18:00:00Z")
        cases = [good, late, window, non_h24, secondary, after_stop,
                 non_regular, early]
        specs = [{"case": c, "arm": arm, "fpts": 12.0, "minutes": 24.0}
                 for c in (good, non_h24, secondary, after_stop,
                           non_regular, early)
                 for arm in ("released_baseline", "recent_workload")]
        # window: published 45 min after the H24 slot (outside +/-30 min).
        specs += [{"case": window, "arm": arm, "fpts": 12.0, "minutes": 24.0,
                   "issue": "2026-12-30T20:45:00Z"}
                  for arm in ("released_baseline", "recent_workload")]
        # late: issued after the final tipoff (lateIssuance=true).
        specs += [{"case": late, "arm": arm, "fpts": 12.0, "minutes": 24.0,
                   "issue": "2026-12-31T20:05:00Z", "late": True}
                  for arm in ("released_baseline", "recent_workload")]
        labels = [{"player": case["playerId"]} for case in cases]
        result = self._run(cases, labels, specs)
        scorecard = result["scorecard"]
        cohort = scorecard["cohort"]
        # good + late + window are in the full eligible cohort; late and
        # window are arm-record exclusions inside the primary cohort (the
        # cases stay eligible, their records fail H24 eligibility).
        self.assertEqual(cohort["fullEligible"]["distinctOutcomes"], 3)
        self.assertEqual(cohort["primaryEligible"]["distinctOutcomes"], 3)
        self.assertEqual(cohort["excluded"]["count"], 0)
        outside = cohort["outsideCohort"]["byReason"]
        self.assertEqual(outside, {
            "excluded_non_h24_slot": 1,
            "excluded_secondary_lead_window": 1,
            "excluded_after_stop_date": 1,
            "excluded_non_regular_season": 1,
            "excluded_outside_study_start": 1,
        })
        self.assertEqual(cohort["secondaryWindows"]["caseCount"], 1)
        self.assertEqual(cohort["secondaryWindows"]["bySlot"], {"H3": 1})
        self.assertEqual(scorecard["matched"]["pairs"], 1)
        # The window case (issue 45 min after origin) and the late case are
        # record-level excluded; only the good case is usable.
        for arm in ("released_baseline", "recent_workload"):
            cats = scorecard["coverage"]["fullEligible"]["perArm"][arm][
                "categories"]
            self.assertEqual(cats["issued"], 1)
            self.assertEqual(cats["excluded"], 2)
            self.assertEqual(scorecard["coverage"]["primaryEligible"][
                "perArm"][arm]["categories"]["excluded"], 2)
        # H3 case is never in primary coverage or gates.
        self.assertEqual(scorecard["cohort"]["primaryEligible"][
            "outcomeStates"]["verified_played"], 3)

    def test_latest_common_eligible_origin_selection(self):
        origin_late = "2026-12-30T20:10:00Z"
        case_s = _case("925001")
        case_s2 = _case("925001", origin=origin_late)
        case_other = _case("925002")
        cases = [case_s, case_s2, case_other]
        specs = []
        # 925001: records at both origins for both arms; the latest common
        # origin S2 carries the values used by the pair.
        for arm in ("released_baseline", "recent_workload"):
            specs.append({"case": case_s, "arm": arm, "fpts": 10.0,
                          "minutes": 20.0})
        specs += [
            {"case": case_s2, "arm": "released_baseline", "fpts": 12.0,
             "minutes": 22.0},
            {"case": case_s2, "arm": "recent_workload", "fpts": 8.0,
             "minutes": 18.0},
        ]
        # 925002: only origin S, both arms identical to actual.
        for arm in ("released_baseline", "recent_workload"):
            specs.append({"case": case_other, "arm": arm, "fpts": 10.0,
                          "minutes": 20.0})
        labels = [
            {"player": "925001", "box": TIE_10_6_BOX, "minutes": 30.0},
            {"player": "925002", "box": TIE_10_6_BOX, "minutes": 30.0},
        ]
        result = self._run(cases, labels, specs)
        scorecard = result["scorecard"]
        self.assertEqual(scorecard["cohort"]["fullEligible"][
            "distinctOutcomes"], 2)
        self.assertEqual(scorecard["matched"]["explicitPairs"], 2)
        metrics = scorecard["matched"]["armMetrics"]
        # 925001 uses the S2 draws: baseline 12.0 -> CRPS 1.4, candidate 8.0
        # -> CRPS 2.6 (against actual 10.6).  925002 uses S: 10.0 -> CRPS 0.6
        # for both arms.  If the earlier S origin had been used for 925001
        # both arms would show 0.6 overall.
        self.assertAlmostEqual(
            metrics["released_baseline"]["fptsCrps"], (1.4 + 0.6) / 2.0)
        self.assertAlmostEqual(
            metrics["recent_workload"]["fptsCrps"], (2.6 + 0.6) / 2.0)
        origin_counts = scorecard["cohort"]["originCounts"]
        self.assertEqual(origin_counts["selectedOrigins"],
                         {"H24@2026-12-30T20:00:00Z": 1,
                          "H24@2026-12-30T20:10:00Z": 1})
        self.assertEqual(origin_counts["supersededOrigins"],
                         {"H24@2026-12-30T20:00:00Z": 1})
        self.assertEqual(origin_counts["supersededCaseCount"], 1)

    def test_revised_identity_unverified_tipoff_and_pending(self):
        revised = _case("926001")
        unverified = _case("926002")
        pending = _case("926003")
        cases = [revised, unverified, pending]
        specs = []
        for case in cases:
            for arm in ("released_baseline", "recent_workload"):
                specs.append({"case": case, "arm": arm, "fpts": 11.0,
                              "minutes": 21.0})
        labels = [
            {"player": "926001", "box": NORMAL_BOX, "minutes": 24.0,
             "identity": "revised", "tipoff": "2026-12-31T21:30:00Z"},
            {"player": "926002", "state": "unverified",
             "reason": "provisional_scoring_evidence",
             "provenance": {"source": "test", "tipoffStatus": "unverified"}},
            {"player": "926003", "state": "pending",
             "provenance": {"source": "test",
                            "tipoffStatus": "scheduled_origin_known"}},
        ]
        result = self._run(cases, labels, specs)
        scorecard = result["scorecard"]
        cohort = scorecard["cohort"]
        self.assertEqual(cohort["fullEligible"]["distinctOutcomes"], 3)
        self.assertEqual(cohort["primaryEligible"]["distinctOutcomes"], 1)
        self.assertEqual(cohort["excluded"]["byReason"], {
            "excluded_revised_game_identity": 1,
            "excluded_unverified_tipoff": 1,
        })
        self.assertEqual(cohort["primaryEligible"]["outcomeStates"],
                         {"verified_played": 0, "verified_dnp": 0,
                          "pending": 1, "missing": 0, "unverified": 0})
        self.assertEqual(scorecard["matched"]["pairs"], 0)
        excluded = {row["playerGameKey"]: row["code"]
                    for row in cohort["excluded"]["cases"]}
        self.assertEqual(excluded[f"{SEASON}|{GAME}|926001"],
                         "excluded_revised_game_identity")
        self.assertEqual(excluded[f"{SEASON}|{GAME}|926002"],
                         "excluded_unverified_tipoff")

    def test_corrected_final_regrade_is_revision_keyed_and_retains_forecasts(self):
        case = _case("927001")
        specs = [{"case": case, "arm": arm, "fpts": 12.0, "minutes": 25.0}
                 for arm in ("released_baseline", "recent_workload")]
        store, _ = _build_store(self.root, [case], specs)
        records_sha_before = hashlib.sha256(
            (store / "forecast-records.jsonl").read_bytes()).hexdigest()
        labels_v1 = _build_labels(
            self.root, [{"player": "927001", "revision": "rev-1",
                         "box": ZERO_BOX, "minutes": 5.0}],
            directory=self.root / "labels-v1")
        labels_v2 = _build_labels(
            self.root, [{"player": "927001", "revision": "rev-2",
                         "box": TIE_10_6_BOX, "minutes": 30.0,
                         "known": "2027-01-01T12:00:00Z"}],
            directory=self.root / "labels-v2")
        v1 = _grade(self.root, cases=[case], store_dir=store,
                    labels_dir=labels_v1, protocol=self.protocol)
        v2 = _grade(self.root, cases=[case], store_dir=store,
                    labels_dir=labels_v2, protocol=self.protocol)
        self.assertNotEqual(v1["gradeKey"], v2["gradeKey"])
        self.assertTrue(Path(v1["gradeDir"]).is_dir())
        self.assertTrue(Path(v2["gradeDir"]).is_dir())
        v1_score = json.loads(
            (Path(v1["gradeDir"]) / "scorecard.json").read_text())
        v2_score = json.loads(
            (Path(v2["gradeDir"]) / "scorecard.json").read_text())
        self.assertEqual(v1_score["inputs"]["labels"]["labelRevisionIds"],
                         ["rev-1"])
        self.assertEqual(v2_score["inputs"]["labels"]["labelRevisionIds"],
                         ["rev-2"])
        # Corrected final: actual FPTS 0.0 -> 10.6; candidate draws 12.0,
        # CRPS changes from 12.0 to 1.4.
        self.assertAlmostEqual(
            v1_score["matched"]["armMetrics"]["recent_workload"]["fptsCrps"],
            12.0)
        self.assertAlmostEqual(
            v2_score["matched"]["armMetrics"]["recent_workload"]["fptsCrps"],
            1.4)
        # Original forecasts and the earlier grade manifest are retained
        # unchanged (the store is never edited by grading).
        self.assertEqual(
            hashlib.sha256((store / "forecast-records.jsonl").read_bytes()
                           ).hexdigest(), records_sha_before)
        self.assertEqual(
            json.loads((Path(v1["gradeDir"]) / "grade-manifest.json")
                       .read_text())["contentSha256"],
            v1["contentSha256"])
        # Regrading the same corrected label revision is idempotent.
        v2_again = _grade(self.root, cases=[case], store_dir=store,
                          labels_dir=labels_v2, protocol=self.protocol)
        self.assertTrue(v2_again["replayed"])
        self.assertEqual(v2_again["contentSha256"], v2["contentSha256"])
        self.assertEqual(
            (Path(v2_again["gradeDir"]) / "scorecard.json").read_bytes(),
            (Path(v2["gradeDir"]) / "scorecard.json").read_bytes())

    def test_invalid_comparator_and_diagnostic_arm_never_qualify(self):
        cases = [_case("928001"), _case("928002")]
        labels = [{"player": "928001", "box": NORMAL_BOX, "minutes": 24.0},
                  {"player": "928002", "box": NORMAL_BOX, "minutes": 24.0}]
        # (a) baseline calibration is non-authoritative diagnostic -> invalid.
        specs = []
        for case in cases:
            specs.append({"case": case, "arm": "released_baseline",
                          "fpts": 12.0, "minutes": 24.0,
                          "classification":
                              "non_authoritative_uncalibrated_diagnostic"})
            specs.append({"case": case, "arm": "recent_workload",
                          "fpts": 11.0, "minutes": 24.0})
        result = self._run(cases, labels, specs)
        gates = result["scorecard"]["gates"]
        self.assertFalse(gates["comparator"]["valid"])
        self.assertEqual(gates["releaseConclusion"], "invalid_comparator")
        self.assertEqual(result["scorecard"]["matched"][
            "releaseEligiblePairs"], 0)
        self.assertFalse(gates["releaseEligible"])
        self.assertTrue(any(
            "non_authoritative_uncalibrated" in reason
            for reason in gates["comparator"]["reasons"]))
        # (b) baseline diagnostic provenance + a diagnostic extra arm.
        shutil.rmtree(self.root)
        self.root = Path(self.tmp.name)
        specs = []
        for case in cases:
            specs.append({"case": case, "arm": "released_baseline",
                          "fpts": 12.0, "minutes": 24.0,
                          "kind": "retrospective_diagnostic",
                          "diagnostic": True,
                          "classification": "historically_reconstructable_reference"})
            specs.append({"case": case, "arm": "recent_workload",
                          "fpts": 11.0, "minutes": 24.0})
            specs.append({"case": case, "arm": "diagnostic_arm",
                          "fpts": 9.0, "minutes": 20.0,
                          "kind": "retrospective_diagnostic",
                          "diagnostic": True,
                          "classification": "historically_reconstructable_reference"})
        result = self._run(cases, labels, specs)
        scorecard = result["scorecard"]
        gates = scorecard["gates"]
        self.assertFalse(gates["comparator"]["valid"])
        self.assertTrue(any(
            "no_baseline_usable_forecasts" in reason
            for reason in gates["comparator"]["reasons"]))
        self.assertEqual(result["scorecard"]["coverage"]["primaryEligible"][
            "perArm"]["released_baseline"]["categories"]["diagnostic"], 2)
        self.assertEqual(gates["releaseConclusion"], "invalid_comparator")
        self.assertIn("diagnostic_arm", scorecard["diagnosticComparators"])
        self.assertFalse(scorecard["diagnosticComparators"]["diagnostic_arm"][
            "protocolArm"])
        self.assertFalse(scorecard["diagnosticComparators"]["diagnostic_arm"][
            "qualifiesForRelease"])
        # (c) valid serving comparator: gates evaluate, but a draft protocol
        # cannot form release-eligible pairs (the frozen-protocol check is
        # covered by ReleaseProvenanceTests).
        shutil.rmtree(self.root)
        self.root = Path(self.tmp.name)
        specs = []
        for case in cases:
            specs.append({"case": case, "arm": "released_baseline",
                          "fpts": 12.0, "minutes": 24.0})
            specs.append({"case": case, "arm": "recent_workload",
                          "fpts": 11.0, "minutes": 24.0})
        result = self._run(cases, labels, specs)
        gates = result["scorecard"]["gates"]
        self.assertTrue(gates["comparator"]["valid"])
        self.assertEqual(result["scorecard"]["matched"][
            "releaseEligiblePairs"], 0)
        self.assertEqual(gates["releaseConclusion"],
                         "pending_no_release_eligible_pairs")
        self.assertFalse(gates["activationAllowed"])
        self.assertFalse(gates["releaseEligible"])
        self.assertEqual(gates["checks"]["headlineSampleMinimum"]["status"],
                         "pending")
        self.assertEqual(gates["checks"]["validComparatorAndProvenance"][
            "status"], "pending")

    def test_pre_final_pending_state_is_not_an_invalid_comparator(self):
        # First-pair pre-final state: all eligible outcomes pending.  The
        # comparator is not assessable yet (valid=None), so the release
        # conclusion is pending, never invalid_comparator.
        case = _case("929101")
        specs = [
            {"case": case, "arm": "released_baseline", "fpts": 12.0,
             "minutes": 24.0},
            {"case": case, "arm": "recent_workload", "fpts": 11.0,
             "minutes": 24.0},
        ]
        labels = [{"player": "929101", "state": "pending"}]
        result = self._run([case], labels, specs)
        scorecard = result["scorecard"]
        gates = scorecard["gates"]
        self.assertIsNone(gates["comparator"]["valid"])
        self.assertIn("no_verified_played_outcomes_yet",
                      gates["comparator"]["reasons"])
        self.assertEqual(scorecard["cohort"]["primaryEligible"][
            "outcomeStates"]["pending"], 1)
        self.assertEqual(scorecard["matched"]["pairs"], 0)
        self.assertEqual(gates["releaseConclusion"],
                         "pending_no_verified_played_outcomes")
        self.assertEqual(gates["checks"]["validComparatorAndProvenance"][
            "status"], "pending")
        self.assertFalse(gates["releaseEligible"])
        self.assertFalse(gates["activationAllowed"])

    def test_final_evidence_leakage_into_forecast_is_detected(self):
        case = _case("929001")
        specs = [{"case": case, "arm": arm, "fpts": 11.0, "minutes": 22.0,
                  "evidenceIds": ["ev:final:0022600478:929001"]}
                 for arm in ("released_baseline", "recent_workload")]
        labels = [{"player": "929001", "box": NORMAL_BOX, "minutes": 24.0}]
        result = self._run([case], labels, specs)
        leakage = result["scorecard"]["leakage"]
        self.assertTrue(leakage["checked"])
        self.assertTrue(leakage["findings"])
        self.assertTrue(any("final evidence id" in finding["issue"]
                            for finding in leakage["findings"]))
        # The report itself is attached; the grade must never present leakage
        # as clean evidence.
        self.assertNotEqual(leakage["findings"], [])
        self.assertEqual(result["scorecard"]["study"]["releaseEligible"], False)


# ===========================================================================
# Release provenance consistency (Fix 2)
# ===========================================================================


class ReleaseProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protocol_path, self.protocol, self.protocol_sha = \
            _frozen_protocol_file(self.root / "protocol")

    def tearDown(self):
        self.tmp.cleanup()

    def _package(self, name, *, cases, labels, record_specs,
                 protocol=None, protocol_path=None, protocol_sha=None,
                 **kwargs):
        return _build_release_package(
            self.root / name, cases=cases, label_specs=labels,
            record_specs=record_specs,
            protocol_path=protocol_path or self.protocol_path,
            protocol=protocol or self.protocol,
            protocol_sha=protocol_sha or self.protocol_sha, **kwargs)

    def _specs(self, cases, **spec_overrides):
        return [{"case": case, "arm": arm, "fpts": 12.0, "minutes": 24.0,
                 **spec_overrides} for case in cases
                for arm in ("released_baseline", "recent_workload")]

    def test_valid_frozen_pair_and_wrong_or_missing_protocol(self):
        case = _case("930101")
        labels = [{"player": "930101", "box": NORMAL_BOX, "minutes": 24.0}]
        valid = self._package(
            "valid", cases=[case], labels=labels,
            record_specs=self._specs([case]))
        scorecard = _grade_release_package(valid)
        self.assertTrue(
            scorecard["inputs"]["protocolCheck"]["consistent"])
        self.assertEqual(scorecard["matched"]["explicitPairs"], 1)
        self.assertEqual(scorecard["matched"]["releaseEligiblePairs"], 1)
        self.assertTrue(
            scorecard["releaseEligibility"]["packageEligible"])
        self.assertTrue(scorecard["releaseEligibility"]["slots"][
            case["originSlot"]]["eligible"])
        # A different frozen protocol artifact cannot validate the package's
        # store/capture protocol identity, while diagnostic grading remains.
        other_path, other_protocol, other_sha = _frozen_protocol_file(
            self.root / "other-protocol", now="2026-12-30T19:45:00Z")
        wrong = _grade_release_package(
            valid, protocol=other_protocol, protocol_sha256=other_sha)
        self.assertFalse(
            wrong["inputs"]["protocolCheck"]["consistent"])
        self.assertEqual(wrong["matched"]["explicitPairs"], 1)
        self.assertEqual(wrong["matched"]["releaseEligiblePairs"], 0)
        self.assertIn("protocol_check_inconsistent",
                      wrong["releaseEligibility"]["globalReasons"])
        # Missing capture-manifest protocol identity is explicit ineligibility.
        no_identity = self._package(
            "no-identity", cases=[case], labels=labels,
            record_specs=self._specs([case]),
            capture_mutate=lambda manifest, ctx: manifest.update(protocol={}))
        result = _grade_release_package(no_identity)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertFalse(
            result["inputs"]["protocolCheck"]["consistent"])
        # A draft protocol cannot form release-eligible pairs at all.
        draft = self._package(
            "draft", cases=[case], labels=labels,
            record_specs=self._specs([case]),
            protocol=pp.build_protocol(),
            protocol_path=self.protocol_path)
        draft_result = _grade_release_package(
            draft, protocol=pp.build_protocol(),
            protocol_sha256=None)
        self.assertEqual(
            draft_result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn("protocol_not_frozen",
                      draft_result["releaseEligibility"]["globalReasons"])

    def test_incorrect_store_or_universe_evidence_zeroes_release_pairs(self):
        case = _case("930201")
        labels = [{"player": "930201", "box": NORMAL_BOX, "minutes": 24.0}]
        specs = self._specs(
            [case], issue="2026-12-30T20:01:12Z",
            commit="2026-12-30T20:01:13Z")
        base = self._package("base", cases=[case], labels=labels,
                             record_specs=specs)
        self.assertEqual(
            _grade_release_package(base)["matched"]["releaseEligiblePairs"],
            1)

        def wrong_both(manifest, ctx):
            manifest["storeManifestSha256"] = "0" * 64
            manifest["universe"]["sha256"] = "1" * 64

        mismatched = self._package(
            "mismatched", cases=[case], labels=labels, record_specs=specs,
            capture_mutate=wrong_both)
        result = _grade_release_package(mismatched)
        self.assertFalse(result["inputs"]["protocolCheck"]["consistent"])
        self.assertTrue(result["inputs"]["warnings"])
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn("protocol_check_inconsistent",
                      result["releaseEligibility"]["globalReasons"])
        self.assertIn(
            "capture_manifest_universe_sha256_mismatch",
            result["releaseEligibility"]["globalReasons"])
        # Wrong universe hash alone (store and protocol unaffected) is still
        # explicit release ineligibility and keeps diagnostic denominators.
        wrong_universe = self._package(
            "wrong-universe", cases=[case], labels=labels,
            record_specs=specs,
            capture_mutate=lambda manifest, ctx: manifest["universe"].update(
                sha256="2" * 64))
        result = _grade_release_package(wrong_universe)
        self.assertTrue(result["inputs"]["protocolCheck"]["consistent"])
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "capture_manifest_universe_sha256_mismatch",
            result["releaseEligibility"]["globalReasons"])
        # Wrong per-slot universe-row hash and record hash.
        wrong_slot_universe = self._package(
            "wrong-slot-universe", cases=[case], labels=labels,
            record_specs=specs,
            slot_mutate=lambda slot, rows, records: slot.update(
                universeRowsSha256="3" * 64))
        result = _grade_release_package(wrong_slot_universe)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "capture_manifest_universe_rows_sha256_mismatch",
            result["releaseEligibility"]["slots"][case["originSlot"]][
                "reasons"])
        wrong_records = self._package(
            "wrong-records", cases=[case], labels=labels,
            record_specs=specs,
            slot_mutate=lambda slot, rows, records: slot["records"].update(
                recordsSha256="4" * 64))
        result = _grade_release_package(wrong_records)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "capture_manifest_records_sha256_mismatch",
            result["releaseEligibility"]["slots"][case["originSlot"]][
                "reasons"])
        # Missing capture manifest and missing universe evidence.
        no_manifest = self._package(
            "no-manifest", cases=[case], labels=labels, record_specs=specs,
            include_capture_manifest=False)
        result = _grade_release_package(
            no_manifest, capture_manifest_path=None)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn("capture_manifest_missing",
                      result["releaseEligibility"]["globalReasons"])
        result = _grade_release_package(base, universe_path=None)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn("universe_evidence_missing",
                      result["releaseEligibility"]["globalReasons"])

    def test_omitted_slot_and_roster_conflict_zero_release_pairs(self):
        case = _case("930301")
        labels = [{"player": "930301", "box": NORMAL_BOX, "minutes": 24.0}]
        specs = self._specs([case])
        omitted = self._package(
            "omitted", cases=[case], labels=labels, record_specs=specs,
            capture_mutate=lambda manifest, ctx: manifest.update(slots=[]))
        result = _grade_release_package(omitted)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "capture_manifest_slot_missing",
            result["releaseEligibility"]["slots"][case["originSlot"]][
                "reasons"])
        bad_roster = self._package(
            "bad-roster", cases=[case], labels=labels, record_specs=specs,
            slot_mutate=lambda slot, rows, records: slot.update(
                caseKeys=slot["caseKeys"] + ["extra-case"],
                eligibleCaseCount=slot["eligibleCaseCount"] + 1))
        result = _grade_release_package(bad_roster)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        reasons = result["releaseEligibility"]["slots"][
            case["originSlot"]]["reasons"]
        self.assertIn("capture_manifest_case_keys_mismatch", reasons)
        self.assertIn(
            "capture_manifest_eligible_case_count_mismatch", reasons)

    def test_publication_freeze_window_and_commit_boundaries(self):
        case = _case("930401")
        labels = [{"player": "930401", "box": NORMAL_BOX, "minutes": 24.0}]
        specs = self._specs(
            [case], issue="2026-12-30T20:01:12Z",
            commit="2026-12-30T20:01:13Z")
        # Issue and commit both predate the protocol freeze (issue is still
        # inside the origin window, so the diagnostic pair remains).
        late_freeze_path, late_freeze, late_freeze_sha = \
            _frozen_protocol_file(
                self.root / "late-freeze", now="2026-12-30T20:02:00Z")
        before_freeze = self._package(
            "before-freeze", cases=[case], labels=labels,
            record_specs=specs, protocol=late_freeze,
            protocol_path=late_freeze_path, protocol_sha=late_freeze_sha)
        result = _grade_release_package(before_freeze)
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        reasons = result["releaseEligibility"]["denied"][case["originSlot"]][0]
        self.assertIn("publication_before_protocol_freeze", reasons)
        # Issue inside the window but the distinct commit time crosses it.
        commit_late = self._package(
            "commit-late", cases=[case], labels=labels,
            record_specs=self._specs(
                [case], commit="2026-12-30T20:45:00Z"))
        result = _grade_release_package(commit_late)
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "publication_commit_outside_origin_window",
            result["releaseEligibility"]["denied"][case["originSlot"]][0])
        # Commit exactly at the origin-known tipoff is not pre-tip.
        commit_tipoff = self._package(
            "commit-tipoff", cases=[case], labels=labels,
            record_specs=self._specs(
                [case], commit="2026-12-31T20:00:00Z"))
        result = _grade_release_package(commit_tipoff)
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "publication_commit_at_or_after_origin_known_tipoff",
            result["releaseEligibility"]["denied"][case["originSlot"]][0])
        # Issue after the +/-30 min cutoff (also structurally excluded).
        issue_late = self._package(
            "issue-late", cases=[case], labels=labels,
            record_specs=self._specs(
                [case], issue="2026-12-30T20:45:00Z",
                commit="2026-12-30T20:45:01Z"))
        result = _grade_release_package(issue_late)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertEqual(result["matched"]["explicitPairs"], 0)
        per_arm = result["coverage"]["primaryEligible"]["perArm"][
            "released_baseline"]
        self.assertEqual(per_arm["categories"]["excluded"], 1)

    def test_detected_leakage_and_illegal_fit_cutoffs(self):
        case = _case("930501")
        labels = [{"player": "930501", "box": NORMAL_BOX, "minutes": 24.0}]
        leak_specs = self._specs(
            [case], evidenceIds=[f"ev:final:{GAME}:930501"])
        leaked = self._package(
            "leaked", cases=[case], labels=labels, record_specs=leak_specs)
        result = _grade_release_package(leaked)
        self.assertTrue(result["leakage"]["findings"])
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            f"label_leakage_findings:{len(result['leakage']['findings'])}",
            result["releaseEligibility"]["globalReasons"])
        self.assertEqual(
            result["gates"]["checks"]["leakageClean"]["status"], "fail")
        # v1's declared fit-before-first-origin rule rejects a later rolling
        # cutoff even though it is before that record's own origin.
        later = _case("930502", tipoff="2027-01-01T20:00:00Z",
                      origin="2026-12-31T20:00:00Z",
                      target="2027-01-01")
        later_labels = [{
            "player": "930502", "box": NORMAL_BOX, "minutes": 24.0,
            "tipoff": "2027-01-01T20:00:00Z",
            "target": "2027-01-01"}]
        later_specs = self._specs(
            [later], fitCutoff="2026-12-31T00:00:00Z")
        later_package = self._package(
            "later-cutoff", cases=[later], labels=later_labels,
            record_specs=later_specs)
        result = _grade_release_package(later_package)
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "fit_cutoff_not_before_first_origin",
            result["releaseEligibility"]["denied"][later["originSlot"]][0])
        # A successor protocol's declared fixed cutoff is enforced.
        fixed_path, fixed_protocol, fixed_sha = _frozen_protocol_file(
            self.root / "fixed-protocol",
            mutate=lambda protocol: protocol.update(fitCutoffPolicy={
                "mode": "fixed",
                "cutoffUtc": "2026-12-30T00:00:00Z"}))
        fixed_specs = self._specs(
            [case], fitCutoff="2026-12-30T01:00:00Z")
        fixed_package = self._package(
            "fixed", cases=[case], labels=labels, record_specs=fixed_specs,
            protocol=fixed_protocol, protocol_path=fixed_path,
            protocol_sha=fixed_sha)
        result = _grade_release_package(fixed_package)
        self.assertEqual(result["matched"]["explicitPairs"], 1)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 0)
        self.assertIn(
            "fit_cutoff_after_declared_fixed_cutoff",
            result["releaseEligibility"]["denied"][case["originSlot"]][0])
        # The same later-origin record is eligible under a declared rolling
        # rule with a pinned floor.
        rolling_path, rolling_protocol, rolling_sha = _frozen_protocol_file(
            self.root / "rolling-protocol",
            mutate=lambda protocol: protocol.update(fitCutoffPolicy={
                "mode": "rolling",
                "floorUtc": "2026-12-30T00:00:00Z"}))
        rolling_package = self._package(
            "rolling", cases=[later], labels=later_labels,
            record_specs=later_specs, protocol=rolling_protocol,
            protocol_path=rolling_path, protocol_sha=rolling_sha)
        result = _grade_release_package(rolling_package)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 1)

    def test_valid_slot_survives_other_slot_issue_and_correct_package_restores(self):
        case_a = _case("930601")
        case_b = _case("930602", tipoff="2026-12-31T21:00:00Z",
                       origin="2026-12-30T21:00:00Z")
        cases = [case_a, case_b]
        labels = [
            {"player": "930601", "box": NORMAL_BOX, "minutes": 24.0},
            {"player": "930602", "box": NORMAL_BOX, "minutes": 24.0,
             "tipoff": "2026-12-31T21:00:00Z"},
        ]
        specs = self._specs(cases)

        def break_slot_b(manifest, ctx):
            for slot in manifest["slots"]:
                if slot["originSlot"] == case_b["originSlot"]:
                    slot["universeRowsSha256"] = "9" * 64

        broken = self._package(
            "two-slots-broken", cases=cases, labels=labels,
            record_specs=specs, capture_mutate=break_slot_b)
        result = _grade_release_package(broken)
        self.assertEqual(result["matched"]["explicitPairs"], 2)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 1)
        self.assertTrue(result["releaseEligibility"]["slots"][
            case_a["originSlot"]]["eligible"])
        self.assertFalse(result["releaseEligibility"]["slots"][
            case_b["originSlot"]]["eligible"])
        # Replacing the mismatched package with the correct one restores the
        # expected count (both slots eligible).
        correct = self._package(
            "two-slots-correct", cases=cases, labels=labels,
            record_specs=specs)
        result = _grade_release_package(correct)
        self.assertEqual(result["matched"]["explicitPairs"], 2)
        self.assertEqual(result["matched"]["releaseEligiblePairs"], 2)

    def test_grade_command_reports_release_provenance(self):
        case = _case("930701")
        labels = [{"player": "930701", "box": NORMAL_BOX, "minutes": 24.0}]
        package = self._package(
            "command-valid", cases=[case], labels=labels,
            record_specs=self._specs([case]))
        cohorts = self.root / "cohorts.json"
        cohorts.write_text("{}\n", encoding="utf-8")

        def run(out_name):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = g.main([
                    "grade", "--store", str(package["store"]),
                    "--universe", str(package["universe"]),
                    "--capture-manifest", str(package["captureManifest"]),
                    "--labels-dir", str(package["labels"]),
                    "--protocol", str(package["protocolPath"]),
                    "--cohorts", str(cohorts),
                    "--out-root", str(self.root / out_name),
                    "--no-followup", "--no-episodes"])
            self.assertEqual(code, 0)
            return json.loads(out.getvalue())

        valid = run("grades-valid")
        self.assertEqual(valid["releaseEligiblePairs"], 1)
        self.assertEqual(valid["releaseConclusion"],
                         "pending_headline_minimum")
        manifest = json.loads(package["captureManifest"].read_text())
        manifest["storeManifestSha256"] = "f" * 64
        manifest["universe"]["sha256"] = "e" * 64
        package["captureManifest"].write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        invalid = run("grades-invalid")
        self.assertEqual(invalid["releaseEligiblePairs"], 0)
        score_files = list((self.root / "grades-invalid" / "grades").glob(
            "grade-*/scorecard.json"))
        self.assertEqual(len(score_files), 1)
        scorecard = json.loads(score_files[0].read_text())
        self.assertFalse(scorecard["inputs"]["protocolCheck"]["consistent"])
        self.assertEqual(scorecard["matched"]["explicitPairs"], 1)


# ===========================================================================
# DB verified-final ingestion
# ===========================================================================


INIT_SQL = """
CREATE TABLE schedule_revisions (revision_id TEXT, kind TEXT, source TEXT,
    known_from TEXT, season TEXT, payload_hash TEXT, payload BLOB,
    recorded_at TEXT);
CREATE TABLE final_game_coverage (game TEXT, season TEXT, date TEXT,
    tipoff TEXT, schedule_revision_id TEXT, final_status TEXT,
    verified_final INTEGER, coverage_status TEXT, final_known_from TEXT,
    final_revision TEXT, final_payload_hash TEXT, unresolved_reasons TEXT,
    state_revision TEXT, updated_at TEXT, last_attempt_at TEXT);
CREATE TABLE final_game_coverage_revisions (game TEXT,
    available_from TEXT, available_until TEXT, state_revision TEXT,
    season TEXT, date TEXT, tipoff TEXT, schedule_revision_id TEXT,
    final_status TEXT, verified_final INTEGER, coverage_status TEXT,
    final_known_from TEXT, final_revision TEXT, final_payload_hash TEXT,
    unresolved_reasons TEXT);
CREATE TABLE final_player_coverage (game TEXT, player TEXT,
    result_state TEXT, status TEXT, appearance_revision TEXT,
    box_known_from TEXT, evidence_fingerprint TEXT, state_revision TEXT);
CREATE TABLE final_player_coverage_revisions (game TEXT, player TEXT,
    available_from TEXT, available_until TEXT, result_state TEXT,
    status TEXT, appearance_revision TEXT, box_known_from TEXT,
    evidence_fingerprint TEXT, state_revision TEXT);
CREATE TABLE appearances (game TEXT, player TEXT, date TEXT, body BLOB,
    known_from TEXT);
CREATE TABLE appearance_revisions (game TEXT, player TEXT, date TEXT,
    known_from TEXT, known_until TEXT, body BLOB);
"""

PLAYED_BODY = {
    "status": "played", "min": 24.0, "fga": 11, "fgm": 5, "fg3a": 5,
    "fg3m": 2, "fta": 2, "ftm": 2, "oreb": 1, "dreb": 4, "ast": 3, "stl": 1,
    "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0, "pts": 14,
    "disciplineVerified": True,
}
DNP_BODY = {"status": "dnp", "min": 0, "reason": "coach"}
PROVISIONAL_BODY = {
    "status": "played", "min": 22.0, "fga": 9, "fgm": 4, "fg3a": 4, "fg3m": 1,
    "fta": 2, "ftm": 1, "oreb": 0, "dreb": 3, "ast": 2, "stl": 0, "blk": 0,
    "tov": 1, "pf": 1, "tf": 1, "ff": 0, "pts": 10,
    "disciplineVerified": False,
}
# Corrected final boxes for player 942001: A scores 0.0, B scores 10.6.
CORR_A = dict(ZERO_BOX)
CORR_B = dict(TIE_10_6_BOX)
T1 = "2026-12-30T23:00:00+00:00"
T2 = "2026-12-31T01:00:00+00:00"
ASOF_1 = "2026-12-30T23:30:00Z"
ASOF_2 = "2026-12-31T01:30:00Z"


def _app_body(box, minutes):
    return {**box, "status": "played", "min": float(minutes),
            "disciplineVerified": True}


def _gz(payload):
    return gzip.compress(json.dumps(payload).encode("utf-8"))


class IngestLabelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.db_path = cls.root / "snapshot.sqlite3"
        cls._build_db()
        cls.cases = cls._cases()
        cls.protocol = pp.build_protocol()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def _cases():
        g1, g2 = "0022600478", "0022600479"
        g3, g4 = "0022600480", "0022600481"
        g5, g6 = "0022600482", "0022600483"
        g7, g8 = "0022600484", "0022600485"
        return [
            _case("940001", game=g1), _case("940002", game=g1),
            _case("940011", game=g2), _case("940012", game=g2),
            _case("940021", game=g3), _case("940022", game=g3),
            _case("940031", game=g4),
            _case("940041", game=g5),
            _case("940051", game=g6, tipoff="2026-12-31T21:30:00Z"),
            _case("940061", game=g7),
            _case("940071", game=g8),
        ]

    @classmethod
    def _build_db(cls):
        db = sqlite3.connect(cls.db_path)
        db.executescript(INIT_SQL)
        games = {
            "0022600478": ("2026-12-31", "2026-12-31T20:00:00+00:00", 1,
                           "verified_final", "complete"),
            "0022600479": ("2026-12-31", "2026-12-31T20:00:00+00:00", 0,
                           "scheduled", "scheduled"),
            "0022600480": ("2026-12-31", "2026-12-31T20:00:00+00:00", 1,
                           "verified_final", "complete"),
            "0022600481": ("2026-12-31", "2026-12-31T20:00:00+00:00", 1,
                           "verified_final", "complete"),
            "0022600482": ("2026-12-31", "2026-12-31T20:00:00+00:00", 1,
                           "verified_final", "complete"),
            "0022600483": ("2026-12-31", "2026-12-31T21:30:00+00:00", 1,
                           "verified_final", "complete"),
            "0022600484": ("2026-12-31", "2026-12-31T20:00:00+00:00", 0,
                           "incomplete", "incomplete"),
        }
        payload_games = []
        for game_id, (day, tipoff, verified, final_status, coverage) in \
                games.items():
            payload_games.append({
                "gameId": game_id, "date": day, "tipoff": tipoff,
                "scheduledTipoff": tipoff, "verifiedTipoff": None,
                "rescheduled": game_id == "0022600483",
                "postponed": False, "replacesGameId": None,
                "status": 1, "season": "2026",
            })
        payload = {"season": "2026", "seasonYear": "2026-27",
                   "source": "nba_official_schedule",
                   "games": payload_games, "teams": {}, "nbaWeeks": []}
        db.execute(
            "insert into schedule_revisions values (?,?,?,?,?,?,?,?)",
            ("sched-test", "nba_schedule", "nba_official_schedule",
             "2026-12-30T14:16:00+00:00", "2026", "h" * 64,
             _gz(payload), "2026-12-30T14:16:00+00:00"))
        for game_id, (day, tipoff, verified, final_status, coverage) in \
                games.items():
            row = (game_id, "2027", day, tipoff, "sched-test", final_status,
                   verified, coverage,
                   "2026-12-30T14:16:00+00:00" if verified else None,
                   f"archive:2027:{game_id}", "p" * 64, "[]",
                   f"final_game_state:{game_id}", "2026-12-30T14:16:00+00:00",
                   "2026-12-30T14:16:00+00:00")
            db.execute(
                "insert into final_game_coverage values (" +
                ",".join("?" * 15) + ")", row)
            db.execute(
                "insert into final_game_coverage_revisions (game, "
                "available_from, available_until, state_revision, season, "
                "date, tipoff, schedule_revision_id, final_status, "
                "verified_final, coverage_status, final_known_from, "
                "final_revision, final_payload_hash, unresolved_reasons) "
                "values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (game_id, "2026-12-30T14:16:00+00:00", None,
                 f"final_game_state:{game_id}", "2027", day, tipoff,
                 "sched-test", final_status, verified, coverage,
                 "2026-12-30T14:16:00+00:00" if verified else None,
                 f"archive:2027:{game_id}", "p" * 64, "[]"))

        def add_player(game, player, result_state, status="played",
                       state_rev=None, known="2026-12-30T14:16:00+00:00",
                       available_from="2026-12-30T14:16:00+00:00",
                       available_until=None):
            state_rev = state_rev or f"final_player_state:{game}:{player}"
            db.execute(
                "insert into final_player_coverage values (?,?,?,?,?,?,?,?)",
                (game, player, result_state, status, known, known,
                 ("f" * 64), state_rev))
            db.execute(
                "insert into final_player_coverage_revisions (game, player, "
                "available_from, available_until, result_state, status, "
                "appearance_revision, box_known_from, evidence_fingerprint, "
                "state_revision) values (?,?,?,?,?,?,?,?,?,?)",
                (game, player, available_from, available_until, result_state,
                 status, known, known, "f" * 64, state_rev))

        def add_appearance(game, player, body, known="2026-12-30T14:16:00+00:00",
                           date="2026-12-31", *, revision=False,
                           known_until=None, raw_known_from=None):
            raw = _gz(body)
            if revision:
                db.execute(
                    "insert into appearance_revisions values (?,?,?,?,?,?)",
                    (game, player, date,
                     raw_known_from if raw_known_from is not None else known,
                     known_until, raw))
            else:
                db.execute(
                    "insert into appearances values (?,?,?,?,?)",
                    (game, player, date, raw, known))

        # G1: verified played + verified DNP.
        add_player("0022600478", "940001", "verified_played")
        add_appearance("0022600478", "940001", PLAYED_BODY)
        add_player("0022600478", "940002", "verified_dnp", status="dnp")
        add_appearance("0022600478", "940002", DNP_BODY)
        # G3: final complete game; 940021 has no coverage row (missing player
        # coverage), 940022 is verified_played but has no appearance row.
        add_player("0022600480", "940022", "verified_played")
        # G4: provisional scoring evidence (nonzero discipline unverified).
        add_player("0022600481", "940031", "verified_played")
        add_appearance("0022600481", "940031", PROVISIONAL_BODY)
        # G5: corrected final as-of T1 -> T2.
        add_player("0022600482", "940041", "verified_played", known=T1,
                   available_from=T1)
        add_player("0022600482", "940041", "verified_played", known=T2,
                   available_from=T2)
        # (duplicate current row for G5: latest)
        db.execute("delete from final_player_coverage where game=? and player=?",
                   ("0022600482", "940041"))
        db.execute(
            "insert into final_player_coverage values (?,?,?,?,?,?,?,?)",
            ("0022600482", "940041", "verified_played", "played", T2, T2,
             "f" * 64, "final_player_state:0022600482:940041"))
        add_appearance("0022600482", "940041",
                       _app_body(CORR_A, 5.0), revision=True,
                       known=T1, known_until=T2, raw_known_from="")
        add_appearance("0022600482", "940041",
                       _app_body(CORR_B, 30.0), revision=True,
                       known=T2, known_until=None, raw_known_from=T2)
        # G6: revised schedule identity.
        add_player("0022600483", "940051", "verified_played")
        add_appearance("0022600483", "940051", PLAYED_BODY)
        # G7: unverified final not observed as a verified completion.
        add_player("0022600484", "940061", "verified_played")
        add_appearance("0022600484", "940061", PLAYED_BODY)
        db.commit()
        db.close()

    def test_ingest_states_revisions_and_schedule_identity(self):
        result = g.ingest_final_labels(
            self.db_path, cases=self.cases,
            label_package_dir=self.root / "labels-2",
            as_of=ASOF_2, protocol=self.protocol, followup=False)
        package = g.load_final_package(result["packageDir"])
        labels = package["labelsByPlayerGame"]
        pg = lambda player: f"{SEASON}|{GAME}|{player}"  # noqa: E731

        def state(player, game=GAME):
            return labels[f"{SEASON}|{game}|{player}"]

        played = state("940001")
        self.assertEqual(played["outcomeState"], "verified_played")
        self.assertEqual(played["minutes"], 24.0)
        self.assertAlmostEqual(played["fpts"], 13.7)
        self.assertEqual(played["boxScore"]["pts"], 14)
        self.assertEqual(played["scheduleIdentity"], "original")
        self.assertEqual(played["verifiedTipoffUtc"], TIPOFF)
        self.assertTrue(played["finalEvidenceIds"])
        self.assertEqual(
            pc.validate_final_label(played, scoring=pc.scoring_block()), [])

        dnp = state("940002")
        self.assertEqual(dnp["outcomeState"], "verified_dnp")
        self.assertIsNone(dnp["minutes"])
        self.assertIsNone(dnp["boxScore"])

        pending = state("940011", "0022600479")
        self.assertEqual(pending["outcomeState"], "pending")
        self.assertIsNone(pending["verifiedTipoffUtc"])
        self.assertEqual(pending["provenance"]["tipoffStatus"],
                         "scheduled_origin_known")

        missing_row = state("940021", "0022600480")
        self.assertEqual(missing_row["outcomeState"], "missing")
        self.assertEqual(missing_row["reason"], "missing_player_coverage")
        missing_app = state("940022", "0022600480")
        self.assertEqual(missing_app["outcomeState"], "missing")
        self.assertEqual(missing_app["reason"], "missing_appearance")

        provisional = state("940031", "0022600481")
        self.assertEqual(provisional["outcomeState"], "unverified")
        self.assertEqual(provisional["reason"], "provisional_scoring_evidence")

        revised = state("940051", "0022600483")
        self.assertEqual(revised["outcomeState"], "verified_played")
        self.assertEqual(revised["scheduleIdentity"], "revised")

        unverified = state("940061", "0022600484")
        self.assertEqual(unverified["outcomeState"], "unverified")
        self.assertIn("unverified_final", unverified["reason"])
        self.assertIsNone(unverified["verifiedTipoffUtc"])
        self.assertEqual(unverified["provenance"]["tipoffStatus"],
                         "unverified")

        absent = state("940071", "0022600485")
        self.assertEqual(absent["outcomeState"], "missing")
        self.assertEqual(absent["reason"], "missing_final")

        corrected = state("940041", "0022600482")
        self.assertEqual(corrected["outcomeState"], "verified_played")
        self.assertAlmostEqual(corrected["fpts"], 10.6)
        self.assertEqual(corrected["minutes"], 30.0)

    def test_as_of_corrected_final_and_replay_idempotency(self):
        first = g.ingest_final_labels(
            self.db_path, cases=self.cases,
            label_package_dir=self.root / "labels-1", as_of=ASOF_1,
            protocol=self.protocol, followup=False)
        package1 = g.load_final_package(first["packageDir"])
        label1 = package1["labelsByPlayerGame"][f"{SEASON}|0022600482|940041"]
        self.assertEqual(label1["outcomeState"], "verified_played")
        self.assertAlmostEqual(label1["fpts"], 0.0)
        self.assertEqual(label1["minutes"], 5.0)
        second = g.ingest_final_labels(
            self.db_path, cases=self.cases,
            label_package_dir=self.root / "labels-2", as_of=ASOF_2,
            protocol=self.protocol, followup=False)
        package2 = g.load_final_package(second["packageDir"])
        label2 = package2["labelsByPlayerGame"][f"{SEASON}|0022600482|940041"]
        self.assertAlmostEqual(label2["fpts"], 10.6)
        self.assertEqual(label2["minutes"], 30.0)
        self.assertNotEqual(label1["revisionId"], label2["revisionId"])
        self.assertNotEqual(first["labelRevisionKey"],
                            second["labelRevisionKey"])
        self.assertNotEqual(first["labelsSha256"], second["labelsSha256"])
        # Repeated ingestion of the same as-of snapshot is byte-idempotent.
        replay = g.ingest_final_labels(
            self.db_path, cases=self.cases,
            label_package_dir=self.root / "labels-2", as_of=ASOF_2,
            protocol=self.protocol, followup=False)
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["labelsSha256"], second["labelsSha256"])
        self.assertEqual(replay["finalManifestSha256"],
                         second["finalManifestSha256"])
        self.assertEqual(replay["labelRevisionKey"],
                         second["labelRevisionKey"])
        self.assertEqual(
            (Path(first["packageDir"]) / "final-labels.jsonl").read_bytes(),
            (Path(first["packageDir"]) / "final-labels.jsonl").read_bytes())

    def test_ingested_labels_grade_through_the_full_grader(self):
        labels_result = g.ingest_final_labels(
            self.db_path, cases=self.cases,
            label_package_dir=self.root / "labels", as_of=ASOF_2,
            protocol=self.protocol, followup=False)
        store, _ = _build_store(
            self.root, self.cases,
            [{"case": case, "arm": arm, "fpts": 12.0, "minutes": 24.0}
             for case in self.cases
             for arm in ("released_baseline", "recent_workload")])
        result = _grade(self.root, cases=self.cases, store_dir=store,
                        labels_dir=labels_result["packageDir"],
                        protocol=self.protocol)
        scorecard = result["scorecard"]
        cohort = scorecard["cohort"]
        self.assertEqual(cohort["fullEligible"]["distinctOutcomes"], 11)
        # Excluded from primary: revised identity (940051), unverified tipoff
        # (940061). Late/window rules not triggered here.
        self.assertEqual(cohort["excluded"]["byReason"], {
            "excluded_revised_game_identity": 1,
            "excluded_unverified_tipoff": 1,
        })
        # Pending (G2 x2), missing (G3 x2, G8), provisional unverified (G4)
        # and the two verified played cases stay in primary.
        self.assertEqual(cohort["primaryEligible"]["outcomeStates"], {
            "verified_played": 2,   # 940001 (G1), 940041 (G5)
            "verified_dnp": 1,      # 940002 (G1)
            "pending": 2,           # G2
            "missing": 3,           # G3 x2, G8
            "unverified": 1,        # 940031 provisional scoring evidence
        })
        # Matched pairs: both verified played cases with both arms usable.
        self.assertEqual(scorecard["matched"]["explicitPairs"], 2)
        # G1 actual FPTS 13.7, G5 corrected final actual FPTS 10.6; candidate
        # draws 12.0 -> CRPS (1.7 + 1.4) / 2 = 1.55.
        self.assertAlmostEqual(
            scorecard["matched"]["armMetrics"]["recent_workload"]["fptsCrps"],
            1.55)

    def test_leakage_check_flags_final_evidence_in_records(self):
        labels = g.load_final_package(
            g.ingest_final_labels(
                self.db_path, cases=self.cases[:1],
                label_package_dir=self.root / "labels-leak", as_of=ASOF_2,
                protocol=self.protocol, followup=False)["packageDir"])
        token = next(
            item for item in labels["labels"][0]["finalEvidenceIds"]
            if not item.startswith("ev:schedule:"))
        record = {
            "arm": "released_baseline", "recordType": "forecast",
            "case": {"caseKey": "x"},
            "evidenceIds": [token],
            "provenance": {"kind": "serving"},
        }
        leakage = g.check_no_label_leakage([record], labels["labels"])
        self.assertTrue(leakage["findings"])
        self.assertEqual(g.check_no_label_leakage(
            [], labels["labels"])["findings"], [])


# ===========================================================================
# Freeze flow with the fixture dry-run
# ===========================================================================


class FreezeFlowTests(unittest.TestCase):
    def test_freeze_after_fixture_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft_path = root / "draft.json"
            draft_path.write_bytes(pp.protocol_file_bytes(pp.build_protocol()))
            result = g.grade_fixture(
                FIXTURE, protocol_path=draft_path,
                grading_root=root / "dry-run",
                command={"argv": ["test", "grade", "--fixture"]})
            manifest_path = Path(result["gradeDir"]) / "grade-manifest.json"
            # The dry-run manifest written by the CLI carries fixture +
            # rulesSha256 evidence; the test path attaches it explicitly.
            manifest = json.loads(manifest_path.read_text())
            manifest["fixture"] = {
                "directory": str(FIXTURE),
                "storeManifestSha256": hashlib.sha256(
                    (FIXTURE / "store" / "manifest.json").read_bytes()
                ).hexdigest(),
                "storeRecordsSha256": hashlib.sha256(
                    (FIXTURE / "store" / "forecast-records.jsonl").read_bytes()
                ).hexdigest(),
                "universeSha256": hashlib.sha256(
                    (FIXTURE / "universe.jsonl").read_bytes()).hexdigest(),
                "labelsSha256": hashlib.sha256(
                    (FIXTURE / "final-labels" / "final-labels.jsonl")
                    .read_bytes()).hexdigest(),
                "labelRevisionKey": manifest["labelRevisionKey"],
            }
            manifest["rulesSha256"] = manifest["protocolRulesSha256"]
            manifest_path.write_text(json.dumps(manifest, indent=2,
                                                sort_keys=True) + "\n")
            # Freeze at 19:30Z, before the fixture's 20:01Z H24 publications:
            # valid even though the capture store already holds them.
            frozen = g.freeze_from_dry_run(
                protocol_path=draft_path,
                dry_run_manifest_path=manifest_path,
                out_dir=root / "protocol",
                fixture_dir=FIXTURE,
                capture_store=FIXTURE / "store",
                test_result="model.test_pretip_grade OK",
                now="2026-12-30T19:30:00Z")
            protocol_path = Path(frozen["protocolPath"])
            protocol = pp.load_protocol(protocol_path)
            self.assertEqual(protocol["protocol"]["status"], "frozen")
            self.assertEqual(protocol["protocol"]["frozenAtUtc"],
                             "2026-12-30T19:30:00Z")
            self.assertEqual(protocol["rulesSha256"],
                             pp.build_protocol()["rulesSha256"])
            self.assertEqual(frozen["protocolSha256"],
                             hashlib.sha256(protocol_path.read_bytes())
                             .hexdigest())
            self.assertEqual(
                frozen["dryRun"]["scorecardSha256"],
                result["contentSha256"])
            self.assertEqual(
                protocol["freeze"]["firstEligiblePublicationUtc"],
                "2026-12-30T20:01:12Z")
            self.assertEqual(
                set(protocol["artifacts"]["sourceHashes"]),
                {"model/pretip_grade.py", "model/prospective_protocol.py",
                 "tests/test_pretip_grade.py"})
            # Frozen protocol artifact has a stable SHA + manifest.
            dump = json.loads((root / "protocol" / "manifest.json").read_text())
            self.assertEqual(dump["protocolSha256"], frozen["protocolSha256"])
            # Freezing after the first eligible publication is rejected.
            with self.assertRaises(ValueError):
                g.freeze_from_dry_run(
                    protocol_path=draft_path,
                    dry_run_manifest_path=manifest_path,
                    out_dir=root / "protocol-late",
                    fixture_dir=FIXTURE,
                    capture_store=FIXTURE / "store",
                    test_result="tests ok",
                    now="2026-12-31T20:30:00Z")


if __name__ == "__main__":
    unittest.main()
