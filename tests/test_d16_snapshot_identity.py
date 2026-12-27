"""D16 focused regression tests: canonical saved snapshot identity resolution.

All databases, snapshots and decisions in this module are synthetic temporary
contract fixtures.  They exercise equivalent/conflicting snapshot identity
resolution across roster/player views, Lock-In record/finalize, scorecard
enumeration, weekly-gate baseline resolution and retention/pruning.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
import warnings
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from . import lock_in, retention, revision_store, scorecard, service
from . import snapshot_identity, weekly_gate
from .service import connect, pack

T_OLDER = "2026-12-01T08:00:00+00:00"
T_1100 = "2026-12-01T11:00:00+00:00"
T_1200 = "2026-12-01T12:00:00+00:00"
T_1300 = "2026-12-01T13:00:00+00:00"
T_1400 = "2026-12-01T14:00:00+00:00"
T_NOON = "2026-12-01T12:00:00+00:00"
T_AFTER = "2026-12-02T01:00:00+00:00"
INSTANT = "2026-12-01T23:00:00+00:00"
INSTANT_OFFSET = "2026-12-02T04:00:00+05:00"
INSTANT_Z = "2026-12-01T23:00:00Z"
TIPOFF = "2026-12-12T23:00:00+00:00"


def snapshot_body(tag, issued_at, *, forecast_id=None, league="1", roster="7",
                  player="p1", game="g1", include_issued_at=True):
    payload = {
        "schemaVersion": 1,
        "leagueId": league, "rosterId": roster, "issuedAt": issued_at,
        "modelVersion": "m1", "scoringVersion": "s1",
        "scoringWeights": {"pts": 1.0}, "scheduleVersion": "sched-1",
        "dataThrough": "2026-12-01", "currentWeek": 8,
        "roster": [{"playerId": player, "name": f"Player {player}"}],
        "people": {player: {"id": player, "name": f"Player {player}",
                            "team": "DEN", "position": "G"}},
        "forecasts": {player: [{
            "gameId": game, "date": "2026-12-12", "week": 8,
            "tipoff": TIPOFF, "forecastBasis": "assumes_playing",
            "forecastId": forecast_id or f"f-{tag}",
            "issuedAt": issued_at, "_draws": [10, 30],
        }]},
        "results": {}, "forms": {}, "weekSchedule": {},
        "scheduleWeeksByDate": {},
        "tag": tag,
    }
    if not include_issued_at:
        payload.pop("issuedAt", None)
    return payload


def put_snapshot(db, key, payload):
    raw = payload if isinstance(payload, (bytes, bytearray)) else pack(payload)
    db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
               ("1", "7", key, raw))
    db.commit()
    return raw


def record_decision(db, *, decision_at=T_NOON, forecast_issued_at=None,
                    player="p1", game_id="g1", week=8, score=20,
                    now="2026-12-01T14:00:00+00:00"):
    kwargs = {
        "league": "1", "roster": "7", "player": player, "week": week,
        "decision_at": decision_at, "score_to_beat": score,
        "game_ids": game_id, "action": "lock",
        "score_source": "user_entered",
        "eligibility_source": "user_entered", "now": now,
    }
    if forecast_issued_at is not None:
        kwargs["forecast_issued_at"] = forecast_issued_at
    return lock_in.record(db, **kwargs)


def selection_of(entry):
    return entry.get("resolution") or {}


class SnapshotIdentityTestBase(unittest.TestCase):
    def make_db(self, name="d16.db"):
        tmp = TemporaryDirectory(prefix="d16-test-")
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / name
        db = connect(path)
        self.addCleanup(db.close)
        return db, path

    def baseline_resolution(self, db, league="1", roster="7"):
        return snapshot_identity.resolve_snapshot_rows(
            db, league=league, roster=roster)


class D16SnapshotIdentityTest(SnapshotIdentityTestBase):
    def test_public_lookup_reuses_history_and_rechecks_changed_evidence(self):
        from datetime import timedelta
        from unittest.mock import patch

        db, _ = self.make_db("d51-cache.db")
        start = datetime.fromisoformat(T_OLDER)
        for count in (1, 10, 50):
            previous = db.execute("SELECT count(*) FROM snapshots").fetchone()[0]
            for index in range(previous, count):
                issued = (start + timedelta(seconds=index)).isoformat()
                put_snapshot(db, issued, snapshot_body(f"d51-{index}", issued))

            params = {"league": "1", "roster": "7", "as_of": T_NOON}
            expected = snapshot_identity.select_snapshot(
                self.baseline_resolution(db), as_of=T_NOON)
            self.assertEqual(snapshot_identity.lookup_snapshot(db, **params), expected)
            with patch.object(revision_store, "unpack", wraps=revision_store.unpack) as unpack:
                self.assertEqual(snapshot_identity.lookup_snapshot(db, **params), expected)
                self.assertEqual(unpack.call_count, 1)

        latest = expected["issuedAt"]
        payload = expected["snapshot"]
        revision_store.record_publication_identity(
            db, league="1", roster="7", issued=latest, payload=payload,
            published_at=T_1300, availability_verified=True)
        def compare():
            full = snapshot_identity.select_snapshot(self.baseline_resolution(db), as_of=T_NOON)
            self.assertEqual(snapshot_identity.lookup_snapshot(db, **params), full)
            return full

        self.assertNotEqual(compare()["issuedAt"], latest)
        db.execute("UPDATE snapshots SET body=? WHERE issued=?", (b"broken", latest))
        self.assertTrue(compare()["fallback"])

    def test_legacy_publication_digest_requires_exact_body(self):
        db, _ = self.make_db()
        payload = snapshot_body("legacy", T_1100)
        payload["scheduleKnownFrom"] = T_OLDER
        legacy_digest = revision_store.body_digest(payload)
        self.assertNotEqual(legacy_digest, revision_store.publication_digest(payload))
        put_snapshot(db, T_1100, payload)
        revision_store.record_publication_identity(
            db, league="1", roster="7", issued=T_1100, payload=payload,
            body_sha256=legacy_digest)
        self.assertEqual(service.snapshot(db, "1", "7", as_of=T_NOON)["tag"], "legacy")

        payload["scheduleKnownFrom"] = T_1100
        db.execute("UPDATE snapshots SET body=?", (pack(payload),))
        result = snapshot_identity.lookup_snapshot(
            db, league="1", roster="7", requested_issued_at=T_1100)
        self.assertEqual(result["code"], snapshot_identity.SNAPSHOT_IDENTITY_CONFLICT)

    def test_equal_instant_same_body_resolves_one_identity_both_orders(self):
        representatives = []
        for index, order in enumerate((
                (INSTANT_OFFSET, INSTANT_Z), (INSTANT_Z, INSTANT_OFFSET))):
            db, _ = self.make_db(f"equivalent_{index}.db")
            payload = snapshot_body("same", INSTANT)
            raw_a = put_snapshot(db, INSTANT_OFFSET, payload)
            # Same semantic body, stored under the second equivalent key.
            db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                       ("1", "7", INSTANT_Z, pack(payload)))
            db.commit()
            resolution = self.baseline_resolution(db)
            self.assertEqual(resolution["contractVersion"],
                             snapshot_identity.CONTRACT_VERSION)
            self.assertEqual(len(resolution["identities"]), 1)
            identity = resolution["identities"][0]
            expected_keys = sorted([INSTANT_OFFSET, INSTANT_Z])
            self.assertEqual(identity["storedKeys"], expected_keys)
            self.assertEqual(identity["equivalentStoredKeys"], expected_keys)
            self.assertIn(
                "EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY",
                identity["labels"])
            self.assertEqual(identity["representativeStoredIssued"],
                             "2026-12-01T23:00:00Z")
            self.assertEqual(identity["status"], "eligible")
            representatives.append(
                (identity["representativeStoredIssued"],
                 identity["bodySha256"], identity["storedKeys"]))
            # Both stored bodies/keys are preserved byte-for-byte.
            rows = db.execute(
                "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(dict(rows)[INSTANT_OFFSET], raw_a)

            snap = service.snapshot(db, "1", "7")
            self.assertEqual(snap["tag"], "same")
            meta = snap["snapshotResolution"]
            self.assertEqual(meta["status"], "available_degraded")
            self.assertEqual(meta["equivalentStoredKeys"], expected_keys)
            self.assertEqual(meta["selectedStoredKeys"], expected_keys)
            self.assertIn(
                "EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY",
                meta["labels"])

            entries = lock_in._snapshots(db, "1", "7")
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["equivalentStoredKeys"],
                             expected_keys)
            self.assertEqual(entries[0]["storedKeys"], expected_keys)
            self.assertEqual(
                selection_of(entries[0])["labels"],
                ["EQUIVALENT_TIMESTAMP_SAME_BODY_RESOLVED_AS_ONE_IDENTITY"])
            implicit = lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_AFTER), None)
            explicit = lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_AFTER),
                INSTANT_OFFSET)
            self.assertEqual(implicit["snapshot"]["tag"], "same")
            self.assertEqual(explicit["snapshot"]["tag"], "same")
            self.assertEqual(explicit["issuedAt"], INSTANT)

            _snap, info, row, weekly_selection = weekly_gate._snapshot_row(
                db, "1", "7", INSTANT_Z)
            self.assertEqual(_snap["tag"], "same")
            self.assertEqual(info["equivalentStoredKeys"], expected_keys)
            self.assertEqual(info["storedIssuedKeys"], expected_keys)
            self.assertEqual(row["issued"], INSTANT)
            self.assertEqual(weekly_selection["status"],
                             "available_degraded")

            revisions = scorecard._snapshot_revisions(db, "1")
            self.assertEqual([rev["forecastId"] for rev in revisions],
                             ["f-same"])

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pruned = retention.prune_snapshots(db, "1", "7", keep=1)
            self.assertEqual(caught, [])
            self.assertEqual(pruned["deleted"], 0)
            self.assertEqual(pruned["retained"], 2)
            self.assertEqual(pruned["conflictingIssued"], [])
            self.assertEqual(pruned["identityConflicts"], [])
            self.assertEqual(
                {r[0] for r in db.execute("SELECT issued FROM snapshots")},
                {INSTANT_OFFSET, INSTANT_Z})
        # Representative selection is independent of insertion order.
        self.assertEqual(representatives[0], representatives[1])

    def test_conflicting_equivalent_instant_bodies_reversed_order_and_publication(self):
        bodies = {
            "a": (INSTANT_OFFSET, snapshot_body("conflict_a", INSTANT_OFFSET)),
            "b": (INSTANT_Z, snapshot_body("conflict_b", INSTANT_Z)),
        }
        fallback_results = []
        for order in (("a", "b"), ("b", "a")):
            db, _ = self.make_db(f"conflict_{''.join(order)}.db")
            stored = {}
            for name in order:
                key, payload = bodies[name]
                stored[key] = put_snapshot(db, key, payload)
            resolution = self.baseline_resolution(db)
            self.assertEqual(resolution["identities"], [])
            self.assertEqual(len(resolution["conflicts"]), 1)
            group = resolution["conflicts"][0]
            self.assertEqual(group["status"], "conflict")
            self.assertEqual(group["reason"], "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(group["storedKeys"], sorted(stored))
            self.assertEqual(len(group["skippedRows"]), 2)
            self.assertTrue(all(
                row["status"] == "conflict"
                for row in group["skippedRows"]))

            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                service.snapshot(db, "1", "7")
            self.assertIsInstance(caught.exception, ValueError)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(caught.exception.status, "conflict")
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                service.snapshot(db, "1", "7", as_of=T_AFTER)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")

            when = datetime.fromisoformat(T_AFTER)
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                lock_in._select_snapshot(db, "1", "7", when, None)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                lock_in._select_snapshot(db, "1", "7", when, INSTANT)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_IDENTITY_CONFLICT")

            weekly_snapshot, _info, _row, weekly_selection = (
                weekly_gate._snapshot_row(db, "1", "7", INSTANT))
            self.assertIsNone(weekly_snapshot)
            self.assertEqual(weekly_selection["status"],
                             "unavailable_conflict")
            self.assertEqual(weekly_selection["code"],
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(scorecard._snapshot_revisions(db, "1"), [])

            # Both stored bodies stay byte-for-byte intact.
            rows = dict(db.execute(
                "SELECT issued,body FROM snapshots").fetchall())
            self.assertEqual(rows, stored)

            # A retained older valid snapshot is an explicitly labelled
            # fallback and is identical under either insertion order.
            older = put_snapshot(db, T_OLDER,
                                 snapshot_body("older", T_OLDER))
            snap = service.snapshot(db, "1", "7", as_of=T_AFTER)
            self.assertEqual(snap["tag"], "older")
            meta = snap["snapshotResolution"]
            self.assertEqual(meta["status"], "fallback_older_valid")
            self.assertTrue(meta["fallback"])
            self.assertEqual(meta["fallbackReason"],
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertIn(
                "OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
                meta["labels"])
            self.assertEqual(len(meta["skippedCandidates"]), 2)
            self.assertEqual(meta["selectedIssuedAt"], T_OLDER)
            entry = lock_in._select_snapshot(db, "1", "7", when, None)
            self.assertEqual(entry["snapshot"]["tag"], "older")
            self.assertEqual(entry["issuedAt"], T_OLDER)
            self.assertTrue(selection_of(entry)["fallback"])
            self.assertEqual(selection_of(entry)["fallbackReason"],
                             "SNAPSHOT_IDENTITY_CONFLICT")
            self.assertEqual(
                [rev["forecastId"] for rev in
                 scorecard._snapshot_revisions(db, "1")],
                ["f-older"])
            fallback_results.append((
                synopsis := (meta["status"], meta["fallbackReason"],
                             meta["selectedIssuedAt"],
                             tuple(r["storedIssued"] for r in meta["skippedCandidates"])),
                dict(db.execute(
                    "SELECT issued,body FROM snapshots").fetchall()) == {**stored, T_OLDER: older},
            ))
            del synopsis

            # Durable publication identity resolves the conflicting instant.
            revision_store.record_publication_identity(
                db, league="1", roster="7", issued=INSTANT_Z,
                payload=bodies["b"][1])
            db.commit()
            resolved = self.baseline_resolution(db)
            self.assertEqual(len(resolved["identities"]), 2)
            identity = next(
                item for item in resolved["identities"]
                if item["payload"]["tag"] == "conflict_b")
            self.assertTrue(identity["resolvedByPublicationIdentity"])
            self.assertIn(
                "SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY",
                identity["labels"])
            self.assertEqual(len(identity["skippedRows"]), 1)
            self.assertEqual(identity["skippedRows"][0]["storedIssued"],
                             INSTANT_OFFSET)
            snap = service.snapshot(db, "1", "7")
            self.assertEqual(snap["tag"], "conflict_b")
            self.assertTrue(
                snap["snapshotResolution"]["resolvedByPublicationIdentity"])
            self.assertIn(
                "SNAPSHOT_IDENTITY_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY",
                snap["snapshotResolution"]["labels"])
            self.assertEqual(
                [row["storedIssued"] for row in
                 snap["snapshotResolution"]["skippedCandidates"]],
                [INSTANT_OFFSET])
            entry = lock_in._select_snapshot(
                db, "1", "7", when, INSTANT_OFFSET)
            self.assertEqual(entry["snapshot"]["tag"], "conflict_b")
            weekly_snapshot, _info, _row, weekly_selection = (
                weekly_gate._snapshot_row(db, "1", "7", INSTANT))
            self.assertEqual(weekly_snapshot["tag"], "conflict_b")
            self.assertEqual(weekly_selection["status"],
                             "available_degraded")
            self.assertEqual(
                [rev["forecastId"] for rev in
                 scorecard._snapshot_revisions(db, "1")],
                ["f-conflict_b", "f-older"])
        self.assertEqual(fallback_results[0], fallback_results[1])

    def test_row_stamped_1100_with_1300_payload_queries_at_noon(self):
        db, _ = self.make_db("row_payload_only.db")
        put_snapshot(db, T_1100, snapshot_body("future_payload", T_1300))
        resolution = self.baseline_resolution(db)
        self.assertEqual(resolution["identities"], [])
        self.assertEqual(len(resolution["conflicts"]), 1)
        group = resolution["conflicts"][0]
        self.assertEqual(group["instant"],
                         datetime.fromisoformat(T_1100))
        self.assertEqual(group["status"], "conflict")
        self.assertEqual(group["reason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(group["issuedAt"], T_1100)
        self.assertTrue(group["rows"][0]["rowPayloadTimestampConflict"])
        self.assertEqual(group["rows"][0]["payloadIssuedCanonical"], T_1300)

        for as_of in (T_NOON, T_1400, None):
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                service.snapshot(db, "1", "7", as_of=as_of)
            self.assertEqual(
                caught.exception.code,
                "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
            self.assertEqual(caught.exception.status, "conflict")
        when = datetime.fromisoformat(T_NOON)
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            lock_in._select_snapshot(db, "1", "7", when, None)
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        # Explicit requests pass the same eligibility rules: both the row key
        # (11:00) and the payload instant (13:00) are conflicted, never valid.
        for requested in (T_1100, T_1300):
            with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
                lock_in._select_snapshot(
                    db, "1", "7", datetime.fromisoformat(T_1400), requested)
            self.assertEqual(caught.exception.code,
                             "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        for requested in (T_1100, T_1300):
            snap, _info, _row, weekly_selection = weekly_gate._snapshot_row(
                db, "1", "7", requested)
            self.assertIsNone(snap)
            self.assertEqual(weekly_selection["status"],
                             "unavailable_conflict")
            self.assertEqual(weekly_selection["code"],
                             "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(scorecard._snapshot_revisions(db, "1"), [])
        for requested in (T_1100, T_1300):
            status = retention.revision_status(db, "1", "7", requested)
            self.assertEqual(status["status"], "conflict")
            self.assertEqual(status["code"],
                             "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
            self.assertEqual(status["source"], "snapshot_identity")

        # Adding an older valid snapshot yields an explicitly labelled
        # fallback at noon; the conflicted row is never selected and the
        # explicit 11:00/13:00 requests still fail as conflicts.
        put_snapshot(db, T_OLDER, snapshot_body("older", T_OLDER))
        snap = service.snapshot(db, "1", "7", as_of=T_NOON)
        self.assertEqual(snap["tag"], "older")
        self.assertEqual(snap["issuedAt"], T_OLDER)
        meta = snap["snapshotResolution"]
        self.assertEqual(meta["status"], "fallback_older_valid")
        self.assertTrue(meta["fallback"])
        self.assertEqual(meta["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(meta["selectedIssuedAt"], T_OLDER)
        self.assertEqual(
            [row["storedIssued"]
             for row in meta["skippedCandidates"]], [T_1100])
        entry = lock_in._select_snapshot(db, "1", "7", when, None)
        self.assertEqual(entry["snapshot"]["tag"], "older")
        self.assertEqual(entry["issuedAt"], T_OLDER)
        self.assertTrue(selection_of(entry)["fallback"])
        self.assertEqual(selection_of(entry)["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(
            [rev["forecastId"] for rev in
             scorecard._snapshot_revisions(db, "1")],
            ["f-older"])
        older_snap, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db, "1", "7", T_OLDER))
        self.assertEqual(older_snap["tag"], "older")
        self.assertEqual(weekly_selection["status"], "available")

        # An identity recorded without a durable publication timestamp resolves
        # the row/payload disagreement but keeps legacy unverified availability
        # at the payload's model cutoff.
        db2, _ = self.make_db("row_payload_unverified.db")
        payload = snapshot_body("future_payload", T_1300)
        put_snapshot(db2, T_1100, payload)
        revision_store.record_publication_identity(
            db2, league="1", roster="7", issued=T_1100, payload=payload)
        db2.commit()
        resolved = self.baseline_resolution(db2)
        self.assertEqual(len(resolved["identities"]), 1)
        identity = resolved["identities"][0]
        self.assertTrue(identity["resolvedByPublicationIdentity"])
        self.assertTrue(identity["rowPayloadTimestampConflictResolved"])
        self.assertIn(
            "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT_RESOLVED_BY_PUBLICATION_IDENTITY",
            identity["labels"])
        availability = identity["availability"]
        self.assertFalse(availability["availabilityVerified"])
        self.assertTrue(availability["legacy"])
        self.assertIsNone(availability["publishedAt"])
        self.assertEqual(availability["availableAt"], T_1300)
        self.assertEqual(availability["availabilityBasis"],
                         "legacy_direct_unverified")
        # The noon cutoff rejects this unverified legacy availability.
        with self.assertRaises(LookupError):
            service.snapshot(db2, "1", "7", as_of=T_NOON)
        with self.assertRaises(LookupError):
            record_decision(db2, decision_at=T_NOON, now=T_1400)
        with self.assertRaises(lock_in.ForecastNotPublishedAtDecision):
            record_decision(db2, decision_at=T_NOON,
                            forecast_issued_at=T_1100, score=31,
                            now=T_1400)
        # At its eligible fallback instant it is admitted with unverified
        # provenance through roster/Lock-In/weekly consumers alike.
        snap = service.snapshot(db2, "1", "7", as_of=T_1300)
        self.assertEqual(snap["tag"], "future_payload")
        self.assertTrue(
            snap["snapshotResolution"]["rowPayloadTimestampConflictResolved"])
        self.assertEqual(snap["snapshotResolution"]["status"],
                         "available_degraded")
        self.assertFalse(snap["snapshotResolution"]["fallback"])
        decision = record_decision(
            db2, decision_at=T_1300, score=21, now=T_1400)
        self.assertEqual(decision["forecastIssuedAt"], T_1100)
        selection = decision["evidence"]["forecast"]["snapshotSelection"]
        self.assertEqual(selection["resolutionStatus"], "available_degraded")
        stored = lock_in._fetch_decision(db2, decision["decisionId"])
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db2, stored, None,
            cutoff_dt=datetime.fromisoformat(T_1300))
        self.assertEqual(blockers, [])
        self.assertEqual(baseline["snapshot"]["issuedAt"], T_1100)
        self.assertEqual(baseline["snapshotPayload"]["tag"], "future_payload")
        self.assertEqual(baseline["snapshotIdentityResolution"]["status"],
                         "available_degraded")
        # Weekly grading rejects the same revision at the noon cutoff.
        noon_decision = dict(stored, forecastIssuedAt=T_1100,
                             decisionAt=T_NOON, issuedAt=T_1100)
        rejected, blockers = weekly_gate._resolve_baseline_forecast(
            db2, noon_decision, None,
            cutoff_dt=datetime.fromisoformat(T_NOON))
        self.assertIsNone(rejected)
        self.assertIn("baseline_snapshot_not_published_at_decision",
                      blockers)

        # A genuinely durable publication timestamp after the cutoff rejects
        # the revision until publication and falls back to an older edition.
        db3, _ = self.make_db("row_payload_durable.db")
        put_snapshot(db3, T_OLDER, snapshot_body("older", T_OLDER))
        payload = snapshot_body("future_payload", T_1300)
        put_snapshot(db3, T_1100, payload)
        recorded = revision_store.record_publication_identity(
            db3, league="1", roster="7", issued=T_1100, payload=payload,
            published_at=T_1400)
        db3.commit()
        self.assertEqual(recorded["publishedAt"], T_1400)
        resolved = self.baseline_resolution(db3)
        durable = next(item for item in resolved["identities"]
                       if item["instant"] == datetime.fromisoformat(T_1100))
        self.assertTrue(durable["availability"]["availabilityVerified"])
        self.assertEqual(durable["availability"]["publishedAt"], T_1400)
        self.assertEqual(durable["availability"]["availableAt"], T_1400)
        self.assertEqual(durable["availability"]["availabilityBasis"],
                         "durable_publication")
        for as_of in (T_NOON, T_1300):
            snap = service.snapshot(db3, "1", "7", as_of=as_of)
            self.assertEqual(snap["tag"], "older")
            self.assertEqual(snap["issuedAt"], T_OLDER)
            roster = service.roster_view(snap)
            self.assertEqual(roster["issuedAt"], T_OLDER)
            self.assertEqual(
                roster["players"][0]["games"][0]["forecastId"], "f-older")
            decision = record_decision(
                db3, decision_at=as_of, score=22, now=T_1400)
            self.assertEqual(decision["forecastIssuedAt"], T_OLDER)
            stored = lock_in._fetch_decision(db3, decision["decisionId"])
            baseline, blockers = weekly_gate._resolve_baseline_forecast(
                db3, stored, None, cutoff_dt=datetime.fromisoformat(as_of))
            self.assertEqual(blockers, [])
            self.assertEqual(baseline["snapshot"]["issuedAt"], T_OLDER)
            self.assertEqual(baseline["snapshotPayload"]["tag"], "older")
        with self.assertRaises(lock_in.ForecastNotPublishedAtDecision):
            record_decision(db3, decision_at=T_NOON,
                            forecast_issued_at=T_1100, score=23,
                            now=T_1400)
        noon = record_decision(db3, decision_at=T_NOON, score=24, now=T_1400)
        stored_noon = dict(lock_in._fetch_decision(db3, noon["decisionId"]))
        stored_noon.update(forecastIssuedAt=T_1100, issuedAt=T_1100)
        rejected, blockers = weekly_gate._resolve_baseline_forecast(
            db3, stored_noon, None,
            cutoff_dt=datetime.fromisoformat(T_NOON))
        self.assertIsNone(rejected)
        self.assertIn("baseline_snapshot_not_published_at_decision",
                      blockers)
        # At the publication instant the durable revision wins everywhere.
        snap = service.snapshot(db3, "1", "7", as_of=T_1400)
        self.assertEqual(snap["tag"], "future_payload")
        self.assertTrue(
            snap["snapshotResolution"]["durablePublicationIdentityResolved"])
        self.assertFalse(snap["snapshotResolution"]["fallback"])
        decision = record_decision(
            db3, decision_at=T_1400, score=25, now=T_1400)
        self.assertEqual(decision["forecastIssuedAt"], T_1100)
        stored = lock_in._fetch_decision(db3, decision["decisionId"])
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db3, stored, None, cutoff_dt=datetime.fromisoformat(T_1400))
        self.assertEqual(blockers, [])
        self.assertEqual(baseline["snapshot"]["issuedAt"], T_1100)
        self.assertEqual(baseline["snapshotPayload"]["tag"], "future_payload")
        # A durable-resolved identity expires normally once beyond window.
        db4, _ = self.make_db("row_payload_durable_prune.db")
        put_snapshot(db4, T_1100, snapshot_body("future_payload", T_1300))
        revision_store.record_publication_identity(
            db4, league="1", roster="7", issued=T_1100,
            payload=snapshot_body("future_payload", T_1300),
            published_at=T_1400)
        db4.commit()
        put_snapshot(db4, T_1400, snapshot_body("newer", T_1400))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pruned = retention.prune_snapshots(db4, "1", "7", keep=1)
        self.assertEqual(caught, [])
        self.assertEqual(pruned["deleted"], 1)
        self.assertEqual(
            [r[0] for r in db4.execute("SELECT issued FROM snapshots")],
            [T_1400])
        self.assertEqual(pruned["identityConflicts"], [])

    def test_malformed_timestamps_bodies_and_payload_issued_at(self):
        db, _ = self.make_db("malformed.db")
        put_snapshot(db, T_OLDER, snapshot_body("older", T_OLDER))
        put_snapshot(db, "not-a-timestamp",
                     snapshot_body("malformed_row", "2026-12-01T09:30:00+00:00"))
        put_snapshot(db, "2026-12-01T10:00:00+00:00", b"not-a-gzip-body")
        put_snapshot(db, "2026-12-01T10:30:00+00:00", pack([1, 2, 3]))
        put_snapshot(db, T_1100, snapshot_body("garbled_payload", "garbled"))
        resolution = self.baseline_resolution(db)
        self.assertEqual(
            [rev["forecastId"] for rev in
             scorecard._snapshot_revisions(db, "1")],
            ["f-older"])
        self.assertEqual(len(resolution["invalidRows"]), 1)
        invalid = resolution["invalidRows"][0]
        self.assertEqual(invalid["storedIssued"], "not-a-timestamp")
        self.assertEqual(invalid["reason"],
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(invalid["payloadIssuedCanonical"],
                         "2026-12-01T09:30:00+00:00")
        reasons = {group["reason"]: group for group in resolution["groups"]}
        self.assertEqual(
            reasons["SNAPSHOT_BODY_INVALID"]["status"], "ineligible")
        self.assertEqual(
            reasons["SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID"]["status"],
            "conflict")

        snap = service.snapshot(db, "1", "7", as_of=T_NOON)
        self.assertEqual(snap["tag"], "older")
        meta = snap["snapshotResolution"]
        self.assertEqual(meta["status"], "fallback_older_valid")
        self.assertTrue(meta["fallback"])
        self.assertEqual(meta["fallbackReason"],
                         "SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID")
        self.assertIn("MALFORMED_SNAPSHOT_ROWS_SKIPPED", meta["labels"])
        self.assertIn(
            "OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
            meta["labels"])
        skipped = {row["storedIssued"] for row in meta["skippedCandidates"]}
        self.assertEqual(skipped, {
            "not-a-timestamp", "2026-12-01T10:00:00+00:00",
            "2026-12-01T10:30:00+00:00", T_1100})
        self.assertEqual(meta["selectedIssuedAt"], T_OLDER)

        # Lock-In implicit selection skips malformed rows instead of crashing.
        entry = lock_in._select_snapshot(
            db, "1", "7", datetime.fromisoformat(T_NOON), None)
        self.assertEqual(entry["snapshot"]["tag"], "older")
        self.assertEqual(selection_of(entry)["status"],
                         "fallback_older_valid")
        self.assertTrue(selection_of(entry)["fallback"])
        self.assertIn("MALFORMED_SNAPSHOT_ROWS_SKIPPED",
                      selection_of(entry)["labels"])
        self.assertEqual(
            {row["storedIssued"]
             for row in selection_of(entry)["skippedCandidates"]}, skipped)
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_NOON),
                "2026-12-01T09:30:00+00:00")
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(caught.exception.status, "ineligible")

        expected_weekly = {
            "2026-12-01T09:30:00+00:00": (
                "unavailable_ineligible", "SNAPSHOT_ISSUED_TIMESTAMP_INVALID"),
            "2026-12-01T10:00:00+00:00": (
                "unavailable_ineligible", "SNAPSHOT_BODY_INVALID"),
            T_1100: ("unavailable_conflict",
                     "SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID"),
        }
        for requested, (status, code) in expected_weekly.items():
            snap_row, _info, _row, weekly_selection = (
                weekly_gate._snapshot_row(db, "1", "7", requested))
            self.assertIsNone(snap_row)
            self.assertEqual(weekly_selection["status"], status)
            self.assertEqual(weekly_selection["code"], code)
        older_snap, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db, "1", "7", T_OLDER))
        self.assertEqual(older_snap["tag"], "older")
        self.assertEqual(weekly_selection["status"], "available")

        status = retention.revision_status(
            db, "1", "7", "2026-12-01T09:30:00+00:00")
        self.assertEqual(status["status"], "ineligible")
        self.assertEqual(status["code"], "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(
            retention.revision_status(db, "1", "7", T_OLDER)["status"],
            "available")

        # Payload without issuedAt uses the stored row instant (compatible).
        db2, _ = self.make_db("missing_payload_issued.db")
        put_snapshot(db2, "2026-12-01T06:00:00+00:00",
                     snapshot_body("no_payload_issued",
                                   "2026-12-01T06:00:00+00:00",
                                   include_issued_at=False))
        resolved = self.baseline_resolution(db2)
        self.assertEqual(len(resolved["identities"]), 1)
        self.assertEqual(resolved["identities"][0]["issuedAt"],
                         "2026-12-01T06:00:00+00:00")
        self.assertEqual(
            service.snapshot(db2, "1", "7")["tag"], "no_payload_issued")
        weekly_snap, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db2, "1", "7",
                                      "2026-12-01T06:00:00+00:00"))
        self.assertEqual(weekly_snap["tag"], "no_payload_issued")
        self.assertEqual(weekly_selection["status"], "available")

        # No eligible snapshot at all: specific ineligible status everywhere.
        db3, _ = self.make_db("only_malformed.db")
        put_snapshot(db3, "not-a-timestamp",
                     snapshot_body("malformed_row",
                                   "2026-12-01T09:30:00+00:00"))
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            service.snapshot(db3, "1", "7")
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        self.assertEqual(caught.exception.status, "ineligible")
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            lock_in._select_snapshot(
                db3, "1", "7", datetime.fromisoformat(T_NOON), None)
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")
        snap_row, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db3, "1", "7",
                                      "2026-12-01T09:30:00+00:00"))
        self.assertIsNone(snap_row)
        self.assertEqual(weekly_selection["status"], "unavailable_ineligible")
        self.assertEqual(weekly_selection["code"],
                         "SNAPSHOT_ISSUED_TIMESTAMP_INVALID")

    def test_actual_retention_expiry_agrees_across_consumers(self):
        db, _ = self.make_db("expiry.db")
        put_snapshot(db, T_OLDER, snapshot_body("t1", T_OLDER))
        put_snapshot(db, "2026-12-01T10:00:00+00:00",
                     snapshot_body("t2", "2026-12-01T10:00:00+00:00"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pruned = retention.prune_snapshots(db, "1", "7", keep=1)
        self.assertEqual(caught, [])
        self.assertEqual(pruned["deleted"], 1)
        self.assertEqual(pruned["retained"], 1)
        self.assertEqual(pruned["conflictingIssued"], [])
        self.assertEqual(
            [row[0] for row in db.execute("SELECT issued FROM snapshots")],
            ["2026-12-01T10:00:00+00:00"])

        # Roster/player snapshot lookup and Lock-In agree on the expiry.
        with self.assertRaises(LookupError) as caught:
            service.snapshot(db, "1", "7", as_of="2026-12-01T09:00:00+00:00")
        self.assertEqual(
            str(caught.exception),
            "No saved forecast for this league, roster and time. "
            "Request a refresh first.")
        self.assertEqual(service.snapshot(db, "1", "7")["tag"], "t2")
        when = datetime.fromisoformat("2026-12-01T09:00:00+00:00")
        with self.assertRaises(LookupError):
            lock_in._select_snapshot(db, "1", "7", when, None)
        with self.assertRaises(lock_in.ForecastRevisionExpired) as caught:
            lock_in._select_snapshot(
                db, "1", "7", datetime.fromisoformat(T_1400), T_OLDER)
        self.assertEqual(caught.exception.code, "FORECAST_REVISION_EXPIRED")
        expired = lock_in._select_snapshot(
            db, "1", "7", datetime.fromisoformat(T_1400),
            "2026-12-01T10:00:00+00:00")
        self.assertEqual(expired["snapshot"]["tag"], "t2")
        self.assertEqual(
            retention.revision_status(db, "1", "7", T_OLDER)["status"],
            "expired")
        self.assertEqual(
            retention.revision_status(
                db, "1", "7", T_OLDER)["code"],
            "FORECAST_REVISION_EXPIRED")
        self.assertEqual(
            retention.revision_status(
                db, "1", "7", "2026-12-01T10:00:00+00:00")["status"],
            "available")
        snap_row, _info, _row, weekly_selection = (
            weekly_gate._snapshot_row(db, "1", "7", T_OLDER))
        self.assertIsNone(snap_row)
        self.assertEqual(weekly_selection["status"], "unavailable_missing")
        self.assertEqual(weekly_selection["code"],
                         "SNAPSHOT_REVISION_NOT_FOUND")
        self.assertEqual(
            [rev["forecastId"] for rev in
             scorecard._snapshot_revisions(db, "1")], ["f-t2"])

        # Weekly-gate baseline resolution reports the missing snapshot.
        decision = {
            "leagueId": "1", "rosterId": "7", "playerId": "p1",
            "week": 8, "forecastIssuedAt": T_OLDER,
            "scoringVersion": "s1", "modelVersion": "m1",
            "scoringWeights": {"pts": 1.0}, "gameIds": ["g1"],
            "gameInputs": [], "scoreToBeat": 20,
        }
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db, decision, None,
            cutoff_dt=datetime.fromisoformat(T_1400))
        self.assertIsNone(baseline)
        self.assertIn("forecast_snapshot_revision_expired_or_missing",
                      blockers)
        self.assertIn("absent_retention_evidence", blockers)

    def test_conflict_rows_retained_beyond_window_and_audited(self):
        db, _ = self.make_db("conflict_retention.db")
        older_valid = put_snapshot(db, T_OLDER, snapshot_body("old", T_OLDER))
        conflict_a = put_snapshot(
            db, "2026-12-01T09:00:00+00:00",
            snapshot_body("conflict_a", "2026-12-01T09:00:00+00:00"))
        conflict_b = put_snapshot(
            db, "2026-12-01T09:30:00+00:00",
            snapshot_body("conflict_b", "2026-12-01T09:30:00+00:00"))
        # Equivalent canonical instant with differing bodies: rewrite key b to
        # an offset spelling of the same 09:00Z instant.
        db.execute("DELETE FROM snapshots WHERE issued=?",
                   ("2026-12-01T09:30:00+00:00",))
        conflict_b = put_snapshot(
            db, "2026-12-01T14:00:00+05:00",
            snapshot_body("conflict_b", "2026-12-01T14:00:00+05:00"))
        db.commit()
        row_payload = put_snapshot(
            db, "2026-12-01T10:00:00+00:00",
            snapshot_body("row_payload", "2026-12-01T12:00:00+00:00"))
        newer_valid = put_snapshot(
            db, "2026-12-01T11:00:00+00:00",
            snapshot_body("newer", "2026-12-01T11:00:00+00:00"))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pruned = retention.prune_snapshots(db, "1", "7", keep=1)
        self.assertTrue(caught)
        self.assertEqual(pruned["deleted"], 1)
        self.assertEqual(pruned["retained"], 4)
        expected_conflicting = {
            "2026-12-01T09:00:00+00:00",
            "2026-12-01T14:00:00+05:00",
            "2026-12-01T10:00:00+00:00",
        }
        self.assertEqual(set(pruned["conflictingIssued"]),
                         expected_conflicting)
        self.assertEqual(set(pruned["retainedBeyondWindow"]),
                         expected_conflicting)
        self.assertEqual(len(pruned["identityConflicts"]), 2)
        conflict_reasons = {
            entry["reason"] for entry in pruned["identityConflicts"]}
        self.assertEqual(conflict_reasons, {
            "SNAPSHOT_IDENTITY_CONFLICT",
            "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT"})
        self.assertTrue(all(
            entry["status"] == "conflict"
            for entry in pruned["identityConflicts"]))
        remaining = dict(db.execute(
            "SELECT issued,body FROM snapshots").fetchall())
        self.assertEqual(remaining, {
            "2026-12-01T09:00:00+00:00": conflict_a,
            "2026-12-01T14:00:00+05:00": conflict_b,
            "2026-12-01T10:00:00+00:00": row_payload,
            "2026-12-01T11:00:00+00:00": newer_valid,
        })
        self.assertNotIn(T_OLDER, remaining)
        del older_valid
        audit = revision_store.publication_conflicts(db)
        self.assertEqual(len(audit), 2)
        self.assertEqual(
            {row["resolution"] for row in audit},
            {"equivalent_timestamp_payload_conflict_retained",
             "snapshot_identity_conflict_retained"})
        # Retrying pruning is idempotent for the audit trail.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again = retention.prune_snapshots(db, "1", "7", keep=1)
        self.assertEqual(again["deleted"], 0)
        self.assertEqual(len(revision_store.publication_conflicts(db)), 2)

    def test_public_views_lock_in_record_finalize_and_weekly_gate_agree(self):
        db, db_path = self.make_db("public.db")
        put_snapshot(db, T_OLDER, snapshot_body("older", T_OLDER))
        put_snapshot(db, T_1100, snapshot_body("bad", T_1300))
        db.commit()

        value = service.snapshot(db, "1", "7", as_of=T_NOON)
        self.assertEqual(value["tag"], "older")
        self.assertEqual(value["issuedAt"], T_OLDER)
        self.assertEqual(value["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertIn("OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
                      value["snapshotResolution"]["labels"])
        roster = service.roster_view(value)
        player = service.player_view(value, "p1")
        self.assertEqual(roster["issuedAt"], T_OLDER)
        self.assertEqual(roster["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertEqual(roster["players"][0]["games"][0]["forecastId"],
                         "f-older")
        self.assertEqual(player["games"][0]["forecastId"], "f-older")
        meta = service.public_meta(value)
        self.assertEqual(meta["snapshotResolution"]["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")

        # CLI projections (roster view) and player-lookup (individual view)
        # agree on the same fallback snapshot identity.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        base_cmd = [sys.executable, "-m", "fantasy_projections",
                    "--db", str(db_path)]
        roster_run = subprocess.run(
            base_cmd + ["projections", "--league", "1", "--roster", "7",
                        "--as-of", T_NOON],
            capture_output=True, text=True, env=env)
        self.assertEqual(roster_run.returncode, 0, roster_run.stderr)
        roster_cli = json.loads(roster_run.stdout)
        self.assertEqual(roster_cli["issuedAt"], T_OLDER)
        self.assertEqual(roster_cli["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertEqual(
            roster_cli["snapshotResolution"]["fallbackReason"],
            "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertEqual(
            roster_cli["players"][0]["games"][0]["forecastId"], "f-older")
        self.assertNotIn("f-bad", roster_run.stdout)
        player_run = subprocess.run(
            base_cmd + ["player-lookup", "--league", "1", "--roster", "7",
                        "--player", "p1", "--as-of", T_NOON],
            capture_output=True, text=True, env=env)
        self.assertEqual(player_run.returncode, 0, player_run.stderr)
        player_cli = json.loads(player_run.stdout)
        self.assertEqual(player_cli["issuedAt"], T_OLDER)
        self.assertEqual(player_cli["snapshotResolution"]["status"],
                         "fallback_older_valid")
        self.assertEqual(player_cli["games"][0]["forecastId"], "f-older")
        self.assertNotIn("f-bad", player_run.stdout)

        # Lock-In implicit record falls back to the same older snapshot with
        # explicit labels; finalize resolves the exact recorded revision.
        decision = record_decision(db)
        self.assertEqual(decision["forecastIssuedAt"], T_OLDER)
        selection = decision["evidence"]["forecast"]["snapshotSelection"]
        self.assertEqual(selection["resolutionStatus"],
                         "fallback_older_valid")
        self.assertTrue(selection["fallback"])
        self.assertEqual(selection["fallbackReason"],
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        self.assertIn("OLDER_VALID_SNAPSHOT_FALLBACK_AFTER_INELIGIBLE_LATEST",
                      selection["labels"])
        self.assertEqual(selection["selectedStoredIssued"], T_OLDER)
        self.assertEqual(selection["selectedForecastIssuedAt"], T_OLDER)
        finalized = lock_in.finalize(
            db, decision["decisionId"], now="2026-12-01T14:05:00+00:00")
        self.assertEqual(finalized["decisionId"], decision["decisionId"])
        self.assertEqual(finalized["forecastIssuedAt"], T_OLDER)
        self.assertEqual(finalized["gradeStatus"], "pending")

        # Lock-In explicit request at the conflicted instant fails with the
        # same specific conflict status as implicit/roster lookup.
        with self.assertRaises(snapshot_identity.SnapshotIdentityError) as caught:
            record_decision(db, forecast_issued_at=T_1100)
        self.assertEqual(caught.exception.code,
                         "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT")
        explicit_ok = record_decision(
            db, forecast_issued_at=T_OLDER, score=21,
            now="2026-12-01T14:01:00+00:00")
        self.assertEqual(explicit_ok["forecastIssuedAt"], T_OLDER)
        explicit_selection = (
            explicit_ok["evidence"]["forecast"]["snapshotSelection"])
        self.assertEqual(explicit_selection["resolutionStatus"], "available")
        self.assertFalse(explicit_selection["fallback"])

        # Weekly-gate baseline resolution agrees for the Lock-In decision.
        stored_decision = lock_in._fetch_decision(
            db, decision["decisionId"])
        baseline, blockers = weekly_gate._resolve_baseline_forecast(
            db, stored_decision, None,
            cutoff_dt=datetime.fromisoformat("2026-12-01T14:00:00+00:00"))
        self.assertEqual(blockers, [])
        self.assertEqual(baseline["snapshot"]["issuedAt"], T_OLDER)
        self.assertEqual(baseline["snapshot"]["resolutionStatus"], "available")
        self.assertEqual(baseline["snapshotRow"]["issued"], T_OLDER)
        self.assertEqual(
            baseline["snapshotIdentityResolution"]["status"], "available")

        conflict_decision = dict(
            stored_decision, forecastIssuedAt=T_1100, issuedAt=T_1100)
        baseline_conflict, blockers_conflict = (
            weekly_gate._resolve_baseline_forecast(
                db, conflict_decision, None,
                cutoff_dt=datetime.fromisoformat("2026-12-01T14:00:00+00:00")))
        self.assertIsNone(baseline_conflict)
        self.assertIn("snapshot_identity_conflict", blockers_conflict)
        self.assertIn(
            "snapshot_identity_reason:SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT",
            blockers_conflict)

    def test_resolver_contract_cutoffs_explicit_requests_and_read_only(self):
        self.assertEqual(snapshot_identity.CONTRACT_VERSION,
                         "d16-snapshot-identity-1")
        for code in ("SNAPSHOT_ISSUED_TIMESTAMP_INVALID",
                     "SNAPSHOT_BODY_INVALID",
                     "SNAPSHOT_PAYLOAD_ISSUED_TIMESTAMP_INVALID",
                     "SNAPSHOT_ROW_PAYLOAD_TIMESTAMP_CONFLICT",
                     "SNAPSHOT_IDENTITY_CONFLICT"):
            self.assertTrue(snapshot_identity.is_identity_reason(code))
        self.assertFalse(snapshot_identity.is_identity_reason("OTHER"))
        with self.assertRaises(ValueError):
            snapshot_identity.normalize_instant(
                datetime(2026, 12, 1, 12, 0, 0))
        with self.assertRaises(ValueError):
            snapshot_identity.normalize_instant("not-a-time")
        self.assertEqual(
            snapshot_identity.normalize_instant(INSTANT_OFFSET).isoformat(),
            INSTANT)

        db, _ = self.make_db("contract.db")
        put_snapshot(db, T_OLDER, snapshot_body("t1", T_OLDER))
        put_snapshot(db, "2026-12-01T10:00:00+00:00",
                     snapshot_body("t2", "2026-12-01T10:00:00+00:00"))
        db.commit()
        resolution = self.baseline_resolution(db)
        # Selection is read-only: rows and audit trail unchanged.
        before_rows = db.execute(
            "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
        before_audit = db.execute(
            "SELECT COUNT(*) FROM publication_conflicts").fetchone()[0]
        self.assertEqual(resolution["publicationConflictEvidence"], [])
        selection = snapshot_identity.select_snapshot(
            resolution, as_of="2026-12-01T09:00:00+00:00",
            purpose="test_as_of")
        self.assertTrue(selection["available"])
        self.assertEqual(selection["identity"]["payload"]["tag"], "t1")
        self.assertEqual(selection["selectionBasis"], "implicit_as_of")
        self.assertEqual(selection["status"], "available")
        self.assertFalse(selection["degraded"])
        self.assertEqual(
            snapshot_identity.select_snapshot(
                resolution, as_of="2026-12-01T11:00:00+00:00",
                purpose="test_as_of")["identity"]["payload"]["tag"], "t2")
        self.assertEqual(
            snapshot_identity.select_snapshot(
                resolution, purpose="test_latest")["identity"]["payload"]["tag"],
            "t2")
        # Before the earliest retained revision -> missing (never later).
        early = snapshot_identity.select_snapshot(
            resolution, as_of="2026-12-01T06:00:00+00:00",
            purpose="test_as_of")
        self.assertFalse(early["available"])
        self.assertEqual(early["status"], "unavailable_missing")
        self.assertEqual(early["code"], "SNAPSHOT_REVISION_NOT_FOUND")
        # Explicit request for a missing revision never substitutes a later one.
        explicit_missing = snapshot_identity.select_snapshot(
            resolution, requested_issued_at="2026-12-01T09:00:00+00:00",
            purpose="test_explicit")
        self.assertFalse(explicit_missing["available"])
        self.assertEqual(explicit_missing["status"], "unavailable_missing")
        self.assertTrue(explicit_missing["laterRevisionExists"])
        self.assertTrue(
            explicit_missing["resolution"]["neverSelectsLaterRevision"])
        self.assertEqual(
            explicit_missing["resolution"]["requestedIssuedAt"],
            "2026-12-01T09:00:00+00:00")
        with self.assertRaises(ValueError):
            snapshot_identity.select_snapshot(
                resolution, as_of=T_NOON, requested_issued_at=T_OLDER)
        error = snapshot_identity.selection_error(
            early, league="1", roster="7")
        self.assertIsInstance(error, ValueError)
        self.assertEqual(error.code, "SNAPSHOT_REVISION_NOT_FOUND")
        self.assertEqual(error.leagueId, "1")
        self.assertEqual(error.rosterId, "7")
        with self.assertRaises(ValueError):
            snapshot_identity.select_snapshot(
                resolution, as_of="2026-12-01T12:00:00",
                purpose="naive_cutoff")
        after_rows = db.execute(
            "SELECT issued,body FROM snapshots ORDER BY issued").fetchall()
        after_audit = db.execute(
            "SELECT COUNT(*) FROM publication_conflicts").fetchone()[0]
        self.assertEqual(before_rows, after_rows)
        self.assertEqual(before_audit, after_audit)


if __name__ == "__main__":
    unittest.main()
