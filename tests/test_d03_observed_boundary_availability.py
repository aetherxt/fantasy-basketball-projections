"""D03 observed-availability boundary calendar regression tests.

All fixtures are synthetic contract-only data.  No real calendar/source
evidence, main DB write, refresh or candidate activation is performed.
"""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from . import lock_in
from . import ml_features
from . import replay_origin
from . import schedule
from . import service


def _tmpdir():
    try:
        return tempfile.TemporaryDirectory(prefix="d03-")
    except OSError:
        return tempfile.TemporaryDirectory(prefix="d03-")


def _db(tmp):
    return service.connect(Path(tmp) / "d03-boundary.db")


def _verified_rows(end_week8="2026-12-09T00:00:00Z",
                   start_week9="2026-12-09T00:00:00Z"):
    return [
        {"week": 8, "startAt": "2026-12-07T00:00:00Z",
         "endAt": end_week8},
        {"week": 9, "startAt": start_week9,
         "endAt": "2026-12-16T00:00:00Z"},
    ]


def _insert_retained_boundary_revision(db, *, revision_id, league, season,
                                       rows, known_from, recorded_at,
                                       source="sleeper_matchup_calendar",
                                       source_version=None, observed_at=None,
                                       observed_at_explicit=None,
                                       extra_payload=None):
    """Insert a pre-fix/retained boundary row shape directly into SQLite."""
    normalized = schedule.normalize_boundaries(
        rows, league=str(league), season=season, default_source=source,
        default_verified=True)
    payload = {
        "leagueId": str(league),
        "season": str(season),
        "source": source,
        "observedAt": (observed_at if observed_at is not None
                       else str(known_from)),
        "observedAtExplicit": (bool(observed_at_explicit)
                               if observed_at_explicit is not None
                               else observed_at is not None),
        "sourceVersion": source_version,
        "timezone": normalized[0].get("timezone") if normalized else None,
        "allowGaps": False,
        "gaps": schedule.boundary_gaps(normalized),
        "boundaries": normalized,
    }
    if extra_payload:
        payload.update(extra_payload)
    payload_hash = schedule._hash(payload)
    known = schedule.utc_text(known_from, "knownFrom")
    recorded = schedule.utc_text(recorded_at, "recordedAt")
    db.execute(
        "INSERT INTO schedule_revisions(revision_id,kind,source,known_from,"
        "season,payload_hash,payload,recorded_at) VALUES (?,?,?,?,?,?,?,?)",
        (revision_id, "sleeper_matchup_boundaries", source, known,
         str(season), payload_hash, schedule._pack(payload), recorded))
    for row in normalized:
        db.execute(
            "INSERT INTO matchup_week_boundaries(league,season,week,start_at,"
            "end_at,source,verified,revision_id,recorded_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (str(league), str(season), row["week"], row["startAt"],
             row["endAt"], row["source"], int(row["verified"]), revision_id,
             recorded))
    db.commit()
    return {"revisionId": revision_id, "payloadHash": payload_hash,
            "payload": payload, "knownFrom": known, "recordedAt": recorded}


class _PublicationVerifier:
    """Synthetic contract verifier for independently verified publication."""

    def __init__(self, *, published_at, observed_at=None, verified_at=None,
                 method="retained-source-capture-v1",
                 source_record_id="sleeper-calendar-artifact-1",
                 independent=True, structurally_valid=True, blockers=None,
                 fixture_only=False, digest=None, verifier_version="d03-test-1",
                 raises=None, extra=None):
        self.published_at = published_at
        self.observed_at = observed_at
        self.verified_at = verified_at or "2026-12-26T00:00:00Z"
        self.method = method
        self.source_record_id = source_record_id
        self.independent = independent
        self.structurally_valid = structurally_valid
        self.blockers = list(blockers or [])
        self.fixture_only = fixture_only
        self.digest = digest
        self.verifier_version = verifier_version
        self.raises = raises
        self.extra = dict(extra or {})
        self.calls = []

    def verify(self, record):
        self.calls.append(record)
        if self.raises is not None:
            raise self.raises
        disposition = {
            "structurallyValid": self.structurally_valid,
            "independentVerified": self.independent,
            "sourceRecordId": self.source_record_id,
            "captureId": None,
            "artifactDigest": (self.digest if self.digest is not None
                               else record["contentDigest"]),
            "publishedAt": self.published_at,
            "observedAt": (self.observed_at
                           if self.observed_at is not None
                           else self.published_at),
            "verifiedAt": self.verified_at,
            "method": self.method,
            "blockers": list(self.blockers),
            "fixtureOnly": self.fixture_only,
            "verifierVersion": self.verifier_version,
        }
        disposition.update(self.extra)
        return disposition


class ObservedBoundaryAvailabilityTest(unittest.TestCase):
    def test_reproduction_backdated_correction_ineligible_until_observation(self):
        with _tmpdir() as tmp:
            db = _db(tmp)
            try:
                original = schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-08T00:00:00Z"}],
                    known_from="2026-11-01T00:00:00Z",
                    observed_at="2026-11-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v1",
                    revision_id="bnd-original",
                    recorded_at="2026-11-01T01:00:00Z")
                correction = schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-11-10T00:00:00Z",
                    observed_at="2026-12-10T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v2",
                    revision_id="bnd-correction",
                    recorded_at="2026-12-11T06:00:00Z")
                self.assertEqual(original["availabilityBasis"],
                                 "documented_availability")
                self.assertEqual(original["effectiveAvailableAt"],
                                 "2026-11-01T00:00:00+00:00")
                self.assertEqual(correction["knownFrom"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertEqual(correction["observedAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(correction["recordedAt"],
                                 "2026-12-11T06:00:00+00:00")
                self.assertEqual(correction["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(correction["availabilityBasis"],
                                 "observed_availability")
                self.assertEqual(
                    correction["availabilityReason"],
                    "SUPPLIED_BACKDATE_USES_OBSERVATION_TIME")
                self.assertTrue(correction["availabilityBackdatedClaim"])
                self.assertFalse(correction["earlierPublicationVerified"])
                self.assertEqual(
                    correction["availabilityContractVersion"],
                    schedule.BOUNDARY_AVAILABILITY_CONTRACT_VERSION)

                before = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026",
                    cutoff="2026-12-05T00:00:00Z")
                self.assertEqual(before["revisionId"], original["revisionId"])
                self.assertEqual(before["boundaries"][0]["endAt"],
                                 "2026-12-08T00:00:00+00:00")
                self.assertEqual(before["effectiveAvailableAt"],
                                 "2026-11-01T00:00:00+00:00")
                self.assertEqual(before["cutoff"],
                                 "2026-12-05T00:00:00+00:00")
                selection = before["selection"]
                self.assertEqual(selection["selectedRevisionId"],
                                 original["revisionId"])
                self.assertEqual(selection["ineligibleRevisionCount"], 1)
                self.assertEqual(
                    selection["skippedIneligibleRevisions"][0]["revisionId"],
                    correction["revisionId"])
                self.assertEqual(
                    selection["skippedIneligibleRevisions"][0]
                    ["effectiveAvailableAt"],
                    "2026-12-10T00:00:00+00:00")
                self.assertEqual(
                    schedule.boundaries_for_cutoff(
                        db, league="1", season="2026",
                        cutoff="2026-12-05T00:00:00Z")[0]["endAt"],
                    "2026-12-08T00:00:00+00:00")

                after = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026",
                    cutoff="2026-12-11T00:00:00Z")
                self.assertEqual(after["revisionId"], correction["revisionId"])
                self.assertEqual(after["boundaries"][0]["endAt"],
                                 "2026-12-09T00:00:00+00:00")
                self.assertEqual(after["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(after["availabilityBasis"],
                                 "observed_availability")
                self.assertEqual(after["selection"]["ineligibleRevisionCount"], 0)
                self.assertEqual(after["boundaries"][0]["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")

                stored = schedule.boundary_revision_by_id(
                    db, correction["revisionId"])
                self.assertEqual(stored["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(stored["knownFrom"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertEqual(stored["recordedAt"],
                                 "2026-12-11T06:00:00+00:00")

                index = replay_origin.EvidenceIndex(db)
                self.assertEqual(
                    index._boundary_at_origin(
                        "2026-12-05T00:00:00Z", "1", "2026")["revisionId"],
                    original["revisionId"])
                origin_after = index._boundary_at_origin(
                    "2026-12-11T00:00:00Z", "1", "2026")
                self.assertEqual(origin_after["revisionId"],
                                 correction["revisionId"])
                self.assertEqual(origin_after["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(origin_after["availabilityBasis"],
                                 "observed_availability")

                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [{
                        "gameId": "0022600801", "week": 8,
                        "date": "2026-12-08",
                        "tipoff": "2026-12-08T12:00:00Z",
                        "home": "DEN", "away": "LAL",
                        "homeTeamId": "10", "awayTeamId": "20"}]},
                    source="nba_official_schedule",
                    known_from="2026-11-15T00:00:00Z", season="2026")
                index2 = replay_origin.EvidenceIndex(db)
                before_schedule = index2.schedule_at(
                    "2026-12-05T00:00:00Z", league="1", season="2026")
                self.assertEqual(before_schedule["boundaryRevisionId"],
                                 original["revisionId"])
                self.assertEqual(
                    before_schedule["boundaryEffectiveAvailableAt"],
                    "2026-11-01T00:00:00+00:00")
                after_schedule = index2.schedule_at(
                    "2026-12-11T00:00:00Z", league="1", season="2026")
                self.assertEqual(after_schedule["boundaryRevisionId"],
                                 correction["revisionId"])
                self.assertEqual(
                    after_schedule["boundaryEffectiveAvailableAt"],
                    "2026-12-10T00:00:00+00:00")
                self.assertEqual(after_schedule["boundaryAvailabilityBasis"],
                                 "observed_availability")
                self.assertEqual(
                    after_schedule["boundarySelection"]["selectedRevisionId"],
                    correction["revisionId"])
            finally:
                db.close()

    def test_existing_retained_revisions_and_missing_observation(self):
        with _tmpdir() as tmp:
            db = _db(tmp)
            try:
                _insert_retained_boundary_revision(
                    db, revision_id="ret-original", league="1", season="2026",
                    rows=[{"week": 8,
                           "startAt": "2026-12-07T00:00:00Z",
                           "endAt": "2026-12-08T00:00:00Z"}],
                    known_from="2026-11-01T00:00:00Z",
                    recorded_at="2026-11-01T02:00:00Z",
                    source_version="ret-v1",
                    observed_at="2026-11-01T00:00:00Z",
                    observed_at_explicit=True)
                _insert_retained_boundary_revision(
                    db, revision_id="ret-backdated", league="1", season="2026",
                    rows=[{"week": 8,
                           "startAt": "2026-12-07T00:00:00Z",
                           "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-11-10T00:00:00Z",
                    recorded_at="2026-12-11T00:00:00Z",
                    source_version="ret-v2",
                    observed_at="2026-12-10T00:00:00Z",
                    observed_at_explicit=True)
                before = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026",
                    cutoff="2026-12-05T00:00:00Z")
                self.assertEqual(before["revisionId"], "ret-original")
                self.assertEqual(
                    before["selection"]["skippedIneligibleRevisions"][0]
                    ["revisionId"], "ret-backdated")
                after = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026",
                    cutoff="2026-12-11T00:00:00Z")
                self.assertEqual(after["revisionId"], "ret-backdated")
                self.assertEqual(after["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(after["availabilityBasis"],
                                 "observed_availability")

                # Legacy pre-observation/earlier-observation revision shapes.
                _insert_retained_boundary_revision(
                    db, revision_id="missing-observation", league="1",
                    season="2026",
                    rows=[{"week": 8,
                           "startAt": "2026-12-07T00:00:00Z",
                           "endAt": "2026-12-10T00:00:00Z"}],
                    known_from="2026-12-15T00:00:00Z",
                    recorded_at="2026-12-20T00:00:00Z",
                    source_version="missing-obs-v1")
                # Remove observedAt keys entirely to mimic a pre-observation
                # retained payload.
                row = db.execute(
                    "SELECT payload_hash,payload FROM schedule_revisions "
                    "WHERE revision_id='missing-observation'").fetchone()
                payload = schedule._unpack(row[1])
                payload.pop("observedAt", None)
                payload.pop("observedAtExplicit", None)
                new_hash = schedule._hash(payload)
                db.execute(
                    "UPDATE schedule_revisions SET payload_hash=?,payload=? "
                    "WHERE revision_id='missing-observation'",
                    (new_hash, schedule._pack(payload)))
                db.commit()
                selected = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026",
                    cutoff="2026-12-15T00:00:00Z")
                self.assertEqual(selected["revisionId"], "missing-observation")
                self.assertTrue(selected["observationMissing"])
                self.assertFalse(selected["observedAtExplicit"])
                self.assertEqual(selected["observedAt"],
                                 "2026-12-15T00:00:00+00:00")
                self.assertEqual(selected["effectiveAvailableAt"],
                                 "2026-12-15T00:00:00+00:00")
                self.assertEqual(selected["availabilityBasis"],
                                 "documented_availability")
                self.assertEqual(
                    selected["availabilityReason"],
                    "OBSERVATION_MISSING_USES_DOCUMENTED_AVAILABILITY")
                self.assertEqual(selected["recordedAt"],
                                 "2026-12-20T00:00:00+00:00")

                # Explicit observation before documented availability is not a
                # supplied backdate; documented availability still governs.
                _insert_retained_boundary_revision(
                    db, revision_id="observed-earlier", league="2",
                    season="2026",
                    rows=[{"week": 3,
                           "startAt": "2026-11-01T00:00:00Z",
                           "endAt": "2026-11-08T00:00:00Z"}],
                    known_from="2026-11-01T00:00:00Z",
                    recorded_at="2026-11-05T00:00:00Z",
                    source_version="earlier-v1",
                    observed_at="2026-10-31T12:00:00Z",
                    observed_at_explicit=True)
                earlier = schedule.boundary_revision_for_cutoff(
                    db, league="2", season="2026",
                    cutoff="2026-11-01T00:00:00Z")
                self.assertEqual(earlier["revisionId"], "observed-earlier")
                self.assertEqual(earlier["effectiveAvailableAt"],
                                 "2026-11-01T00:00:00+00:00")
                self.assertEqual(earlier["availabilityBasis"],
                                 "documented_availability")
                self.assertFalse(earlier["availabilityBackdatedClaim"])
                self.assertIsNone(earlier["availabilityReason"])
            finally:
                db.close()

    def test_exact_cutoff_with_utc_offsets_and_post_cutoff_correction(self):
        with _tmpdir() as tmp:
            db = _db(tmp)
            try:
                schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-08T00:00:00Z"}],
                    known_from="2026-11-01T00:00:00Z",
                    observed_at="2026-11-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-original")
                schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-12-09T12:00:00Z",
                    observed_at="2026-12-10T05:00:00+05:00",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-correction-1")
                schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T12:00:00Z"}],
                    known_from="2026-12-12T00:00:00Z",
                    observed_at="2026-12-12T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-correction-2")

                def chosen(cutoff):
                    rev = schedule.boundary_revision_for_cutoff(
                        db, league="1", season="2026", cutoff=cutoff)
                    return rev["revisionId"] if rev else None

                self.assertEqual(chosen("2026-12-09T23:59:59Z"), "bnd-original")
                # Same UTC instant expressed with positive/negative offsets.
                self.assertEqual(chosen("2026-12-10T02:00:00+02:00"),
                                 "bnd-correction-1")
                self.assertEqual(chosen("2026-12-09T19:00:00-05:00"),
                                 "bnd-correction-1")
                self.assertEqual(chosen("2026-12-10T00:00:00Z"),
                                 "bnd-correction-1")
                self.assertEqual(chosen("2026-12-10T00:00:00.000001Z"),
                                 "bnd-correction-1")
                self.assertEqual(chosen("2026-12-11T23:59:59Z"),
                                 "bnd-correction-1")
                self.assertEqual(chosen("2026-12-12T00:00:00Z"),
                                 "bnd-correction-2")
                # Post-cutoff correction is not visible before its own
                # effective availability at an exact offset cutoff.
                self.assertEqual(chosen("2026-12-12T01:00:00+02:00"),
                                 "bnd-correction-1")
                stored = schedule.boundary_revision_by_id(
                    db, "bnd-correction-1")
                self.assertEqual(stored["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(stored["knownFrom"],
                                 "2026-12-09T12:00:00+00:00")
            finally:
                db.close()

    def test_independent_earlier_publication_verifier_and_refusal(self):
        with _tmpdir() as tmp:
            db = _db(tmp)
            try:
                schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-08T00:00:00Z"}],
                    known_from="2026-11-01T00:00:00Z",
                    observed_at="2026-11-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-original")
                verifier = _PublicationVerifier(
                    published_at="2026-11-09T12:00:00Z",
                    observed_at="2026-11-09T12:00:00Z")
                verified = schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-11-10T00:00:00Z",
                    observed_at="2026-12-10T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    source_version="calendar-v2",
                    revision_id="bnd-verified-publication",
                    publication_verifier=verifier,
                    recorded_at="2026-12-11T00:00:00Z")
                self.assertEqual(len(verifier.calls), 1)
                self.assertEqual(verifier.calls[0]["knownFrom"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertEqual(verified["effectiveAvailableAt"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertEqual(verified["availabilityBasis"],
                                 "verified_earlier_publication")
                self.assertTrue(verified["earlierPublicationVerified"])
                self.assertFalse(verified["availabilityBackdatedClaim"])
                self.assertIsNone(verified["availabilityReason"])
                self.assertEqual(verified["publicationVerificationStatus"],
                                 "independently_verified")
                self.assertEqual(
                    verified["publicationVerification"]["sourceRecordId"],
                    "sleeper-calendar-artifact-1")
                # Read from storage, not just the import return value.
                at_dec5 = schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026",
                    cutoff="2026-12-05T00:00:00Z")
                self.assertEqual(at_dec5["revisionId"],
                                 "bnd-verified-publication")
                self.assertEqual(at_dec5["effectiveAvailableAt"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertEqual(at_dec5["availabilityBasis"],
                                 "verified_earlier_publication")
                self.assertTrue(at_dec5["earlierPublicationVerified"])
                self.assertEqual(at_dec5["knownFrom"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertEqual(at_dec5["observedAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(at_dec5["recordedAt"],
                                 "2026-12-11T00:00:00+00:00")
                index = replay_origin.EvidenceIndex(db)
                origin = index._boundary_at_origin(
                    "2026-12-05T00:00:00Z", "1", "2026")
                self.assertEqual(origin["revisionId"],
                                 "bnd-verified-publication")
                self.assertEqual(origin["effectiveAvailableAt"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertTrue(origin["earlierPublicationVerified"])

                # Verifier refusal is stored conservatively as observed
                # availability and never grants the claimed earlier time.
                refusing = _PublicationVerifier(
                    published_at="2026-11-09T12:00:00Z",
                    independent=False,
                    blockers=["NO_RETAINED_PROVIDER_ARTIFACT"])
                refused = schedule.import_boundaries(
                    db, league="2", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-11-10T00:00:00Z",
                    observed_at="2026-12-10T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-refused",
                    publication_verifier=refusing)
                self.assertEqual(refused["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(refused["availabilityBasis"],
                                 "observed_availability")
                self.assertFalse(refused["earlierPublicationVerified"])
                self.assertEqual(
                    refused["availabilityReason"],
                    "EARLIER_PUBLICATION_NOT_INDEPENDENTLY_VERIFIED_"
                    "USES_OBSERVATION_TIME")
                self.assertEqual(refused["publicationVerificationStatus"],
                                 "refused")
                self.assertIsNone(schedule.boundary_revision_for_cutoff(
                    db, league="2", season="2026",
                    cutoff="2026-12-05T00:00:00Z"))
                self.assertEqual(
                    schedule.boundary_revision_for_cutoff(
                        db, league="2", season="2026",
                        cutoff="2026-12-11T00:00:00Z")["revisionId"],
                    "bnd-refused")
            finally:
                db.close()

    def test_contradictory_verifier_imports_reject_without_writes(self):
        with _tmpdir() as tmp:
            db = _db(tmp)
            try:
                rows = [{"week": 8,
                         "startAt": "2026-12-07T00:00:00Z",
                         "endAt": "2026-12-09T00:00:00Z"}]
                base = dict(
                    published_at="2026-11-09T12:00:00Z", observed_at=None)
                bad_verifiers = [
                    _PublicationVerifier(**{**base, "digest": "0" * 64}),
                    _PublicationVerifier(**{**base,
                                            "published_at": "2026-11-10T00:00:01Z"}),
                    _PublicationVerifier(**{**base,
                                            "published_at": "2026-12-11T00:00:00Z"}),
                    _PublicationVerifier(**{**base, "structurally_valid": False}),
                    _PublicationVerifier(**{**base,
                                            "blockers": ["CONFLICTING_ARTIFACT"]}),
                    _PublicationVerifier(**{**base, "fixture_only": True}),
                    _PublicationVerifier(**{**base, "source_record_id": ""}),
                    _PublicationVerifier(**{**base, "method": ""}),
                    _PublicationVerifier(**{**base, "published_at": "not-a-time"}),
                    _PublicationVerifier(**{**base,
                                            "raises": RuntimeError("verifier down")}),
                ]
                for index, verifier in enumerate(bad_verifiers):
                    with self.subTest(index=index, verifier=verifier):
                        with self.assertRaises(ValueError):
                            schedule.import_boundaries(
                                db, league="1", season="2026",
                                boundaries=rows,
                                known_from="2026-11-10T00:00:00Z",
                                observed_at="2026-12-10T00:00:00Z",
                                source="sleeper_matchup_calendar",
                                verified=True,
                                revision_id=f"bad-{index}",
                                publication_verifier=verifier)
                # Missing keys and non-callable verifier reject too.
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="1", season="2026", boundaries=rows,
                        known_from="2026-12-05T00:00:00Z",
                        observed_at="2026-12-10T00:00:00Z",
                        source="sleeper_matchup_calendar", verified=True,
                        publication_verifier=lambda record: {"independentVerified": True})
                with self.assertRaises(ValueError):
                    schedule.import_boundaries(
                        db, league="1", season="2026", boundaries=rows,
                        known_from="2026-12-05T00:00:00Z",
                        observed_at="2026-12-10T00:00:00Z",
                        source="sleeper_matchup_calendar", verified=True,
                        publication_verifier=object())
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM schedule_revisions").fetchone()[0], 0)
                self.assertEqual(db.execute(
                    "SELECT COUNT(*) FROM matchup_week_boundaries").fetchone()[0], 0)

                # Self-asserted proof embedded in a caller JSON payload is
                # never trusted; it remains a supplied backdate.
                payload = {
                    "leagueId": "1", "season": "2026",
                    "knownFrom": "2026-11-10T00:00:00Z",
                    "observedAt": "2026-12-10T00:00:00Z",
                    "source": "sleeper_matchup_calendar",
                    "verified": True,
                    "revisionId": "self-asserted",
                    "publicationVerification": {
                        "independentVerified": True,
                        "publishedAt": "2026-11-09T00:00:00Z",
                        "method": "caller-claimed"},
                    "boundaries": rows,
                }
                imported = schedule.import_boundary_payload(
                    db, payload, revision_id="self-asserted")
                self.assertEqual(imported["effectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(imported["availabilityBasis"],
                                 "observed_availability")
                self.assertFalse(imported["earlierPublicationVerified"])
                self.assertIsNone(schedule.boundary_revision_for_cutoff(
                    db, league="1", season="2026",
                    cutoff="2026-12-05T00:00:00Z"))
            finally:
                db.close()

    def test_mixed_leagues_seasons_and_scope_inference(self):
        with _tmpdir() as tmp:
            db = _db(tmp)
            try:
                schedule.import_boundaries(
                    db, league="L1", season="2025",
                    boundaries=[{"week": 1,
                                 "startAt": "2025-11-01T00:00:00Z",
                                 "endAt": "2025-11-08T00:00:00Z"}],
                    known_from="2025-11-01T00:00:00Z",
                    observed_at="2025-10-31T12:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="l1-2025")
                schedule.import_boundaries(
                    db, league="L1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-11-10T00:00:00Z",
                    observed_at="2026-12-10T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="l1-2026")
                schedule.import_boundaries(
                    db, league="L2", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T05:00:00Z",
                                 "endAt": "2026-12-09T05:00:00Z"}],
                    known_from="2026-11-01T00:00:00Z",
                    observed_at="2026-11-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="l2-2026")
                cutoff = "2026-12-05T00:00:00Z"
                self.assertIsNone(schedule.boundary_revision_for_cutoff(
                    db, league="L1", season="2026", cutoff=cutoff))
                self.assertEqual(
                    schedule.boundary_revision_for_cutoff(
                        db, league="L1", season="2025",
                        cutoff=cutoff)["revisionId"], "l1-2025")
                self.assertEqual(
                    schedule.boundary_revision_for_cutoff(
                        db, league="L1", season=None,
                        cutoff=cutoff)["revisionId"], "l1-2025")
                self.assertEqual(
                    schedule.boundary_seasons_for_cutoff(
                        db, league="L1", cutoff=cutoff), ["2025"])
                self.assertEqual(
                    schedule.boundary_seasons_for_cutoff(
                        db, league="L1", cutoff="2026-12-11T00:00:00Z"),
                    ["2025", "2026"])
                self.assertEqual(
                    schedule.boundary_revision_for_cutoff(
                        db, league="L2", season="2026",
                        cutoff=cutoff)["revisionId"], "l2-2026")
                index = replay_origin.EvidenceIndex(db)
                # Only the eligible 2025 season supports scope inference.
                inferred = index._boundary_at_origin(cutoff, "L1", None)
                self.assertEqual(inferred["revisionId"], "l1-2025")
                self.assertEqual(inferred["season"], "2025")
                # Explicit 2026 scope has no eligible boundary yet.
                self.assertIsNone(index._boundary_at_origin(
                    cutoff, "L1", "2026"))
                # After the observation both seasons are eligible; omitted
                # season inference is explicitly ambiguous instead of leaking.
                self.assertIsNone(index._boundary_at_origin(
                    "2026-12-11T00:00:00Z", "L1", None))
                self.assertEqual(
                    index._boundary_at_origin(
                        "2026-12-11T00:00:00Z", "L1", "2026")["revisionId"],
                    "l1-2026")
                self.assertEqual(
                    index._boundary_at_origin(
                        "2026-12-11T00:00:00Z", "L2", "2026")["revisionId"],
                    "l2-2026")
                self.assertIsNone(index._boundary_at_origin(
                    "2026-12-11T00:00:00Z", "L1", "2024"))

                # A league whose only revision is an ineligible backdate has
                # no inferable season and no fabricated boundary.
                schedule.import_boundaries(
                    db, league="L3", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-11-10T00:00:00Z",
                    observed_at="2026-12-10T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True)
                self.assertEqual(
                    schedule.boundary_seasons_for_cutoff(
                        db, league="L3", cutoff=cutoff), [])
                self.assertIsNone(index._boundary_at_origin(cutoff, "L3", None))
                index3 = replay_origin.EvidenceIndex(db)
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [{
                        "gameId": "g1", "week": 8, "date": "2026-12-08",
                        "tipoff": "2026-12-08T12:00:00Z", "home": "DEN",
                        "away": "LAL", "homeTeamId": "10",
                        "awayTeamId": "20"}]},
                    source="nba_official_schedule",
                    known_from="2026-11-15T00:00:00Z", season="2026")
                missing = replay_origin.EvidenceIndex(db).schedule_at(
                    cutoff, league="L3", season="2026")
                self.assertTrue(missing["available"])
                self.assertIsNone(missing["boundaryRevisionId"])
                self.assertEqual(
                    missing["boundaryReason"],
                    "NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE")
                self.assertTrue(missing["boundaryProvisional"])
            finally:
                db.close()

    def test_cache_identity_and_feature_provenance_freeze_availability(self):
        with _tmpdir() as tmp:
            db = _db(tmp)
            try:
                schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-08T00:00:00Z"}],
                    known_from="2026-11-01T00:00:00Z",
                    observed_at="2026-11-01T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-original")
                schedule.store_schedule_revision(
                    db, {"season": "2026", "games": [{
                        "gameId": "g1", "week": 8, "date": "2026-12-07",
                        "tipoff": "2026-12-07T18:00:00Z", "home": "DEN",
                        "away": "LAL", "homeTeamId": "10",
                        "awayTeamId": "20"}]},
                    source="nba_official_schedule",
                    known_from="2026-11-15T00:00:00Z", season="2026")
                index = replay_origin.EvidenceIndex(db)
                token_before = index._calendar_revision_token(
                    league="1", season="2026")
                first = index.schedule_at(
                    "2026-12-05T12:00:00Z", league="1", season="2026")
                self.assertEqual(first["boundaryRevisionId"], "bnd-original")
                self.assertEqual(first["boundaryEffectiveAvailableAt"],
                                 "2026-11-01T00:00:00+00:00")
                self.assertEqual(first["boundaryAvailabilityBasis"],
                                 "documented_availability")
                # Later backdated correction does not invalidate the frozen
                # before-observation result; cache key/token changes.
                schedule.import_boundaries(
                    db, league="1", season="2026",
                    boundaries=[{"week": 8,
                                 "startAt": "2026-12-07T00:00:00Z",
                                 "endAt": "2026-12-09T00:00:00Z"}],
                    known_from="2026-11-10T00:00:00Z",
                    observed_at="2026-12-10T00:00:00Z",
                    source="sleeper_matchup_calendar", verified=True,
                    revision_id="bnd-correction")
                token_after = index._calendar_revision_token(
                    league="1", season="2026")
                self.assertNotEqual(token_before, token_after)
                again = index.schedule_at(
                    "2026-12-05T12:00:00Z", league="1", season="2026")
                self.assertEqual(again["boundaryRevisionId"], "bnd-original")
                self.assertEqual(again["boundaries"], first["boundaries"])
                self.assertEqual(again["boundaryEffectiveAvailableAt"],
                                 "2026-11-01T00:00:00+00:00")
                self.assertEqual(
                    first["boundarySelection"]["skippedIneligibleRevisions"],
                    [])
                self.assertEqual(
                    again["boundarySelection"]["skippedIneligibleRevisions"][0]
                    ["revisionId"], "bnd-correction")
                after = index.schedule_at(
                    "2026-12-11T12:00:00Z", league="1", season="2026")
                self.assertEqual(after["boundaryRevisionId"], "bnd-correction")
                self.assertEqual(after["boundaryEffectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(after["boundaryAvailabilityBasis"],
                                 "observed_availability")
                self.assertEqual(
                    after["boundaryAvailabilityReason"],
                    "SUPPLIED_BACKDATE_USES_OBSERVATION_TIME")
                self.assertEqual(
                    after["boundarySelection"]["selectedRevisionId"],
                    "bnd-correction")

                evidence = replay_origin.EvidenceIndex(db).evidence(
                    "2026-12-11T12:00:00Z", target_date="2026-12-07",
                    league="1", season="2026", calibration_mode="none",
                    include_team=False, include_role_events=False,
                    include_injuries=False, include_schedule=True)
                source = evidence["sources"]["schedule"]
                self.assertEqual(source["boundaryRevisionId"], "bnd-correction")
                self.assertEqual(source["boundaryEffectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(source["boundaryAvailabilityBasis"],
                                 "observed_availability")
                self.assertEqual(source["boundaryAvailabilityReason"],
                                 "SUPPLIED_BACKDATE_USES_OBSERVATION_TIME")
                self.assertIsNotNone(source["boundaryRecordedAt"])
                self.assertEqual(source["boundaryKnownFrom"],
                                 "2026-11-10T00:00:00+00:00")
                self.assertEqual(source["boundaryObservedAt"],
                                 "2026-12-10T00:00:00+00:00")
                entry, _meta = ml_features._schedule_input_entry(
                    evidence, None, "g1")
                self.assertIsNotNone(entry)
                self.assertEqual(entry["boundaryEffectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(entry["boundaryAvailabilityBasis"],
                                 "observed_availability")
                self.assertEqual(entry["boundaryAvailabilityReason"],
                                 "SUPPLIED_BACKDATE_USES_OBSERVATION_TIME")
                self.assertEqual(entry["boundaryKnownFrom"],
                                 "2026-11-10T00:00:00+00:00")
                # Canonicalization preserves the new provenance fields.
                issues = []
                canonical = ml_features._canonicalize_input_entry(
                    entry, context="d03.schedule", issues=issues)
                self.assertEqual(issues, [])
                self.assertEqual(canonical["boundaryEffectiveAvailableAt"],
                                 "2026-12-10T00:00:00+00:00")
                self.assertEqual(canonical["boundaryAvailabilityBasis"],
                                 "observed_availability")
                self.assertEqual(canonical["boundaryKnownFrom"],
                                 "2026-11-10T00:00:00+00:00")
            finally:
                db.close()


class ObservedBoundaryWeeklyAndLockInTest(unittest.TestCase):
    def _build_schedule_and_boundaries(self, db):
        schedule.store_schedule_revision(
            db, {
                "season": "2026",
                "teams": {"10": "DEN", "20": "LAL", "30": "BOS"},
                "games": [
                    {"gameId": "gD", "week": 8, "date": "2026-12-07",
                     "tipoff": "2026-12-07T18:00:00Z",
                     "verifiedTipoff": "2026-12-07T18:00:00Z",
                     "verifiedTipoffSource": "nba_official_record",
                     "status": 3, "homeTeamId": "10",
                     "awayTeamId": "20", "home": "DEN", "away": "LAL"},
                    {"gameId": "gA", "week": 8, "date": "2026-12-08",
                     "tipoff": "2026-12-08T12:00:00Z",
                     "verifiedTipoff": "2026-12-08T12:00:00Z",
                     "verifiedTipoffSource": "nba_official_record",
                     "status": 3, "homeTeamId": "10",
                     "awayTeamId": "20", "home": "DEN", "away": "LAL"},
                    {"gameId": "gB", "week": 8, "date": "2026-12-07",
                     "tipoff": "2026-12-07T23:00:00Z",
                     "verifiedTipoff": "2026-12-08T12:00:00Z",
                     "verifiedTipoffSource": "nba_official_record",
                     "postponed": True, "rescheduled": True,
                     "status": 1, "homeTeamId": "10",
                     "awayTeamId": "30", "home": "DEN", "away": "BOS"},
                ],
            },
            source="nba_official_schedule",
            known_from="2026-11-15T00:00:00Z", season="2026")
        original = schedule.import_boundaries(
            db, league="L", season="2026",
            boundaries=[
                {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                 "endAt": "2026-12-09T00:00:00Z"},
                {"week": 9, "startAt": "2026-12-09T00:00:00Z",
                 "endAt": "2026-12-16T00:00:00Z"},
            ],
            known_from="2026-11-01T00:00:00Z",
            observed_at="2026-11-01T00:00:00Z",
            source="sleeper_matchup_calendar", verified=True,
            source_version="calendar-v1", revision_id="bnd-original")
        correction = schedule.import_boundaries(
            db, league="L", season="2026",
            boundaries=[
                {"week": 8, "startAt": "2026-12-07T00:00:00Z",
                 "endAt": "2026-12-08T00:00:00Z"},
                {"week": 9, "startAt": "2026-12-08T00:00:00Z",
                 "endAt": "2026-12-16T00:00:00Z"},
            ],
            known_from="2026-11-10T00:00:00Z",
            observed_at="2026-12-10T00:00:00Z",
            source="sleeper_matchup_calendar", verified=True,
            source_version="calendar-v2", revision_id="bnd-correction")
        return original, correction

    def _snapshot(self, issued, *, player="p1", team="DEN", league="L",
                  roster="7", season="2026", current_week=8,
                  schedule_version="sched-1", boundary_revision_id=None):
        snapshot = {
            "schemaVersion": 1, "leagueId": league, "rosterId": roster,
            "issuedAt": issued, "currentWeek": current_week,
            "season": season, "scoringVersion": "s1",
            "scoringWeights": {"pts": 1.0},
            "people": {player: {"id": player, "name": "Test Player",
                                "team": team, "nbaTeamId": team}},
            "forecasts": {player: []}, "results": {player: []},
            "roster": [{"playerId": player}],
            "scheduleVersion": schedule_version,
        }
        if boundary_revision_id is not None:
            snapshot["boundaryRevisionId"] = boundary_revision_id
        return snapshot

    def _appearance(self, game, day, *, player="p1", team="DEN", pts=20):
        return {
            "game": game, "date": day, "player": player, "team": team,
            "opponent": "OPP", "min": 30.0, "pts": pts, "fgm": pts // 2, "fga": max(16, pts // 2 + 3),
            "fg3m": 0, "fg3a": 3, "ftm": pts % 2, "fta": 4, "oreb": 1, "dreb": 5,
            "ast": 3, "stl": 1, "blk": 0, "tov": 2, "pf": 2, "tf": 0,
            "ff": 0, "status": "played", "starter": True,
            "disciplineVerified": True,
        }

    def _team_game(self, game, day, team="DEN"):
        return {"game": game, "date": day, "team": team, "pace": 99.0,
                "off_rating": 112.0, "def_rating": 110.0,
                "opp_tov_per100": 14.0, "opp_misses_per100": 44.0,
                "opp_fta_per100": 21.0}

    def test_weekly_history_membership_one_game_week_and_reschedule(self):
        with _tmpdir() as tmp:
            db = service.connect(Path(tmp) / "d03-history.db")
            try:
                _original, correction = self._build_schedule_and_boundaries(db)
                service._save_appearances(
                    db, [
                        self._appearance("gD", "2026-12-07", pts=20),
                        self._appearance("gA", "2026-12-08", pts=25),
                        self._appearance("gB", "2026-12-08", pts=30),
                    ],
                    "2026-12-09T12:00:00Z")
                service._save_team_games(
                    db, [
                        self._team_game("gD", "2026-12-07"),
                        self._team_game("gA", "2026-12-08"),
                        self._team_game("gB", "2026-12-08"),
                    ],
                    "2026-12-09T12:00:00Z")
                db.commit()
                before_snapshot = self._snapshot(
                    "2026-12-09T18:00:00Z", current_week=9)
                after_snapshot = self._snapshot(
                    "2026-12-16T12:00:00Z", current_week=10)
                before = service.player_history(
                    db, before_snapshot, "p1", 10, "teamGames")
                after = service.player_history(
                    db, after_snapshot, "p1", 10, "teamGames")
                self.assertEqual(
                    before["weekScheduleCoverage"]["boundaryRevisionId"],
                    "bnd-original")
                self.assertEqual(
                    after["weekScheduleCoverage"]["boundaryRevisionId"],
                    correction["revisionId"])
                before_weeks = {int(row["week"]): row
                                for row in before["weekCounts"]}
                after_weeks = {int(row["week"]): row
                               for row in after["weekCounts"]}
                # Before observation: gD, gA, gB are all week 8 for DEN.
                self.assertEqual(
                    set(before_weeks[8]["scheduledGameIds"]),
                    {"gD", "gA", "gB"})
                self.assertFalse(before_weeks[8]["teamScheduledOneGame"])
                # After observation: correction moves gA and rescheduled gB
                # (verified actual tipoff Dec 8 12:00Z) into week 9; gD is
                # DEN's true one-game week 8.
                self.assertEqual(after_weeks[8]["scheduledGameIds"], ["gD"])
                self.assertTrue(after_weeks[8]["teamScheduledOneGame"])
                self.assertEqual(
                    set(after_weeks[9]["scheduledGameIds"]), {"gA", "gB"})
                self.assertEqual(after_weeks[9]["scheduled"], 2)
                before_highs = {int(row["week"]): row
                                for row in before["weeklyHighs"]["highs"]}
                after_highs = {int(row["week"]): row
                               for row in after["weeklyHighs"]["highs"]}
                self.assertEqual(before_highs[8]["high"], 30.0)
                self.assertEqual(after_highs[8]["high"], 20.0)
                self.assertTrue(after_highs[8]["teamScheduledOneGame"])
                self.assertEqual(after_highs[9]["high"], 30.0)
                view_before = service.player_view(
                    before_snapshot, "p1", db=db)
                view_after = service.player_view(
                    after_snapshot, "p1", db=db)
                self.assertEqual(
                    view_before["weekScheduleCoverage"]["boundaryRevisionId"],
                    "bnd-original")
                self.assertEqual(
                    view_after["weekScheduleCoverage"]["boundaryRevisionId"],
                    correction["revisionId"])
                after_view_weeks = {int(row["week"]): row
                                    for row in view_after["weekCounts"]}
                self.assertEqual(
                    after_view_weeks[8]["scheduledGameIds"], ["gD"])
                self.assertTrue(after_view_weeks[8]["teamScheduledOneGame"])
            finally:
                db.close()

    def test_lock_in_entrypoint_uses_observed_boundary_revision(self):
        with _tmpdir() as tmp:
            db = service.connect(Path(tmp) / "d03-lockin.db")
            try:
                _original, correction = self._build_schedule_and_boundaries(db)
                stamp = "2026-12-07T12:00:00Z"
                snapshot = {
                    "leagueId": "L", "rosterId": "7", "issuedAt": stamp,
                    "modelVersion": "m1", "scoringVersion": "s1",
                    "scoringWeights": {"pts": 1.0},
                    "roster": [{"playerId": "p1"}],
                    "forecasts": {"p1": [{
                        "gameId": "gA", "date": "2026-12-08",
                        "week": 8, "tipoff": "2026-12-08T12:00:00Z",
                        "forecastBasis": "assumes_playing",
                        "forecastId": "f-gA", "issuedAt": stamp,
                        "_draws": [10, 30],
                    }]},
                    "scheduleVersion": "sched-1",
                }
                db.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    ("L", "7", stamp, service.pack(snapshot)))
                db.commit()
                decision = lock_in.record(
                    db, league="L", roster="7", player="p1", week=8,
                    decision_at="2026-12-07T13:00:00Z",
                    score_to_beat=20, game_ids="gA",
                    eligibility_source="sleeper_verified",
                    now="2026-12-07T13:00:00Z")
                service._save_appearances(
                    db, [
                        self._appearance("gA", "2026-12-08", pts=25),
                        self._appearance("gB", "2026-12-08", pts=30),
                    ],
                    "2026-12-09T12:00:00Z")
                # A postponed/rescheduled game whose verified actual tipoff
                # crosses the corrected boundary is also resolved at the
                # Lock-In entry point by observed boundary availability.
                reschedule_stamp = "2026-12-07T12:30:00Z"
                reschedule_snapshot = {
                    "leagueId": "L", "rosterId": "7",
                    "issuedAt": reschedule_stamp,
                    "modelVersion": "m1", "scoringVersion": "s1",
                    "scoringWeights": {"pts": 1.0},
                    "roster": [{"playerId": "p1"}],
                    "forecasts": {"p1": [{
                        "gameId": "gB", "date": "2026-12-07",
                        "week": 8, "tipoff": "2026-12-07T23:00:00Z",
                        "forecastBasis": "assumes_playing",
                        "forecastId": "f-gB",
                        "issuedAt": reschedule_stamp,
                        "_draws": [10, 30],
                    }]},
                    "scheduleVersion": "sched-1",
                }
                db.execute(
                    "INSERT INTO snapshots VALUES (?,?,?,?)",
                    ("L", "7", reschedule_stamp,
                     service.pack(reschedule_snapshot)))
                db.commit()
                reschedule_decision = lock_in.record(
                    db, league="L", roster="7", player="p1", week=8,
                    decision_at="2026-12-07T13:00:00Z",
                    score_to_beat=20, game_ids="gB",
                    eligibility_source="sleeper_verified",
                    now="2026-12-07T13:00:00Z")
                before = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-09T18:00:00Z")
                after = lock_in.finalize(
                    db, decision["decisionId"],
                    now="2026-12-10T12:00:00Z")
                before_reschedule = lock_in.finalize(
                    db, reschedule_decision["decisionId"],
                    now="2026-12-09T18:00:00Z")
                after_reschedule = lock_in.finalize(
                    db, reschedule_decision["decisionId"],
                    now="2026-12-10T12:00:00Z")
                before_game = before["games"][0]
                after_game = after["games"][0]
                self.assertEqual(before_game["actualWeek"], 8)
                self.assertEqual(before_game["boundaryRevisionId"],
                                 "bnd-original")
                self.assertEqual(after_game["actualWeek"], 9)
                self.assertEqual(after_game["boundaryRevisionId"],
                                 correction["revisionId"])
                self.assertTrue(after_game["weekAssignmentChanged"])
                self.assertTrue(after_game["weekAssignmentVerified"])
                self.assertTrue(after_game["timingVerified"])
                self.assertEqual(after_game["weekAssignmentSource"],
                                 "sleeper_matchup_boundaries")
                self.assertEqual(after["decision"]["gameIds"], ["gA"])
                self.assertEqual(after["decision"]["week"], 8)
                before_rescheduled = before_reschedule["games"][0]
                after_rescheduled = after_reschedule["games"][0]
                self.assertEqual(before_rescheduled["actualWeek"], 8)
                self.assertEqual(before_rescheduled["boundaryRevisionId"],
                                 "bnd-original")
                self.assertEqual(after_rescheduled["actualWeek"], 9)
                self.assertEqual(after_rescheduled["boundaryRevisionId"],
                                 correction["revisionId"])
                self.assertTrue(after_rescheduled["weekAssignmentChanged"])
                self.assertTrue(after_rescheduled["weekAssignmentVerified"])
                self.assertTrue(after_rescheduled["timingVerified"])
                self.assertEqual(after_rescheduled["scheduledTipoff"],
                                 "2026-12-07T23:00:00+00:00")
                self.assertEqual(after_rescheduled["resolvedTipoff"],
                                 "2026-12-08T12:00:00+00:00")
                listed = lock_in.list_decisions(
                    db, league="L", roster="7",
                    decision_id=decision["decisionId"])
                self.assertEqual([entry["gradeStatus"]
                                  for entry in listed["decisions"][0]["results"]],
                                 [before["gradeStatus"], after["gradeStatus"]])
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
