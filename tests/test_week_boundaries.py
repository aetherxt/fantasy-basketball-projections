"""Regression tests for week boundaries."""
from __future__ import annotations

from pathlib import Path
import json
import sqlite3
import tempfile
import unittest

from . import lock_in
from . import ml_features
from . import player_schedule
from . import replay_origin
from . import schedule
from . import service
from .service import _save_appearances
from .service import _save_team_games
from .service import connect
from .service import pack


# Observed boundary availability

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


# Boundary cutoff

LEAGUE = "L"
SEASON = "2026"
DEC1 = "2026-12-01T00:00:00+00:00"
DEC2 = "2026-12-02T12:00:00+00:00"
DEC5 = "2026-12-05T12:00:00+00:00"
DEC6_OBS = "2026-12-06T12:00:00+00:00"
DEC7 = "2026-12-07T12:00:00+00:00"
DEC10 = "2026-12-10T12:00:00+00:00"

EARLY_WINDOWS = [
    {"week": 9, "startAt": "2026-12-01T05:00:00+00:00",
     "endAt": "2026-12-08T05:00:00+00:00"},
    {"week": 10, "startAt": "2026-12-08T05:00:00+00:00",
     "endAt": "2026-12-15T05:00:00+00:00"},
]
LATE_WINDOWS = [
    {"week": 9, "startAt": "2026-12-01T05:00:00+00:00",
     "endAt": "2026-12-07T05:00:00+00:00"},
    {"week": 10, "startAt": "2026-12-07T05:00:00+00:00",
     "endAt": "2026-12-14T05:00:00+00:00"},
]


def _tempdir():
    return tempfile.TemporaryDirectory(prefix="d25b-")


def _raw_schedule(games=None):
    return {
        "season": SEASON,
        "teams": {"DEN": "DEN", "LAL": "LAL"},
        "games": games if games is not None else [
            {"gameId": "g_dec2", "week": 9, "date": "2026-12-02",
             "tipoff": "2026-12-02T18:00:00+00:00",
             "verifiedTipoff": "2026-12-02T18:00:00+00:00",
             "status": 3, "homeTeamId": "DEN", "awayTeamId": "LAL"},
            {"gameId": "g_dec7", "week": 9, "date": "2026-12-07",
             "tipoff": "2026-12-07T18:00:00+00:00",
             "status": 1, "homeTeamId": "DEN", "awayTeamId": "LAL"},
        ],
    }


def _boundary_row(game, day, pts, team="DEN"):
    return {
        "game": game, "date": day, "player": "p1", "team": team,
        "opponent": "OPP", "min": 30.0, "pts": pts, "fgm": pts // 2,
        "fga": pts // 2 + 4, "fg3m": 0, "fg3a": 1,
        "ftm": pts - 2 * (pts // 2), "fta": pts - 2 * (pts // 2),
        "oreb": 1, "dreb": 4, "ast": 3, "stl": 1, "blk": 0, "tov": 2,
        "pf": 1, "tf": 0, "ff": 0, "status": "played", "starter": True,
        "disciplineVerified": True,
    }


def _team_game(game, day, team="DEN"):
    return {
        "game": game, "date": day, "team": team, "pace": 99.0,
        "off_rating": 112.0, "def_rating": 110.0, "opp_tov_per100": 14.0,
        "opp_misses_per100": 44.0, "opp_fta_per100": 21.0,
    }


def _snapshot(issued, *, boundary_revision_id=None, schedule_version=None,
              calendar=None, current_week=10,
              week_by_date=None, forecasts=None, league=LEAGUE):
    value = {
        "schemaVersion": 1, "leagueId": league, "rosterId": "7",
        "issuedAt": issued, "currentWeek": current_week, "season": SEASON,
        "scoringVersion": "s1", "scoringWeights": {"pts": 1.0},
        "scheduleWeeksByDate": (week_by_date if week_by_date is not None
                                else {"2026-12-02": 9, "2026-12-07": 9}),
        "people": {"p1": {"id": "p1", "name": "Test Player", "team": "DEN",
                          "nbaTeamId": "DEN"}},
        "forecasts": {"p1": forecasts or []},
        "results": {"p1": []}, "roster": [{"playerId": "p1"}],
        "weekSchedule": {},
    }
    if schedule_version is not None:
        value["scheduleVersion"] = schedule_version
    if boundary_revision_id is not None:
        value["boundaryRevisionId"] = boundary_revision_id
    if calendar is not None:
        value["scheduleCalendar"] = calendar
    return value


def _forecast(game_id, week, *, day, tipoff, issued, draws=(10, 30)):
    return {
        "gameId": game_id, "date": day, "week": week, "tipoff": tipoff,
        "forecastBasis": "assumes_playing", "forecastId": f"f-{game_id}",
        "issuedAt": issued, "_draws": list(draws),
    }


def _store_schedule(db, *, revision_id=None, known_from=DEC1):
    return schedule.store_schedule_revision(
        db, _raw_schedule(), source="nba_official_schedule",
        known_from=known_from, season=SEASON, revision_id=revision_id)


def _import_boundary(db, *, league=LEAGUE, season=SEASON, known_from=DEC1,
                     observed_at=None, windows=None, source_observation=None,
                     revision_id=None, publication_verifier=None):
    return schedule.import_boundaries(
        db, league=league, season=season, known_from=known_from,
        observed_at=observed_at, source="sleeper_matchup_calendar",
        verified=True, boundaries=windows or EARLY_WINDOWS,
        revision_id=revision_id, source_observation=source_observation,
        publication_verifier=publication_verifier)


class _SnapshotBoundaryPublicationVerifier:
    """Synthetic contract verifier for independently verified publication."""

    def __init__(self, *, published_at, observed_at):
        self.published_at = published_at
        self.observed_at = observed_at
        self.calls = []

    def verify(self, record):
        self.calls.append(record)
        return {
            "structurallyValid": True,
            "independentVerified": True,
            "sourceRecordId": "sleeper-calendar-artifact-1",
            "captureId": None,
            "artifactDigest": record["contentDigest"],
            "publishedAt": self.published_at,
            "observedAt": self.observed_at,
            "verifiedAt": DEC7,
            "method": "retained-source-capture-v1",
            "blockers": [],
            "fixtureOnly": False,
            "verifierVersion": "d25b-test-1",
        }


class BoundaryRevisionAvailabilityTest(unittest.TestCase):
    def test_availability_rules_and_verified_earlier_publication(self):
        plain = schedule.boundary_revision_availability({
            "knownFrom": DEC1, "observedAt": DEC1,
            "observedAtExplicit": False, "recordedAt": DEC6_OBS})
        self.assertEqual(plain["effectiveAvailableAt"], DEC1)
        self.assertEqual(plain["availabilityBasis"], "known_from")
        self.assertEqual(plain["recordedAt"], DEC6_OBS)
        self.assertFalse(plain["verifiedEarlierPublication"])

        backdated = schedule.boundary_revision_availability({
            "knownFrom": DEC1, "observedAt": DEC6_OBS,
            "observedAtExplicit": True})
        self.assertEqual(backdated["effectiveAvailableAt"], DEC6_OBS)
        self.assertEqual(backdated["availabilityBasis"],
                         "conservative_observed_at")
        eligible, reason, _ = schedule.boundary_revision_eligible_at(
            {"knownFrom": DEC1, "observedAt": DEC6_OBS,
             "observedAtExplicit": True}, DEC5)
        self.assertFalse(eligible)
        self.assertEqual(reason, "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        eligible, reason, _ = schedule.boundary_revision_eligible_at(
            {"knownFrom": DEC1, "observedAt": DEC6_OBS,
             "observedAtExplicit": True}, DEC6_OBS)
        self.assertTrue(eligible)
        self.assertIsNone(reason)

        early_observation = schedule.boundary_revision_availability({
            "knownFrom": DEC2, "observedAt": DEC1,
            "observedAtExplicit": True})
        self.assertEqual(early_observation["effectiveAvailableAt"], DEC2)
        self.assertEqual(early_observation["availabilityBasis"], "known_from")

        for verified in (
                {"knownFrom": DEC1, "observedAt": DEC6_OBS,
                 "observedAtExplicit": True, "verifiedEarlierPublication": True},
                {"knownFrom": DEC1, "observedAt": DEC6_OBS,
                 "observedAtExplicit": True,
                 "sourceObservation": {"verifiedEarlierPublication": True}},
                {"knownFrom": DEC1, "observedAt": DEC6_OBS,
                 "observedAtExplicit": True,
                 "sourceObservation": {"verifiedPublication": True}}):
            info = schedule.boundary_revision_availability(verified)
            self.assertEqual(info["effectiveAvailableAt"], DEC1)
            self.assertEqual(info["availabilityBasis"],
                             "verified_earlier_publication")
            self.assertTrue(info["verifiedEarlierPublication"])
            self.assertTrue(schedule.boundary_revision_eligible_at(
                verified, DEC2)[0])

        explicit = schedule.boundary_revision_availability({
            "knownFrom": DEC1, "observedAt": DEC6_OBS,
            "effectiveAvailableAt": DEC2,
            "availabilityBasis": "d03_canonical_effective_availability"})
        self.assertEqual(explicit["effectiveAvailableAt"], DEC2)
        self.assertEqual(explicit["availabilityBasis"],
                         "d03_canonical_effective_availability")

        missing = schedule.boundary_revision_availability({})
        self.assertIsNone(missing["effectiveAvailableAt"])
        self.assertEqual(missing["availabilityBasis"], "missing")
        eligible, reason, _ = schedule.boundary_revision_eligible_at({}, DEC2)
        self.assertFalse(eligible)
        self.assertEqual(reason, "BOUNDARY_AVAILABILITY_UNKNOWN")
        self.assertTrue(schedule.boundary_revision_eligible_at({}, None)[0])

        offset = schedule.boundary_revision_availability({
            "knownFrom": "2026-12-02T01:00:00+08:00",
            "observedAtExplicit": False})
        self.assertEqual(offset["effectiveAvailableAt"],
                         "2026-12-01T17:00:00+00:00")
        self.assertTrue(schedule.boundary_revision_eligible_at(
            {"knownFrom": "2026-12-02T01:00:00+08:00"},
            "2026-12-01T17:00:00+00:00")[0])
        eligible, reason, _ = schedule.boundary_revision_eligible_at(
            {"knownFrom": "2026-12-02T01:00:00+08:00"},
            "2026-12-01T16:59:59+00:00")
        self.assertFalse(eligible)
        self.assertEqual(reason, "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")

    def test_selection_validation_errors_and_provenance(self):
        with _tempdir() as tmp:
            db = connect(Path(tmp) / "avail.db")
            try:
                early = _import_boundary(db, known_from=DEC1,
                                         windows=EARLY_WINDOWS)
                late = _import_boundary(db, known_from=DEC6_OBS,
                                        windows=LATE_WINDOWS)
                other_league = _import_boundary(
                    db, league="L2", known_from=DEC1, windows=LATE_WINDOWS)
                other_season = _import_boundary(
                    db, season="2025", known_from=DEC1, windows=LATE_WINDOWS)

                ok = schedule.boundary_revision_selection(
                    db, league=LEAGUE, season=SEASON,
                    boundary_revision_id=early["revisionId"], timestamp=DEC2)
                self.assertEqual(ok["status"], "explicit_eligible")
                self.assertEqual(ok["selectedRevisionId"], early["revisionId"])
                self.assertFalse(ok["requestedRejected"])
                self.assertFalse(ok["fallbackUsed"])
                self.assertIsNone(ok["rejectionReason"])
                self.assertTrue(ok["scope"]["scopeValidated"])
                self.assertEqual(ok["availabilityBasis"],
                                 "documented_availability")
                self.assertEqual(ok["effectiveAvailableAt"], DEC1)
                self.assertEqual(ok["candidateRejections"], [])
                provenance = schedule.boundary_selection_provenance(ok)
                self.assertNotIn("selectedRevision", provenance)
                self.assertEqual(provenance["selectionVersion"],
                                 schedule.BOUNDARY_SELECTION_VERSION)
                json.dumps(provenance)

                normalized = schedule.boundary_revision_selection(
                    db, league=LEAGUE, season="2026-27",
                    boundary_revision_id=early["revisionId"], timestamp=DEC2)
                self.assertEqual(normalized["status"], "explicit_eligible")

                bad_cutoff = schedule.boundary_revision_selection(
                    db, league=LEAGUE, season=SEASON,
                    boundary_revision_id=early["revisionId"],
                    timestamp="not-a-timestamp")
                self.assertTrue(bad_cutoff["cutoffInvalid"])
                self.assertEqual(bad_cutoff["status"],
                                 "invalid_reference_no_eligible_edition")
                self.assertEqual(bad_cutoff["rejectionReason"],
                                 "BOUNDARY_CUTOFF_INVALID")
                self.assertIsNone(bad_cutoff["selectedRevisionId"])

                for candidate, expected_reason in (
                        (other_league, "BOUNDARY_SCOPE_LEAGUE_MISMATCH"),
                        (other_season, "BOUNDARY_SCOPE_SEASON_MISMATCH")):
                    selection = schedule.boundary_revision_selection(
                        db, league=LEAGUE, season=SEASON,
                        boundary_revision_id=candidate["revisionId"],
                        timestamp=DEC2)
                    self.assertEqual(selection["status"], "fallback_eligible")
                    self.assertTrue(selection["requestedRejected"])
                    self.assertEqual(selection["rejectionReason"],
                                     expected_reason)
                    self.assertTrue(selection["fallbackUsed"])
                    self.assertEqual(selection["selectedRevisionId"],
                                     early["revisionId"])
                    self.assertTrue(selection["scope"]["scopeValidated"])
                    requested = [item for item in
                                 selection["candidateRejections"]
                                 if item.get("revisionId") ==
                                 candidate["revisionId"]]
                    self.assertEqual(len(requested), 1)

                no_fallback = _import_boundary(
                    db, league="L3", known_from=DEC6_OBS, windows=LATE_WINDOWS)
                selection = schedule.boundary_revision_selection(
                    db, league="L3", season=SEASON,
                    boundary_revision_id=no_fallback["revisionId"],
                    timestamp=DEC2)
                self.assertIsNone(selection["selectedRevisionId"])
                self.assertTrue(selection["requestedRejected"])
                self.assertFalse(selection["fallbackUsed"])
                self.assertEqual(selection["rejectionReason"],
                                 "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
            finally:
                db.close()


class SnapshotBoundaryFixtureTest(unittest.TestCase):
    def setUp(self):
        self._tmp = _tempdir()
        self.db = connect(Path(self._tmp.name) / "fixture.db")
        self.addCleanup(self.db.close)
        self.addCleanup(self._tmp.cleanup)

    def test_dec2_snapshot_cannot_use_dec6_boundary_and_uses_dec1_fallback(self):
        stored = _store_schedule(self.db)
        early = _import_boundary(self.db, known_from=DEC1,
                                 windows=EARLY_WINDOWS)
        late = _import_boundary(self.db, known_from=DEC6_OBS,
                                windows=LATE_WINDOWS)
        fixture = schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=stored["revisionId"],
            boundary_revision_id=late["revisionId"], timestamp=DEC2,
            season=SEASON)
        self.assertNotEqual(
            (fixture.get("scheduleCalendar") or {}).get("revisionId"),
            late["revisionId"])
        self.assertEqual(fixture["boundaryRevisionId"], early["revisionId"])
        self.assertEqual((fixture["scheduleCalendar"] or {})["revisionId"],
                         early["revisionId"])
        self.assertEqual(fixture["boundaryRevisionRequestedId"],
                         late["revisionId"])
        self.assertTrue(fixture["boundaryRequestedRejected"])
        self.assertTrue(fixture["boundaryFallbackUsed"])
        self.assertEqual(fixture["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
        self.assertEqual(fixture["boundaryRejectionReason"],
                         "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
        self.assertFalse(fixture["provisional"])
        games = {game["gameId"]: game for game in fixture["games"]}
        self.assertEqual(
            (games["g_dec2"]["week"], games["g_dec2"]["weekAssignmentSource"],
             games["g_dec2"]["weekAssignmentVerified"]),
            (9, "sleeper_matchup_boundaries", True))
        self.assertEqual(
            (games["g_dec7"]["week"], games["g_dec7"]["weekAssignmentSource"],
             games["g_dec7"]["weekAssignmentVerified"]),
            (9, "sleeper_matchup_boundaries", True))
        selection = fixture["boundarySelection"]
        self.assertEqual(selection["selectionVersion"],
                         schedule.BOUNDARY_SELECTION_VERSION)
        self.assertEqual(selection["status"], "fallback_eligible")
        self.assertEqual(selection["selectedRevisionId"], early["revisionId"])
        self.assertTrue(selection["requestedRejected"])
        self.assertTrue(selection["fallbackUsed"])

    def test_explicit_eligible_same_id_replay_matches_implicit_selection(self):
        stored = _store_schedule(self.db)
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        late = _import_boundary(self.db, known_from=DEC6_OBS, windows=LATE_WINDOWS)

        def fixture(**kwargs):
            return schedule.schedule_fixture_for_snapshot(
                self.db, league=LEAGUE, schedule_version=stored["revisionId"],
                timestamp=kwargs.pop("timestamp", DEC2), season=SEASON,
                **kwargs)

        explicit_first = fixture(boundary_revision_id=early["revisionId"])
        explicit_replay = fixture(boundary_revision_id=early["revisionId"])
        implicit = fixture()
        self.assertEqual(explicit_first["boundaryRevisionId"],
                         early["revisionId"])
        self.assertEqual(explicit_first["boundarySelection"]["status"],
                         "explicit_eligible")
        self.assertFalse(explicit_first["boundaryRequestedRejected"])
        self.assertFalse(explicit_first["boundaryFallbackUsed"])
        self.assertIsNone(explicit_first["boundaryEvidenceReason"])
        self.assertEqual(explicit_first["boundaryRevisionRequestedId"],
                         early["revisionId"])
        self.assertEqual(explicit_first["boundarySelection"],
                         explicit_replay["boundarySelection"])
        self.assertEqual(explicit_first["boundaries"], implicit["boundaries"])
        self.assertEqual(
            [(g["gameId"], g["week"], g["weekAssignmentSource"],
              g["weekAssignmentVerified"]) for g in explicit_first["games"]],
            [(g["gameId"], g["week"], g["weekAssignmentSource"],
              g["weekAssignmentVerified"]) for g in implicit["games"]])
        self.assertEqual(implicit["boundarySelection"]["status"],
                         "cutoff_eligible")
        self.assertEqual(implicit["boundaryRevisionId"], early["revisionId"])
        self.assertIsNone(implicit["boundaryRevisionRequestedId"])
        self.assertFalse(implicit["boundaryRequestedRejected"])

        at_dec7 = fixture(timestamp=DEC7,
                          boundary_revision_id=late["revisionId"])
        self.assertEqual(at_dec7["boundaryRevisionId"], late["revisionId"])
        self.assertEqual(at_dec7["boundarySelection"]["status"],
                         "explicit_eligible")
        self.assertFalse(at_dec7["boundaryRequestedRejected"])
        self.assertFalse(at_dec7["boundaryFallbackUsed"])
        games = {game["gameId"]: game for game in at_dec7["games"]}
        self.assertEqual(games["g_dec7"]["week"], 10)
        early_later = fixture(timestamp=DEC7,
                              boundary_revision_id=early["revisionId"])
        self.assertEqual(early_later["boundarySelection"]["status"],
                         "explicit_eligible")
        self.assertEqual({g["gameId"]: g["week"] for g in early_later["games"]},
                         {"g_dec2": 9, "g_dec7": 9})

    def test_future_observation_with_earlier_declared_publication(self):
        stored = _store_schedule(self.db, revision_id="sch-lb")
        backdated = _import_boundary(
            self.db, league="LB", known_from=DEC1, observed_at=DEC6_OBS,
            windows=LATE_WINDOWS)

        implicit = schedule.schedule_fixture_for_snapshot(
            self.db, league="LB", schedule_version=stored["revisionId"],
            timestamp=DEC2, season=SEASON)
        self.assertIsNone(implicit["boundaryRevisionId"])
        self.assertIsNone(implicit["scheduleCalendar"])
        self.assertEqual(implicit["boundaries"], [])
        self.assertTrue(implicit["provisional"])
        self.assertEqual(implicit["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertEqual(implicit["boundarySelection"]["status"],
                         "no_boundary_revision_available")
        rejection = implicit["boundarySelection"]["candidateRejections"][0]
        self.assertEqual(rejection["reason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertEqual(rejection["effectiveAvailableAt"], DEC6_OBS)
        self.assertEqual(rejection["availabilityBasis"],
                         "observed_availability")
        for game in implicit["games"]:
            self.assertFalse(game["weekAssignmentVerified"])
            self.assertNotIn(game["weekAssignmentSource"],
                             schedule.BOUNDARY_ASSIGNMENT_SOURCES)

        explicit = schedule.schedule_fixture_for_snapshot(
            self.db, league="LB", schedule_version=stored["revisionId"],
            boundary_revision_id=backdated["revisionId"], timestamp=DEC2,
            season=SEASON)
        self.assertIsNone(explicit["boundaryRevisionId"])
        self.assertEqual(explicit["boundaryRevisionRequestedId"],
                         backdated["revisionId"])
        self.assertTrue(explicit["boundaryRequestedRejected"])
        self.assertFalse(explicit["boundaryFallbackUsed"])
        self.assertEqual(explicit["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertEqual(explicit["boundaryRejectionReason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertEqual(explicit["boundarySelection"]["status"],
                         "invalid_reference_no_eligible_edition")
        self.assertTrue(explicit["provisional"])
        for game in explicit["games"]:
            self.assertFalse(game["weekAssignmentVerified"])

        observed = schedule.schedule_fixture_for_snapshot(
            self.db, league="LB", schedule_version=stored["revisionId"],
            timestamp=DEC6_OBS, season=SEASON)
        self.assertEqual(observed["boundaryRevisionId"],
                         backdated["revisionId"])
        self.assertEqual(observed["boundarySelection"]["status"],
                         "cutoff_eligible")
        self.assertFalse(observed["provisional"])
        games = {game["gameId"]: game for game in observed["games"]}
        self.assertEqual(games["g_dec7"]["week"], 10)
        self.assertTrue(games["g_dec7"]["weekAssignmentVerified"])

        stored_v = _store_schedule(self.db, revision_id="sch-lv")
        verified = _import_boundary(
            self.db, league="LV", known_from=DEC1, observed_at=DEC6_OBS,
            windows=LATE_WINDOWS,
            publication_verifier=_SnapshotBoundaryPublicationVerifier(
                published_at=DEC1, observed_at=DEC6_OBS))
        self.assertEqual(verified["availabilityBasis"],
                         "verified_earlier_publication")
        accepted = schedule.schedule_fixture_for_snapshot(
            self.db, league="LV", schedule_version=stored_v["revisionId"],
            boundary_revision_id=verified["revisionId"], timestamp=DEC2,
            season=SEASON)
        self.assertEqual(accepted["boundaryRevisionId"],
                         verified["revisionId"])
        self.assertFalse(accepted["boundaryRequestedRejected"])
        self.assertEqual(accepted["boundarySelection"]["status"],
                         "explicit_eligible")
        self.assertEqual(accepted["boundarySelection"]["availabilityBasis"],
                         "verified_earlier_publication")
        self.assertFalse(accepted["provisional"])
        games = {game["gameId"]: game for game in accepted["games"]}
        self.assertEqual(games["g_dec7"]["week"], 10)

    def test_same_instant_boundary_and_schedule_availability(self):
        stored = _store_schedule(self.db, revision_id="sch-tz",
                                 known_from="2026-12-01T16:00:00+00:00")
        boundary = _import_boundary(
            self.db, league="L", known_from="2026-12-02T01:00:00+08:00",
            windows=EARLY_WINDOWS)
        same_instant = schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=stored["revisionId"],
            boundary_revision_id=boundary["revisionId"],
            timestamp="2026-12-01T17:00:00+00:00", season=SEASON)
        self.assertEqual(same_instant["boundaryRevisionId"],
                         boundary["revisionId"])
        self.assertEqual(same_instant["boundarySelection"]["status"],
                         "explicit_eligible")
        before = schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=stored["revisionId"],
            boundary_revision_id=boundary["revisionId"],
            timestamp="2026-12-01T16:59:59+00:00", season=SEASON)
        self.assertIsNone(before["boundaryRevisionId"])
        self.assertTrue(before["boundaryRequestedRejected"])
        self.assertFalse(before["boundaryFallbackUsed"])
        self.assertEqual(before["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
        due = schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=stored["revisionId"],
            timestamp="2026-12-01T16:00:00+00:00", season=SEASON)
        self.assertIsNotNone(due)
        self.assertIsNone(due["boundaryRevisionId"])
        self.assertEqual(due["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
        self.assertIsNone(schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=stored["revisionId"],
            timestamp="2026-12-01T15:59:59+00:00", season=SEASON))

    def test_wrong_league_and_season_references(self):
        stored = _store_schedule(self.db)
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        other_league = _import_boundary(
            self.db, league="L2", known_from=DEC1, windows=LATE_WINDOWS)
        other_season = _import_boundary(
            self.db, season="2025", known_from=DEC1, windows=LATE_WINDOWS)
        for candidate, expected in (
                (other_league, "BOUNDARY_SCOPE_LEAGUE_MISMATCH"),
                (other_season, "BOUNDARY_SCOPE_SEASON_MISMATCH")):
            fixture = schedule.schedule_fixture_for_snapshot(
                self.db, league=LEAGUE, schedule_version=stored["revisionId"],
                boundary_revision_id=candidate["revisionId"], timestamp=DEC2,
                season=SEASON)
            self.assertEqual(fixture["boundaryRevisionRequestedId"],
                             candidate["revisionId"])
            self.assertTrue(fixture["boundaryRequestedRejected"])
            self.assertEqual(fixture["boundaryEvidenceReason"], expected)
            self.assertTrue(fixture["boundaryFallbackUsed"])
            self.assertEqual(fixture["boundaryRevisionId"], early["revisionId"])
            self.assertEqual(fixture["boundarySelection"]["status"],
                             "fallback_eligible")
        self.assertIsNone(schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=stored["revisionId"],
            timestamp=DEC2, season="2025"))

        solo = schedule.schedule_fixture_for_snapshot(
            self.db, league="SOLO", schedule_version=stored["revisionId"],
            boundary_revision_id=other_league["revisionId"], timestamp=DEC2,
            season=SEASON)
        self.assertIsNone(solo["boundaryRevisionId"])
        self.assertTrue(solo["boundaryRequestedRejected"])
        self.assertFalse(solo["boundaryFallbackUsed"])
        self.assertEqual(solo["boundaryEvidenceReason"],
                         "BOUNDARY_SCOPE_LEAGUE_MISMATCH")
        self.assertTrue(solo["provisional"])
        for game in solo["games"]:
            self.assertFalse(game["weekAssignmentVerified"])

    def test_missing_revision_and_missing_older_editions(self):
        stored = _store_schedule(self.db)
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        missing_with_fallback = schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=stored["revisionId"],
            boundary_revision_id="bnd-does-not-exist", timestamp=DEC2,
            season=SEASON)
        self.assertEqual(missing_with_fallback["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_NOT_FOUND")
        self.assertTrue(missing_with_fallback["boundaryFallbackUsed"])
        self.assertEqual(missing_with_fallback["boundaryRevisionId"],
                         early["revisionId"])

        _store_schedule(self.db, revision_id="sch-lonely")
        late = _import_boundary(self.db, league="LONELY", known_from=DEC6_OBS,
                                windows=LATE_WINDOWS)
        no_older = schedule.schedule_fixture_for_snapshot(
            self.db, league="LONELY", schedule_version="sch-lonely",
            boundary_revision_id=late["revisionId"], timestamp=DEC2,
            season=SEASON)
        self.assertIsNone(no_older["boundaryRevisionId"])
        self.assertIsNone(no_older["scheduleCalendar"])
        self.assertTrue(no_older["boundaryRequestedRejected"])
        self.assertFalse(no_older["boundaryFallbackUsed"])
        self.assertEqual(no_older["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
        self.assertTrue(no_older["provisional"])
        for game in no_older["games"]:
            self.assertFalse(game["weekAssignmentVerified"])
            self.assertNotIn(game["weekAssignmentSource"],
                             schedule.BOUNDARY_ASSIGNMENT_SOURCES)

        missing_only = schedule.schedule_fixture_for_snapshot(
            self.db, league="LONELY", schedule_version="sch-lonely",
            boundary_revision_id="bnd-absent", timestamp=DEC2, season=SEASON)
        self.assertIsNone(missing_only["boundaryRevisionId"])
        self.assertEqual(missing_only["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_NOT_FOUND")

        self.assertIsNone(schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version="sched-missing",
            timestamp=DEC2, season=SEASON))
        future = _store_schedule(self.db, revision_id="sch-future",
                                 known_from=DEC7)
        self.assertIsNone(schedule.schedule_fixture_for_snapshot(
            self.db, league=LEAGUE, schedule_version=future["revisionId"],
            timestamp=DEC2, season=SEASON))


class PlayerHistoryBoundaryConsumerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = _tempdir()
        self.db = connect(Path(self._tmp.name) / "history.db")
        self.addCleanup(self.db.close)
        self.addCleanup(self._tmp.cleanup)

    def _seed_played_dec2(self):
        _save_appearances(self.db, [_boundary_row("g_dec2", "2026-12-02", 20)],
                          "2026-12-02T06:00:00+00:00")
        _save_team_games(self.db, [_team_game("g_dec2", "2026-12-02")],
                         "2026-12-02T06:00:00+00:00")
        self.db.commit()

    def test_player_history_dec2_snapshot_uses_early_edition_and_provenance(self):
        stored = _store_schedule(self.db)
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        late = _import_boundary(self.db, known_from=DEC6_OBS, windows=LATE_WINDOWS)
        self._seed_played_dec2()
        snapshot = _snapshot(
            DEC2, boundary_revision_id=late["revisionId"],
            schedule_version=stored["revisionId"],
            forecasts=[_forecast("g_dec7", 9, day="2026-12-07",
                                 tipoff="2026-12-07T18:00:00+00:00",
                                 issued=DEC2)])
        result = service.player_history(self.db, snapshot, "p1", 10, "teamGames")
        calendar = result["scheduleCalendar"]
        self.assertEqual(calendar["revisionId"], early["revisionId"])
        self.assertTrue(calendar["available"])
        self.assertTrue(calendar["verified"])
        self.assertFalse(calendar["provisional"])
        self.assertTrue(calendar["boundaryRequestedRejected"])
        self.assertTrue(calendar["boundaryFallbackUsed"])
        self.assertEqual(calendar["boundaryRevisionRequestedId"],
                         late["revisionId"])
        self.assertEqual(calendar["boundaryRejectionReason"],
                         "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
        selection = result["boundarySelection"]
        self.assertEqual(selection["status"], "fallback_eligible")
        self.assertEqual(selection["selectedRevisionId"], early["revisionId"])
        self.assertEqual(selection["requestedRevisionId"], late["revisionId"])
        self.assertTrue(selection["requestedRejected"])
        self.assertTrue(selection["fallbackUsed"])
        source_schedule = result["historySource"]["schedule"]
        self.assertEqual(source_schedule["boundaryRevisionId"],
                         early["revisionId"])
        self.assertTrue(source_schedule["boundaryVerified"])
        self.assertFalse(source_schedule["provisional"])
        weeks = {str(row["week"]): row for row in result["weekCounts"]}
        self.assertEqual(weeks["9"]["scheduled"], 2)
        self.assertTrue(weeks["9"]["scheduleVerified"])
        self.assertEqual(weeks["9"]["boundaryRevisionId"], early["revisionId"])
        self.assertFalse(weeks["9"]["teamScheduledOneGame"])
        self.assertEqual(weeks["10"]["scheduled"], 0)
        self.assertTrue(weeks["10"]["scheduleVerified"])
        self.assertIn("SCHEDULED_FUTURE_GAME", weeks["9"]["incompleteReasons"])
        self.assertTrue(weeks["9"]["finalHighMayChange"])
        self.assertEqual(result["weeklyHighs"]["highs"], [])
        excluded = {str(row["week"]): row for row in
                    result["weeklyHighs"]["excludedIncompleteWeeks"]}
        self.assertIn("SCHEDULED_FUTURE_GAME", excluded["9"]["reasons"])

        after = _snapshot(
            DEC7, boundary_revision_id=late["revisionId"],
            schedule_version=stored["revisionId"],
            current_week=10,
            week_by_date={"2026-12-02": 9, "2026-12-07": 10},
            forecasts=[_forecast("g_dec7", 10, day="2026-12-07",
                                 tipoff="2026-12-07T18:00:00+00:00",
                                 issued=DEC7)])
        result_after = service.player_history(
            self.db, after, "p1", 10, "teamGames")
        calendar_after = result_after["scheduleCalendar"]
        self.assertEqual(calendar_after["revisionId"], late["revisionId"])
        self.assertFalse(calendar_after["boundaryRequestedRejected"])
        self.assertFalse(calendar_after["boundaryFallbackUsed"])
        selection_after = result_after["boundarySelection"]
        self.assertEqual(selection_after["status"], "explicit_eligible")
        self.assertEqual(selection_after["selectedRevisionId"],
                         late["revisionId"])
        weeks_after = {str(row["week"]): row
                       for row in result_after["weekCounts"]}
        self.assertEqual(weeks_after["9"]["scheduled"], 1)
        self.assertTrue(weeks_after["9"]["scheduleVerified"])
        self.assertEqual(weeks_after["10"]["scheduled"], 1)
        self.assertEqual(weeks_after["10"]["boundaryRevisionId"],
                         late["revisionId"])
        highs_after = {str(row["week"]): row
                       for row in result_after["weeklyHighs"]["highs"]}
        self.assertEqual(highs_after["9"]["high"], 20.0)
        self.assertEqual(highs_after["9"]["qualifyingGames"], 1)

    def test_backdated_observation_never_confers_week_counts_or_high(self):
        stored = _store_schedule(self.db, revision_id="sch-back")
        backdated = _import_boundary(
            self.db, known_from=DEC1, observed_at=DEC6_OBS,
            windows=LATE_WINDOWS, revision_id="bnd-backdated")
        self._seed_played_dec2()
        snapshot = _snapshot(
            DEC5, boundary_revision_id=backdated["revisionId"],
            schedule_version=stored["revisionId"],
            forecasts=[_forecast("g_dec7", 9, day="2026-12-07",
                                 tipoff="2026-12-07T18:00:00+00:00",
                                 issued=DEC5)])
        result = service.player_history(self.db, snapshot, "p1", 10, "teamGames")
        calendar = result["scheduleCalendar"]
        self.assertFalse(calendar["available"])
        self.assertFalse(calendar["verified"])
        self.assertTrue(calendar["provisional"])
        self.assertIsNone(calendar["revisionId"])
        self.assertEqual(calendar["reason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        selection = result["boundarySelection"]
        self.assertEqual(selection["status"],
                         "invalid_reference_no_eligible_edition")
        self.assertTrue(selection["requestedRejected"])
        self.assertFalse(selection["fallbackUsed"])
        self.assertEqual(selection["rejectionReason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertIsNone(selection["selectedRevisionId"])
        weeks = {str(row["week"]): row for row in result["weekCounts"]}
        self.assertIsNone(weeks["9"]["scheduled"])
        self.assertFalse(weeks["9"]["scheduleVerified"])
        self.assertIsNone(weeks["9"]["boundaryRevisionId"])
        self.assertIn("BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF",
                      weeks["9"]["coverageGaps"])
        self.assertIn("WEEK_ASSIGNMENT_PROVISIONAL",
                      weeks["9"]["coverageGaps"])
        self.assertIn("BOUNDARY_REFERENCE_INVALID",
                      weeks["9"]["incompleteReasons"])
        self.assertTrue(weeks["9"]["finalHighMayChange"])
        self.assertEqual(result["weeklyHighs"]["highs"], [])
        excluded = {str(row["week"]): row for row in
                    result["weeklyHighs"]["excludedIncompleteWeeks"]}
        self.assertIn("BOUNDARY_REFERENCE_INVALID", excluded["9"]["reasons"])
        source_schedule = result["historySource"]["schedule"]
        self.assertIsNone(source_schedule["boundaryRevisionId"])
        self.assertFalse(source_schedule["boundaryVerified"])
        self.assertTrue(source_schedule["provisional"])

        observed = _snapshot(
            DEC7, boundary_revision_id=backdated["revisionId"],
            schedule_version=stored["revisionId"], current_week=10,
            week_by_date={"2026-12-02": 9, "2026-12-07": 10},
            forecasts=[])
        result_after = service.player_history(
            self.db, observed, "p1", 10, "teamGames")
        self.assertEqual(result_after["scheduleCalendar"]["revisionId"],
                         "bnd-backdated")
        self.assertFalse(result_after["boundarySelection"]["requestedRejected"])
        highs = {str(row["week"]): row
                 for row in result_after["weeklyHighs"]["highs"]}
        self.assertEqual(highs["9"]["high"], 20.0)
        self.assertEqual(highs["9"]["qualifyingGames"], 1)
        self.assertTrue(highs["9"]["tentative"])

    def test_embedded_snapshot_calendar_validated_and_placeholders_preserved(self):
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        backdated = _import_boundary(
            self.db, league="LEMB", known_from=DEC1, observed_at=DEC6_OBS,
            windows=LATE_WINDOWS, revision_id="bnd-embed-back")
        backdated_l = _import_boundary(
            self.db, known_from=DEC1, observed_at=DEC6_OBS,
            windows=LATE_WINDOWS, revision_id="bnd-embed-back-l")
        early_calendar = schedule.boundary_revision_by_id(
            self.db, early["revisionId"])
        back_calendar = schedule.boundary_revision_by_id(
            self.db, backdated["revisionId"])
        self._seed_played_dec2()

        rejected = _snapshot(
            DEC5, boundary_revision_id=backdated["revisionId"],
            calendar=back_calendar, league="LEMB")
        rejected_result = service.player_history(
            self.db, rejected, "p1", 10, "teamGames")
        self.assertFalse(rejected_result["scheduleCalendar"]["available"])
        self.assertEqual(
            rejected_result["scheduleCalendar"]["reason"],
            "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertTrue(
            rejected_result["boundarySelection"]["requestedRejected"])
        self.assertIsNone(
            rejected_result["boundarySelection"]["selectedRevisionId"])

        fallback_calendar = schedule.boundary_revision_by_id(
            self.db, backdated_l["revisionId"])
        fallback = _snapshot(
            DEC5, boundary_revision_id=backdated_l["revisionId"],
            calendar=fallback_calendar)
        fallback_result = service.player_history(
            self.db, fallback, "p1", 10, "teamGames")
        self.assertTrue(fallback_result["scheduleCalendar"]["available"])
        self.assertEqual(fallback_result["scheduleCalendar"]["revisionId"],
                         early["revisionId"])
        self.assertTrue(
            fallback_result["boundarySelection"]["requestedRejected"])
        self.assertTrue(fallback_result["boundarySelection"]["fallbackUsed"])
        self.assertEqual(
            fallback_result["boundarySelection"]["selectedRevisionId"],
            early["revisionId"])

        accepted = _snapshot(
            DEC2, boundary_revision_id=early["revisionId"],
            calendar=early_calendar)
        accepted_result = service.player_history(
            self.db, accepted, "p1", 10, "teamGames")
        self.assertTrue(accepted_result["scheduleCalendar"]["available"])
        self.assertEqual(accepted_result["scheduleCalendar"]["revisionId"],
                         early["revisionId"])
        self.assertEqual(accepted_result["boundarySelection"]["status"],
                         "explicit_eligible")
        self.assertFalse(
            accepted_result["boundarySelection"]["requestedRejected"])

        placeholder = _snapshot(DEC2)
        placeholder["scheduleCalendar"] = {
            "available": False, "reason": "NO_MATCHUP_BOUNDARY_REVISION",
            "revisionId": None, "boundaries": [], "verified": False,
            "provisional": True, "weekOrder": [],
        }
        placeholder_result = service.player_history(
            self.db, placeholder, "p1", 10, "teamGames")
        self.assertFalse(placeholder_result["scheduleCalendar"]["available"])
        self.assertEqual(placeholder_result["scheduleCalendar"]["reason"],
                         "NO_MATCHUP_BOUNDARY_REVISION")
        self.assertIsNone(placeholder_result["boundarySelection"])

    def test_legacy_snapshot_without_boundary_metadata_preserves_history(self):
        self._seed_played_dec2()
        legacy = _snapshot(DEC2)
        legacy["scheduleWeeksByDate"] = {}
        result = service.player_history(self.db, legacy, "p1", 10, "teamGames")
        self.assertIsNone(result["boundarySelection"])
        self.assertFalse(result["scheduleCalendar"]["available"])
        self.assertEqual(result["scheduleCalendar"]["reason"],
                         "NO_MATCHUP_BOUNDARY_REVISION")
        self.assertIsInstance(result["weekCounts"], list)
        self.assertIn("games", result)
        self.assertEqual(result["summary"]["appearances"], 1)

    def test_resolve_context_and_weekly_resolution_follow_eligible_edition(self):
        stored = _store_schedule(self.db)
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        late = _import_boundary(self.db, known_from=DEC6_OBS, windows=LATE_WINDOWS)
        self._seed_played_dec2()

        fallback_snapshot = _snapshot(
            DEC2, boundary_revision_id=late["revisionId"],
            schedule_version=stored["revisionId"])
        context = player_schedule.resolve_context(fallback_snapshot, db=self.db)
        self.assertTrue(context["available"])
        self.assertEqual(context["boundaryRevisionId"], early["revisionId"])
        self.assertTrue(context["boundaryRequestedRejected"])
        self.assertTrue(context["boundaryFallbackUsed"])
        self.assertEqual(context["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF")
        self.assertEqual(context["sourceKind"], "stored_schedule_revision")
        self.assertTrue(context["boundaryVerified"])
        self.assertFalse(context["provisional"])
        self.assertEqual(context["gamesById"]["g_dec7"]["week"], 9)
        self.assertTrue(context["gamesById"]["g_dec7"]["weekAssignmentVerified"])

        after_snapshot = _snapshot(
            DEC7, boundary_revision_id=late["revisionId"],
            schedule_version=stored["revisionId"])
        context_after = player_schedule.resolve_context(after_snapshot, db=self.db)
        self.assertEqual(context_after["boundaryRevisionId"], late["revisionId"])
        self.assertFalse(context_after["boundaryRequestedRejected"])
        self.assertFalse(context_after["boundaryFallbackUsed"])
        self.assertEqual(context_after["gamesById"]["g_dec7"]["week"], 10)

        stored_back = _store_schedule(self.db, revision_id="sch-back2")
        backdated = _import_boundary(
            self.db, league="LBACK", known_from=DEC1, observed_at=DEC6_OBS,
            windows=LATE_WINDOWS, revision_id="bnd-back2")
        back_snapshot = _snapshot(
            DEC5, boundary_revision_id=backdated["revisionId"],
            schedule_version=stored_back["revisionId"], league="LBACK")
        context_back = player_schedule.resolve_context(back_snapshot, db=self.db)
        self.assertIsNone(context_back["boundaryRevisionId"])
        self.assertTrue(context_back["boundaryRequestedRejected"])
        self.assertEqual(context_back["boundaryEvidenceReason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertFalse(context_back["boundaryVerified"])
        self.assertTrue(context_back["provisional"])
        self.assertEqual(context_back["gamesById"]["g_dec7"]["week"], 9)
        self.assertFalse(
            context_back["gamesById"]["g_dec7"]["weekAssignmentVerified"])
        resolution = player_schedule.weekly_high_resolution(
            back_snapshot, "p1", context=context_back, db=self.db,
            rows=[_boundary_row("g_dec2", "2026-12-02", 20)], as_of=DEC5)
        week9 = resolution["result"]["weeks"]["9"]
        self.assertFalse(week9["scheduleVerified"])
        self.assertIn("BOUNDARY_REFERENCE_INVALID",
                      week9["incompleteReasons"])
        self.assertIn("BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF",
                      week9["coverageGaps"])
        self.assertTrue(week9["finalHighMayChange"])
        self.assertTrue(resolution["scheduleCoverage"]["boundaryReferenceInvalid"])
        self.assertEqual(
            resolution["scheduleCoverage"]["boundaryEvidenceReason"],
            "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")


class LockInBoundaryConsumerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = _tempdir()
        self.db = connect(Path(self._tmp.name) / "lockin.db")
        self.addCleanup(self.db.close)
        self.addCleanup(self._tmp.cleanup)

    def _save_snapshot(self, snapshot, stamp):
        self.db.execute("INSERT INTO snapshots VALUES (?,?,?,?)",
                        (str(snapshot["leagueId"]), str(snapshot["rosterId"]),
                         stamp, pack(snapshot)))
        self.db.commit()

    def _lock_in_snapshot(self, issued, *, boundary_revision_id=None,
                          calendar=None, week=9):
        return {
            "leagueId": LEAGUE, "rosterId": "7", "issuedAt": issued,
            "season": SEASON, "modelVersion": "m1", "scoringVersion": "s1",
            "scoringWeights": {"pts": 1.0}, "scheduleVersion": "sched-1",
            "boundaryRevisionId": boundary_revision_id,
            "scheduleCalendar": calendar,
            "roster": [{"playerId": "p1"}],
            "forecasts": {"p1": [
                _forecast("g_dec7", week, day="2026-12-07",
                          tipoff="2026-12-07T18:00:00+00:00", issued=issued)]},
        }

    def test_invalid_boundary_reference_blocks_prospective_eligibility_and_grade(self):
        backdated = _import_boundary(
            self.db, known_from=DEC1, observed_at=DEC6_OBS,
            windows=LATE_WINDOWS, revision_id="bnd-lock-back")
        calendar = schedule.boundary_revision_by_id(
            self.db, backdated["revisionId"])
        self._save_snapshot(
            self._lock_in_snapshot(DEC5,
                                   boundary_revision_id=backdated["revisionId"],
                                   calendar=calendar, week=10), DEC5)
        decision = lock_in.record(
            self.db, league=LEAGUE, roster="7", player="p1", week=10,
            decision_at="2026-12-05T12:30:00+00:00", score_to_beat=20,
            game_ids=["g_dec7"], action="lock",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified",
            now="2026-12-05T12:35:00+00:00")
        self.assertFalse(decision["prospectiveEligible"])
        self.assertFalse(decision["authoritativeProspectiveEligible"])
        self.assertIn("BOUNDARY_REFERENCE_INVALID",
                      decision["prospectiveBlockers"])
        self.assertIn("BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF",
                      decision["prospectiveBlockers"])
        advisories = decision["evidence"]["prospectiveEligibility"]["advisories"]
        self.assertNotIn("BOUNDARY_REVISION_FALLBACK_USED", advisories)
        game_input = decision["gameInputs"][0]
        self.assertIsNone(game_input["boundaryRevisionId"])
        self.assertEqual(game_input["boundaryRevisionRequestedId"],
                         backdated["revisionId"])
        self.assertTrue(game_input["boundaryRevisionRequestedRejected"])
        self.assertFalse(game_input["boundaryRevisionFallbackUsed"])
        self.assertTrue(game_input["boundaryRevisionInvalid"])
        self.assertEqual(game_input["boundaryRevisionRejectionReason"],
                         "BOUNDARY_REVISION_OBSERVED_AFTER_CUTOFF")
        self.assertEqual(game_input["boundaryRevisionSelectionStatus"],
                         "invalid_reference_no_eligible_edition")
        self.assertTrue(decision["odds"]["boundaryRevisionInvalid"])
        self.assertIsNone(decision["odds"]["boundaryRevisionId"])

        _store_schedule(self.db)
        _save_appearances(self.db, [_boundary_row("g_dec7", "2026-12-07", 25)],
                          "2026-12-08T06:00:00+00:00")
        self.db.commit()
        finalized = lock_in.finalize(
            self.db, decision["decisionId"], now=DEC10)
        self.assertEqual(finalized["gradeStatus"], "excluded")
        self.assertFalse(finalized["eligibilityVerified"])
        self.assertFalse(finalized["prospectiveEligible"])
        self.assertTrue(finalized["flags"]["boundaryReferenceInvalid"])
        self.assertIn("boundary_reference_invalid",
                      finalized["weekly"]["reasonCodes"])
        self.assertIn("unverifiable_eligibility",
                      finalized["weekly"]["reasonCodes"])
        self.assertEqual(
            finalized["scheduleVerification"]["boundaryReferenceInvalidGameIds"],
            ["g_dec7"])

    def test_fallback_boundary_advisory_and_idempotent_replay(self):
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        late = _import_boundary(self.db, known_from=DEC6_OBS, windows=LATE_WINDOWS)
        calendar = schedule.boundary_revision_by_id(
            self.db, early["revisionId"])
        self._save_snapshot(
            self._lock_in_snapshot(DEC2,
                                   boundary_revision_id=late["revisionId"],
                                   calendar=calendar, week=9), DEC2)
        decision = lock_in.record(
            self.db, league=LEAGUE, roster="7", player="p1", week=9,
            decision_at="2026-12-02T13:00:00+00:00", score_to_beat=20,
            game_ids=["g_dec7"], action="lock",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified",
            now="2026-12-02T14:00:00+00:00")
        self.assertTrue(decision["prospectiveEligible"])
        self.assertEqual(decision["prospectiveBlockers"], [])
        advisories = decision["evidence"]["prospectiveEligibility"]["advisories"]
        self.assertIn("BOUNDARY_REVISION_FALLBACK_USED", advisories)
        self.assertIn("BOUNDARY_REVISION_NOT_AVAILABLE_AT_CUTOFF", advisories)
        game_input = decision["gameInputs"][0]
        self.assertEqual(game_input["boundaryRevisionId"], early["revisionId"])
        self.assertEqual(game_input["boundaryRevisionRequestedId"],
                         late["revisionId"])
        self.assertTrue(game_input["boundaryRevisionRequestedRejected"])
        self.assertTrue(game_input["boundaryRevisionFallbackUsed"])
        self.assertFalse(game_input["boundaryRevisionInvalid"])
        self.assertTrue(game_input["boundaryRevisionVerified"])
        self.assertEqual(game_input["boundaryRevisionSelectionStatus"],
                         "fallback_eligible")
        self.assertTrue(decision["odds"]["boundaryRevisionFallbackUsed"])
        self.assertEqual(decision["odds"]["boundaryRevisionId"],
                         early["revisionId"])
        self.assertEqual(decision["odds"]["selectedGameIds"], ["g_dec7"])

        replay = lock_in.record(
            self.db, league=LEAGUE, roster="7", player="p1", week=9,
            decision_at="2026-12-02T13:00:00+00:00", score_to_beat=20,
            game_ids=["g_dec7"], action="lock",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified",
            now="2026-12-02T14:05:00+00:00")
        self.assertTrue(replay["idempotentReplay"])
        self.assertEqual(replay["decisionId"], decision["decisionId"])

    def test_lock_in_game_set_follows_calendar_correction_visibility(self):
        early = _import_boundary(self.db, known_from=DEC1, windows=EARLY_WINDOWS)
        late = _import_boundary(self.db, known_from=DEC6_OBS, windows=LATE_WINDOWS)
        early_calendar = schedule.boundary_revision_by_id(
            self.db, early["revisionId"])
        late_calendar = schedule.boundary_revision_by_id(
            self.db, late["revisionId"])
        self._save_snapshot(
            self._lock_in_snapshot(DEC2,
                                   boundary_revision_id=late["revisionId"],
                                   calendar=early_calendar, week=9), DEC2)
        first = lock_in.record(
            self.db, league=LEAGUE, roster="7", player="p1", week=9,
            decision_at="2026-12-02T13:00:00+00:00", score_to_beat=20,
            game_ids=["g_dec7"], action="lock",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified",
            now="2026-12-02T14:00:00+00:00")
        self.assertEqual(first["odds"]["selectedGameIds"], ["g_dec7"])
        self.assertEqual(first["gameInputs"][0]["boundaryRevisionId"],
                         early["revisionId"])
        self.assertTrue(first["gameInputs"][0]["boundaryRevisionFallbackUsed"])

        self._save_snapshot(
            self._lock_in_snapshot(DEC7,
                                   boundary_revision_id=late["revisionId"],
                                   calendar=late_calendar, week=10), DEC7)
        with self.assertRaises(ValueError) as caught:
            lock_in.record(
                self.db, league=LEAGUE, roster="7", player="p1", week=9,
                decision_at="2026-12-07T13:00:00+00:00", score_to_beat=20,
                game_ids=["g_dec7"], action="lock",
                score_source="sleeper_verified",
                eligibility_source="sleeper_verified",
                now="2026-12-07T14:00:00+00:00")
        self.assertIn("does not match decision week", str(caught.exception))
        second = lock_in.record(
            self.db, league=LEAGUE, roster="7", player="p1", week=10,
            decision_at="2026-12-07T13:00:00+00:00", score_to_beat=20,
            game_ids=["g_dec7"], action="lock",
            score_source="sleeper_verified",
            eligibility_source="sleeper_verified",
            now="2026-12-07T14:00:00+00:00")
        self.assertEqual(second["odds"]["selectedGameIds"], ["g_dec7"])
        second_input = second["gameInputs"][0]
        self.assertEqual(second_input["boundaryRevisionId"], late["revisionId"])
        self.assertFalse(second_input["boundaryRevisionRequestedRejected"])
        self.assertFalse(second_input["boundaryRevisionFallbackUsed"])
        self.assertFalse(second_input["boundaryRevisionInvalid"])
        self.assertEqual(second_input["boundaryRevisionSelectionStatus"],
                         "explicit_eligible")

    def test_legacy_snapshot_without_calendar_preserves_lock_in_metadata(self):
        snapshot = {
            "leagueId": LEAGUE, "rosterId": "7", "issuedAt": DEC5,
            "modelVersion": "m1", "scoringVersion": "s1",
            "scoringWeights": {"pts": 1.0}, "scheduleVersion": "sched-1",
            "roster": [{"playerId": "p1"}],
            "forecasts": {"p1": [
                _forecast("g_dec7", 10, day="2026-12-07",
                          tipoff="2026-12-07T18:00:00+00:00", issued=DEC5)]},
        }
        self._save_snapshot(snapshot, DEC5)
        decision = lock_in.record(
            self.db, league=LEAGUE, roster="7", player="p1", week=10,
            decision_at="2026-12-05T12:30:00+00:00", score_to_beat=20,
            game_ids=["g_dec7"], action="lock",
            score_source="user_entered", eligibility_source="user_entered",
            now="2026-12-05T12:35:00+00:00")
        game_input = decision["gameInputs"][0]
        self.assertIsNone(game_input["boundaryRevisionId"])
        self.assertFalse(game_input["boundaryRevisionVerified"])
        self.assertNotIn("BOUNDARY_REFERENCE_INVALID",
                         decision["prospectiveBlockers"])
        self.assertIsNone(decision["odds"]["boundaryRevisionId"])


if __name__ == "__main__":
    unittest.main()
