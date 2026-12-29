"""Regression tests for forecast role inputs."""
from __future__ import annotations

from datetime import date
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from tempfile import gettempdir
from types import SimpleNamespace
from unittest import mock
import copy
import datetime
import datetime as dt
import hashlib
import json
import shutil
import sqlite3
import tempfile
import unittest

import numpy as np

from . import calibration
from . import closing
from . import ml_components as mc
from . import ml_components_a09d as a09d
from . import ml_components_real as mcr
from . import ml_composer_evidence as mce
from . import ml_counts_oof as mco
from . import ml_features as mf
from . import ml_minutes as mm
from . import ml_replay as mr
from . import model
from . import periods
from . import profile_donors
from . import replay_origin
from . import replay_origin as replay
from . import role_events
from . import scoring_line
from . import service
from .context import TeamHistory
from .model import forecast
from .model import make_profile
from .model import scoring_version
from .service import connect
from .service import pack
from .service import unpack
from .test_replay_origin import STANDARD_WEIGHTS
from .test_replay_origin import _refresh_scope
from .test_replay_origin import build_refresh_fixture
from .test_replay_origin import deployable_calibration_payload
from .test_replay_origin import make_row
from .test_replay_origin import run_refresh


# Minutes cap evidence

FIXTURE_PATH = (Path(__file__).resolve().parent / "fixtures" /
                "part2_task1" / "feature_fixture.json")


def make_target(day, game, pid, regulation, overtime=0.0):
    q = float(regulation) / 4.0
    quarters = [q, q, q, float(regulation) - 3.0 * q]
    return {
        "targetSchemaVersion": mm.TARGET_CONTRACT_VERSION,
        "targetType": "verified_regulation_minutes",
        "verificationStatus": "verified_regulation",
        "fallbackReason": None,
        "regulationMinutes": float(regulation),
        "overtimeMinutes": float(overtime),
        "gameMinutes": float(regulation + overtime),
        "wholeGameMinutes": float(regulation + overtime),
        "quarterMinutes": quarters + [float(overtime)],
        "quarterSeconds": [x * 60.0 for x in quarters] + [float(overtime) * 60.0],
        "reconciliationDiff": 0.0,
        "starter": True,
        "reason": None,
        "knownFrom": day,
        "playedVerified": True,
        "outcomeId": mf.outcome_id(day, game, pid),
        "gameId": game,
        "playerId": pid,
        "targetDate": day,
        "status": "played",
    }


def make_outcome(day, game, pid, regulation=28.0, overtime=0.0):
    oid = mf.outcome_id(day, game, pid)
    return {
        "recordType": "outcome", "outcomeVersion": mf.OUTCOME_VERSION,
        "outcomeId": oid, "gameId": game, "playerId": pid,
        "targetDate": day, "league": "fixture-league-primary",
        "season": "2027", "status": "played", "playedVerified": True,
        "positiveMinutes": True, "minutes": float(regulation + overtime),
        "starter": True, "disciplineVerified": True, "boxScore": None,
        "minutesTarget": make_target(day, game, pid, regulation, overtime),
    }


def build_case(template, day, game, pid, *, split="development", seed=777,
               origin_offset=1):
    case = copy.deepcopy(template)
    origin = ((datetime.date.fromisoformat(day) -
               datetime.timedelta(days=origin_offset)).isoformat()
              + "T12:00:00+00:00")
    case.update({
        "origin": origin, "informationCutoff": origin, "knownDateBound": origin,
        "targetDate": day, "gameId": game, "playerId": pid,
        "outcomeId": mf.outcome_id(day, game, pid),
        "caseId": f"{origin}|{day}|{pid}|{game}", "caseWeight": 1.0,
        "seed": int(seed), "split": split,
        "caseKey": {"gameId": game, "playerId": pid, "origin": origin,
                    "targetDate": day,
                    "scoringVersion": case.get("scoringVersion")},
    })
    return case


def _create_legacy_db(path, rows):
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE role_events (player TEXT, effective_date TEXT, "
        "event_type TEXT, known_from TEXT, body BLOB)")
    for player, day, kind, known, body in rows:
        conn.execute("INSERT INTO role_events VALUES (?,?,?,?,?)",
                     (player, day, kind, known, role_events.pack(body)))
    conn.commit()
    conn.close()
    return path


def _create_sidecar_db(path):
    db = service.connect(path)
    db.close()
    return path


def _insert_cap_version(conn, *, game, player, cap, effective_date,
                        end_date="", claimed_known_from, known_from,
                        observed_at, recorded_at="", event_type="minutes_cap",
                        verified=True, provenance="verified_publication",
                        availability_basis="verified_claimed_publication",
                        source="verified_source_vintage", legacy=0,
                        legacy_blank=0, body_overrides=None):
    body = {
        "player": str(player), "type": event_type,
        "effectiveDate": effective_date,
        "knownFrom": claimed_known_from,
        "endDate": end_date or None,
        "gameId": game, "game": game,
        "capMinutes": float(cap), "source": source,
    }
    if body_overrides:
        body.update(body_overrides)
    blob = role_events.pack(body)
    digest = role_events._body_digest(blob)
    revision_id = role_events._revision_identity(
        str(player), effective_date, event_type, claimed_known_from,
        known_from, observed_at or "", digest)
    conn.execute(
        "INSERT INTO role_event_versions "
        "(player,effective_date,event_type,claimed_known_from,known_from,"
        "known_until,observed_at,recorded_at,source,verified,legacy,"
        "legacy_blank,provenance,availability_basis,body_sha256,revision_id,"
        "body) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (str(player), effective_date, event_type, claimed_known_from,
         known_from, None, observed_at or "", recorded_at or "", source,
         1 if verified else 0, int(legacy), int(legacy_blank), provenance,
         availability_basis, digest, revision_id, blob))
    # Maintain C17 half-open revision intervals for this documented key.
    starts = sorted(
        str(row[0]) for row in conn.execute(
            "SELECT known_from FROM role_event_versions "
            "WHERE player=? AND effective_date=? AND event_type=? "
            "AND claimed_known_from=? AND known_from!=''",
            (str(player), effective_date, event_type,
             claimed_known_from)).fetchall())
    for index, start in enumerate(starts):
        until = starts[index + 1] if index + 1 < len(starts) else None
        conn.execute(
            "UPDATE role_event_versions SET known_until=? "
            "WHERE player=? AND effective_date=? AND event_type=? "
            "AND claimed_known_from=? AND known_from=?",
            (until, str(player), effective_date, event_type,
             claimed_known_from, start))
    conn.commit()
    return revision_id, digest


class _MinutesCaseBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        package = mf.load_fixture_package(FIXTURE_PATH)
        dataset = mf.build_fixture_dataset(package, "fixture_primary")
        cases = [case for case in dataset["cases"]
                 if not mm.is_status_override_case(case)]
        by_player = {}
        for case in cases:
            by_player.setdefault(str(case["playerId"]), case)
        templates = [by_player[p] for p in
                     ("900001", "900002", "900003", "900005")]
        high = by_player["900002"]
        training_cases = []
        training_outcomes = {}
        player_regs = {
            "900001": (14.0, 24.0, 34.0, 2.0),
            "900002": (26.0, 34.0, 30.0, 3.0),
            "900003": (12.0, 16.0, 20.0, 0.0),
            "900005": (30.0, 36.0, 32.0, 4.0),
        }
        for index, day in enumerate(("2025-11-01", "2025-11-05", "2025-11-09")):
            for template in templates:
                pid = str(template["playerId"])
                regs = player_regs[pid]
                regulation = regs[index]
                overtime = (regs[3] if index == 1
                            else (2.0 if index == 2 else 0.0))
                game = f"002250{index:03d}{pid[-1]}"
                case = build_case(template, day, game, pid, split="training",
                                  seed=1000 + index * 10 + int(pid[-1]))
                outcome = make_outcome(day, game, pid, regulation, overtime)
                training_cases.append(case)
                training_outcomes[outcome["outcomeId"]] = outcome
        cls.dev_case = build_case(
            high, "2026-01-15", "0022600999", "900002", seed=777)
        cls.dev_outcome = make_outcome(
            "2026-01-15", "0022600999", "900002", 28.0, 3.0)
        cls.fitted = mm.MinutesBoostedCandidate(
            quantiles=mm.DEFAULT_QUANTILES, minimum_rows=1,
            hgb_settings={"max_iter": 20, "max_leaf_nodes": 7,
                          "min_samples_leaf": 3})
        cls.fitted.fit(training_cases, training_outcomes,
                       training_cutoff="2025-11-09")

    def _uncapped(self, case=None, draw_count=64, seed=777):
        return self.fitted.predict_exposure(
            case or self.dev_case, draw_count=draw_count, seed=seed,
            include_period_profiles=False)

    def _cap_body(self, *, game=None, player=None, cap=18.0,
                  effective="2026-01-15", end="2026-01-15",
                  known="2026-01-14T08:00:00+00:00", **extra):
        body = {
            "player": player or self.dev_case["playerId"],
            "type": "minutes_cap",
            "effectiveDate": effective,
            "endDate": end,
            "gameId": game or self.dev_case["gameId"],
            "capMinutes": float(cap),
            "knownFrom": known,
            "note": "synthetic test cap",
        }
        body.update(extra)
        return body


class LegacyCapReproductionTest(_MinutesCaseBase):
    def test_legacy_18_minute_cap_is_not_authoritative_and_draws_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "legacy.sqlite3"
            body = self._cap_body(known="2026-01-14T08:00:00+00:00")
            _create_legacy_db(db, [
                ("900002", "2026-01-15", "minutes_cap",
                 "2026-01-14T08:00:00+00:00", body)])
            before = hashlib.sha256(db.read_bytes()).hexdigest()
            events = mm.load_role_event_cap_events(db)
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertFalse(event["verified"])
            self.assertEqual(event["observedAtRaw"], "")
            self.assertEqual(event["provenanceStatus"],
                             "legacy_unverified_claim")
            self.assertTrue(event["retainedRevision"])
            self.assertFalse(event["authorityEligible"])
            resolved = mm.resolve_cap_for_case(
                self.dev_case, cap_events=events)
            self.assertFalse(resolved["applied"])
            self.assertIsNone(resolved["capMinutes"])
            self.assertFalse(resolved["originKnownFromVerifiedContext"])
            self.assertFalse(resolved["authoritative"])
            self.assertEqual(resolved["authorityStatus"],
                             mm.CAP_AUTHORITY_NOT_APPLIED)
            self.assertEqual(resolved["ignoredEvents"]["unverified_evidence"], 1)
            self.assertTrue(resolved["ignoredEvidence"])
            self.assertEqual(
                resolved["ignoredEvidence"][0]["provenanceStatus"],
                "legacy_unverified_claim")
            self.assertEqual(
                resolved["ignoredEvidence"][0]["revisionId"],
                event["revisionId"])
            uncapped = self._uncapped()
            capped = self.fitted.predict_exposure(
                self.dev_case, draw_count=64, seed=777,
                cap_events=events, include_period_profiles=False)
            prov = capped["provenance"]["documentedCap"]
            self.assertFalse(prov["applied"])
            self.assertFalse(prov["authoritative"])
            self.assertFalse(prov["originKnownFromVerifiedContext"])
            self.assertEqual(prov["authorityStatus"], mm.CAP_AUTHORITY_NOT_APPLIED)
            self.assertIsNone(prov["consumedCapIdentity"])
            self.assertEqual(prov["capAppliedToDraws"], 0)
            self.assertNotIn("documented_cap_applied",
                             "|".join(capped["sourceFlags"]))
            self.assertEqual(mm._exposure_digest(capped),
                             mm._exposure_digest(uncapped))
            self.assertEqual(capped["provenance"]["capAdjustmentStatus"],
                             mm.CAP_AUTHORITY_NOT_APPLIED)
            common = self.fitted.predict(
                self.dev_case, draw_count=64, seed=777,
                cap_events=events)
            self.assertEqual(
                common["minutesDraws"]["provenance"]["documentedCap"]["applied"],
                False)
            self.assertEqual(
                mm.validate_minutes_output(common, self.dev_case,
                                           expected_draw_count=64)["valid"],
                True)
            self.assertEqual(
                hashlib.sha256(db.read_bytes()).hexdigest(), before)


class RetainedVerifiedCapTest(_MinutesCaseBase):
    def test_verified_observed_cap_applies_with_consumed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _create_sidecar_db(Path(tmp) / "verified.sqlite3")
            conn = sqlite3.connect(db)
            try:
                origin = self.dev_case["origin"]
                revision_id, body_sha = _insert_cap_version(
                    conn, game=self.dev_case["gameId"],
                    player=self.dev_case["playerId"], cap=18.0,
                    effective_date="2026-01-15", end_date="2026-01-15",
                    claimed_known_from=origin, known_from=origin,
                    observed_at=origin, recorded_at=origin)
            finally:
                conn.close()
            events = mm.load_role_event_cap_events(db)
            self.assertEqual(len(events), 1)
            self.assertTrue(events[0]["verified"])
            self.assertTrue(events[0]["authorityEligible"])
            self.assertEqual(events[0]["revisionId"], revision_id)
            # Exactly at availableFrom is included.
            exact = mm.resolve_cap_for_case(self.dev_case, cap_events=events)
            self.assertTrue(exact["applied"])
            self.assertTrue(exact["authoritative"])
            self.assertTrue(exact["authoritativeApplied"])
            self.assertTrue(exact["originKnownFromVerifiedContext"])
            self.assertFalse(exact["diagnosticOnly"])
            self.assertEqual(exact["authorityStatus"],
                             mm.CAP_AUTHORITY_AUTHORITATIVE)
            self.assertEqual(exact["revisionId"], revision_id)
            self.assertEqual(exact["bodySha256"], body_sha)
            self.assertEqual(exact["availableFrom"], origin)
            self.assertEqual(exact["observedAt"], origin)
            self.assertEqual(exact["consumedCapIdentity"]["revisionId"],
                             revision_id)
            self.assertEqual(
                exact["consumedCapIdentity"]["capIdentitySha256"],
                exact["capIdentitySha256"])
            # One second before availability is excluded by half-open interval.
            earlier_case = dict(self.dev_case,
                                origin="2026-01-14T11:59:59+00:00",
                                knownDateBound="2026-01-14T11:59:59+00:00")
            before = mm.resolve_cap_for_case(earlier_case, cap_events=events)
            self.assertFalse(before["applied"])
            self.assertFalse(before["originKnownFromVerifiedContext"])
            self.assertEqual(before["ignoredEvents"]["known_after_origin"], 1)
            # Real sampler consumes the cap and logs the same identity.
            capped = self.fitted.predict_exposure(
                self.dev_case, draw_count=64, seed=777,
                cap_events=events, include_period_profiles=False)
            prov = capped["provenance"]["documentedCap"]
            self.assertTrue(prov["applied"])
            self.assertTrue(prov["authoritative"])
            self.assertTrue(prov["originKnownFromVerifiedContext"])
            self.assertEqual(prov["authorityStatus"],
                             mm.CAP_AUTHORITY_AUTHORITATIVE)
            self.assertEqual(prov["capMinutes"], 18.0)
            self.assertLessEqual(max(capped["gameMinutes"]), 18.0 + 1e-9)
            self.assertGreater(max(self._uncapped()["gameMinutes"]), 18.0)
            self.assertEqual(
                prov["consumedCapIdentity"]["revisionId"], revision_id)
            self.assertEqual(
                prov["consumedCapIdentity"]["bodySha256"], body_sha)
            self.assertEqual(capped["provenance"]["capAdjustmentStatus"],
                             mm.CAP_AUTHORITY_AUTHORITATIVE)
            self.assertTrue(capped["provenance"]["authoritativeCapApplied"])
            self.assertEqual(
                sum(1 for flag in capped["sourceFlags"]
                    if flag.endswith("|documented_cap_applied")),
                prov["capAppliedToDraws"])
            common = self.fitted.predict(
                self.dev_case, draw_count=64, seed=777, cap_events=events)
            common_prov = common["minutesDraws"]["provenance"]["documentedCap"]
            self.assertEqual(common_prov["authorityStatus"],
                             mm.CAP_AUTHORITY_AUTHORITATIVE)
            self.assertEqual(
                common_prov["consumedCapIdentity"]["revisionId"], revision_id)
            self.assertEqual(
                mm.validate_minutes_output(common, self.dev_case,
                                           expected_draw_count=64)["valid"],
                True)

    def test_unverified_observation_is_diagnostic_only_not_authoritative(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _create_sidecar_db(Path(tmp) / "observed.sqlite3")
            conn = sqlite3.connect(db)
            try:
                origin = self.dev_case["origin"]
                _insert_cap_version(
                    conn, game=self.dev_case["gameId"],
                    player=self.dev_case["playerId"], cap=18.0,
                    effective_date="2026-01-15", end_date="2026-01-15",
                    claimed_known_from="2026-01-14T08:00:00+00:00",
                    known_from="2026-01-14T08:00:00+00:00",
                    observed_at="2026-01-14T08:00:00+00:00",
                    verified=False, provenance="recorded_observation",
                    availability_basis="max_claimed_publication_and_observed_at")
            finally:
                conn.close()
            events = mm.load_role_event_cap_events(db)
            resolved = mm.resolve_cap_for_case(
                self.dev_case, cap_events=events)
            self.assertFalse(resolved["applied"])
            self.assertFalse(resolved["originKnownFromVerifiedContext"])
            self.assertEqual(resolved["ignoredEvents"]["unverified_evidence"], 1)
            self.assertEqual(
                resolved["unverifiedProvenanceCounts"]["recorded_observation"], 1)
            capped = self.fitted.predict_exposure(
                self.dev_case, draw_count=64, seed=777,
                cap_events=events, include_period_profiles=False)
            self.assertFalse(
                capped["provenance"]["documentedCap"]["applied"])
            self.assertEqual(mm._exposure_digest(capped),
                             mm._exposure_digest(self._uncapped()))

    def test_future_publication_ignored_and_expired_wrong_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _create_sidecar_db(Path(tmp) / "variants.sqlite3")
            conn = sqlite3.connect(db)
            try:
                # Valid verified cap for wrong game and wrong player.
                _insert_cap_version(
                    conn, game="other-game", player="900002", cap=15.0,
                    effective_date="2026-01-15", end_date="2026-01-15",
                    claimed_known_from="2026-01-13T08:00:00+00:00",
                    known_from="2026-01-13T08:00:00+00:00",
                    observed_at="2026-01-13T08:00:00+00:00")
                _insert_cap_version(
                    conn, game="0022600999", player="other-player", cap=16.0,
                    effective_date="2026-01-15", end_date="2026-01-15",
                    claimed_known_from="2026-01-13T08:00:00+00:00",
                    known_from="2026-01-13T08:00:00+00:00",
                    observed_at="2026-01-13T08:00:00+00:00")
                # Expired cap and effective-after-target cap for the case.
                _insert_cap_version(
                    conn, game="0022600999", player="900002", cap=17.0,
                    effective_date="2026-01-10", end_date="2026-01-14",
                    claimed_known_from="2026-01-09T08:00:00+00:00",
                    known_from="2026-01-09T08:00:00+00:00",
                    observed_at="2026-01-09T08:00:00+00:00")
                _insert_cap_version(
                    conn, game="0022600999", player="900002", cap=16.0,
                    effective_date="2026-01-16", end_date="2026-01-17",
                    claimed_known_from="2026-01-13T08:00:00+00:00",
                    known_from="2026-01-13T08:00:00+00:00",
                    observed_at="2026-01-13T08:00:00+00:00")
                # Future verified publication hidden at this origin.
                _insert_cap_version(
                    conn, game="0022600999", player="900002", cap=14.0,
                    effective_date="2026-01-15", end_date="2026-01-15",
                    claimed_known_from="2026-01-15T08:00:00+00:00",
                    known_from="2026-01-15T08:00:00+00:00",
                    observed_at="2026-01-15T08:00:00+00:00")
            finally:
                conn.close()
            events = mm.load_role_event_cap_events(db)
            resolved = mm.resolve_cap_for_case(
                self.dev_case, cap_events=events)
            self.assertFalse(resolved["applied"])
            ignored = resolved["ignoredEvents"]
            self.assertEqual(ignored["wrong_game"], 1)
            self.assertEqual(ignored["wrong_player"], 1)
            self.assertEqual(ignored["cap_expired_before_target"], 1)
            self.assertEqual(ignored["effective_after_target"], 1)
            self.assertEqual(ignored["known_after_origin"], 1)
            self.assertFalse(resolved["originKnownFromVerifiedContext"])
            capped = self.fitted.predict_exposure(
                self.dev_case, draw_count=64, seed=777,
                cap_events=events, include_period_profiles=False)
            self.assertFalse(capped["provenance"]["documentedCap"]["applied"])
            self.assertEqual(mm._exposure_digest(capped),
                             mm._exposure_digest(self._uncapped()))

    def test_later_correction_is_origin_selected_with_revision_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = _create_sidecar_db(Path(tmp) / "correction.sqlite3")
            conn = sqlite3.connect(db)
            try:
                first_rev, first_sha = _insert_cap_version(
                    conn, game="0022600999", player="900002", cap=18.0,
                    effective_date="2026-01-20", end_date="2026-01-20",
                    claimed_known_from="2026-01-13T08:00:00+00:00",
                    known_from="2026-01-13T08:00:00+00:00",
                    observed_at="2026-01-13T08:00:00+00:00")
                corrected_rev, corrected_sha = _insert_cap_version(
                    conn, game="0022600999", player="900002", cap=22.0,
                    effective_date="2026-01-20", end_date="2026-01-25",
                    claimed_known_from="2026-01-13T08:00:00+00:00",
                    known_from="2026-01-20T12:00:00+00:00",
                    observed_at="2026-01-20T12:00:00+00:00")
            finally:
                conn.close()
            events = mm.load_role_event_cap_events(db)
            self.assertEqual(len(events), 2)
            template = copy.deepcopy(self.dev_case)
            template.update(gameId="0022600999", playerId="900002")

            def case_at(origin, target):
                case = copy.deepcopy(template)
                case.update({"origin": origin, "knownDateBound": origin,
                             "targetDate": target,
                             "caseId": f"{origin}|{target}|{case['gameId']}"})
                return case

            before = mm.resolve_cap_for_case(
                case_at("2026-01-19T12:00:00+00:00", "2026-01-20"),
                cap_events=events)
            self.assertTrue(before["applied"])
            self.assertEqual(before["capMinutes"], 18.0)
            self.assertEqual(before["revisionId"], first_rev)
            self.assertEqual(before["bodySha256"], first_sha)
            self.assertTrue(before["originKnownFromVerifiedContext"])
            # One second before correction still selects the earlier version.
            just_before = mm.resolve_cap_for_case(
                case_at("2026-01-20T12:00:00+00:00".replace(
                    "12:00:00", "11:59:59"), "2026-01-20"),
                cap_events=events)
            self.assertEqual(just_before["capMinutes"], 18.0)
            self.assertEqual(just_before["revisionId"], first_rev)
            # At the exact correction boundary the later version is selected.
            at_boundary = mm.resolve_cap_for_case(
                case_at("2026-01-20T12:00:00+00:00", "2026-01-20"),
                cap_events=events)
            self.assertTrue(at_boundary["applied"])
            self.assertEqual(at_boundary["capMinutes"], 22.0)
            self.assertEqual(at_boundary["revisionId"], corrected_rev)
            self.assertEqual(at_boundary["bodySha256"], corrected_sha)
            self.assertEqual(at_boundary["consumedCapIdentity"]["revisionId"],
                             corrected_rev)
            # The earlier correction stays visible at earlier origins.
            self.assertNotEqual(first_rev, corrected_rev)

    def test_blank_and_date_only_legacy_caps_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "legacy_dates.sqlite3"
            blank = self._cap_body(cap=17.0, known="")
            date_only = self._cap_body(cap=16.0, known="2026-01-14")
            _create_legacy_db(db, [
                ("900002", "2026-01-15", "minutes_cap", "", blank),
                ("900002", "2026-01-15", "minutes_cap", "2026-01-14",
                 date_only)])
            before = hashlib.sha256(db.read_bytes()).hexdigest()
            events = mm.load_role_event_cap_events(db)
            by_cap = {event["capMinutes"]: event for event in events}
            self.assertEqual(by_cap[17.0]["provenanceStatus"],
                             "legacy_unknown_time")
            self.assertEqual(by_cap[17.0]["availableFromRaw"], "")
            self.assertEqual(by_cap[16.0]["provenanceStatus"],
                             "legacy_unverified_date_only_claim")
            self.assertEqual(by_cap[16.0]["observedAtRaw"], "")
            self.assertFalse(by_cap[16.0]["authorityEligible"])
            resolved = mm.resolve_cap_for_case(
                self.dev_case, cap_events=events)
            self.assertFalse(resolved["applied"])
            self.assertFalse(resolved["originKnownFromVerifiedContext"])
            ignored = resolved["ignoredEvents"]
            self.assertEqual(ignored["missing_or_unparseable_context"], 1)
            self.assertEqual(ignored["unverified_evidence"], 1)
            self.assertEqual(ignored["date_only_evidence_not_authoritative"], 1)
            capped = self.fitted.predict_exposure(
                self.dev_case, draw_count=64, seed=777,
                cap_events=events, include_period_profiles=False)
            self.assertFalse(capped["provenance"]["documentedCap"]["applied"])
            self.assertEqual(mm._exposure_digest(capped),
                             mm._exposure_digest(self._uncapped()))
            self.assertEqual(hashlib.sha256(db.read_bytes()).hexdigest(), before)


class CallerCapAndProvenanceTest(_MinutesCaseBase):
    def test_bare_caller_cap_is_diagnostic_and_authoritative_mode_rejects(self):
        case = self.dev_case
        key = f"{case['gameId']}:{case['playerId']}"
        resolved = mm.resolve_cap_for_case(case, known_caps={key: 18.0})
        self.assertTrue(resolved["applied"])
        self.assertFalse(resolved["authoritative"])
        self.assertFalse(resolved["authoritativeApplied"])
        self.assertFalse(resolved["originKnownFromVerifiedContext"])
        self.assertTrue(resolved["diagnosticOnly"])
        self.assertEqual(resolved["authorityStatus"],
                         mm.CAP_AUTHORITY_DIAGNOSTIC)
        self.assertEqual(resolved["source"], "caller_supplied_documented_cap")
        self.assertTrue(resolved["consumedCapIdentity"]["capIdentitySha256"])
        diagnostic = self.fitted.predict_exposure(
            case, draw_count=64, seed=777,
            known_caps={key: 18.0}, include_period_profiles=False)
        prov = diagnostic["provenance"]["documentedCap"]
        self.assertTrue(prov["applied"])
        self.assertFalse(prov["authoritative"])
        self.assertTrue(prov["diagnosticOnly"])
        self.assertFalse(prov["originKnownFromVerifiedContext"])
        self.assertEqual(prov["authorityStatus"],
                         mm.CAP_AUTHORITY_DIAGNOSTIC)
        self.assertLessEqual(max(diagnostic["gameMinutes"]), 18.0 + 1e-9)
        self.assertEqual(diagnostic["provenance"]["capAdjustmentStatus"],
                         mm.CAP_AUTHORITY_DIAGNOSTIC)
        self.assertTrue(
            diagnostic["provenance"]["diagnosticOnlyCapAdjustment"])
        # Explicit authoritative mode rejects caller-supplied caps.
        rejected = mm.resolve_cap_for_case(
            case, known_caps={key: 18.0},
            cap_authority_mode="authoritative")
        self.assertFalse(rejected["applied"])
        self.assertEqual(
            rejected["ignoredEvents"]["caller_cap_rejected_in_authoritative_mode"],
            1)
        authoritative = self.fitted.predict_exposure(
            case, draw_count=64, seed=777, known_caps={key: 18.0},
            cap_authority_mode="authoritative",
            include_period_profiles=False)
        self.assertFalse(
            authoritative["provenance"]["documentedCap"]["applied"])
        self.assertEqual(mm._exposure_digest(authoritative),
                         mm._exposure_digest(self._uncapped()))
        # Bare raw cap events are diagnostic in auto mode and rejected in
        # authoritative mode; never verified context.
        raw_event = {
            "gameId": case["gameId"], "playerId": case["playerId"],
            "capMinutes": 18.0, "knownFromRaw": case["origin"],
            "effectiveDate": case["targetDate"], "endDate": case["targetDate"],
            "eventType": "minutes_cap",
        }
        raw_resolved = mm.resolve_cap_for_case(
            case, cap_events=[raw_event])
        self.assertTrue(raw_resolved["applied"])
        self.assertFalse(raw_resolved["originKnownFromVerifiedContext"])
        self.assertEqual(raw_resolved["authorityStatus"],
                         mm.CAP_AUTHORITY_DIAGNOSTIC)
        raw_rejected = mm.resolve_cap_for_case(
            case, cap_events=[raw_event], cap_authority_mode="authoritative")
        self.assertFalse(raw_rejected["applied"])
        self.assertEqual(
            raw_rejected["ignoredEvents"][
                "diagnostic_caller_supplied_rejected"], 1)

    def test_replay_and_serialized_fit_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy_db = Path(tmp) / "legacy.sqlite3"
            body = self._cap_body(known="2026-01-14T08:00:00+00:00")
            _create_legacy_db(legacy_db, [
                ("900002", "2026-01-15", "minutes_cap",
                 "2026-01-14T08:00:00+00:00", body)])
            legacy_events = mm.load_role_event_cap_events(legacy_db)
            verified_db = _create_sidecar_db(Path(tmp) / "verified.sqlite3")
            conn = sqlite3.connect(verified_db)
            try:
                origin = self.dev_case["origin"]
                revision_id, _ = _insert_cap_version(
                    conn, game=self.dev_case["gameId"],
                    player=self.dev_case["playerId"], cap=18.0,
                    effective_date="2026-01-15", end_date="2026-01-15",
                    claimed_known_from=origin, known_from=origin,
                    observed_at=origin, recorded_at=origin)
            finally:
                conn.close()
            verified_events = mm.load_role_event_cap_events(verified_db)
            outcomes = {self.dev_outcome["outcomeId"]: self.dev_outcome}
            legacy_replay = mm.run_minutes_replay(
                self.fitted, [self.dev_case], outcomes,
                evaluation_split="development", draw_count=64,
                cap_events=legacy_events, bootstrap_replicates=5,
                return_case_records=True)
            cap_summary = legacy_replay["capEvidence"]
            self.assertEqual(cap_summary["contractVersion"],
                             mm.CAP_EVIDENCE_CONTRACT_VERSION)
            self.assertEqual(cap_summary["authoritativeAppliedCases"], 0)
            self.assertEqual(cap_summary["diagnosticAppliedCases"], 0)
            self.assertEqual(cap_summary["consumedCapIdentityCount"], 0)
            self.assertIn("legacy_unverified_claim",
                          {item.get("provenanceStatus")
                           for item in cap_summary["ignoredCapEvidence"]})
            self.assertFalse(
                legacy_replay["caseRecords"][0]["documentedCap"]["applied"])
            verified_replay = mm.run_minutes_replay(
                self.fitted, [self.dev_case], outcomes,
                evaluation_split="development", draw_count=64,
                cap_events=verified_events,
                cap_authority_mode="authoritative",
                bootstrap_replicates=5, return_case_records=True)
            verified_summary = verified_replay["capEvidence"]
            self.assertEqual(verified_summary["authoritativeAppliedCases"], 1)
            self.assertEqual(verified_summary["diagnosticAppliedCases"], 0)
            self.assertEqual(verified_summary["consumedCapIdentityCount"], 1)
            identity = verified_summary["consumedCapIdentities"][0]
            self.assertEqual(identity["revisionId"], revision_id)
            self.assertTrue(identity["authoritative"])
            self.assertEqual(
                verified_replay["caseRecords"][0]["documentedCap"][
                    "consumedCapIdentity"]["revisionId"], revision_id)
            # Fit artifact payload records the cap evidence policy.
            payload, arrays = mm.serialize_minutes_head(self.fitted)
            self.assertEqual(payload["capEvidenceContractVersion"],
                             mm.CAP_EVIDENCE_CONTRACT_VERSION)
            self.assertEqual(
                payload["capEvidencePolicy"]["authoritativeRequirement"],
                mm.cap_evidence_policy()["authoritativeRequirement"])
            self.assertTrue(arrays)

    def test_public_cli_replay_uses_authoritative_policy_and_logs_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_dir = root / "dataset"
            cases = [self.dev_case]
            outcomes = {self.dev_outcome["outcomeId"]: self.dev_outcome}
            mf.write_feature_dataset(
                dataset_dir, cases, outcomes,
                manifest={"fixture": "d08-cap-cli"})
            targets_path = root / "targets.json"
            targets_path.write_text(json.dumps({
                "targets": {self.dev_outcome["outcomeId"]:
                            self.dev_outcome["minutesTarget"]}}),
                encoding="utf-8")
            artifact = root / "artifact"
            mm.save_minutes_artifact(artifact, self.fitted)
            legacy_db = Path(tmp) / "legacy.sqlite3"
            body = self._cap_body(known="2026-01-14T08:00:00+00:00")
            _create_legacy_db(legacy_db, [
                ("900002", "2026-01-15", "minutes_cap",
                 "2026-01-14T08:00:00+00:00", body)])
            output_path = root / "replay.json"
            options = SimpleNamespace(
                ml_action="minutes-replay", input=dataset_dir,
                artifact=artifact, minutes_db=legacy_db, db=None,
                targets=targets_path, split="development", draw_count=16,
                bootstrap_replicates=2, scoring="primary",
                skip_comparators=True, skip_appearance_audit=True,
                include_period_profiles=False, include_case_records=True,
                max_cases=None, output=output_path)
            result = mm.cli_command(options)
            self.assertEqual(result["roleEventCapEvents"], 1)
            self.assertEqual(
                result["roleEventCapEvidence"]["authoritativeEligibleCount"],
                0)
            self.assertEqual(
                result["roleEventCapEvidence"]["provenanceCounts"][
                    "legacy_unverified_claim"], 1)
            self.assertEqual(result["capEvidence"]["authoritativeAppliedCases"],
                             0)
            self.assertEqual(result["capEvidence"]["diagnosticAppliedCases"], 0)
            self.assertIn("legacy_unverified_claim",
                          {item.get("provenanceStatus")
                           for item in result["capEvidence"][
                               "ignoredCapEvidence"]})
            self.assertTrue(output_path.exists())
            full_result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                full_result["caseRecords"][0]["documentedCap"]["applied"],
                False)
            self.assertEqual(
                full_result["capEvidencePolicy"]["contractVersion"],
                mm.CAP_EVIDENCE_CONTRACT_VERSION)

    def test_composed_draw_output_propagates_cap_provenance(self):
        package = mf.load_fixture_package(FIXTURE_PATH)
        dataset = mf.build_fixture_dataset(package, "fixture_primary")
        case = next(item for item in dataset["cases"]
                    if not mm.is_status_override_case(item))
        case = build_case(case, "2026-01-15", case["gameId"],
                          case["playerId"], seed=777)
        origin = case["origin"]
        event = {
            "gameId": case["gameId"], "playerId": case["playerId"],
            "capMinutes": 18.0, "knownFromRaw": origin,
            "claimedKnownFromRaw": origin, "availableFromRaw": origin,
            "availableUntilRaw": "", "observedAtRaw": origin,
            "recordedAtRaw": origin, "effectiveDate": case["targetDate"],
            "endDate": case["targetDate"], "eventType": "minutes_cap",
            "revisionId": "role-rev-d08-composed-cap-0001",
            "bodySha256": "a" * 64,
            "provenanceStatus": "verified_publication",
            "evidenceQuality": "verified_publication",
            "availabilityBasis": "verified_claimed_publication",
            "source": "verified_source_vintage",
            "verified": True, "legacy": False, "legacyBlank": False,
            "retainedRevision": True,
            "evidenceOrigin": "retained_role_event_revision",
        }

        class _CappedFixtureMinutesHead:
            source_version = "d08-composed-fixture-minutes-1"

            def expose(self, case, *, draw_count=320, seed=None,
                       feature_context=None, metadata=None, **kwargs):
                return self.candidate.predict_exposure(
                    case, draw_count=int(draw_count), seed=seed,
                    cap_events=[event], cap_authority_mode="authoritative",
                    include_period_profiles=True)

        wrapper = _CappedFixtureMinutesHead()
        wrapper.candidate = self.fitted
        donor_line = {
            "pts": 11, "fgm": 4, "fga": 9, "fg3m": 1, "fg3a": 3,
            "ftm": 2, "fta": 2, "oreb": 1, "dreb": 4, "ast": 3,
            "stl": 1, "blk": 0, "tov": 1, "pf": 2, "tf": 0, "ff": 0,
        }
        donors = mc.donor_pool_from_outcomes([
            {
                "outcomeId": f"{day}|g-donor-{index}|p-donor",
                "targetDate": day, "gameId": f"g-donor-{index}",
                "playerId": "p-donor", "minutes": 28.0,
                "playedVerified": True, "positiveMinutes": True,
                "status": "played", "boxScore": copy.deepcopy(donor_line),
                "starter": True, "disciplineVerified": True,
                "league": "fixture-league-primary",
                "revisionKnownFrom": "2025-12-02T12:00:00+00:00",
            }
            for index, day in enumerate(("2025-11-20", "2025-11-25",
                                         "2025-12-01"))
        ])
        candidate = mc.ComponentsCandidate(
            minutes_head=wrapper,
            shooting_head=mc.FixtureShootingHead(),
            counts_head=mc.FixtureCountsHead(),
            current_simulator_head=mc.FixtureCurrentSimulatorHead(),
            baseline_exposure_provider=mc.FixtureBaselineMinutesHead(),
            donors=donors,
            evidence_kind="fixture_mock",
            training_cutoff="2025-11-09")
        output = candidate.predict(case, draw_count=8, seed=777)
        exposure_prov = output["provenance"]["exposure"]
        cap_prov = exposure_prov.get("documentedCap")
        self.assertIsInstance(cap_prov, dict)
        self.assertTrue(cap_prov["applied"])
        self.assertTrue(cap_prov["authoritative"])
        self.assertEqual(cap_prov["authorityStatus"],
                         mm.CAP_AUTHORITY_AUTHORITATIVE)
        self.assertEqual(
            cap_prov["consumedCapIdentity"]["revisionId"],
            "role-rev-d08-composed-cap-0001")
        self.assertEqual(exposure_prov.get("capAuthorityStatus"),
                         mm.CAP_AUTHORITY_AUTHORITATIVE)
        self.assertLessEqual(max(output["minutesDraws"]), 18.0 + 1e-9)


# Profile donors c18

PLAYER = {"id": "p1", "team": "DEN", "nbaTeamId": "DEN"}
GAME = {"id": "target", "gameId": "target", "week": 10,
        "date": "2026-11-20", "home": "DEN", "away": "LAL",
        "tipoff": "2026-11-20T00:00:00Z"}
WEIGHTS = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 2.0, "blk": 2.0,
           "to": -1.0, "fg3m": 0.5, "oreb": 0.2, "dreb": 0.8}


def add_period_counts(row, *, period=3):
    row["periodCounts"] = {
        stat: [0, 0, 0, 0, 0] for stat in model.PERIOD_COUNTS}
    for stat in model.PERIOD_COUNTS:
        row["periodCounts"][stat][period] = int(row[stat])
    return row


def valid_row(index, *, player="p1", team="DEN", **overrides):
    day = (date(2026, 11, 1) + timedelta(days=index)).isoformat()
    make_keys = (
        "starter", "fga", "fgm", "fg3a", "fg3m", "fta", "ftm", "oreb",
        "dreb", "ast", "stl", "blk", "tov", "pf", "quarter")
    kwargs = {key: overrides[key] for key in make_keys if key in overrides}
    row = make_row(
        day, game=f"g-{player}-{index}", player=player, team=team,
        opponent="LAL", minutes=overrides.pop("minutes", 30.0), **kwargs)
    if "pts" in overrides:
        row["pts"] = overrides["pts"]
    if "status" in overrides:
        row["status"] = overrides["status"]
    return add_period_counts(row)


def rows_for(count=10, **kwargs):
    return [valid_row(index, **kwargs) for index in range(count)]


def assert_draws_canonical(test, result, *, n=32):
    research = result["_research"]
    test.assertTrue(research["lineValidation"]["valid"])
    test.assertTrue(research["lineValidation"]["wholeLineRescoreExact"])
    test.assertTrue(research["flags"]["lineEvidenceComplete"])
    test.assertEqual(research["scoreDraws"], result["_draws"])
    test.assertEqual(len(research["lines"]), n)
    for counted, minutes in zip(research["lines"], research["minutes"]):
        counts = {field: counted[field] for field in model.COUNTS}
        scoring_line.validate_scoring_line(counts, require_complete=True)
        scoring_line.validate_minutes_value(minutes, allow_zero=True)


class ReconciledDonorReproductionTest(unittest.TestCase):
    def test_twelve_mutated_q4_rows_fall_back_without_artificial_quarter_output(self):
        rows = [make_row((date(2026, 11, 1) + timedelta(days=i)).isoformat(),
                         game=f"g{i}", player="p1", team="DEN",
                         opponent="LAL") for i in range(12)]
        for row in rows:
            row["quarter"][3]["attempts"][0] += 10
        for row in rows:
            self.assertEqual(periods.validate_quarter(row),
                             (False, "quarter_shot_totals_mismatch"))
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertIsNotNone(profile)
        self.assertEqual(profile["quarterGames"], 0)
        self.assertEqual(profile["quarterMinutes"], 0)
        self.assertNotIn("rates", profile)
        self.assertNotIn("quarterRows", profile)
        self.assertNotIn("countParameters", profile)
        self.assertEqual(len(profile["rows"]), 12)
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["rawRows"], 12)
        self.assertEqual(coverage["eligibleRows"], 12)
        self.assertEqual(coverage["excludedRows"], 0)
        self.assertEqual(coverage["excludedReasons"], {})
        self.assertEqual(coverage["quarter"]["eligibleGames"], 0)
        self.assertEqual(coverage["quarter"]["reconciledQuarterGames"], 0)
        self.assertEqual(coverage["quarter"]["reconciledQuarterMinutes"], 0)
        self.assertEqual(coverage["quarter"]["rejectedRows"], 12)
        self.assertEqual(coverage["quarter"]["rejectedReasons"],
                         {"quarter:quarter_shot_totals_mismatch": 12})
        self.assertFalse(coverage["closing"]["available"])
        self.assertTrue(coverage["hasInvalidDonors"])
        self.assertTrue(profile["profileIdentity"]["bindsRevisionsAndAvailability"])
        identity = profile["profileIdentity"]["sourceDigest"]

        normal = forecast(PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=7)
        self.assertEqual(normal["forecastBasis"], "assumes_playing")
        self.assertEqual(normal["sample"]["games"], 12)
        self.assertEqual(normal["sample"]["quarterGames"], 0)
        self.assertEqual(normal["sample"]["fourthQuarterMinutes"], 0)
        self.assertIn("GAME_TOTALS_FALLBACK", normal["reasonCodes"])
        self.assertNotIn("QUARTER_FEATURES", normal["reasonCodes"])
        self.assertIn("donorCoverage", normal)
        self.assertEqual(normal["donorCoverage"]["quarter"]["rejectedRows"], 12)
        self.assertEqual(normal["verifiedQuarterCountGames"], {})
        self.assertIsNotNone(normal["projectedFpts"]["p50"])

        # Removing the unreconciled quarter entirely produces the same
        # deterministic full-game distribution (no artificial quarter draws).
        stripped = [{key: value for key, value in row.items()
                     if key != "quarter"} for row in rows]
        stripped_profile = make_profile(stripped, "DEN", date(2026, 11, 20))
        self.assertEqual(stripped_profile["quarterGames"], 0)
        self.assertEqual(stripped_profile["donorCoverage"]["quarter"]["rejectedRows"], 0)
        self.assertEqual(len(stripped_profile["rows"]), 12)
        stripped_result = forecast(
            PLAYER, GAME, stripped, WEIGHTS, None, n=64, seed=7)
        self.assertEqual(normal["_draws"], stripped_result["_draws"])
        self.assertEqual(normal["projectedFpts"], stripped_result["projectedFpts"])
        self.assertNotIn("donorCoverage", stripped_result)

        researched = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=7,
            research_export=True)
        self.assertEqual(researched["_draws"], normal["_draws"])
        assert_draws_canonical(self, researched, n=64)
        self.assertEqual(profile["profileIdentity"]["sourceDigest"], identity)

    def test_valid_quarter_rows_unaffected_by_invalid_quarter_neighbors(self):
        valid = rows_for(12)
        dirty = []
        for index in range(2):
            row = valid_row(12 + index, minutes=27.0)
            row["quarter"][3]["attempts"][0] += 10
            dirty.append(row)
        clean_profile = make_profile(valid, "DEN", date(2026, 11, 20))
        mixed_profile = make_profile(valid + dirty, "DEN", date(2026, 11, 20))
        self.assertIsNotNone(clean_profile)
        self.assertIsNotNone(mixed_profile)
        self.assertEqual(mixed_profile["quarterGames"], 12)
        self.assertEqual(mixed_profile["quarterRows"], clean_profile["quarterRows"])
        np.testing.assert_allclose(
            mixed_profile["rates"], clean_profile["rates"])
        np.testing.assert_allclose(
            mixed_profile["conversion"], clean_profile["conversion"])
        np.testing.assert_allclose(
            mixed_profile["quarterWeights"], clean_profile["quarterWeights"])
        self.assertEqual(mixed_profile["quarterMinutes"],
                         clean_profile["quarterMinutes"])
        coverage = mixed_profile["donorCoverage"]
        self.assertEqual(coverage["eligibleRows"], 14)
        self.assertEqual(coverage["excludedRows"], 0)
        self.assertEqual(coverage["quarter"]["eligibleGames"], 12)
        self.assertEqual(coverage["quarter"]["rejectedRows"], 2)
        self.assertEqual(coverage["quarter"]["rejectedReasons"],
                         {"quarter:quarter_shot_totals_mismatch": 2})
        # No period-count rows are present in this fixture, so the default
        # quarter score distribution is unchanged for the same seed.
        clean = forecast(PLAYER, GAME, valid, WEIGHTS, None, n=64, seed=11)
        mixed = forecast(PLAYER, GAME, valid + dirty, WEIGHTS, None,
                         n=64, seed=11)
        self.assertEqual(clean["_draws"], mixed["_draws"])
        self.assertEqual(clean["projectedFpts"], mixed["projectedFpts"])
        self.assertEqual(clean["sample"]["quarterGames"], 12)
        self.assertEqual(mixed["sample"]["quarterGames"], 12)
        self.assertNotIn("donorCoverage", clean)
        self.assertIn("donorCoverage", mixed)

    def test_period_stat_failure_is_independent_and_supported_in_forecast(self):
        rows = rows_for(10)
        rows[0]["periodCounts"]["ast"] = [0, 0, rows[0]["ast"] + 1, 0, 0]
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["periodCounts"]["statSupport"]["ast"], 9)
        self.assertEqual(coverage["periodCounts"]["statSupport"]["dreb"], 10)
        self.assertEqual(coverage["periodCounts"]["statSupport"]["oreb"], 10)
        self.assertEqual(
            coverage["periodCounts"]["statRejectedReasons"]["ast"],
            {"period_count_total_mismatch": 1})
        self.assertEqual(coverage["periodCounts"]["rejectedStatRows"], 1)
        self.assertEqual(profile["countGames"]["ast"], 9)
        self.assertEqual(profile["countGames"]["dreb"], 10)
        self.assertEqual(profile["countGames"]["oreb"], 10)
        calibration_value = {"boxScoreCountStats": ["ast", "dreb"]}
        first = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=19,
            calibration=calibration_value, research_export=True)
        second = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=64, seed=19,
            calibration=calibration_value)
        self.assertEqual(first["_draws"], second["_draws"])
        self.assertEqual(first["verifiedQuarterCountGames"]["ast"], 9)
        self.assertEqual(first["verifiedQuarterCountGames"]["dreb"], 10)
        self.assertEqual(first["quarterModeledStats"], ["ast", "dreb"])
        assert_draws_canonical(self, first, n=64)


class DonorValidationEdgeCaseTest(unittest.TestCase):
    def test_exposure_and_shape_rejections(self):
        # Wrong minutes/exposure sum.
        rows = rows_for(10)
        rows[0]["quarter"][0]["seconds"] += 60
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["quarterGames"], 9)
        self.assertEqual(
            profile["donorCoverage"]["quarter"]["rejectedReasons"],
            {"quarter:quarter_exposure_mismatch": 1})
        self.assertEqual(
            profile["donorCoverage"]["periodCounts"]["statSupport"]["ast"], 9)
        self.assertEqual(
            profile["donorCoverage"]["periodCounts"]["statRejectedReasons"]["ast"],
            {"invalid_quarter_exposure:quarter_exposure_mismatch": 1})

        # Individual regulation quarter > 12 minutes while aggregate matches.
        rows = rows_for(10)
        rows[0]["quarter"][0]["seconds"] += 300
        rows[0]["quarter"][1]["seconds"] -= 300
        self.assertEqual(periods.validate_quarter(rows[0]), (True, None))
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["quarterGames"], 9)
        self.assertEqual(
            profile["donorCoverage"]["quarter"]["rejectedReasons"],
            {"quarter:period_exceeds_cap": 1})

        # Malformed quarter shape and malformed count vector are independent.
        rows = rows_for(10)
        rows[0]["quarter"] = rows[0]["quarter"][:4]
        rows[1]["periodCounts"]["ast"] = [0, 0, 1]
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["quarter"]["eligibleGames"], 9)
        self.assertIn("quarter:invalid_quarter_shape",
                      coverage["quarter"]["rejectedReasons"])
        self.assertEqual(coverage["periodCounts"]["statSupport"]["ast"], 8)
        self.assertEqual(coverage["periodCounts"]["statSupport"]["dreb"], 9)
        self.assertEqual(
            coverage["periodCounts"]["statRejectedReasons"]["ast"].get(
                "invalid_period_count_shape"), 1)

        # Overtime-only appearance (zero regulation exposure) remains a valid
        # reconciled quarter donor, as do sub-2-second box/exposure rounding
        # differences within the existing periods tolerance.
        overtime_only = valid_row(0, minutes=1.0)
        overtime_only["quarter"] = [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 60.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        overtime_only["quarter"][4]["attempts"] = [
            overtime_only["fga"] - overtime_only["fg3a"],
            overtime_only["fg3a"], overtime_only["fta"]]
        overtime_only["quarter"][4]["makes"] = [
            overtime_only["fgm"] - overtime_only["fg3m"],
            overtime_only["fg3m"], overtime_only["ftm"]]
        add_period_counts(overtime_only, period=4)
        rounded = valid_row(1, minutes=30.0166667)
        rounded["quarter"] = [
            {"seconds": 450.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        rounded["quarter"][3]["attempts"] = [
            rounded["fga"] - rounded["fg3a"], rounded["fg3a"], rounded["fta"]]
        rounded["quarter"][3]["makes"] = [
            rounded["fgm"] - rounded["fg3m"], rounded["fg3m"], rounded["ftm"]]
        add_period_counts(rounded)
        special_rows = [overtime_only, rounded] + [
            valid_row(index) for index in range(2, 10)]
        special_profile = make_profile(special_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(special_profile["quarterGames"], 10)
        self.assertEqual(
            special_profile["donorCoverage"]["quarter"]["overtimeGames"], 1)
        self.assertEqual(
            special_profile["donorCoverage"]["quarter"]["rejectedRows"], 0)
        self.assertEqual(
            special_profile["donorCoverage"]["periodCounts"]["statSupport"]["ast"], 10)
        special_result = forecast(
            PLAYER, GAME, special_rows, WEIGHTS, None, n=32, seed=31,
            research_export=True)
        assert_draws_canonical(self, special_result, n=32)

    def test_positive_count_without_exposure_and_other_invalid_vectors(self):
        rows = []
        for index in range(10):
            row = valid_row(index, minutes=24.0)
            row.update(fga=8, fgm=3, fg3a=2, fg3m=1, fta=2, ftm=1,
                       pts=2 * (3 - 1) + 3 * 1 + 1)
            row["quarter"] = [
                {"seconds": 720.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                for _ in range(4)] + [
                {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
            row["quarter"][0]["seconds"] = 0.0
            row["quarter"][3]["seconds"] = 0.0
            row["quarter"][1]["attempts"] = [row["fga"] - row["fg3a"],
                                             row["fg3a"], row["fta"]]
            row["quarter"][1]["makes"] = [row["fgm"] - row["fg3m"],
                                          row["fg3m"], row["ftm"]]
            row["periodCounts"] = {
                stat: [0, int(row[stat]), 0, 0, 0]
                for stat in model.PERIOD_COUNTS}
            row["periodCounts"]["stl"] = [1, 0, 0, 0, 0]
            rows.append(row)
        for row in rows:
            self.assertEqual(periods.validate_quarter(row), (True, None))
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]
        self.assertEqual(coverage["periodCounts"]["statSupport"]["stl"], 0)
        self.assertEqual(
            coverage["periodCounts"]["statRejectedReasons"]["stl"],
            {"period_count_without_exposure": 10})
        for stat in ("oreb", "dreb", "ast", "blk", "tov"):
            self.assertEqual(coverage["periodCounts"]["statSupport"][stat], 10)
        self.assertNotIn("stl", profile.get("countParameters", {}))
        self.assertNotIn("stl", profile.get("countGames", {}))
        result = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=32, seed=5,
            calibration={"boxScoreCountStats": ["stl"]}, research_export=True)
        self.assertEqual(result["quarterModeledStats"], [])
        assert_draws_canonical(self, result, n=32)

        # Non-mapping periodCounts marks only count support unavailable, not
        # the valid full-game box or quarter donor.
        rows2 = rows_for(10)
        rows2[0]["periodCounts"] = ["bad"]
        profile2 = make_profile(rows2, "DEN", date(2026, 11, 20))
        self.assertEqual(profile2["quarterGames"], 10)
        self.assertEqual(profile2["donorCoverage"]["periodCounts"]["statSupport"]["ast"], 9)
        self.assertEqual(
            profile2["donorCoverage"]["periodCounts"]["statRejectedReasons"]["ast"],
            {"invalid_period_counts_shape": 1})
        self.assertEqual(profile2["rows"][0]["periodCounts"], ["bad"])

    def test_malformed_box_rows_are_excluded_with_explicit_coverage(self):
        cases = [
            ("makes_exceed_attempts",
             lambda row: row.update(
                 fgm=20, pts=2 * (20 - row["fg3m"]) + 3 * row["fg3m"] + row["ftm"]),
             "invalid_box_score:makes_exceed_attempts"),
            ("points_identity_failed",
             lambda row: row.update(pts=row["pts"] + 5),
             "invalid_box_score:points_identity_failed"),
            ("missing_score_fields",
             lambda row: row.pop("tov", None),
             "missing_score_fields"),
            ("negative_count",
             lambda row: row.update(ast=-1),
             "invalid_box_score:invalid_count:ast"),
        ]
        for name, mutate, reason in cases:
            with self.subTest(case=name):
                rows = rows_for(10)
                mutate(rows[0])
                profile = make_profile(rows, "DEN", date(2026, 11, 20))
                self.assertEqual(profile["donorCoverage"]["eligibleRows"], 9)
                self.assertEqual(profile["donorCoverage"]["excludedRows"], 1)
                self.assertEqual(
                    profile["donorCoverage"]["excludedReasons"], {reason: 1})
                self.assertEqual(profile["quarterGames"], 9)
                result = forecast(PLAYER, GAME, rows, WEIGHTS, None, n=32, seed=3)
                self.assertEqual(result["forecastBasis"], "assumes_playing")
                self.assertIn("donorCoverage", result)

                all_bad = rows_for(10)
                for row in all_bad:
                    mutate(row)
                self.assertIsNone(make_profile(all_bad, "DEN", date(2026, 11, 20)))
                unavailable = forecast(
                    PLAYER, GAME, all_bad, WEIGHTS, None, n=16, seed=3,
                    research_export=True)
                self.assertEqual(unavailable["forecastBasis"], "unavailable")
                self.assertIsNone(unavailable["projectedFpts"])
                if name == "missing_score_fields":
                    self.assertIn("MISSING_REQUIRED_COUNT_EVIDENCE",
                                  unavailable["reasonCodes"])
                    self.assertEqual(
                        unavailable["donorCoverage"]["missingScoreFields"], ["tov"])
                self.assertIn("donorCoverage", unavailable)
                self.assertEqual(unavailable["_research"]["forecastBasis"], "unavailable")

    def test_valid_rare_zero_low_minute_zero_counts_overtime_and_dnp(self):
        # Valid rare zero counts remain supported and modelable.
        rows = []
        for index in range(10):
            row = valid_row(index, blk=0, stl=0)
            rows.append(row)
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["donorCoverage"]["periodCounts"]["statSupport"]["blk"], 10)
        self.assertEqual(profile["donorCoverage"]["periodCounts"]["statSupport"]["stl"], 10)
        self.assertEqual(profile["countGames"]["blk"], 10)
        self.assertEqual(profile["countGames"]["stl"], 10)
        result = forecast(
            PLAYER, GAME, rows, {"blk": 1.0, "stl": 1.0}, None, n=64, seed=13,
            calibration={"boxScoreCountStats": ["blk", "stl"]},
            research_export=True)
        self.assertEqual(result["quarterModeledStats"], ["blk", "stl"])
        assert_draws_canonical(self, result, n=64)
        for line in result["_research"]["lines"]:
            self.assertGreaterEqual(line["blk"], 0)
            self.assertGreaterEqual(line["stl"], 0)

        # Valid low-minute game with valid zero counts stays a donor.
        low = valid_row(0, minutes=0.5, fga=0, fgm=0, fg3a=0, fg3m=0,
                        fta=0, ftm=0, oreb=0, dreb=0, ast=0, stl=0, blk=0,
                        tov=0, pts=0)
        low["quarter"] = [
            {"seconds": 7.5, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        low["periodCounts"] = {
            stat: [0, 0, 0, 0, 0] for stat in model.PERIOD_COUNTS}
        low_rows = [low] + rows_for(9)
        low_profile = make_profile(low_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(low_profile["quarterGames"], 10)
        self.assertEqual(low_profile["donorCoverage"]["excludedRows"], 0)
        self.assertEqual(low_profile["donorCoverage"]["periodCounts"]["statSupport"]["blk"], 10)
        low_result = forecast(
            PLAYER, GAME, low_rows, WEIGHTS, None, n=32, seed=17,
            research_export=True)
        assert_draws_canonical(self, low_result, n=32)

        # Valid zero-count game remains eligible instead of being dropped.
        zero_rows = rows_for(10)
        zero = zero_rows[0]
        zero.update(fga=0, fgm=0, fg3a=0, fg3m=0, fta=0, ftm=0, oreb=0,
                    dreb=0, ast=0, stl=0, blk=0, tov=0, pts=0, min=10.0)
        zero["quarter"] = [
            {"seconds": 150.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for _ in range(4)] + [
            {"seconds": 0.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
        add_period_counts(zero)
        zero_profile = make_profile(zero_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(zero_profile["quarterGames"], 10)
        self.assertEqual(zero_profile["donorCoverage"]["eligibleRows"], 10)
        self.assertEqual(zero_profile["donorCoverage"]["quarter"]["totalMinutes"], 280.0)

        # Multi-OT aggregate overtime exposure compatible with total minutes.
        overtime_rows = []
        for index in range(10):
            row = valid_row(index, minutes=58.0)
            row["quarter"] = [
                {"seconds": 720.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
                for _ in range(4)] + [
                {"seconds": 600.0, "attempts": [0, 0, 0], "makes": [0, 0, 0]}]
            row["quarter"][3]["attempts"] = [
                row["fga"] - row["fg3a"], row["fg3a"], row["fta"]]
            row["quarter"][3]["makes"] = [
                row["fgm"] - row["fg3m"], row["fg3m"], row["ftm"]]
            add_period_counts(row)
            overtime_rows.append(row)
        ot_profile = make_profile(overtime_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(ot_profile["quarterGames"], 10)
        self.assertEqual(
            ot_profile["donorCoverage"]["quarter"]["overtimeGames"], 10)
        self.assertEqual(
            ot_profile["donorCoverage"]["quarter"]["reconciledQuarterMinutes"], 580.0)
        self.assertEqual(ot_profile["donorCoverage"]["quarter"]["overtimeMinutes"], 100.0)
        ot_result = forecast(
            PLAYER, GAME, overtime_rows, WEIGHTS, None, n=32, seed=23,
            research_export=True)
        assert_draws_canonical(self, ot_result, n=32)
        self.assertLessEqual(max(ot_result["_research"]["minutes"]), 60.0)

        # Positive-minute contradictory DNP is excluded from every donor group.
        dnp_rows = rows_for(10)
        dnp_rows[0]["status"] = "DNP - Coach's Decision"
        profile = make_profile(dnp_rows, "DEN", date(2026, 11, 20))
        self.assertEqual(profile["donorCoverage"]["eligibleRows"], 9)
        self.assertEqual(profile["donorCoverage"]["excludedRows"], 1)
        self.assertEqual(
            profile["donorCoverage"]["excludedReasons"],
            {"contradictory_nonappearance": 1})
        self.assertEqual(profile["quarterGames"], 9)
        self.assertNotIn(dnp_rows[0], profile["rows"])
        single = valid_row(0)
        single["status"] = "DNP"
        self.assertIsNone(make_profile([single], "DEN", date(2026, 11, 20)))
        unavailable = forecast(PLAYER, GAME, [single], WEIGHTS, None, n=8)
        self.assertEqual(unavailable["forecastBasis"], "unavailable")
        self.assertIn("contradictory_nonappearance",
                      unavailable["donorCoverage"]["excludedReasons"])

    def test_closing_availability_and_rejection_coverage(self):
        rows = rows_for(10)
        for index, row in enumerate(rows):
            close = index % 2 == 0
            row["closing"] = {
                "version": closing.CLOSING_VERSION,
                "featureVersion": closing.CLOSING_FEATURE_VERSION,
                "reconciled": True, "close": close, "overtime": False,
                "minutes": 4.0 if close else 1.0,
                "fga": 2 if close else 0, "fta": 1 if close else 0,
                "pts": 4 if close else 0,
                "branch": "close" if close else "lopsided",
            }
        profile = make_profile(rows, "DEN", date(2026, 11, 20))
        coverage = profile["donorCoverage"]["closing"]
        self.assertTrue(coverage["available"])
        self.assertEqual(coverage["usableGames"], 10)
        self.assertEqual(coverage["rejectedRows"], 0)
        self.assertEqual(coverage["closeGames"], 5)
        self.assertEqual(coverage["lopsidedGames"], 5)
        self.assertTrue(profile["closingModel"]["available"])
        rows[0]["closing"]["minutes"] = 99.0
        invalid = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertEqual(invalid["quarterGames"], 10)
        self.assertEqual(invalid["donorCoverage"]["closing"]["usableGames"], 9)
        self.assertEqual(invalid["donorCoverage"]["closing"]["rejectedRows"], 1)
        self.assertEqual(
            invalid["donorCoverage"]["closing"]["rejectedReasons"],
            {"closing:closing_minutes_exceed_q4": 1})
        self.assertEqual(invalid["donorCoverage"]["quarter"]["rejectedRows"], 0)
        result = forecast(
            PLAYER, GAME, rows, WEIGHTS, None, n=32, seed=29,
            closing_probability=0.5, research_export=True)
        assert_draws_canonical(self, result, n=32)
        for row in rows:
            row["closing"]["minutes"] = 99.0
        none_profile = make_profile(rows, "DEN", date(2026, 11, 20))
        self.assertNotIn("closingModel", none_profile)
        self.assertFalse(none_profile["donorCoverage"]["closing"]["available"])
        self.assertEqual(none_profile["donorCoverage"]["closing"]["rejectedRows"], 10)


class OriginReplayAndCalibrationTest(unittest.TestCase):
    def test_historical_revisions_recovered_quarter_and_profile_cache_identity(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "origin-profile.db")
            try:
                rows = []
                for index in range(12):
                    day = (date(2026, 11, 1) + timedelta(days=index * 2)).isoformat()
                    rows.append(make_row(day, game=f"g{index}", player="p1",
                                         team="DEN", opponent="LAL"))
                old = [{key: value for key, value in row.items()
                        if key not in {"quarter", "periodCounts"}}
                       for row in rows]
                service._save_appearances(
                    db, old, "2026-11-10T12:00:00+00:00")
                service._save_appearances(
                    db, rows, "2026-11-25T12:00:00+00:00")
                db.commit()
                index = replay_origin.EvidenceIndex(db)
                target = date(2026, 12, 5)
                game = {"id": "target", "gameId": "target", "week": 10,
                        "date": target.isoformat(), "home": "DEN",
                        "away": "LAL", "tipoff": target.isoformat() + "T00:00:00Z"}
                common = dict(
                    player_id="p1", game=game, team="DEN", opponent="LAL",
                    player=PLAYER, target_date=target, n=64, seed=7,
                    include_role=False, include_closing=False,
                    include_context=False, include_calibration=False)
                cache = {}
                early_evidence = index.evidence(
                    "2026-11-20T12:00:00+00:00", target_date=target.isoformat(),
                    scoring_weights=WEIGHTS, include_team=False,
                    include_role_events=False, include_injuries=False,
                    calibration_mode="none")
                early_internal = {}
                early = replay_origin.production_forecast(
                    early_evidence, profile_cache=cache,
                    internal=early_internal, **common)
                self.assertEqual(early["forecastBasis"], "assumes_playing")
                self.assertEqual(early["sample"]["quarterGames"], 0)
                self.assertIn("GAME_TOTALS_FALLBACK", early["reasonCodes"])
                early_profile = early_internal["profile"]
                self.assertEqual(
                    early_profile["donorCoverage"]["quarter"]["eligibleGames"], 0)
                self.assertTrue(
                    early_profile["donorCoverage"]["quarter"]["missingRows"])
                self.assertEqual(len(cache), 1)

                late_evidence = index.evidence(
                    "2026-12-01T12:00:00+00:00", target_date=target.isoformat(),
                    scoring_weights=WEIGHTS, include_team=False,
                    include_role_events=False, include_injuries=False,
                    calibration_mode="none")
                late_internal = {}
                late = replay_origin.production_forecast(
                    late_evidence, profile_cache=cache,
                    internal=late_internal, **common)
                self.assertEqual(late["forecastBasis"], "assumes_playing")
                self.assertEqual(late["sample"]["quarterGames"], 12)
                self.assertIn("QUARTER_FEATURES", late["reasonCodes"])
                late_profile = late_internal["profile"]
                self.assertEqual(
                    late_profile["donorCoverage"]["quarter"]["eligibleGames"], 12)
                self.assertNotEqual(
                    early_profile["profileIdentity"]["sourceDigest"],
                    late_profile["profileIdentity"]["sourceDigest"])
                self.assertNotEqual(early["_draws"], late["_draws"])
                # The same cache cannot alias the two validated source vintages.
                self.assertEqual(len(cache), 2)
                repeated_internal = {}
                repeated = replay_origin.production_forecast(
                    late_evidence, profile_cache=cache,
                    internal=repeated_internal, **common)
                self.assertEqual(repeated["_draws"], late["_draws"])
                self.assertEqual(len(cache), 2)
                self.assertIs(repeated_internal["profile"],
                              late_profile)
            finally:
                db.close()

        # Availability fields alone bind a different profile identity even
        # with identical source bodies.
        body = rows_for(8)
        first = make_profile(body, "DEN", date(2026, 11, 20))
        second_rows = copy.deepcopy(body)
        second_rows[0]["_known_from"] = "2026-11-02T12:00:00+00:00"
        second = make_profile(second_rows, "DEN", date(2026, 11, 20))
        self.assertNotEqual(
            first["profileIdentity"]["sourceDigest"],
            second["profileIdentity"]["sourceDigest"])
        self.assertTrue(first["profileIdentity"]["bindsRevisionsAndAvailability"])

    def test_released_calibration_replay_uses_same_validated_donor_filter(self):
        rows = []
        for index in range(18):
            day = (date(2026, 10, 1) + timedelta(days=index * 2)).isoformat()
            row = make_row(day, game=f"g{index}", player="p0",
                           team="DEN", opponent="LAL")
            add_period_counts(row)
            row["quarter"][3]["attempts"][0] += 10
            rows.append(row)
        stripped = [{key: value for key, value in row.items()
                     if key not in {"quarter", "periodCounts"}}
                    for row in rows]
        team_rows = []
        for row in rows:
            for team, opponent in (("DEN", "LAL"), ("LAL", "DEN")):
                team_rows.append({
                    "game": row["game"], "date": row["date"], "team": team,
                    "opponent": opponent, "pace": 100.0,
                    "off_rating": 114.0, "def_rating": 108.0,
                    "opp_tov_per100": 14.0, "opp_misses_per100": 45.0,
                    "opp_fta_per100": 20.0,
                })
        team_history = TeamHistory(team_rows)
        kwargs = dict(
            max_cases=4, origin="2026-11-20T12:00:00+00:00",
            production=False, point_in_time=True)
        mutated_cases = calibration.replay_cases(
            {"p0": rows}, team_history, WEIGHTS, "2026-11-18", **kwargs)
        stripped_cases = calibration.replay_cases(
            {"p0": stripped}, team_history, WEIGHTS, "2026-11-18", **kwargs)
        self.assertTrue(mutated_cases)
        self.assertEqual([case.day for case in mutated_cases],
                         [case.day for case in stripped_cases])
        for left, right in zip(mutated_cases, stripped_cases):
            np.testing.assert_allclose(left.base, right.base)
            np.testing.assert_allclose(left.empirical, right.empirical)
            self.assertEqual(left.count_trials, right.count_trials)
        # A malformed target outcome row is also excluded by the same filter.
        malformed = dict(rows[17])
        malformed.pop("tov")
        malformed["game"] = "bad-target"
        malformed["date"] = "2026-11-06"
        with_target = calibration.replay_cases(
            {"p0": rows + [malformed]}, team_history, WEIGHTS,
            "2026-11-18", **kwargs)
        self.assertEqual([case.day for case in with_target],
                         [case.day for case in stripped_cases])
        self.assertFalse(any(case.game == "bad-target" for case in with_target))


class RefreshIntegrationTest(unittest.TestCase):
    def test_normal_refresh_snapshot_rejects_mutated_quarters_with_fallback(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "refresh-profile.db")
            try:
                fixture = build_refresh_fixture(db)
                for game, player, body in list(db.execute(
                        "SELECT game,player,body FROM appearances")):
                    row = unpack(body)
                    row["quarter"][3]["attempts"][0] += 10
                    db.execute(
                        "UPDATE appearances SET body=? WHERE game=? AND player=?",
                        (pack(row), game, player))
                for game, player, known_from, known_until, body in list(db.execute(
                        "SELECT game,player,known_from,known_until,body "
                        "FROM appearance_revisions")):
                    row = unpack(body)
                    row["quarter"][3]["attempts"][0] += 10
                    db.execute(
                        "UPDATE appearance_revisions SET body=? "
                        "WHERE game=? AND player=? AND known_from=?",
                        (pack(row), game, player, known_from))
                db.commit()
                # D01b: a refresh fit is installed in serving/cache keys only
                # when its D01a release disposition is deployable for the
                # current model/scoring/scope.  Use the shared approved
                # contract payload so this test still exercises the normal
                # refresh-fit path while mutated quarters fall back.
                fitted = deployable_calibration_payload(
                    fixture["coverage"], scope=_refresh_scope(),
                    fit_information_cutoff=fixture["issued"])
                fit_mock = mock.Mock(return_value=fitted)
                run_refresh(db, fixture, fit_mock)
                self.assertEqual(fit_mock.call_count, 1)
                snapshot_row = db.execute(
                    "SELECT body FROM snapshots WHERE league='L' AND roster='7' "
                    "AND issued=?", (fixture["issued"],)).fetchone()
                self.assertIsNotNone(snapshot_row)
                snapshot = unpack(snapshot_row[0])
                forecasts = snapshot["forecasts"]["12345"]
                self.assertTrue(forecasts)
                future = [item for item in forecasts
                          if item.get("gameId") == "0022600902"]
                self.assertTrue(future)
                card = future[0]
                self.assertEqual(card["forecastBasis"], "assumes_playing")
                self.assertIn("GAME_TOTALS_FALLBACK", card["reasonCodes"])
                self.assertEqual(card["sample"]["quarterGames"], 0)
                self.assertIn("donorCoverage", card)
                self.assertEqual(card["donorCoverage"]["eligibleRows"], 16)
                self.assertEqual(card["donorCoverage"]["quarter"]["eligibleGames"], 0)
                self.assertEqual(card["donorCoverage"]["quarter"]["rejectedRows"], 16)
                self.assertEqual(
                    card["donorCoverage"]["quarter"]["rejectedReasons"],
                    {"quarter:quarter_shot_totals_mismatch": 16})
                self.assertEqual(snapshot["validation"]["source"],
                                 "refresh_fit_at_origin")
            finally:
                db.close()


# Donor source authority

WORKSPACE_TMP = Path(gettempdir())


@lru_cache(maxsize=1)
def _fixture():
    return mco.build_synthetic_fold_fixture(players_per_date=1)


def _oids():
    return sorted(_fixture()["outcomes"])


def _default_known(oid):
    target = dt.date.fromisoformat(str(oid)[:10])
    return (target + dt.timedelta(days=1)).isoformat() + "T12:00:00+00:00"


def _clean_outcome(oid, *, known=None, scoring_version=None,
                   model_version=None, league=None, season=None):
    base = copy.deepcopy(_fixture()["outcomes"][oid])
    base.pop("gradingFinal", None)
    base["source"] = "appearance_revisions_as_of_fit_cutoff"
    known = known if known is not None else (
        base.get("revisionKnownFrom") or _default_known(oid))
    base["revisionKnownFrom"] = known
    base["revisionAvailableAt"] = known
    base["revisionId"] = "appearance_revisions:" + mce.canonical_sha256(
        {"oid": oid, "known": known})
    base["revisionProvenance"] = {
        "source": "appearance_revisions",
        "revisionId": base["revisionId"],
        "bodySha256": mce.canonical_sha256(base.get("boxScore") or {}),
        "knownFrom": known,
        "availableAt": known,
        "authoritative": True,
        "diagnosticOnly": False,
    }
    base["authoritative"] = True
    base["diagnosticOnly"] = False
    base["notRealEvidence"] = False
    base["syntheticOnly"] = False
    base["league"] = league or mr.PRIMARY_LEAGUE["leagueId"]
    base["season"] = season if season is not None else mf.season_for_date(
        str(oid)[:10])
    if scoring_version is not None:
        base["scoringVersion"] = scoring_version
    if model_version is not None:
        base["modelVersion"] = model_version
    return base


def _row_from_outcome(outcome, *, known_from=None, extra=None):
    row = {
        "player": outcome.get("playerId"),
        "game": outcome.get("gameId"),
        "date": str(outcome.get("targetDate") or "")[:10],
        "team": outcome.get("team") or "1610612738",
        "opponent": outcome.get("opponent") or "1610612747",
        "status": "played" if outcome.get("playedVerified", True) else "dnp",
        "min": outcome.get("minutes"),
        "starter": outcome.get("starter"),
        "known_from": known_from or outcome.get("revisionKnownFrom"),
    }
    row.update(copy.deepcopy(outcome.get("boxScore") or {}))
    if "disciplineVerified" in outcome:
        row["disciplineVerified"] = bool(outcome["disciplineVerified"])
    if extra:
        row.update(copy.deepcopy(extra))
    return row


def _store_from_outcomes(outcomes):
    return mf.OutcomeRevisionStore({
        "rows": [_row_from_outcome(outcome) for outcome in outcomes.values()]})


def _retained_store_from_rows(testcase, rows):
    """Build an independently retained SQLite revision source.

    The unpinned in-memory row store is a caller mapping and therefore only
    diagnostic under C25/D02.  Positive donor-authority fixtures must use a
    retained appearance source whose rows carry explicit known-from times.
    The temporary database is closed and removed through testcase cleanup.
    """
    tmp_dir = Path(tempfile.mkdtemp(
        prefix="d23-retained-",
        dir=WORKSPACE_TMP if WORKSPACE_TMP.exists() else None))
    testcase.addCleanup(shutil.rmtree, tmp_dir, True)
    conn = sqlite3.connect(tmp_dir / "revisions.sqlite3")
    testcase.addCleanup(conn.close)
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
    return mf.OutcomeRevisionStore(conn)


def _retained_store_from_outcomes(testcase, outcomes):
    return _retained_store_from_rows(
        testcase, [_row_from_outcome(outcome) for outcome in outcomes.values()])


def _resolve(store, oid, cutoff, *, league=None, season=None):
    day, game, player = str(oid).split("|", 2)
    result = store.resolve_as_of(
        game, player, day, cutoff,
        league=league or mr.PRIMARY_LEAGUE["leagueId"],
        season=season if season is not None else mf.season_for_date(day),
        require_authoritative=True)
    if result.get("status") != "resolved":
        raise AssertionError(
            f"store failed to resolve {oid} at {cutoff}: "
            f"{result.get('status')}")
    return result["outcome"]


def _resolve_many(store, oids, cutoff, *, league=None, season=None):
    return {
        str(oid): _resolve(store, oid, cutoff, league=league, season=season)
        for oid in oids}


class _RetainedStoreVerifier:
    """Reviewable synthetic verifier bounded to retained store revisions."""

    def __init__(self, store, *, allowed_revision_ids=None, reject=False,
                 method="synthetic_independent_retained_store_check"):
        self.store = store
        self.revisions = {
            str(rev["revisionId"]): rev for rev in store.all_revisions()}
        self.allowed = (set(str(item) for item in allowed_revision_ids)
                        if allowed_revision_ids is not None
                        else set(self.revisions))
        self.reject = bool(reject)
        self.method = method
        self.calls = []

    def __call__(self, request):
        self.calls.append(request)
        if self.reject:
            return {"verified": False, "method": self.method,
                    "reason": "synthetic_retained_store_rejected"}
        resolved = request.get("resolvedEntries") or {}
        records = []
        for oid, rec in sorted(resolved.items()):
            rid = str(rec.get("revisionId") or "")
            rev = self.revisions.get(rid)
            if rev is None or rid not in self.allowed:
                return {"verified": False, "method": self.method,
                        "reason": "revision_not_in_retained_store"}
            if str(rec.get("revisionHash") or "") != str(
                    rev.get("bodySha256") or ""):
                return {"verified": False, "method": self.method,
                        "reason": "retained_body_hash_mismatch"}
            records.append({
                "outcomeId": str(oid),
                "revisionId": rid,
                "revisionHash": str(rec.get("revisionHash")),
                "revisionKnownFrom": rec.get("revisionKnownFrom"),
                "gameId": rec.get("gameId"),
                "playerId": rec.get("playerId"),
                "targetDate": rec.get("targetDate"),
            })
        if not records:
            return {"verified": False, "method": self.method,
                    "reason": "no_resolved_entries"}
        record_oids = {item["outcomeId"] for item in records}
        record_revs = {item["revisionId"] for item in records}
        for entry in request.get("entries") or ():
            if not isinstance(entry, dict):
                continue
            oid = str(entry.get("outcomeId") or "")
            rid = str(entry.get("revisionId") or "")
            if oid and oid not in record_oids:
                return {"verified": False, "method": self.method,
                        "reason": "entry_missing_in_resolved"}
            if rid and rid not in record_revs:
                return {"verified": False, "method": self.method,
                        "reason": "entry_revision_mismatch"}
        return {
            "verified": True,
            "independentVerified": True,
            "method": self.method,
            "sourceDigest": request.get("sourceDigest"),
            "verifiedRevisionIds": sorted(self.allowed),
            "entries": records,
        }


class _PreverifiedRetainedSource:
    """D02-style retained source carrying an external verification disposition."""

    def __init__(self, store, *, revision_ids):
        self._store = store
        self.source_verification = {
            "contractVersion":
                mce.DONOR_SOURCE_VERIFICATION_CONTRACT_VERSION,
            "verified": True,
            "externalVerified": True,
            "method": "synthetic_d02_external_retention_check",
            "sourceDigest": store.digest,
            "verifiedRevisionIds": sorted(str(item) for item in revision_ids),
        }

    def __getattr__(self, name):
        return getattr(self._store, name)


def _mock_block(training_sets, *, cutoff="2025-12-20T23:59:59+00:00",
                max_inputs=None, synthetic=False, block_id="d23_probe"):
    heads = {}
    identities = {}
    head_cutoffs = {}
    for kind in ("minutes", "shooting", "counts"):
        training_ids = list(training_sets.get(kind, []))
        max_input = (max_inputs or {}).get(kind) or cutoff
        fit_manifest = {
            "trainingOutcomeIds": training_ids,
            "fitInformationCutoff": cutoff,
            "maxInputAvailability": max_input,
            "modelVersion": f"{kind}-model-1",
            "syntheticOnly": bool(synthetic),
            "evidenceKind": ("synthetic_fixture" if synthetic else "real"),
        }
        heads[kind] = SimpleNamespace(
            fit_manifest=fit_manifest,
            candidateVersion=f"{kind}-model-1",
            source_version=f"{kind}-source-1",
            synthetic_only=bool(synthetic),
            not_real_evidence=bool(synthetic))
        identities[kind] = {
            "trainingCutoff": cutoff,
            "maxInputAvailability": max_input,
            "fitManifestSha256": mce.canonical_sha256(fit_manifest),
            "canonicalArtifactManifestSha256": "a" * 64,
            "evidenceKind": ("synthetic_fixture" if synthetic else "real"),
            "syntheticOnly": bool(synthetic),
            "fitManifestAuthoritative": not synthetic,
            "modelVersion": f"{kind}-model-1",
        }
        head_cutoffs[kind] = cutoff
    block_definition = {
        "blockId": block_id,
        "fold": 1,
        "validationStart": "2026-01-01",
        "validationEnd": "2026-01-28",
    }
    block_entry = {
        "available": True,
        "blockId": block_id,
        "fold": 1,
        "syntheticOnly": bool(synthetic),
        "evidenceKind": "synthetic_fixture" if synthetic else "real",
        "maxHeadCutoff": cutoff,
        "headCutoffs": head_cutoffs,
        "heads": heads,
        "identities": identities,
        "fitManifestSha256s": {
            kind: identities[kind]["fitManifestSha256"]
            for kind in ("minutes", "shooting", "counts")},
    }
    return block_entry, block_definition


def _manifest(resolved, *, cutoff, fit_ids, eval_ids=(), embed_outcomes=False,
              model_version="d23-model-1", weights=None):
    first = next(iter(resolved.values()))
    return mce.build_donor_evidence_manifest(
        resolved,
        fit_information_cutoff=cutoff,
        scoring_weights=dict(weights or mr.PRIMARY_WEIGHTS),
        membership={"fitOutcomeIds": list(fit_ids),
                    "evaluationOutcomeIds": list(eval_ids)},
        scope={"leagueId": mr.PRIMARY_LEAGUE["leagueId"],
               "season": first["season"]},
        model_version=model_version,
        embed_outcomes=embed_outcomes)


def _rehash(manifest):
    manifest["manifestSha256"] = mce.canonical_sha256({
        key: value for key, value in manifest.items()
        if key != "manifestSha256"})
    return manifest


class DonorSourceAuthorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oids = _oids()
        cls.first = cls.oids[0]
        cls.second = cls.oids[1]
        cls.weights = dict(mr.PRIMARY_WEIGHTS)
        cls.league = mr.PRIMARY_LEAGUE["leagueId"]
        cls.cutoff = "2025-12-20T23:59:59+00:00"

    def _clean_pair(self):
        return {
            self.first: _clean_outcome(self.first),
            self.second: _clean_outcome(self.second),
        }

    def _block(self, training_sets=None, **kwargs):
        sets = training_sets or {
            kind: [self.first, self.second]
            for kind in ("minutes", "shooting", "counts")}
        return _mock_block(sets, cutoff=self.cutoff, **kwargs)

    # ------------------------------------------------------------------
    # 1. Existing embedded/compact manifest fixtures & caller-only head path.
    def test_embedded_compact_manifest_and_caller_head_intersection_diagnostic_only(self):
        clean = self._clean_pair()
        block_entry, block_def = self._block()
        embedded = _manifest(
            {oid: _clean_outcome(oid) for oid in (self.first, self.second)},
            cutoff=self.cutoff, fit_ids=[self.first, self.second],
            eval_ids=["2099-01-01|GX|PX"], embed_outcomes=True,
            model_version="d23-model-1", weights=self.weights)
        strict = mce.validate_donor_manifest(
            embedded, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=["2099-01-01|GX|PX"],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            require_authoritative=True)
        self.assertFalse(strict["valid"])
        self.assertFalse(strict["authoritative"])
        self.assertTrue(strict["diagnosticOnly"])
        self.assertFalse(strict["independentSourceVerified"])
        self.assertIn("missing_independent_donor_source", strict["errors"])
        self.assertTrue(all(
            item.get("authoritative") is False
            and item.get("diagnosticOnly") is True
            for item in strict["outcomes"].values()))
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.build_fold_donor_pool(
                clean, block_entry=block_entry, block_definition=block_def,
                scoring_weights=self.weights, require_authoritative=True,
                donor_manifest=embedded,
                expected_model_version="d23-model-1")
        self.assertIn("missing_independent_donor_source",
                      ctx.exception.code)
        # Explicit diagnostic comparison remains readable.
        diagnostic = mce.validate_donor_manifest(
            embedded, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=["2099-01-01|GX|PX"],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            require_authoritative=False)
        self.assertTrue(diagnostic["valid"])
        self.assertFalse(diagnostic["authoritative"])
        self.assertTrue(diagnostic["diagnosticOnly"])
        self.assertFalse(diagnostic["independentSourceVerified"])
        self.assertTrue(all(
            item.get("authoritative") is False
            and item.get("diagnosticOnly") is True
            for item in diagnostic["outcomes"].values()))
        diag_pool, diag_identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=False,
            donor_manifest=embedded,
            expected_model_version="d23-model-1")
        self.assertGreater(len(diag_pool), 0)
        self.assertFalse(diag_identity["authoritative"])
        self.assertTrue(diag_identity["diagnosticOnly"])
        self.assertFalse(diag_identity["independentSourceVerified"])
        self.assertTrue(all(
            donor.get("diagnosticOnly") is True
            and donor.get("authoritative") is False
            and donor.get("sourceVerified") is not True
            for donor in diag_pool))
        # Compact manifest + compatible caller raw outcomes map:
        compact = _manifest(
            {oid: _clean_outcome(oid) for oid in (self.first, self.second)},
            cutoff=self.cutoff, fit_ids=[self.first, self.second],
            eval_ids=["2099-01-01|GX|PX"], embed_outcomes=False,
            model_version="d23-model-1", weights=self.weights)
        compact_validation = mce.validate_donor_manifest(
            compact, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=["2099-01-01|GX|PX"],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            outcomes=clean, require_authoritative=True)
        self.assertFalse(compact_validation["valid"])
        self.assertFalse(compact_validation["authoritative"])
        self.assertIn("missing_independent_donor_source",
                      compact_validation["errors"])
        self.assertFalse(compact_validation["independentSourceVerified"])
        self.assertFalse(any(
            item.get("authoritative") is True
            for item in compact_validation["outcomes"].values()))
        # Caller-only head-training intersection without retained source.
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True)
        self.assertEqual(len(pool), 0)
        self.assertFalse(identity["available"])
        self.assertFalse(identity["authoritative"])
        self.assertEqual(identity["donorCount"], 0)
        self.assertFalse(identity["independentSourceVerified"])
        self.assertFalse(identity["sourceVerification"]["verified"])
        self.assertIn("missing_independent_donor_source",
                      identity["blockers"])
        report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            cutoff=self.cutoff, report=report), [])
        self.assertFalse(report["authoritative"])
        self.assertIn("missing_independent_donor_source", report["blockers"])
        direct = mcr.donor_pool_from_training_outcomes(
            clean, scoring_weights=self.weights,
            require_authoritative=True, cutoff=self.cutoff)
        self.assertEqual(len(direct), 0)
        self.assertFalse(direct.authoritative)
        self.assertEqual(direct.identity["sourceType"],
                         "unverified_outcomes_diagnostic_only")
        # Diagnostic raw comparisons still work.
        diag_raw = mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=False)
        self.assertGreater(len(diag_raw), 0)

    # ------------------------------------------------------------------
    # 2. Independently resolved earlier revisions and late corrections.
    def test_independently_resolved_earlier_revision_and_late_correction(self):
        clean = self._clean_pair()
        day = str(self.first)[:10]
        game = clean[self.first]["gameId"]
        player = clean[self.first]["playerId"]
        early_row = _row_from_outcome(clean[self.first])
        late_row = copy.deepcopy(early_row)
        late_row.update({
            "fgm": int(early_row["fgm"]) + 2,
            "fga": int(early_row["fga"]) + 2,
            "pts": int(early_row["pts"]) + 4,
            "known_from": "2025-12-28T12:00:00+00:00",
        })
        second_row = _row_from_outcome(clean[self.second])
        store = _retained_store_from_rows(
            self, [early_row, late_row, second_row])
        resolved = _resolve_many(
            store, [self.first, self.second], self.cutoff, league=self.league)
        early_id = resolved[self.first]["revisionId"]
        self.assertTrue(str(early_id).startswith("appearances:"))
        late_revision = [
            rev for rev in store.all_revisions()
            if rev["key"] == (day, game, player)
            and rev["availability"]["availableAt"]
            == "2025-12-28T12:00:00+00:00"]
        self.assertEqual(len(late_revision), 1)
        verifier = _RetainedStoreVerifier(
            store, allowed_revision_ids=[
                resolved[self.first]["revisionId"],
                resolved[self.second]["revisionId"]])
        current_map = {
            self.first: _clean_outcome(
                self.first, known="2025-12-28T12:00:00+00:00"),
            self.second: _clean_outcome(self.second),
        }
        current_map[self.first]["boxScore"].update({
            "fgm": late_row["fgm"], "fga": late_row["fga"],
            "pts": late_row["pts"]})
        block_entry, block_def = self._block()
        # Head-training intersection strict path resolves earlier revision.
        pool, identity = a09d.build_fold_donor_pool(
            current_map, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(pool), 2)
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity["independentSourceVerified"])
        self.assertTrue(identity["sourceVerification"]["verified"])
        self.assertEqual(identity["sourceVerification"]["method"],
                         verifier.method)
        by_oid = {item["outcomeId"]: item for item in pool}
        donor = by_oid[self.first]
        self.assertEqual(donor["line"]["pts"], early_row["pts"])
        self.assertNotEqual(donor["line"]["pts"], late_row["pts"])
        self.assertEqual(donor["revisionId"], early_id)
        self.assertEqual(donor["revisionKnownFrom"],
                         early_row["known_from"])
        self.assertEqual(donor["resolutionSource"],
                         "frozen_outcome_revision_store_as_of_cutoff")
        self.assertTrue(donor["sourceVerified"])
        self.assertTrue(donor["laterCorrectionExcluded"])
        self.assertTrue(donor.get("sourceObservationId"))
        for entry in identity["ledger"]:
            self.assertTrue(entry["sourceVerified"])
            self.assertTrue(entry["sourceObservationId"])
            self.assertNotIn("line", entry)
        self.assertEqual(by_oid[self.second]["revisionId"],
                         resolved[self.second]["revisionId"])
        # Compact independent manifest resolves the same earlier revision.
        manifest = _manifest(
            resolved, cutoff=self.cutoff,
            fit_ids=[self.first, self.second], embed_outcomes=False,
            model_version="d23-model-1", weights=self.weights)
        validation = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1",
            evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertTrue(validation["valid"], validation["errors"])
        self.assertTrue(validation["authoritative"])
        self.assertTrue(validation["independentSourceVerified"])
        self.assertEqual(validation["outcomes"][self.first]["revisionId"],
                         early_id)
        pool_m, id_m = a09d.build_fold_donor_pool(
            current_map, block_entry=block_entry,
            block_definition=block_def, scoring_weights=self.weights,
            require_authoritative=True, donor_manifest=manifest,
            revision_store=store, source_verifier=verifier,
            expected_model_version="d23-model-1")
        self.assertEqual(len(pool_m), 2)
        self.assertTrue(id_m["authoritative"])
        self.assertTrue(id_m["independentSourceVerified"])
        self.assertEqual(
            {entry["revisionId"] for entry in id_m["ledger"]},
            {resolved[self.first]["revisionId"],
             resolved[self.second]["revisionId"]})
        self.assertNotIn(late_revision[0]["revisionId"],
                         str([entry["revisionId"]
                              for entry in id_m["ledger"]]))

    # ------------------------------------------------------------------
    # 3. Self-copy, changed body, source identity and canonical ID checks.
    def test_self_copy_changed_body_source_identity_and_canonical_id_rejected(self):
        clean = {self.first: _clean_outcome(self.first)}
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_many(
            store, [self.first], self.cutoff, league=self.league)
        oid = self.first
        manifest = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            embed_outcomes=False, model_version="d23-model-1",
            weights=self.weights)
        ok = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertTrue(ok["valid"], ok["errors"])
        self.assertTrue(ok["authoritative"])
        # Wrong expected league/season scope fails closed.
        wrong_scope = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            expected_scope={"leagueId": "other-league", "season": "1999"},
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(wrong_scope["valid"])
        self.assertFalse(wrong_scope["authoritative"])
        self.assertIn("scope_leagueId_mismatch", wrong_scope["errors"])
        self.assertIn("scope_season_mismatch", wrong_scope["errors"])
        self.assertTrue(
            any(item.startswith("scope_") for item in wrong_scope["errors"]))
        # Self-copy with embedded outcomes and no retained source is rejected.
        embedded = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            embed_outcomes=True, model_version="d23-model-1",
            weights=self.weights)
        self_copy = mce.validate_donor_manifest(
            embedded, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            require_authoritative=True)
        self.assertFalse(self_copy["valid"])
        self.assertFalse(self_copy["authoritative"])
        self.assertIn("missing_independent_donor_source",
                      self_copy["errors"])
        # Embedded body changed after manifest creation (even rehashed).
        changed = copy.deepcopy(embedded)
        changed["ledger"][0]["outcome"]["boxScore"]["pts"] = 99
        changed["ledger"][0]["outcome"]["boxScore"]["fgm"] = 30
        _rehash(changed)
        v_changed = mce.validate_donor_manifest(
            changed, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_changed["valid"])
        self.assertFalse(v_changed["authoritative"])
        self.assertIn("donor_raw_body_mismatch", "|".join(v_changed["errors"]))
        # Even if the ledger line hash is rewritten to the changed body.
        changed_hashed = copy.deepcopy(changed)
        changed_hashed["ledger"][0]["lineSha256"] = mce.canonical_sha256(
            changed_hashed["ledger"][0]["outcome"]["boxScore"])
        _rehash(changed_hashed)
        v_changed2 = mce.validate_donor_manifest(
            changed_hashed, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_changed2["valid"])
        self.assertIn("donor_raw_body_mismatch", "|".join(v_changed2["errors"]))
        # Changed caller raw outcomes map is ignored in strict mode: the
        # retained revision body governs.
        altered_raw = _clean_outcome(oid)
        altered_raw["boxScore"]["pts"] = 99
        altered_raw["boxScore"]["fgm"] = 30
        resolved_ok = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            outcomes={oid: altered_raw}, retained_source=store,
            source_verifier=verifier, require_authoritative=True)
        self.assertTrue(resolved_ok["valid"], resolved_ok["errors"])
        self.assertEqual(resolved_ok["outcomes"][oid]["boxScore"]["pts"],
                         resolved[oid]["boxScore"]["pts"])
        # Source identity mismatches.
        wrong_source = copy.deepcopy(manifest)
        wrong_source["ledger"][0]["revisionSource"] = "wrong_source_table"
        _rehash(wrong_source)
        v_source = mce.validate_donor_manifest(
            wrong_source, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_source["valid"])
        self.assertIn("donor_source_identity_mismatch:",
                      "|".join(v_source["errors"]))
        self.assertTrue(manifest["ledger"][0].get("sourceObservationId"))
        wrong_obs = copy.deepcopy(manifest)
        wrong_obs["ledger"][0]["sourceObservationId"] = "wrong-observation"
        _rehash(wrong_obs)
        v_obs = mce.validate_donor_manifest(
            wrong_obs, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_obs["valid"])
        self.assertIn("donor_source_identity_mismatch:",
                      "|".join(v_obs["errors"]))
        # Non-canonical / mismatched outcome ID.
        wrong_oid = copy.deepcopy(manifest)
        wrong_oid["ledger"][0]["outcomeId"] = (
            str(oid).split("|")[0] + "|OTHERGAME|" + str(oid).split("|")[2])
        wrong_oid["donorOutcomeIds"] = [wrong_oid["ledger"][0]["outcomeId"]]
        wrong_oid["membership"]["fitOutcomeIds"] = [
            wrong_oid["ledger"][0]["outcomeId"]]
        _rehash(wrong_oid)
        v_oid = mce.validate_donor_manifest(
            wrong_oid, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_oid["valid"])
        self.assertTrue(
            any("canonical_outcome_id" in item or
                "outcome_identity" in item for item in v_oid["errors"]),
            v_oid["errors"])

    # ------------------------------------------------------------------
    # 4. Correct donor/time ties and exact cutoff boundaries.
    def test_correct_donor_time_ties_and_exact_cutoff_boundaries(self):
        oid = self.first
        at_cutoff = _clean_outcome(oid, known=self.cutoff)
        store = _retained_store_from_outcomes(self, {oid: at_cutoff})
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_many(store, [oid], self.cutoff, league=self.league)
        manifest = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            model_version="d23-model-1", weights=self.weights)
        validation = mce.validate_donor_manifest(
            manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertTrue(validation["valid"], validation["errors"])
        self.assertTrue(validation["authoritative"])
        pool = mc.donor_pool_from_outcomes(
            {oid: at_cutoff}, scoring_weights=self.weights,
            require_authoritative=True, revision_store=store,
            source_verifier=verifier, cutoff=self.cutoff)
        self.assertEqual(len(pool), 1)
        donor = pool[0]
        self.assertEqual(donor["revisionKnownFrom"], self.cutoff)
        self.assertFalse(mc.donor_available(
            donor, {"origin": self.cutoff, "targetDate": "2026-01-02"},
            require_authoritative=True))
        self.assertTrue(mc.donor_available(
            donor,
            {"origin": "2025-12-21T00:00:00.000001+00:00",
             "targetDate": "2026-01-02"},
            require_authoritative=True))
        # A donor observed after the cutoff is unavailable at that cutoff.
        after = copy.deepcopy(at_cutoff)
        after["revisionKnownFrom"] = "2025-12-21T00:00:00+00:00"
        after_store = _retained_store_from_outcomes(self, {oid: after})
        after_resolve = after_store.resolve_as_of(
            "0022600000", "900000", str(oid)[:10], self.cutoff,
            league=self.league, season=mf.season_for_date(str(oid)[:10]),
            require_authoritative=True)
        self.assertNotEqual(after_resolve["status"], "resolved")
        self.assertEqual(mc.donor_pool_from_outcomes(
            {oid: after}, scoring_weights=self.weights,
            require_authoritative=True, revision_store=after_store,
            source_verifier=_RetainedStoreVerifier(after_store),
            cutoff=self.cutoff), [])
        # Deterministic tie at the same observation instant: the ledger must
        # bind the selected retained revision, not the other tied row.
        clean = _clean_outcome(oid)
        row_a = _row_from_outcome(
            clean, known_from="2025-10-28T12:00:00+00:00")
        row_b = copy.deepcopy(row_a)
        row_b.update({
            "fgm": int(row_a["fgm"]) + 1,
            "fga": int(row_a["fga"]) + 1,
            "pts": int(row_a["pts"]) + 2,
        })
        tie_store = _retained_store_from_rows(self, [row_a, row_b])
        tie_verifier = _RetainedStoreVerifier(tie_store)
        selected = _resolve(
            tie_store, oid, self.cutoff, league=self.league)
        tied = [rev for rev in tie_store.all_revisions()
                if rev["key"] == tuple(str(oid).split("|", 2))]
        self.assertEqual(len(tied), 2)
        other = next(rev for rev in tied
                     if rev["revisionId"] != selected["revisionId"])
        tie_manifest = _manifest(
            {oid: selected}, cutoff=self.cutoff, fit_ids=[oid],
            model_version="d23-model-1", weights=self.weights)
        tie_ok = mce.validate_donor_manifest(
            tie_manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=tie_store, source_verifier=tie_verifier,
            require_authoritative=True)
        self.assertTrue(tie_ok["valid"], tie_ok["errors"])
        tampered_tie = copy.deepcopy(tie_manifest)
        tampered_tie["ledger"][0]["revisionId"] = other["revisionId"]
        tampered_tie["ledger"][0]["revisionHash"] = other["bodySha256"]
        _rehash(tampered_tie)
        v_tie = mce.validate_donor_manifest(
            tampered_tie, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=tie_store, source_verifier=tie_verifier,
            require_authoritative=True)
        self.assertFalse(v_tie["valid"])
        self.assertTrue(any("revision_id_mismatch" in item or
                            "revision_hash_mismatch" in item
                            for item in v_tie["errors"]),
                        v_tie["errors"])

    # ------------------------------------------------------------------
    # 5. Verifier rejection/error/no reviewable binding/preverified source.
    def test_verifier_dispositions_and_preverified_retained_source(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        store = _retained_store_from_outcomes(self, clean)
        resolved = _resolve_many(
            store, [oid], self.cutoff, league=self.league)
        manifest = _manifest(
            resolved, cutoff=self.cutoff, fit_ids=[oid],
            model_version="d23-model-1", weights=self.weights)
        revision_ids = [resolved[oid]["revisionId"]]

        def _validate(verifier=None, source=store):
            return mce.validate_donor_manifest(
                manifest, expected_scoring_weights=self.weights,
                expected_model_version="d23-model-1",
                evaluation_outcome_ids=[],
                evaluated_origins=["2026-01-01T00:00:00+00:00"],
                retained_source=source, source_verifier=verifier,
                require_authoritative=True)

        rejected = _validate(_RetainedStoreVerifier(store, reject=True))
        self.assertFalse(rejected["valid"])
        self.assertIn("donor_source_verifier_rejected",
                      rejected["errors"])
        no_binding = _validate(lambda request: {"verified": True})
        self.assertFalse(no_binding["valid"])
        self.assertTrue(any(
            "not_reviewable" in item or "method_invalid" in item
            for item in no_binding["errors"]), no_binding["errors"])
        self_method = _validate(lambda request: {
            "verified": True,
            "method": "self_comparison",
            "sourceDigest": request.get("sourceDigest"),
            "verifiedRevisionIds": revision_ids})
        self.assertFalse(self_method["valid"])
        self.assertIn("donor_source_verification_method_invalid",
                      self_method["errors"])

        def _raise(request):
            raise RuntimeError("verifier unavailable")

        errored = _validate(_raise)
        self.assertFalse(errored["valid"])
        self.assertIn("donor_source_verifier_error:RuntimeError",
                      errored["errors"])
        wrong_hash = _validate(lambda request: {
            "verified": True,
            "method": "synthetic_reviewable_check",
            "sourceDigest": request.get("sourceDigest"),
            "verifiedRevisionIds": revision_ids,
            "entries": [{
                "outcomeId": oid,
                "revisionId": revision_ids[0],
                "revisionHash": "0" * 64,
            }],
        })
        self.assertFalse(wrong_hash["valid"])
        self.assertIn("donor_source_verifier_hash_mismatch",
                      "|".join(wrong_hash["errors"]))
        # Store present but no verifier/preverified disposition is rejected.
        no_verifier = _validate(None)
        self.assertFalse(no_verifier["valid"])
        self.assertIn("missing_independent_donor_source_verification",
                      no_verifier["errors"])
        # D02-style retained source carrying external verification works.
        wrapper = _PreverifiedRetainedSource(
            store, revision_ids=revision_ids)
        preverified = _validate(None, source=wrapper)
        self.assertTrue(preverified["valid"], preverified["errors"])
        self.assertTrue(preverified["authoritative"])
        self.assertTrue(preverified["sourceVerification"][
            "preverifiedSourceDisposition"])
        block_entry, block_def = self._block()
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True,
            retained_source=wrapper)
        self.assertEqual(len(pool), 1)
        self.assertTrue(identity["authoritative"])
        self.assertTrue(identity["independentSourceVerified"])

    # ------------------------------------------------------------------
    # 6. Fixture marks and shared/disjoint/evaluated membership.
    def test_fixture_marks_and_membership_with_retained_source(self):
        clean = self._clean_pair()
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        resolved = _resolve_many(
            store, [self.first, self.second], self.cutoff,
            league=self.league)
        manifest = _manifest(
            resolved, cutoff=self.cutoff,
            fit_ids=[self.first, self.second],
            model_version="d23-model-1", weights=self.weights)
        fixture_manifest = copy.deepcopy(manifest)
        fixture_manifest["evidenceKind"] = "synthetic_fixture"
        fixture_manifest["syntheticOnly"] = True
        fixture_manifest["notRealEvidence"] = True
        _rehash(fixture_manifest)
        v_fixture = mce.validate_donor_manifest(
            fixture_manifest, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_fixture["valid"])
        self.assertFalse(v_fixture["authoritative"])
        self.assertIn("fixture_marker_rejected", v_fixture["errors"])
        self.assertTrue(v_fixture["syntheticOnly"])
        # Evaluated membership overlap.
        overlap = copy.deepcopy(manifest)
        overlap["membership"]["evaluationOutcomeIds"] = [self.first]
        overlap["membership"]["disjointFromEvaluation"] = False
        _rehash(overlap)
        v_overlap = mce.validate_donor_manifest(
            overlap, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_overlap["valid"])
        self.assertIn("donor_evaluation_membership_overlap",
                      "|".join(v_overlap["errors"]))
        # Manifest membership must cover every consumed donor.
        missing_member = copy.deepcopy(manifest)
        missing_member["membership"]["fitOutcomeIds"] = [self.first]
        del missing_member["donorOutcomeIds"]
        _rehash(missing_member)
        v_member = mce.validate_donor_manifest(
            missing_member, expected_scoring_weights=self.weights,
            expected_model_version="d23-model-1", evaluation_outcome_ids=[],
            evaluated_origins=["2026-01-01T00:00:00+00:00"],
            retained_source=store, source_verifier=verifier,
            require_authoritative=True)
        self.assertFalse(v_member["valid"])
        self.assertIn(f"donor_not_in_manifest_membership:{self.second}",
                      v_member["errors"])
        # Shared head membership selects only the intersection donor.
        shared_block, shared_def = _mock_block({
            "minutes": [self.first, self.second],
            "shooting": [self.second],
            "counts": [self.first, self.second]}, cutoff=self.cutoff)
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=shared_block, block_definition=shared_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(pool), 1)
        self.assertEqual(pool.donors[0]["outcomeId"], self.second)
        self.assertTrue(identity["independentSourceVerified"])
        self.assertEqual(identity["headTrainingIntersectionCount"], 1)
        self.assertFalse(identity["headTrainingUnionUsed"])
        # Disjoint head membership returns the explicit missing donor set.
        disjoint_block, disjoint_def = _mock_block({
            "minutes": [self.first],
            "shooting": [self.second],
            "counts": [self.first, self.second]}, cutoff=self.cutoff)
        empty_pool, empty_identity = a09d.build_fold_donor_pool(
            clean, block_entry=disjoint_block, block_definition=disjoint_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(empty_pool), 0)
        self.assertFalse(empty_identity["available"])
        self.assertEqual(empty_identity["reason"],
                         "empty_head_training_intersection")
        self.assertTrue(empty_identity["missingSharedDonorSet"])
        self.assertFalse(empty_identity["headTrainingUnionUsed"])
        self.assertEqual(empty_identity["donorCount"], 0)

    # ------------------------------------------------------------------
    # 7a. In-memory-only source remains a diagnostic negative control.
    def test_in_memory_only_source_remains_diagnostic_negative_control(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        day, game, player = str(oid).split("|", 2)
        in_memory = _store_from_outcomes(clean)
        self.assertEqual(in_memory.source_basis, "unbound_in_memory_source")
        self.assertEqual(in_memory.source_evidence_kind,
                         "diagnostic_unbound_source")
        self.assertFalse(in_memory.authority_eligible)
        availability = in_memory.revisions_for(
            game, player, day)[0]["availability"]
        self.assertFalse(availability.get("authoritative"))
        self.assertTrue(availability.get("diagnosticOnly"))
        self.assertIn("C25_NO_INDEPENDENT_RETAINED_SOURCE",
                      availability.get("approximationLabels") or [])
        self.assertIn("C25_UNVERIFIED_SOURCE_DIAGNOSTIC_ONLY",
                      availability.get("approximationLabels") or [])
        resolution = in_memory.resolve_as_of(
            game, player, day, self.cutoff, league=self.league,
            season=mf.season_for_date(day), require_authoritative=True)
        self.assertEqual(resolution["status"],
                         "no_authoritative_revision_known_at_cutoff")
        self.assertIsNone(resolution.get("outcome"))
        report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            revision_store=in_memory,
            source_verifier=_RetainedStoreVerifier(in_memory),
            cutoff=self.cutoff, report=report), [])
        self.assertFalse(report["authoritative"])
        self.assertFalse(report["independentSourceVerified"])
        self.assertFalse(report["sourceVerification"]["verified"])
        # The retained positive source resolves authoritative rows.
        retained = _retained_store_from_outcomes(self, clean)
        self.assertEqual(retained.source_basis, "retained_sqlite_database")
        self.assertTrue(retained.authority_eligible)
        positive = retained.resolve_as_of(
            game, player, day, self.cutoff, league=self.league,
            season=mf.season_for_date(day), require_authoritative=True)
        self.assertEqual(positive["status"], "resolved")
        self.assertTrue(positive["outcome"]["authoritative"])

    # ------------------------------------------------------------------
    # 7. Direct strict pool/source-verified availability preservation.
    def test_direct_pool_requires_source_verified_and_preserves_diagnostic_paths(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        report = {}
        direct = mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier,
            cutoff=self.cutoff, report=report)
        self.assertEqual(len(direct), 1)
        self.assertTrue(report["authoritative"])
        self.assertTrue(report["independentSourceVerified"])
        self.assertTrue(report["sourceVerification"]["verified"])
        self.assertTrue(direct[0]["sourceVerified"])
        # defense in depth: strict eligibility rejects a donor without a
        # verified retained source mark.
        stripped = copy.deepcopy(direct[0])
        stripped.pop("sourceVerified", None)
        self.assertFalse(mc.donor_available(
            stripped,
            {"origin": "2025-12-21T00:00:00+00:00",
             "targetDate": "2026-01-02"},
            require_authoritative=True))
        self.assertTrue(mc.donor_available(
            direct[0],
            {"origin": "2025-12-21T00:00:00+00:00",
             "targetDate": "2026-01-02"},
            require_authoritative=True))
        # Store without verifier is explicit unavailable, not raw-map trust.
        unavailable_report = {}
        self.assertEqual(mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, cutoff=self.cutoff,
            report=unavailable_report), [])
        self.assertIn("missing_independent_donor_source_verification",
                      unavailable_report["blockers"])
        # Diagnostic construction remains available without a source.
        diagnostic = mc.donor_pool_from_outcomes(
            clean, scoring_weights=self.weights, require_authoritative=False)
        self.assertEqual(len(diagnostic), 1)
        self.assertEqual(diagnostic[0]["outcomeId"], oid)

    # ------------------------------------------------------------------
    # 8. Production-equivalent fallback export round-trip + export seam.
    def test_export_identity_seam_and_fallback_round_trip(self):
        oid = self.first
        clean = {oid: _clean_outcome(oid)}
        store = _retained_store_from_outcomes(self, clean)
        verifier = _RetainedStoreVerifier(store)
        block_entry, block_def = _mock_block(
            {kind: [oid] for kind in ("minutes", "shooting", "counts")},
            cutoff=self.cutoff)
        pool, identity = a09d.build_fold_donor_pool(
            clean, block_entry=block_entry, block_definition=block_def,
            scoring_weights=self.weights, require_authoritative=True,
            revision_store=store, source_verifier=verifier)
        self.assertEqual(len(pool), 1)
        self.assertTrue(identity["authoritative"])
        issues, missing = a09d._donor_export_identity_check(
            identity, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertEqual(issues, [])
        self.assertEqual(missing, [])
        tampered_unverified = copy.deepcopy(identity)
        tampered_unverified.pop("independentSourceVerified", None)
        issues, _ = a09d._donor_export_identity_check(
            tampered_unverified, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertTrue(any("authoritative_donor_source_unverified" in item
                            for item in issues), issues)
        tampered_verification = copy.deepcopy(identity)
        tampered_verification["sourceVerification"]["method"] = ""
        issues, _ = a09d._donor_export_identity_check(
            tampered_verification, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertTrue(any(
            "authoritative_donor_source_verification_invalid" in item
            for item in issues), issues)
        tampered_entry = copy.deepcopy(identity)
        tampered_entry["ledger"][0]["sourceVerified"] = False
        issues, _ = a09d._donor_export_identity_check(
            tampered_entry, block_id="fold_1",
            origins=["2026-01-01T00:00:00+00:00"])
        self.assertTrue(any(
            "authoritative_donor_ledger_entry_unverified" in item
            for item in issues), issues)

        # Production-equivalent fallback export round-trip (synthetic fixture
        # explicitly labelled diagnostic/non-authoritative).
        tmp_parent = WORKSPACE_TMP if WORKSPACE_TMP.exists() else None
        tmp = Path(tempfile.mkdtemp(prefix="d23-fallback-", dir=tmp_parent))
        self.addCleanup(shutil.rmtree, tmp, True)
        bundle_root = tmp / "bundle"
        a09d.build_synthetic_matched_head_bundle(
            bundle_root, draw_count=4, minutes_draw_count=4,
            execution_timestamp="2026-12-22T13:27:41+00:00",
            generated_at_utc="2026-12-22T13:27:41+00:00",
            overwrite=True, fast=True, tuning_configs=((15, 40),),
            minimum_rows=1)
        dataset = mf.read_feature_dataset(bundle_root / "dataset")
        corrected = json.loads(
            (bundle_root / "corrected_manifest.json").read_text())
        common = a09d.build_common_case_manifest(
            dataset["cases"], corrected_manifest=corrected,
            evidence_kind=a09d.SYNTHETIC_EVIDENCE_KIND, synthetic_only=True,
            generated_at_utc="2026-12-22T13:27:41+00:00",
            max_dates_per_block=1, max_cases_per_date_role=1,
            max_cases_per_block=4)
        fold_bundle = a09d.load_a09d_fold_heads(
            bundle_root / "minutes", bundle_root / "shooting",
            bundle_root / "counts", allow_synthetic_fixture=True,
            require_authoritative=False)

        class _UnavailableShooting:
            def __init__(self, head):
                self.fit_manifest = copy.deepcopy(head.fit_manifest)
                self.source_version = str(head.source_version)
                self.candidateVersion = str(head.source_version)
                self.synthetic_only = True
                self.not_real_evidence = True

            def predict_fragment(self, case, exposure, **kwargs):
                raise mc.ComponentUnavailableError(
                    "synthetic forced D23 fallback",
                    code="SHOOTING_UNAVAILABLE")

        fallback_bundle = dict(fold_bundle)
        fallback_bundle["blocks"] = dict(fold_bundle["blocks"])
        entry = dict(fold_bundle["blocks"]["fold_1"])
        entry["heads"] = dict(entry["heads"])
        entry["heads"]["shooting"] = _UnavailableShooting(
            entry["heads"]["shooting"])
        fallback_bundle["blocks"]["fold_1"] = entry
        result = a09d.run_a09d_composition(
            dataset["cases"], dataset["outcomes"],
            fold_bundle=fallback_bundle, common_manifest=common,
            blocks=["fold_1"], arm_ids=["independent_heads__combined"],
            draw_count=4, min_oof_rows=30, min_donor_rows=12,
            allow_synthetic_fixture=True, auto_synthetic_comparator=True,
            fallback_mode="empirical_donor",
            generated_at_utc="2026-12-22T13:27:41+00:00",
            execution_timestamp="2026-12-22T13:27:41+00:00")
        export_dir = tmp / "export"
        a09d.export_a09d_result(
            result, export_dir, outcomes=dataset["outcomes"],
            overwrite=True, generated_at_utc="2026-12-22T13:27:41+00:00")
        report = a09d.verify_a09d_export(export_dir)
        self.assertTrue(report["valid"])
        self.assertEqual(report["donorEvidenceValidation"]["status"],
                         "verified")
        self.assertTrue(report["donorEvidenceValidation"]["complete"])
        manifest = json.loads(
            (export_dir / "export_manifest.json").read_text())
        donor_source = manifest["artifactIdentities"]["donorSources"]["fold_1"]
        self.assertIn("sourceVerification", donor_source)
        self.assertFalse(donor_source.get("independentSourceVerified"))
        self.assertTrue(donor_source.get("ledger"))
        self.assertTrue(all("line" not in row for row in donor_source["ledger"]))
        loaded = a09d.load_a09d_arm_export(
            export_dir, "independent_heads__combined")
        fallback_rows = [
            row for row in loaded["records"] if row["status"] == "fallback"]
        self.assertGreater(len(fallback_rows), 0)
        expected_hash = mce.canonical_sha256(donor_source)
        for row in fallback_rows:
            meta = row["fallbackMetadata"]
            binding = row["donorEvidenceBinding"]
            self.assertEqual(meta["donorIdentitySha256"], expected_hash)
            self.assertEqual(binding["donorIdentitySha256"], expected_hash)
            self.assertEqual(meta["donorLedgerSha256"],
                             donor_source["ledgerSha256"])
            self.assertFalse(meta["donorAuthoritative"])
            self.assertIn("donorSourceIdentity", meta)
        # Tampered donor ledger in the export manifest is rejected.
        manifest["artifactIdentities"]["donorSources"]["fold_1"]["ledger"][0][
            "lineSha256"] = "0" * 64
        manifest_path = export_dir / "export_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        a09d._write_sha256sums(export_dir)
        with self.assertRaises(a09d.A09DEvidenceError) as ctx:
            a09d.verify_a09d_export(export_dir)
        self.assertEqual(ctx.exception.code, "donor_evidence_invalid")


if __name__ == "__main__":
    unittest.main()
