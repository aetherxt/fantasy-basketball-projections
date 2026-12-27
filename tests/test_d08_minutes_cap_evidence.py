"""Focused D08 regressions: origin-verified evidence for minutes caps."""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import ml_components as mc
from . import ml_features as mf
from . import ml_minutes as mm
from . import ml_replay as mr
from . import role_events
from . import service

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


if __name__ == "__main__":
    unittest.main()
