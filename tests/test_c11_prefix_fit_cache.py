"""C11 — content-state cache identity for origin-dependent prefix fits.

Regression tests cover the audit reproduction (a later revision vintage must
not be reused for an earlier origin), cache hit/miss and identity diagnostics,
reverse/shuffled evaluation order determinism, change of team/pace/role
event/injury/scoring/ablation while the latest date is unchanged, failed fit
followed by changed valid data, mutating/reused input containers and
deterministic identical-content reuse.  All fixtures are synthetic contract
tests; they are not real calibration or release-gate evidence.
"""
from __future__ import annotations

import copy
import gc
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import unittest

from . import calibration, closing as closing_model, form, replay_origin, service
from .context import TeamHistory
from .test_replay_origin import STANDARD_WEIGHTS, make_row, team_fixture_rows
from .test_revision_store import app_row, team_row


class EvidencePrefixCalibrationCacheTest(unittest.TestCase):
    T_OLD = "2026-12-12T01:00:00+00:00"
    T_NEW = "2026-12-12T14:00:00+00:00"
    ORIGIN_LATE = "2026-12-12T16:00:00+00:00"
    ORIGIN_EARLY = "2026-12-12T13:00:00+00:00"
    TARGET = "2026-12-12"

    def _seed_revision_db(self, tmp):
        db = service.connect(Path(tmp) / "c11-repro.db")
        service._save_appearances(
            db, [app_row(19, day="2026-12-11")], self.T_OLD)
        corrected = dict(app_row(17, day="2026-12-11"), fgm=6)
        service._save_appearances(db, [corrected], self.T_NEW)
        db.commit()
        return db

    @staticmethod
    def _evidence(index, origin, **overrides):
        kwargs = {
            "target_date": EvidencePrefixCalibrationCacheTest.TARGET,
            "policy": "strict",
            "scoring_weights": {"pts": 1},
            "scoring_provenance": "probe",
            "scoring_version_value": "probe-score-v1",
            "calibration_mode": "prefix",
            "include_team": False,
            "include_role_events": False,
            "include_injuries": False,
            "include_schedule": False,
        }
        kwargs.update(overrides)
        return index.evidence(origin, **kwargs)

    def _fake_fit(self, calls):
        def fit_release(histories, team_history, scoring, through, **kwargs):
            probe = histories["p1"][0]["pts"]
            calls.append({
                "probe": probe, "through": through,
                "origin": kwargs.get("fit_information_cutoff"),
                "kwargs": sorted(kwargs),
            })
            return {
                "modelVersion": "probe", "through": through, "cdf": None,
                "probe": probe, "call": len(calls),
            }
        return fit_release

    def test_audit_repro_separate_revision_vintages_hit_miss_and_order(self):
        with TemporaryDirectory() as tmp:
            db = self._seed_revision_db(tmp)
            try:
                calls = []
                fit_mock = self._fake_fit(calls)
                captured = {}
                with mock.patch.object(calibration, "fit_release", side_effect=fit_mock):
                    # Forward order: later vintage first, then earlier origin.
                    index = replay_origin.EvidenceIndex(db)
                    late = self._evidence(index, self.ORIGIN_LATE)
                    self.assertEqual(late["histories"]["p1"][0]["pts"], 17)
                    self.assertEqual(late["calibration"]["probe"], 17)
                    self.assertEqual(late["calibration"]["_artifact"]["cacheStatus"], "miss")
                    late_id = late["calibration"]["fitIdentity"]
                    self.assertEqual(late_id["identityVersion"],
                                     replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION)
                    self.assertEqual(late_id["fitCutoff"], self.ORIGIN_LATE)
                    self.assertEqual(late_id["config"]["fitCutoff"], self.ORIGIN_LATE)
                    self.assertEqual(len(calls), 1)
                    if "fit_information_cutoff" in calls[0]["kwargs"]:
                        self.assertEqual(calls[0]["origin"], self.ORIGIN_LATE)
                    # Repeated identical origin reuses one fit.
                    late_again = self._evidence(index, self.ORIGIN_LATE)
                    self.assertEqual(late_again["calibration"]["probe"], 17)
                    self.assertEqual(
                        late_again["calibration"]["_artifact"]["cacheStatus"], "hit")
                    self.assertTrue(late_again["calibration"]["_artifact"]["cacheHit"])
                    self.assertEqual(
                        late_again["calibration"]["fitIdentity"]["cacheKey"],
                        late_id["cacheKey"])
                    self.assertEqual(len(calls), 1)
                    # Earlier origin has older actual history (19) and must fit
                    # separately, not reuse the later-vintage probe.
                    early = self._evidence(index, self.ORIGIN_EARLY)
                    self.assertEqual(early["histories"]["p1"][0]["pts"], 19)
                    self.assertEqual(early["calibration"]["probe"], 19)
                    self.assertEqual(early["calibration"]["_artifact"]["cacheStatus"], "miss")
                    early_id = early["calibration"]["fitIdentity"]
                    self.assertNotEqual(early_id["cacheKey"], late_id["cacheKey"])
                    self.assertNotEqual(
                        early_id["content"]["histories"]["digest"],
                        late_id["content"]["histories"]["digest"])
                    self.assertEqual(len(calls), 2)
                    if "fit_information_cutoff" in calls[1]["kwargs"]:
                        self.assertEqual(calls[1]["origin"], self.ORIGIN_EARLY)
                    # Repeat earlier origin is a hit; still two total fits.
                    early_again = self._evidence(index, self.ORIGIN_EARLY)
                    self.assertEqual(early_again["calibration"]["probe"], 19)
                    self.assertEqual(
                        early_again["calibration"]["_artifact"]["cacheStatus"], "hit")
                    self.assertEqual(len(calls), 2)
                    captured["late_id"] = late_id
                    captured["early_id"] = early_id
                    self.assertNotIn("2026-12-11", repr(index.cache)[:200])

                    # Fresh index, forward order: deterministic identities.
                    calls_forward = []
                    with mock.patch.object(
                            calibration, "fit_release",
                            side_effect=self._fake_fit(calls_forward)):
                        index_f = replay_origin.EvidenceIndex(db)
                        f_late = self._evidence(index_f, self.ORIGIN_LATE)
                        f_early = self._evidence(index_f, self.ORIGIN_EARLY)
                        self.assertEqual(f_late["calibration"]["probe"], 17)
                        self.assertEqual(f_early["calibration"]["probe"], 19)
                        self.assertEqual(len(calls_forward), 2)
                        self.assertEqual(
                            f_late["calibration"]["fitIdentity"]["cacheKey"],
                            late_id["cacheKey"])
                        self.assertEqual(
                            f_early["calibration"]["fitIdentity"]["cacheKey"],
                            early_id["cacheKey"])

                    # Fresh index, reverse/shuffled order: same per-origin output
                    # and same identities for the same consumed content.
                    calls_reverse = []
                    with mock.patch.object(
                            calibration, "fit_release",
                            side_effect=self._fake_fit(calls_reverse)):
                        index_r = replay_origin.EvidenceIndex(db)
                        r_early = self._evidence(index_r, self.ORIGIN_EARLY)
                        r_late = self._evidence(index_r, self.ORIGIN_LATE)
                        self.assertEqual(r_early["histories"]["p1"][0]["pts"], 19)
                        self.assertEqual(r_early["calibration"]["probe"], 19)
                        self.assertEqual(r_late["histories"]["p1"][0]["pts"], 17)
                        self.assertEqual(r_late["calibration"]["probe"], 17)
                        self.assertEqual(len(calls_reverse), 2)
                        self.assertEqual(
                            r_late["calibration"]["fitIdentity"]["cacheKey"],
                            late_id["cacheKey"])
                        self.assertEqual(
                            r_early["calibration"]["fitIdentity"]["cacheKey"],
                            early_id["cacheKey"])
            finally:
                db.close()

    def _variant_index(self, *, pace=100.0, role_note="base",
                       injury_status="Questionable", pts=19):
        row = dict(app_row(pts, day="2026-12-11"),
                   known_from="2026-12-12T01:00:00+00:00")
        team_rows = []
        for item in team_fixture_rows("g1", "2026-12-11", pace=pace):
            team_rows.append(dict(
                item, known_from="2026-12-11T23:00:00+00:00"))
        role_events = {"p1": [{
            "player": "p1", "type": "starter",
            "effectiveDate": "2026-12-12",
            "knownFrom": "2026-12-11T23:00:00+00:00",
            "note": role_note,
        }]}
        injuries = [("target-game", "p1", {
            "status": injury_status, "team": "DEN",
            "statusPublishedAt": "2026-12-11T22:00:00+00:00",
        })]
        return replay_origin.EvidenceIndex.from_data(
            {"p1": [row]}, team_rows, role_events=role_events,
            injuries=injuries)

    def _variant_evidence(self, index, *, scoring_weights=None, ablations=()):
        return index.evidence(
            "2026-12-12T12:00:00+00:00", target_date=self.TARGET,
            policy="strict",
            scoring_weights=scoring_weights or {"pts": 1},
            scoring_provenance="probe", scoring_version_value="probe-score-v1",
            calibration_mode="prefix", include_team=True,
            include_role_events=True, include_injuries=True,
            include_schedule=False, ablations=ablations)

    def test_identity_changes_with_team_pace_role_injury_scoring_and_ablation(self):
        calls = []
        identities = {}
        with mock.patch.object(
                calibration, "fit_release", side_effect=self._fake_fit(calls)):
            base_index = self._variant_index()
            base = self._variant_evidence(base_index)
            base_identity = base["calibration"]["fitIdentity"]
            self.assertEqual(base_identity["fitKind"], "prefix_calibration")
            self.assertEqual(len(calls), 1)
            # Same index + same inputs hits without refitting.
            base_again = self._variant_evidence(base_index)
            self.assertEqual(
                base_again["calibration"]["fitIdentity"]["cacheKey"],
                base_identity["cacheKey"])
            self.assertEqual(
                base_again["calibration"]["_artifact"]["cacheStatus"], "hit")
            self.assertEqual(len(calls), 1)
            identities["base"] = base_identity

            # Team/pace content change while latest history date stays 12-11.
            team_index = self._variant_index(pace=105.0)
            team_ev = self._variant_evidence(team_index)
            identities["team"] = team_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["team"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(
                identities["team"]["content"]["teamRows"]["digest"],
                base_identity["content"]["teamRows"]["digest"])
            self.assertNotEqual(
                identities["team"]["content"]["pace"]["digest"],
                base_identity["content"]["pace"]["digest"])
            self.assertEqual(team_ev["calibration"]["_artifact"]["cacheStatus"], "miss")

            # Role event content change (same latest date/through).
            role_index = self._variant_index(role_note="changed")
            role_ev = self._variant_evidence(role_index)
            identities["role"] = role_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["role"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(
                identities["role"]["content"]["roleEvents"]["digest"],
                base_identity["content"]["roleEvents"]["digest"])

            # Injury status change (same latest date/through).
            injury_index = self._variant_index(injury_status="Out")
            injury_ev = self._variant_evidence(injury_index)
            identities["injury"] = injury_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["injury"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(
                identities["injury"]["content"]["injuries"]["digest"],
                base_identity["content"]["injuries"]["digest"])

            # Scoring values change while explicit scoringVersion stays fixed.
            scoring_index = self._variant_index()
            scoring_ev = self._variant_evidence(
                scoring_index, scoring_weights={"pts": 2})
            identities["scoring"] = scoring_ev["calibration"]["fitIdentity"]
            self.assertEqual(
                identities["scoring"]["config"]["scoringVersion"],
                "probe-score-v1")
            self.assertNotEqual(
                identities["scoring"]["config"]["scoringWeightsDigest"],
                base_identity["config"]["scoringWeightsDigest"])
            self.assertNotEqual(identities["scoring"]["cacheKey"],
                                base_identity["cacheKey"])

            # Ablation/policy configuration change.
            ablation_index = self._variant_index()
            ablation_ev = self._variant_evidence(
                ablation_index, ablations=("role_events",))
            identities["ablation"] = ablation_ev["calibration"]["fitIdentity"]
            self.assertIn("role_events",
                          identities["ablation"]["config"]["ablations"])
            self.assertNotEqual(identities["ablation"]["cacheKey"],
                                base_identity["cacheKey"])

            # Different canonical fit cutoff (origin) also differs even if
            # consumed content is otherwise identical.
            cutoff_index = self._variant_index()
            cutoff_ev = cutoff_index.evidence(
                "2026-12-12T13:00:00+00:00", target_date=self.TARGET,
                policy="strict", scoring_weights={"pts": 1},
                scoring_provenance="probe",
                scoring_version_value="probe-score-v1",
                calibration_mode="prefix", include_team=True,
                include_role_events=True, include_injuries=True,
                include_schedule=False)
            identities["cutoff"] = cutoff_ev["calibration"]["fitIdentity"]
            self.assertNotEqual(identities["cutoff"]["cacheKey"],
                                base_identity["cacheKey"])
            self.assertNotEqual(identities["cutoff"]["fitCutoff"],
                                base_identity["fitCutoff"])
            # Each distinct identity caused exactly one additional fit.
            self.assertEqual(len(calls), 7)
            for key, identity in identities.items():
                self.assertEqual(identity["identityVersion"],
                                 replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION)
                self.assertIsInstance(identity["cacheKey"], str)
                self.assertEqual(len(identity["cacheKey"]), 64)
                self.assertNotIn("cache_scope", repr(identity))
                self.assertIsNotNone(identity["content"]["histories"]["digest"])

    def test_prefix_calibration_cache_caches_error_and_none_by_identity(self):
        histories = {"p1": [app_row(15, day="2026-12-11")]}
        index = replay_origin.EvidenceIndex.from_data(histories)
        calls = []

        def fit_release(histories, team_history, scoring, through, **kwargs):
            pts = histories["p1"][0]["pts"]
            calls.append(pts)
            if pts < 18:
                raise ValueError("thin synthetic fit")
            return {"modelVersion": "probe", "through": through,
                    "cdf": None, "probe": pts}

        with mock.patch.object(calibration, "fit_release", side_effect=fit_release):
            first = self._variant_evidence(index)
            self.assertEqual(first["calibration"]["source"],
                             "uncalibrated_fallback")
            attempt = first["calibrationSelection"]["fitAttempt"]
            self.assertEqual(attempt["fitStatus"],
                             "UNAVAILABLE_PREFIX_FIT_ERROR")
            self.assertEqual(attempt["cacheStatus"], "miss")
            self.assertEqual(attempt["fitIdentity"]["fitKind"],
                             "prefix_calibration")
            failed_id = attempt["fitIdentity"]["cacheKey"]
            self.assertTrue(any(
                item.get("evidence") == "calibration_prefix_fit"
                for item in first["unavailable"]))
            self.assertEqual(len(calls), 1)
            # Repeating the identical failed content reuses the cached outcome.
            repeated = self._variant_evidence(index)
            self.assertEqual(
                repeated["calibrationSelection"]["fitAttempt"]["cacheStatus"],
                "hit")
            self.assertEqual(len(calls), 1)

            # Changed consistent content gets a new identity and a valid fit.
            index_changed = self._variant_index(pts=19)
            recovered = self._variant_evidence(index_changed)
            self.assertEqual(recovered["calibration"]["probe"], 19)
            self.assertEqual(recovered["calibration"]["_artifact"]["cacheStatus"],
                             "miss")
            self.assertNotEqual(
                recovered["calibration"]["fitIdentity"]["cacheKey"], failed_id)
            self.assertEqual(len(calls), 2)

            # A negative (None) fit is cached under its identity too and a
            # changed valid vintage later still refits.
            negative_history = {"p1": [app_row(16, day="2026-12-11")]}
            negative_index = replay_origin.EvidenceIndex.from_data(
                negative_history)
            negative_calls = []

            def negative_fit(histories, team_history, scoring, through,
                             **kwargs):
                pts = histories["p1"][0]["pts"]
                negative_calls.append(pts)
                return None if pts < 18 else {
                    "modelVersion": "probe", "through": through,
                    "cdf": None, "probe": pts}

            with mock.patch.object(calibration, "fit_release",
                                   side_effect=negative_fit):
                neg1 = self._variant_evidence(negative_index)
                self.assertEqual(neg1["calibrationSelection"]["fitAttempt"]
                                 ["fitStatus"], "UNAVAILABLE_PREFIX_FIT")
                self.assertEqual(neg1["calibrationSelection"]["fitAttempt"]
                                 ["cacheStatus"], "miss")
                neg_id = neg1["calibrationSelection"]["fitAttempt"]
                neg_id = neg_id["fitIdentity"]["cacheKey"]
                neg2 = self._variant_evidence(negative_index)
                self.assertEqual(neg2["calibrationSelection"]["fitAttempt"]
                                 ["cacheStatus"], "hit")
                self.assertEqual(len(negative_calls), 1)
                recovered_negative = self._variant_evidence(
                    self._variant_index(pts=19))
                self.assertEqual(recovered_negative["calibration"]["probe"], 19)
                self.assertNotEqual(
                    recovered_negative["calibration"]["fitIdentity"]["cacheKey"],
                    neg_id)
                self.assertEqual(len(negative_calls), 2)

    def test_identity_includes_coordination_provenance_digests_and_scope(self):
        histories = {"p1": [app_row(19, day="2026-12-11")]}
        team_history = TeamHistory([team_row(100.0, day="2026-12-11")])
        base = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1",
            label_source="db")
        self.assertEqual(base["fitKind"], "prefix_calibration")
        self.assertEqual(base["config"]["calibrationContractVersion"],
                         "c10a-case-label-1")
        self.assertEqual(base["config"]["targetLabelContractVersion"],
                         "c10a-target-label-1")
        self.assertEqual(base["config"]["fitMetadataVersion"],
                         "c10a-fit-metadata-1")
        self.assertEqual(base["config"]["scope"],
                         {"league": "L", "season": "2026"})
        self.assertEqual(
            base["content"]["roleEvents"]["selectedEventVersionDigest"],
            "c17-role-digest-a")
        self.assertEqual(
            base["content"]["injuries"]["revisionDigest"],
            "c08-injury-digest-a")

        # C17 role provenance digest change alone changes identity.
        role_changed = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-b"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], role_changed["cacheKey"])
        self.assertNotEqual(
            base["content"]["roleEvents"]["provenanceDigest"],
            role_changed["content"]["roleEvents"]["provenanceDigest"])

        # C08 injury provenance digest change alone changes identity.
        injury_changed = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-b"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], injury_changed["cacheKey"])
        self.assertNotEqual(
            base["content"]["injuries"]["provenanceDigest"],
            injury_changed["content"]["injuries"]["provenanceDigest"])

        # C24 league/season scope and C10a contract version are keyed.
        scoped = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "OTHER", "season": "2026"},
            calibration_contract_version="c10a-case-label-1",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], scoped["cacheKey"])
        versioned = replay_origin.prefix_calibration_cache_identity(
            origin=self.ORIGIN_LATE, through="2026-12-11",
            bound="2026-12-12", policy="strict", scoring={"pts": 1},
            score_version="probe-score-v1", model_version="m1",
            histories=histories, team_history=team_history,
            pace_by_game={("g1", "DEN"): 100.0},
            role_events={"p1": [{"player": "p1", "type": "starter",
                                 "knownFrom": "2026-12-11T23:00:00+00:00"}]},
            role_provenance={"selectedEventVersionDigest": "c17-role-digest-a"},
            injuries={("g1", "p1"): {"status": "Questionable"}},
            injury_provenance={"policyVersion": "pit-injury-replay-1",
                              "policy": "durable_strict",
                              "revisionDigest": "c08-injury-digest-a"},
            scope={"league": "L", "season": "2026"},
            calibration_contract_version="c10a-case-label-2",
            target_label_contract_version="c10a-target-label-1",
            fit_metadata_version="c10a-fit-metadata-1", label_source="db")
        self.assertNotEqual(base["cacheKey"], versioned["cacheKey"])


class PrefixModelCacheIdentityTest(unittest.TestCase):
    @staticmethod
    def _first_pts(histories):
        for pid in sorted(histories or {}):
            rows = histories.get(pid) or []
            if rows:
                return rows[0].get("pts", 0)
        return 0

    def _fake_fitters(self, calls, *, hmm_probe=None, priors_probe=None,
                      closing_probe=None):
        def fake_hmm(histories, day, pace=None):
            pts = self._first_pts(histories)
            calls["hmm"].append(pts)
            if hmm_probe is not None:
                return hmm_probe(histories, day, pace)
            pace_entries = []
            for key, value in (pace or {}).items():
                if isinstance(key, (tuple, list)):
                    key_value = [str(item) for item in key]
                else:
                    key_value = [str(key)]
                pace_entries.append([key_value, float(value)])
            pace_entries.sort(key=lambda item: (item[0], item[1]))
            return {"version": "probe-hmm", "pts": pts,
                    "pace": pace_entries}

        def fake_priors(histories, day, pace=None):
            pts = self._first_pts(histories)
            calls["priors"].append(pts)
            if priors_probe is not None:
                return priors_probe(histories, day, pace)
            return {"version": "probe-priors", "pts": pts}

        def fake_closing(histories, team_history, day):
            rows = [row for items in team_history.by_team.values()
                    for row in items]
            pace = rows[0]["pace"] if rows else None
            pts = self._first_pts(histories)
            calls["closing"].append((pts, pace))
            if closing_probe is not None:
                return closing_probe(histories, team_history, day)
            return {"version": "probe-closing", "pts": pts, "pace": pace}
        return fake_hmm, fake_priors, fake_closing

    def _empty_index(self, tmp):
        db = service.connect(Path(tmp) / "c11-prefix-fit.db")
        return db, replay_origin.EvidenceIndex(db)

    def test_fit_prefix_models_content_identity_mutation_and_reuse(self):
        with TemporaryDirectory() as tmp:
            db, index = self._empty_index(tmp)
            try:
                calls = {"hmm": [], "priors": [], "closing": []}
                fake_hmm, fake_priors, fake_closing = self._fake_fitters(calls)
                histories = {"p1": [dict(app_row(19, day="2026-12-11"),
                                         cacheSentinel="C11_RAW_ROWS_NOT_CACHED")]}
                team_history = TeamHistory(
                    [team_row(109.0, day="2026-12-11")])
                pace = {("g1", "DEN"): 109.0}
                with mock.patch.object(form, "fit_hmm", side_effect=fake_hmm), \
                        mock.patch.object(form, "fit_role_priors",
                                          side_effect=fake_priors), \
                        mock.patch.object(closing_model, "fit_close_model",
                                          side_effect=fake_closing):
                    first = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(first["hmm"]["pts"], 19)
                    self.assertEqual(first["rolePriors"]["pts"], 19)
                    self.assertEqual(first["closing"]["pace"], 109.0)
                    self.assertEqual(first["cacheStatus"],
                                     {"form_hmm": "miss", "role_priors": "miss",
                                      "closing_model": "miss"})
                    first_ids = {
                        kind: item["fitIdentity"]["cacheKey"]
                        for kind, item in first["provenance"].items()}
                    self.assertEqual(
                        first["fitIdentity"]["form_hmm"]["identityVersion"],
                        replay_origin.PREFIX_FIT_CACHE_IDENTITY_VERSION)
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})
                    # Identity/cache keys never copy raw training rows.
                    self.assertNotIn("C11_RAW_ROWS_NOT_CACHED", repr(index.cache))

                    # A new container with identical content reuses all fits.
                    clone_histories = copy.deepcopy(histories)
                    clone_team = TeamHistory(
                        [dict(row) for row in team_history.by_team["DEN"]])
                    second = index.fit_prefix_models(
                        clone_histories, clone_team, dict(pace), "2026-12-12")
                    self.assertEqual(second["hmm"]["pts"], 19)
                    self.assertEqual(
                        second["cacheStatus"],
                        {"form_hmm": "hit", "role_priors": "hit",
                         "closing_model": "hit"})
                    self.assertEqual(
                        {kind: item["fitIdentity"]["cacheKey"]
                         for kind, item in second["provenance"].items()},
                        first_ids)
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})

                    # Mutating the same container in place must miss (old id
                    # based key would alias the stale fit).
                    histories["p1"][0]["pts"] = 17
                    third = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(third["hmm"]["pts"], 17)
                    self.assertEqual(third["rolePriors"]["pts"], 17)
                    self.assertEqual(third["closing"]["pts"], 17)
                    self.assertEqual(
                        third["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "miss"})
                    third_ids = {
                        kind: item["fitIdentity"]["cacheKey"]
                        for kind, item in third["provenance"].items()}
                    for kind in third_ids:
                        self.assertNotEqual(third_ids[kind], first_ids[kind])
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 2, "priors": 2, "closing": 2})

                    # Team-row mutation only changes the closing-model fit
                    # dependency set.
                    team_history.by_team["DEN"][0]["pace"] = 112.0
                    fourth = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(fourth["closing"]["pace"], 112.0)
                    self.assertEqual(
                        fourth["cacheStatus"],
                        {"form_hmm": "hit", "role_priors": "hit",
                         "closing_model": "miss"})
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 2, "priors": 2, "closing": 3})

                    # Pace-map mutation only changes role-model fit inputs
                    # (closing consumes team rows, not the separate pace map).
                    pace[("g1", "DEN")] = 115.0
                    fifth = index.fit_prefix_models(
                        histories, team_history, pace, "2026-12-12")
                    self.assertEqual(
                        fifth["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "hit"})
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 3, "priors": 3, "closing": 3})
                    self.assertIn([["g1", "DEN"], 115.0],
                                  fifth["hmm"]["pace"])
            finally:
                db.close()

    def test_fit_prefix_models_failed_and_negative_fits_use_identity(self):
        with TemporaryDirectory() as tmp:
            db, index = self._empty_index(tmp)
            try:
                calls = {"hmm": [], "priors": [], "closing": []}

                def flaky_hmm(histories, day, pace=None):
                    pts = histories["p1"][0]["pts"]
                    calls["hmm"].append(pts)
                    if pts < 10:
                        raise ValueError("thin")
                    return {"version": "good", "pts": pts}

                def negative_priors(histories, day, pace=None):
                    pts = histories["p1"][0]["pts"]
                    calls["priors"].append(pts)
                    return None if pts < 10 else {"version": "good", "pts": pts}

                def good_closing(histories, team_history, day):
                    pts = histories["p1"][0]["pts"]
                    calls["closing"].append(pts)
                    return {"version": "good", "pts": pts}

                histories = {"p1": [app_row(5, day="2026-12-11")]}
                team_history = TeamHistory(
                    [team_row(100.0, day="2026-12-11")])
                with mock.patch.object(form, "fit_hmm", side_effect=flaky_hmm), \
                        mock.patch.object(form, "fit_role_priors",
                                          side_effect=negative_priors), \
                        mock.patch.object(closing_model, "fit_close_model",
                                          side_effect=good_closing):
                    failed = index.fit_prefix_models(
                        histories, team_history, {}, "2026-12-12")
                    self.assertIsNone(failed["hmm"])
                    self.assertIsNone(failed["rolePriors"])
                    self.assertIsNotNone(failed["closing"])
                    self.assertEqual(
                        failed["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "miss"})
                    hmm_unavail = [item for item in failed["unavailable"]
                                   if item["evidence"] == "form_hmm"][0]
                    priors_unavail = [item for item in failed["unavailable"]
                                      if item["evidence"] == "role_priors"][0]
                    self.assertEqual(hmm_unavail["fitStatus"], "error")
                    self.assertEqual(priors_unavail["fitStatus"], "empty")
                    failed_hmm_id = failed["fitIdentity"]["form_hmm"]["cacheKey"]
                    failed_priors_id = failed["fitIdentity"]["role_priors"]["cacheKey"]
                    self.assertEqual(
                        hmm_unavail["fitIdentity"]["cacheKey"], failed_hmm_id)
                    self.assertEqual(
                        priors_unavail["fitIdentity"]["cacheKey"],
                        failed_priors_id)
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})

                    # Same failed/negative content is a cache hit (no refit).
                    failed_again = index.fit_prefix_models(
                        {"p1": [app_row(5, day="2026-12-11")]},
                        TeamHistory([team_row(100.0, day="2026-12-11")]),
                        {}, "2026-12-12")
                    self.assertEqual(
                        failed_again["cacheStatus"],
                        {"form_hmm": "hit", "role_priors": "hit",
                         "closing_model": "hit"})
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 1, "priors": 1, "closing": 1})

                    # Mutated later valid data gets a new identity and fits.
                    histories["p1"][0]["pts"] = 15
                    recovered = index.fit_prefix_models(
                        histories, team_history, {}, "2026-12-12")
                    self.assertEqual(recovered["hmm"]["pts"], 15)
                    self.assertEqual(recovered["rolePriors"]["pts"], 15)
                    self.assertEqual(
                        recovered["cacheStatus"],
                        {"form_hmm": "miss", "role_priors": "miss",
                         "closing_model": "miss"})
                    self.assertNotEqual(
                        recovered["fitIdentity"]["form_hmm"]["cacheKey"],
                        failed_hmm_id)
                    self.assertNotEqual(
                        recovered["fitIdentity"]["role_priors"]["cacheKey"],
                        failed_priors_id)
                    self.assertFalse(any(
                        item["evidence"] in {"form_hmm", "role_priors"}
                        for item in recovered["unavailable"]))
                    self.assertEqual(
                        {kind: len(items) for kind, items in calls.items()},
                        {"hmm": 2, "priors": 2, "closing": 2})
            finally:
                db.close()

    def test_object_id_reuse_and_mutated_copied_container_do_not_alias(self):
        with TemporaryDirectory() as tmp:
            db, index = self._empty_index(tmp)
            try:
                calls = {"hmm": [], "priors": [], "closing": []}
                fake_hmm, fake_priors, fake_closing = self._fake_fitters(calls)
                team_history = TeamHistory(
                    [team_row(100.0, day="2026-12-11")])
                with mock.patch.object(form, "fit_hmm", side_effect=fake_hmm), \
                        mock.patch.object(form, "fit_role_priors",
                                          side_effect=fake_priors), \
                        mock.patch.object(closing_model, "fit_close_model",
                                          side_effect=fake_closing):
                    first_container = {"p1": [app_row(19, day="2026-12-11")]}
                    first_id = id(first_container)
                    first = index.fit_prefix_models(
                        first_container, team_history, {}, "2026-12-12")
                    self.assertEqual(first["hmm"]["pts"], 19)
                    old_identity = first["fitIdentity"]["form_hmm"]["cacheKey"]

                    # Try to force CPython id reuse with different content.
                    del first_container
                    gc.collect()
                    reused = None
                    for _ in range(2000):
                        candidate = {"p1": [app_row(17, day="2026-12-11")]}
                        if id(candidate) == first_id:
                            reused = candidate
                            break
                        del candidate
                    if reused is not None:
                        self.assertEqual(id(reused), first_id)
                        after_reuse = index.fit_prefix_models(
                            reused, team_history, {}, "2026-12-12")
                        self.assertEqual(after_reuse["hmm"]["pts"], 17)
                        self.assertEqual(after_reuse["cacheStatus"]["form_hmm"],
                                         "miss")
                        self.assertNotEqual(
                            after_reuse["fitIdentity"]["form_hmm"]["cacheKey"],
                            old_identity)

                    # Mutate a copied input container before calling: the key
                    # follows content, not a stale copied container identity.
                    mutated = copy.deepcopy(
                        {"p1": [app_row(19, day="2026-12-11")]})
                    mutated["p1"][0]["pts"] = 21
                    after_mutation = index.fit_prefix_models(
                        mutated, team_history, {}, "2026-12-12")
                    self.assertEqual(after_mutation["hmm"]["pts"], 21)
                    self.assertEqual(
                        after_mutation["cacheStatus"]["form_hmm"], "miss")
                    self.assertNotEqual(
                        after_mutation["fitIdentity"]["form_hmm"]["cacheKey"],
                        old_identity)
            finally:
                db.close()

    def test_calibration_block_cache_content_identity_and_replay_cases(self):
        # Direct block cache: same container id mutation misses, identical
        # content in new containers hits, unconsumed later rows do not churn.
        block_cache = {}
        histories = {
            "p1": [
                dict(app_row(19, day="2026-12-10"), game="g1",
                     cacheSentinel="C11_BLOCK_RAW_ROWS_NOT_CACHED"),
                dict(app_row(20, day="2026-12-11"), game="g2"),
                dict(app_row(23, day="2026-12-13"), game="g3"),
            ]
        }
        team_rows = [
            team_row(100.0, day="2026-12-10", game="g1"),
            team_row(101.0, day="2026-12-11", game="g2"),
        ]
        team_history = TeamHistory(team_rows)
        pace = {("g1", "DEN"): 100.0, ("g2", "DEN"): 101.0,
                ("g3", "DEN"): 99.0}
        role_events = {"p1": [{"player": "p1", "type": "starter",
                               "knownFrom": "2026-12-10T00:00:00+00:00",
                               "note": "base"}]}
        block_origin = "2026-12-12T12:00:00+00:00"
        block_day = date(2026, 12, 12)
        calls = {"hmm": [], "priors": [], "closing": []}
        fake_hmm, fake_priors, fake_closing = self._fake_fitters(calls)
        with mock.patch.object(form, "fit_hmm", side_effect=fake_hmm), \
                mock.patch.object(form, "fit_role_priors",
                                  side_effect=fake_priors), \
                mock.patch.object(closing_model, "fit_close_model",
                                  side_effect=fake_closing):
            first = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, (id(histories), id(team_history)))
            self.assertEqual(first["hmm"]["pts"], 19)
            self.assertEqual(first["cacheStatus"], "miss")
            self.assertIn("fitIdentity", first)
            fully_qualified = first["fitIdentity"]
            self.assertNotIn("C11_BLOCK_RAW_ROWS_NOT_CACHED",
                             repr(block_cache))
            self.assertEqual(
                {kind: len(items) for kind, items in calls.items()},
                {"hmm": 1, "priors": 1, "closing": 1})

            # Identical content in fresh containers and a fresh TeamHistory
            # with the same cache hits deterministically.
            clone_histories = copy.deepcopy(histories)
            clone_team = TeamHistory([dict(row) for row in team_rows])
            second = calibration._calibration_prefix_models(
                clone_histories, clone_team, block_origin, block_day,
                dict(pace), copy.deepcopy(role_events), block_cache, None)
            self.assertEqual(second["cacheStatus"], "hit")
            self.assertEqual(second["fitIdentity"]["cacheKey"],
                             fully_qualified["cacheKey"])
            self.assertEqual(
                {kind: len(items) for kind, items in calls.items()},
                {"hmm": 1, "priors": 1, "closing": 1})

            # Mutating consumed row content in the same container id misses.
            histories["p1"][0]["pts"] = 17
            third = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(third["hmm"]["pts"], 17)
            self.assertEqual(third["cacheStatus"], "miss")
            self.assertNotEqual(third["fitIdentity"]["cacheKey"],
                                fully_qualified["cacheKey"])
            self.assertNotEqual(
                third["fitIdentity"]["content"]["histories"]["digest"],
                fully_qualified["content"]["histories"]["digest"])

            # Role-event content change misses.
            role_events["p1"][0]["note"] = "changed"
            fourth = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(fourth["cacheStatus"], "miss")
            self.assertNotEqual(
                fourth["fitIdentity"]["content"]["roleEvents"]["digest"],
                third["fitIdentity"]["content"]["roleEvents"]["digest"])

            # Team row / pace change misses (closing consumes team rows and
            # pace map is part of prefix role fit inputs).
            team_history.by_team["DEN"][0]["pace"] = 111.0
            fifth = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(fifth["cacheStatus"], "miss")
            self.assertNotEqual(
                fifth["fitIdentity"]["content"]["teamRows"]["digest"],
                fourth["fitIdentity"]["content"]["teamRows"]["digest"])
            pace[("g1", "DEN")] = 117.0
            sixth = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(sixth["cacheStatus"], "miss")
            self.assertNotEqual(
                sixth["fitIdentity"]["content"]["pace"]["digest"],
                fifth["fitIdentity"]["content"]["pace"]["digest"])

            # Mutating only a row at/after the block cutoff is not consumed
            # by the prefix block fit, so the cache identity is unchanged.
            histories["p1"][2]["pts"] = 99
            seventh = calibration._calibration_prefix_models(
                histories, team_history, block_origin, block_day, pace,
                role_events, block_cache, None)
            self.assertEqual(seventh["cacheStatus"], "hit")
            self.assertEqual(seventh["fitIdentity"]["cacheKey"],
                             sixth["fitIdentity"]["cacheKey"])

        # Normal replay_cases entry point with a shared model_cache: identical
        # replay content reuses block models; mutating consumed content misses
        # and diagnostics expose fit identity/availability per case.
        start = date(2026, 10, 1)
        base_rows = [make_row((start + timedelta(days=index * 2)).isoformat(),
                              game=f"g{index}", player="p0",
                              team="DEN", opponent="LAL")
                     for index in range(16)]
        for index, row in enumerate(base_rows):
            row["_known_from"] = (
                (start + timedelta(days=index * 2 + 1)).isoformat()
                + "T05:00:00+00:00")
        team_rows = []
        for row in base_rows:
            team_rows.extend(team_fixture_rows(row["game"], row["date"]))
        team_history = TeamHistory(team_rows)
        pace_by_game = {(row["game"], row["team"]): float(row["pace"])
                        for row in team_rows}
        replay_calls = {"hmm": [], "priors": [], "closing": []}
        replay_hmm, replay_priors, replay_closing = self._fake_fitters(
            replay_calls)
        shared_cache = {}
        origin = "2026-11-10T12:00:00+00:00"
        through = "2026-10-31"
        with mock.patch.object(form, "fit_hmm", side_effect=replay_hmm), \
                mock.patch.object(form, "fit_role_priors",
                                  side_effect=replay_priors), \
                mock.patch.object(closing_model, "fit_close_model",
                                  side_effect=replay_closing):
            replay_first = calibration.replay_cases(
                {"p0": list(base_rows)}, team_history, STANDARD_WEIGHTS,
                through, max_cases=8, origin=origin, production=True,
                block_days=30, pace_by_game=pace_by_game,
                role_events={}, model_cache=shared_cache)
            self.assertTrue(replay_first)
            for case in replay_first:
                block = case.provenance["blockModels"]
                self.assertIn("fitIdentity", block)
                self.assertEqual(block["cacheStatus"], "miss")
                self.assertIn("fitAvailability", block)
                self.assertEqual(block["fitIdentity"]["fitKind"],
                                 "calibration_block_prefix_models")
                self.assertIsInstance(block["fitCutoff"], str)
            first_arrays = [list(case.base) for case in replay_first]
            first_counts = {kind: len(items) for kind, items in
                            replay_calls.items()}
            first_identities = [case.provenance["blockModels"]["fitIdentity"]
                                ["cacheKey"] for case in replay_first]
            self.assertTrue(all(first_counts.values()))

            # Identical content passed in fresh containers hits shared cache;
            # deterministic per-case distributions and identities.
            clone_rows = [dict(row) for row in base_rows]
            clone_team = TeamHistory([dict(row) for row in team_rows])
            replay_second = calibration.replay_cases(
                {"p0": clone_rows}, clone_team, STANDARD_WEIGHTS, through,
                max_cases=8, origin=origin, production=True, block_days=30,
                pace_by_game=dict(pace_by_game), role_events={},
                model_cache=shared_cache)
            self.assertEqual([list(case.base) for case in replay_second],
                             first_arrays)
            self.assertEqual(
                {kind: len(items) for kind, items in replay_calls.items()},
                first_counts)
            self.assertTrue(all(
                case.provenance["blockModels"]["cacheStatus"] == "hit"
                for case in replay_second))
            self.assertEqual(
                [case.provenance["blockModels"]["fitIdentity"]["cacheKey"]
                 for case in replay_second],
                first_identities)

            # Mutating consumed input content in place misses the shared cache.
            mutated_rows = [dict(row) for row in base_rows]
            mutated_rows[0]["pts"] = 44
            mutated_rows[0]["fgm"] = 12
            replay_third = calibration.replay_cases(
                {"p0": mutated_rows}, team_history, STANDARD_WEIGHTS, through,
                max_cases=8, origin=origin, production=True, block_days=30,
                pace_by_game=pace_by_game, role_events={},
                model_cache=shared_cache)
            third_counts = {kind: len(items) for kind, items in
                            replay_calls.items()}
            self.assertTrue(any(third_counts[kind] > first_counts[kind]
                                for kind in third_counts))
            self.assertTrue(any(
                case.provenance["blockModels"]["cacheStatus"] == "miss"
                for case in replay_third))


class ReleasedCalibrationFitIdentityTest(unittest.TestCase):
    def test_released_fit_identity_helper_and_fit_release_diagnostics(self):
        histories = {"p1": [app_row(19, day="2026-12-11")]}
        team_history = TeamHistory([team_row(100.0, day="2026-12-11")])
        base = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertEqual(base["fitKind"], "released_calibration_fit")
        self.assertEqual(base["fitCutoff"], "2026-12-12T12:00:00+00:00")
        self.assertEqual(base["config"]["labelSource"], "db")
        self.assertEqual(base["config"]["scoringWeights"], {"pts": 1.0})
        same = calibration.released_fit_identity(
            copy.deepcopy(histories),
            TeamHistory([team_row(100.0, day="2026-12-11")]),
            {"pts": 1}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertEqual(base["cacheKey"], same["cacheKey"])
        changed_scoring = calibration.released_fit_identity(
            histories, team_history, {"pts": 2}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertNotEqual(base["cacheKey"], changed_scoring["cacheKey"])
        changed_origin = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={"p1": [{"type": "starter", "knownFrom":
                                 "2026-12-11T12:00:00+00:00"}]},
            pace_by_game={("g1", "DEN"): 100.0},
            fit_information_cutoff="2026-12-12T13:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"})
        self.assertNotEqual(base["cacheKey"], changed_origin["cacheKey"])
        self.assertNotIn("C11_RAW", repr(base))

        # C12 manifest/predeclaration/selected-configuration identity is bound
        # by digest without copying large fitManifest/frozen payloads.
        manifest_a = {
            "manifestVersion": "c12-fit-manifest-1",
            "manifestSha256": "c12-manifest-a",
            "predeclarationSha256": "c12-predeclaration-a",
            "selectionGateVersion": "c12-release-gate-1",
            "fitManifest": {
                "manifestSha256": "c12-manifest-a",
                "frozenPredictions": [{"sentinel": "C12_LARGE_PAYLOAD_NOT_COPIED"}],
            },
            "caseIds": ["case-a"],
        }
        manifest_b = dict(manifest_a)
        manifest_b["manifestSha256"] = "c12-manifest-b"
        manifest_b["predeclarationSha256"] = "c12-predeclaration-b"
        with_manifest_a = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={}, pace_by_game={},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"},
            manifest_identity=manifest_a)
        with_manifest_b = calibration.released_fit_identity(
            histories, team_history, {"pts": 1}, "2026-12-11",
            role_events={}, pace_by_game={},
            fit_information_cutoff="2026-12-12T12:00:00+00:00",
            fit_cutoff_source="replay_origin", label_source="db",
            scope={"league": "L", "season": "2026"},
            manifest_identity=manifest_b)
        self.assertNotEqual(with_manifest_a["cacheKey"],
                            with_manifest_b["cacheKey"])
        self.assertNotEqual(with_manifest_a["cacheKey"], base["cacheKey"])
        compact = with_manifest_a["config"]["manifestIdentity"]
        self.assertEqual(compact["manifestSha256"], "c12-manifest-a")
        self.assertEqual(compact["predeclarationSha256"],
                         "c12-predeclaration-a")
        self.assertIn("fitManifestDigest", compact)
        self.assertIn("caseIdentityDigest", compact)
        self.assertNotIn("C12_LARGE_PAYLOAD_NOT_COPIED", repr(with_manifest_a))

        # fit_release normal entry persists fitIdentity through the
        # integrated C12 selection/gate pipeline (patched replay_cases here
        # supplies a bounded synthetic 31-day/310-case cohort).
        import numpy as _np

        def _fit_cases():
            cases = []
            start_day = date(2026, 10, 1)
            for day_index in range(31):
                day = (start_day + timedelta(days=day_index)).isoformat()
                for player_index in range(10):
                    pid = f"p{player_index}"
                    game = f"g{day_index}-{player_index}"
                    center = 20.0 + (player_index % 3)
                    offsets = _np.asarray(
                        [-1.5, -0.9, -0.4, -0.1, 0.1, 0.4, 0.9, 1.5],
                        dtype=float)
                    cases.append(calibration.Case(
                        day, pid, game, float(center),
                        _np.sort(center + offsets),
                        _np.sort(center + offsets),
                        _np.sort(center + offsets), 0.5, {},
                        provenance={
                            "caseId": f"test|{day}|{pid}|{game}",
                            "predictionOrigin": f"{day}T12:00:00+00:00",
                            "labelStatus": "authoritative",
                            "labelRevisionId": f"rev-{day}-{pid}",
                            "labelRevisionHash": f"hash-{day}-{pid}",
                            "scoringVersion": "test",
                        }))
            return cases

        def run_patched_fit(scoring):
            with mock.patch.object(
                    calibration, "replay_cases",
                    side_effect=lambda *args, **kwargs: list(_fit_cases())):
                return calibration.fit_release(
                    histories, team_history, scoring, "2026-10-31",
                    role_events={}, pace_by_game={}, production=False)
        result = run_patched_fit({"pts": 1})
        self.assertIn("fitIdentity", result)
        self.assertEqual(result["fitIdentity"]["fitKind"],
                         "released_calibration_fit")
        self.assertEqual(result["replayProvenance"]["fitIdentity"]["cacheKey"],
                         result["fitIdentity"]["cacheKey"])
        changed = run_patched_fit({"pts": 2})
        self.assertNotEqual(result["fitIdentity"]["cacheKey"],
                            changed["fitIdentity"]["cacheKey"])


if __name__ == "__main__":
    unittest.main()
