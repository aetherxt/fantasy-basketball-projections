"""Tests for model/episode_grade.py (Part I.2 role-episode grading)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from model import episode_grade as eg

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "model" / "fixtures" / "part1_task2"


def load_json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class EpisodeFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_json("episode_fixture.json")
        cls.policy = eg.DEFAULT_POLICY
        cls.targets = eg.build_episode_targets(
            cls.fixture["episodes"], cls.fixture["targets"], policy=cls.policy
        )
        cls.alerts = eg.build_alerts(
            cls.fixture["episodes"],
            cls.targets,
            cls.fixture["forecasts"],
            policy=cls.policy,
            arms=cls.fixture["arms"],
        )
        cls.metrics = eg.grade_episode_alerts(
            cls.alerts,
            cls.fixture["outcomes"],
            episodes=cls.fixture["episodes"],
            policy=cls.policy,
        )
        cls.labels = eg.label_followups(
            cls.fixture["episodes"], cls.fixture["outcomes"], policy=cls.policy
        )["labels"]

    def _group(self, metrics=None, event_type="roleExpansion", block="allBlocks", **kwargs):
        metrics = metrics or self.metrics
        return metrics[block][event_type]

    def _alert(self, player: str, arm: str):
        return next(
            row
            for row in self.alerts
            if row["playerId"] == player and row["arm"] == arm
        )

    # -- keys, channels, targets, alert identity -------------------------

    def test_episode_key_precedence_and_channels(self) -> None:
        self.assertEqual(
            eg.role_episode_key({"episodeKey": "explicit", "playerId": "p"}),
            "explicit",
        )
        self.assertEqual(
            eg.role_episode_key(
                {"roleEpisodeKey": "p|2026-01-10|expansion", "playerId": "p"}
            ),
            "p|2026-01-10|expansion",
        )
        fallback = eg.role_episode_key(
            {"playerId": "p", "triggerDate": "2026-01-10", "direction": "expansion"}
        )
        self.assertEqual(fallback, "p|2026-01-10|expansion")
        self.assertEqual(
            eg.role_episode_key(
                {
                    "playerId": "p",
                    "triggerDate": "2026-01-10",
                    "triggerGameId": "G1",
                    "direction": "expansion",
                },
                include_trigger_game=True,
                prefer_explicit=False,
            ),
            "p|2026-01-10|G1|expansion",
        )
        self.assertEqual(
            eg.role_channels_for_types(["minutes_jump_up"], "expansion"),
            ["minutes"],
        )
        self.assertEqual(
            eg.role_channels_for_types(["opportunity_jump_up"], "expansion"),
            ["opportunity"],
        )
        self.assertEqual(
            eg.role_channels_for_types(["starter_change"], "expansion"), ["minutes"]
        )
        self.assertEqual(
            eg.role_channels_for_types(["minutes_jump_up"], "contraction"), None
        )
        self.assertEqual(
            eg.role_channels_for_types(
                ["minutes_jump_down", "opportunity_jump_down"], "contraction"
            ),
            ["minutes", "opportunity"],
        )
        self.assertIsNone(eg.role_channels_for_types([], "expansion"))

    def test_target_selection_first_five_and_eligibility(self) -> None:
        p1 = [
            row
            for row in self.targets
            if row["episodeKey"] == "role|900001|2026-01-10|TG900001|expansion"
        ]
        self.assertEqual([row["targetOrdinal"] for row in p1], [1, 2, 3, 4, 5])
        self.assertEqual(
            [row["targetDate"] for row in p1],
            ["2026-01-12", "2026-01-14", "2026-01-16", "2026-01-18", "2026-01-20"],
        )
        # 6 eligible target dates exist (including 2026-01-22) but only five are
        # selected; the pre-trigger-unknown row (origin date == trigger date),
        # the lead-3 row and the sixth target row are all excluded.
        self.assertEqual(p1[0]["eligibleTargetDates"], 6)
        self.assertNotIn("2026-01-11", [row["targetDate"] for row in p1])
        self.assertNotIn("2026-01-22", [row["targetDate"] for row in p1])
        self.assertTrue(all(row["originDate"] > "2026-01-10" for row in p1))

    def test_repeated_origins_latest_origin_and_one_alert_per_episode(self) -> None:
        # P3 has three candidate rows for target 2026-01-12: 12:00Z, 12:00Z and
        # 18:00Z.  The latest origin's forecast (21/8.5) does not qualify, so
        # the alert is the second target (ordinal 2), not ordinal 1.
        p3 = [
            row
            for row in self.targets
            if row["episodeKey"] == "role|900003|2026-01-10|TG900003|expansion"
        ]
        self.assertEqual(len(p3), 5)
        self.assertEqual(p3[0]["targetDate"], "2026-01-12")
        self.assertEqual(p3[0]["origin"], "2026-01-11T18:00:00+00:00")
        for arm in ("hmm_current", "online_update"):
            alert = self._alert("900003", arm)
            self.assertTrue(alert["alert"])
            self.assertEqual(alert["alertTargetOrdinal"], 2)
            self.assertEqual(alert["alertTargetDate"], "2026-01-14")
            self.assertEqual(alert["alertElapsedDays"], 3)  # origin 01-13 - trigger 01-10
            self.assertEqual(alert["alertTargetElapsedDays"], 4)
            self.assertEqual(alert["alertForecastIndex"], 2)
            self.assertEqual(alert["alertChannels"], ["minutes"])
        # One row per episode and arm, including no-alert rows.
        self.assertEqual(len(self.alerts), len(self.fixture["episodes"]) * len(self.fixture["arms"]))
        keys = [(row["episodeKey"], row["arm"]) for row in self.alerts]
        self.assertEqual(len(keys), len(set(keys)))

    def test_alert_channel_and_response_delay_fields(self) -> None:
        p1_hmm = self._alert("900001", "hmm_current")
        self.assertTrue(p1_hmm["alert"])
        self.assertEqual(p1_hmm["alertTargetOrdinal"], 1)
        self.assertEqual(p1_hmm["alertTargetDate"], "2026-01-12")
        self.assertEqual(p1_hmm["alertOriginDate"], "2026-01-11")
        self.assertEqual(p1_hmm["alertElapsedDays"], 1)
        self.assertEqual(p1_hmm["alertTargetElapsedDays"], 2)
        self.assertEqual(p1_hmm["alertChannels"], ["minutes"])
        self.assertAlmostEqual(p1_hmm["alertMinutesMedian"], 24.0)
        self.assertAlmostEqual(p1_hmm["alertMeanOpportunity"], 9.0)
        p1_online = self._alert("900001", "online_update")
        self.assertFalse(p1_online["alert"])
        self.assertEqual(p1_online["alertStatus"], "no_alert")
        self.assertIsNone(p1_online["alertTargetOrdinal"])
        self.assertEqual(p1_online["evaluatedTargets"], 5)
        # P9: opportunity-trigger episode qualifies on the opportunity channel only.
        p9 = self._alert("900009", "hmm_current")
        self.assertTrue(p9["alert"])
        self.assertEqual(p9["alertChannels"], ["opportunity"])
        self.assertEqual(p9["alertTargetOrdinal"], 1)

    # -- follow-up labels and DNP / pending / missing --------------------

    def test_followup_labels_complete_partial_censored_and_skips(self) -> None:
        p1 = self.labels["role|900001|2026-01-10|TG900001|expansion"]
        self.assertEqual(p1["followupObserved"], 5)
        self.assertEqual(p1["status"], "complete")
        self.assertTrue(p1["followupComplete"])
        self.assertAlmostEqual(p1["followupMeanMinutes"], 25.6)
        self.assertAlmostEqual(p1["followupMeanOpportunities"], 10.2)
        self.assertTrue(p1["minutesSustained"])
        self.assertTrue(p1["opportunitySustained"])
        self.assertTrue(p1["sustained"])
        self.assertEqual(p1["observedStateCounts"]["dnpSkipped"], 1)
        self.assertEqual(p1["observedStateCounts"]["pendingSkipped"], 1)

        # P5: 3 observed, 3 DNP -> partial 3-4, DNP skipped not zero-filled.
        p5 = self.labels["role|900005|2026-01-10|TG900005|expansion"]
        self.assertEqual(p5["followupObserved"], 3)
        self.assertEqual(p5["status"], "partial")
        self.assertTrue(p5["followupPartial"])
        self.assertFalse(p5["followupComplete"])
        self.assertEqual(p5["observedStateCounts"]["dnpSkipped"], 3)
        self.assertAlmostEqual(p5["followupMeanMinutes"], 25.0)
        self.assertTrue(p5["sustained"])

        # P6: 2 observed -> censored, sustained label None.
        p6 = self.labels["role|900006|2026-01-10|TG900006|expansion"]
        self.assertEqual(p6["followupObserved"], 2)
        self.assertEqual(p6["status"], "censored")
        self.assertTrue(p6["followupCensored"])
        self.assertFalse(p6["evaluable"])
        self.assertIsNone(p6["sustained"])
        self.assertIsNone(p6["sustainedEither"])

        # P4: pending and missing rows are skipped and counted; 3 observed.
        p4 = self.labels["role|900004|2026-01-10|TG900004|expansion"]
        self.assertEqual(p4["followupObserved"], 3)
        self.assertEqual(p4["status"], "partial")
        self.assertEqual(p4["observedStateCounts"]["pendingSkipped"], 1)
        self.assertEqual(p4["observedStateCounts"]["missingSkipped"], 1)
        self.assertAlmostEqual(p4["followupMeanMinutes"], 27.0)
        self.assertAlmostEqual(p4["followupMeanOpportunities"], 11.0)

        # P9: channel separation: minutes fail, opportunity persists.
        p9 = self.labels["role|900009|2026-01-10|TG900009|expansion"]
        self.assertAlmostEqual(p9["followupMeanMinutes"], 15.6)
        self.assertAlmostEqual(p9["followupMeanOpportunities"], 7.4)
        self.assertFalse(p9["minutesSustained"])
        self.assertTrue(p9["opportunitySustained"])
        self.assertFalse(p9["sustained"])  # primary = minutes AND opportunity
        self.assertTrue(p9["sustainedEither"])

        # P10 contraction: symmetric persistence.
        p10 = self.labels["role|900010|2026-01-10|TG900010|contraction"]
        self.assertTrue(p10["minutesSustained"])
        self.assertTrue(p10["opportunitySustained"])
        self.assertFalse(p10["opportunitySustainedDelta"])  # 6.6 > 6.0
        self.assertTrue(p10["sustained"])

    def test_followup_state_denominators(self) -> None:
        ep = self._group()["episodes"]
        self.assertEqual(ep["episodes"], 9)
        self.assertEqual(
            ep["followupObservedDistribution"],
            {"0": 0, "1": 0, "2": 1, "3": 2, "4": 0, "5": 6},
        )
        self.assertEqual(ep["complete5"], 6)
        self.assertEqual(ep["partial3to4"], 2)
        self.assertEqual(ep["censoredLt3"], 1)
        self.assertEqual(ep["evaluable"], 8)
        self.assertEqual(ep["sustainedAll"]["sustained"], 6)
        self.assertEqual(ep["sustainedAll"]["notSustained"], 2)
        self.assertEqual(ep["sustainedAll"]["sustainedEither"], 7)
        self.assertEqual(ep["sustainedAll"]["sustainedMinutes"], 6)
        self.assertEqual(ep["sustainedAll"]["sustainedOpportunity"], 7)
        self.assertEqual(ep["sustainedAll"]["sustainedOpportunityOnly"], 1)
        state = ep["followupStateCounts"]
        self.assertEqual(state["authoritativeObserved"], 38)
        self.assertEqual(state["dnpSkipped"], 5)
        self.assertEqual(state["pendingSkipped"], 2)
        self.assertEqual(state["missingSkipped"], 1)
        self.assertEqual(ep["episodesWithDnpSkips"], 3)

    # -- sustained-expansion metrics and controls ------------------------

    def test_role_expansion_alert_false_and_missed_rates(self) -> None:
        group = self._group()
        hmm = group["arms"]["hmm_current"]
        self.assertEqual(hmm["alerts"]["alerts"], 7)
        self.assertEqual(hmm["alerts"]["alertsWithEvaluableFollowup"], 6)
        self.assertEqual(hmm["alerts"]["alertsOnCensoredFollowup"], 1)  # P6
        self.assertEqual(hmm["alerts"]["alertsOnMissingBaseline"], 0)
        # P1 (durable), P3 (durable), P4 (corrected durable), P5 (partial durable)
        # are true alerts; P2 (isolated spike) and P9 (minutes did not persist)
        # are false; P6's alert is censored and excluded from the false rate.
        self.assertEqual(hmm["falseAlerts"]["trueSustainedAlerts"], 4)
        self.assertEqual(hmm["falseAlerts"]["falseAlerts"], 2)
        self.assertAlmostEqual(
            hmm["falseAlerts"]["falseAlertRateAmongEvaluableAlerts"], 2 / 6
        )
        self.assertAlmostEqual(hmm["falseAlerts"]["falseAlertRateAmongAllAlerts"], 2 / 7)
        # Either-channel sensitivity: only P2 remains false.
        self.assertEqual(
            hmm["falseAlerts"]["sensitivityEitherChannel"]["falseAlerts"], 1
        )
        self.assertAlmostEqual(
            hmm["falseAlerts"]["sensitivityEitherChannel"][
                "falseAlertRateAmongEvaluableAlerts"
            ],
            1 / 6,
        )
        # Alert-channel sensitivity: P9's opportunity alert did persist -> true;
        # only P2 is false.
        self.assertEqual(hmm["falseAlerts"]["sensitivityAlertChannel"]["falseAlerts"], 1)
        # Sustained episodes: P1,P3,P4,P5,P7,P8; with usable forecast all six.
        # P7 (no alert) and P8 (usable no alert) are missed; P1/P4/P5 are
        # detected? P1/P4/P5 are alerts; P3 alert; so missed = P7,P8 = 2.
        self.assertEqual(hmm["sustainedDetection"]["sustainedEpisodes"], 6)
        self.assertEqual(hmm["sustainedDetection"]["sustainedEpisodesWithUsableForecast"], 6)
        self.assertEqual(hmm["sustainedDetection"]["missedSustained"], 2)
        self.assertAlmostEqual(
            hmm["sustainedDetection"]["missedRateAmongSustained"], 2 / 6
        )
        self.assertEqual(hmm["sustainedDetection"]["sustainedEpisodesNoUsableForecast"], 0)

        online = group["arms"]["online_update"]
        # P3 and P7 alert; P8 has no usable forecast anywhere.
        self.assertEqual(online["alerts"]["alerts"], 2)
        self.assertEqual(online["falseAlerts"]["falseAlerts"], 0)
        self.assertEqual(online["falseAlerts"]["trueSustainedAlerts"], 2)
        self.assertEqual(online["sustainedDetection"]["sustainedEpisodes"], 6)
        self.assertEqual(online["sustainedDetection"]["sustainedEpisodesWithUsableForecast"], 5)
        self.assertEqual(online["sustainedDetection"]["sustainedEpisodesNoUsableForecast"], 1)
        self.assertEqual(online["sustainedDetection"]["missedSustained"], 3)  # P1, P4, P5
        self.assertAlmostEqual(
            online["sustainedDetection"]["missedRateAmongSustained"], 3 / 5
        )

    def test_followup_completeness_breakdown(self) -> None:
        hmm = self._group()["arms"]["hmm_current"]
        complete = hmm["byFollowupCompleteness"]["complete5"]
        partial = hmm["byFollowupCompleteness"]["partial3to4"]
        self.assertEqual(complete["episodes"], 6)
        # P9 is a complete episode; alerts in complete: P1, P2, P3, P9 = 4;
        # false in complete: P2, P9 = 2.
        self.assertEqual(complete["alerts"], 4)
        self.assertEqual(complete["falseAlerts"], 2)
        self.assertAlmostEqual(complete["falseAlertRateAmongEvaluableAlerts"], 0.5)
        self.assertEqual(complete["sustained"], 4)  # P1, P3, P7, P8
        self.assertEqual(complete["missedSustained"], 2)  # P7, P8
        self.assertEqual(partial["episodes"], 2)  # P4, P5
        self.assertEqual(partial["alerts"], 2)
        self.assertEqual(partial["falseAlerts"], 0)
        self.assertAlmostEqual(partial["falseAlertRateAmongEvaluableAlerts"], 0.0)
        self.assertEqual(partial["sustained"], 2)
        self.assertEqual(partial["missedSustained"], 0)

    def test_controls_comparison(self) -> None:
        blocks = self.metrics["allBlocks"]
        spike = blocks["oneGameSpike"]
        self.assertEqual(spike["episodes"]["episodes"], 1)
        self.assertEqual(spike["arms"]["hmm_current"]["alerts"]["alerts"], 1)
        self.assertEqual(spike["arms"]["hmm_current"]["falseAlerts"]["falseAlerts"], 1)
        self.assertAlmostEqual(
            spike["arms"]["hmm_current"]["falseAlerts"][
                "falseAlertRateAmongEvaluableAlerts"
            ],
            1.0,
        )
        self.assertEqual(spike["arms"]["online_update"]["alerts"]["alerts"], 0)

        stable = blocks["stableRole"]
        self.assertEqual(stable["episodes"]["sustainedAll"]["sustained"], 1)
        self.assertEqual(stable["arms"]["hmm_current"]["alerts"]["alerts"], 0)
        self.assertEqual(stable["arms"]["hmm_current"]["sustainedDetection"]["missedSustained"], 1)
        self.assertEqual(stable["arms"]["online_update"]["alerts"]["alerts"], 1)
        self.assertEqual(stable["arms"]["online_update"]["falseAlerts"]["falseAlerts"], 0)

        for event_type in ("hotShootingTrigger", "overtimeTrigger", "teammateAbsenceOpening"):
            group = blocks[event_type]
            self.assertEqual(group["episodes"]["sustainedAll"]["sustained"], 0)
            self.assertEqual(group["episodes"]["sustainedAll"]["notSustained"], 1)
            self.assertEqual(
                group["arms"]["hmm_current"]["falseAlerts"]["falseAlerts"], 1
            )
        self.assertEqual(blocks["overtimeTrigger"]["arms"]["online_update"]["falseAlerts"]["falseAlerts"], 1)
        self.assertEqual(blocks["hotShootingTrigger"]["arms"]["online_update"]["alerts"]["alerts"], 1)
        self.assertEqual(blocks["teammateAbsenceOpening"]["arms"]["online_update"]["alerts"]["alerts"], 0)

        contraction = blocks["roleContraction"]
        self.assertEqual(contraction["episodes"]["sustainedAll"]["sustained"], 1)
        self.assertEqual(contraction["arms"]["hmm_current"]["alerts"]["alerts"], 1)
        self.assertEqual(contraction["arms"]["hmm_current"]["falseAlerts"]["falseAlerts"], 0)
        self.assertEqual(contraction["arms"]["online_update"]["alerts"]["alerts"], 0)
        self.assertEqual(contraction["arms"]["online_update"]["sustainedDetection"]["missedSustained"], 1)

    def test_response_delay_aggregate(self) -> None:
        delay = self._group()["arms"]["hmm_current"]["responseDelay"]
        self.assertEqual(delay["ordinalDistribution"]["1"], 6)
        self.assertEqual(delay["ordinalDistribution"]["2"], 1)
        self.assertEqual(delay["elapsedDays"]["median"], 1.0)
        self.assertEqual(delay["elapsedDays"]["count"], 7)
        self.assertEqual(delay["alertChannels"]["minutesOnly"], 6)
        self.assertEqual(delay["alertChannels"]["opportunityOnly"], 1)
        self.assertEqual(delay["crossBlockAlerts"], 0)

    # -- late / corrected finals and retention ---------------------------

    def test_corrected_final_followup_as_of_and_authoritative_sensitivity(self) -> None:
        # P4 third follow-up appearance: provisional r1 (known 01-16) vs
        # corrected authoritative r2 (known 01-20).  Default (latest) -> 28 min.
        p4 = self.labels["role|900004|2026-01-10|TG900004|expansion"]
        self.assertEqual(
            p4["followupOutcomeIds"][2], "2026-01-15|O20260115|900004"
        )
        self.assertEqual(p4["followupRevisionIds"][2], "r2")
        self.assertAlmostEqual(p4["followupMeanMinutes"], 27.0)

        # Snapshot as of 2026-01-18: r2 not yet known -> provisional r1 counts
        # as observed by default; mean drops below the +4.0 cutoff -> P4 is not
        # sustained and hmm_current's P4 alert becomes a false alert.
        old = eg.grade_episode_alerts(
            self.alerts,
            self.fixture["outcomes"],
            episodes=self.fixture["episodes"],
            policy=self.policy.with_overrides(label_as_of="2026-01-18T00:00:00+00:00"),
        )
        group_old = old["allBlocks"]["roleExpansion"]
        self.assertEqual(group_old["episodes"]["sustainedAll"]["sustained"], 5)
        self.assertEqual(group_old["episodes"]["sustainedAll"]["notSustained"], 3)
        p4_old = eg.label_followups(
            self.fixture["episodes"],
            self.fixture["outcomes"],
            policy=self.policy.with_overrides(label_as_of="2026-01-18T00:00:00+00:00"),
        )["labels"]["role|900004|2026-01-10|TG900004|expansion"]
        self.assertAlmostEqual(p4_old["followupMeanMinutes"], (26 + 27 + 18) / 3)
        self.assertEqual(p4_old["observedStateCounts"]["provisionalObserved"], 1)
        self.assertFalse(p4_old["sustained"])
        self.assertEqual(
            group_old["arms"]["hmm_current"]["falseAlerts"]["falseAlerts"], 3
        )
        self.assertEqual(
            group_old["arms"]["hmm_current"]["falseAlerts"]["evaluableAlerts"], 6
        )

        # Authoritative-only follow-up at the same snapshot: provisional r1 is
        # skipped as pending -> P4 has only 2 observed appearances -> censored;
        # its alert is reported on censored follow-up, not counted false.
        auth = eg.grade_episode_alerts(
            self.alerts,
            self.fixture["outcomes"],
            episodes=self.fixture["episodes"],
            policy=self.policy.with_overrides(
                followup_requires_authoritative=True,
                label_as_of="2026-01-18T00:00:00+00:00",
            ),
        )
        group_auth = auth["allBlocks"]["roleExpansion"]
        self.assertEqual(
            group_auth["episodes"]["followupObservedDistribution"],
            {"0": 0, "1": 0, "2": 2, "3": 1, "4": 0, "5": 6},
        )
        self.assertEqual(
            group_auth["arms"]["hmm_current"]["alerts"]["alertsOnCensoredFollowup"], 2
        )
        self.assertEqual(
            group_auth["arms"]["hmm_current"]["falseAlerts"]["falseAlerts"], 2
        )
        self.assertEqual(
            group_auth["arms"]["hmm_current"]["falseAlerts"]["evaluableAlerts"], 5
        )

        # Late labels never change the alert table: alerts are built from
        # forecasts/episodes/targets only and are identical regardless of the
        # outcome snapshot used for grading.
        alerts_without_labels = eg.build_alerts(
            self.fixture["episodes"],
            self.targets,
            self.fixture["forecasts"],
            policy=self.policy,
            arms=self.fixture["arms"],
        )
        self.assertEqual(alerts_without_labels, self.alerts)

    def test_repeated_grading_same_revision_is_idempotent(self) -> None:
        again = eg.grade_episode_alerts(
            self.alerts,
            self.fixture["outcomes"],
            episodes=self.fixture["episodes"],
            policy=self.policy,
        )
        self.assertEqual(again, self.metrics)


class ForecastAndEligibilityTests(unittest.TestCase):
    def test_classify_forecast_row(self) -> None:
        self.assertTrue(eg.classify_forecast_row(True, True, "usable", "")["usable"])
        fallback = eg.classify_forecast_row(True, True, "fallback", "")
        self.assertTrue(fallback["fallback"])
        self.assertFalse(fallback["usable"])
        unavailable = eg.classify_forecast_row(True, True, "unavailable", "")
        self.assertTrue(unavailable["unavailable"])
        self.assertFalse(unavailable["usable"])
        absent = eg.classify_forecast_row(False, True, "usable", "")
        self.assertFalse(absent["usable"])
        bad_draws = eg.classify_forecast_row(True, False, "usable", "")
        self.assertFalse(bad_draws["usable"])

    def test_forecast_summary_from_draws_and_means(self) -> None:
        summary = eg.forecast_summary(
            {
                "present": True,
                "minutesDraws": [10.0, 20.0, 30.0],
                "opportunityDraws": [4.0, 6.0, 8.0],
            }
        )
        self.assertTrue(summary["usable"])
        self.assertAlmostEqual(summary["minutesMedian"], 20.0)
        self.assertAlmostEqual(summary["meanOpportunity"], 6.0)
        summary = eg.forecast_summary(
            {"usable": True, "fgaMean": 8.0, "ftaMean": 5.0, "astMean": 2.0,
             "minutesMedian": 24.0}
        )
        self.assertAlmostEqual(summary["meanOpportunity"], 8.0 + 0.44 * 5.0 + 2.0)
        self.assertAlmostEqual(summary["minutesMedian"], 24.0)
        # Unusable rows expose no forecast values even if numbers are present.
        hidden = eg.forecast_summary(
            {"usable": False, "minutesMedian": 30.0, "meanOpportunity": 12.0}
        )
        self.assertFalse(hidden["usable"])
        self.assertIsNone(hidden["minutesMedian"])
        self.assertIsNone(hidden["meanOpportunity"])
        # NaN draw invalidates an explicitly usable row.
        nan_row = eg.forecast_summary(
            {"usable": True, "minutesDraws": [10.0, float("nan")]}
        )
        self.assertFalse(nan_row["usable"])

    def test_h24_primary_lead_flags(self) -> None:
        self.assertTrue(eg.is_primary_lead_target({"isH24": True, "leadOffsetDays": 7}))
        self.assertFalse(eg.is_primary_lead_target({"isH24": False, "leadOffsetDays": 1}))
        self.assertTrue(eg.is_primary_lead_target({"primaryLead": True}))
        self.assertTrue(eg.is_primary_lead_target({"leadOffsetDays": 1}))
        self.assertFalse(eg.is_primary_lead_target({"leadOffsetDays": 3}))
        self.assertTrue(eg.is_primary_lead_target({"leadWindow": "H24"}))
        # No lead metadata: assumed already filtered to the primary lead.
        self.assertTrue(eg.is_primary_lead_target({}))

    def test_trigger_known_timestamp_rule_for_real_h24(self) -> None:
        episode = {
            "episodeKey": "role|p|2026-01-15|TG|expansion",
            "playerId": "p",
            "triggerDate": "2026-01-15",
            "triggerKnownAt": "2026-01-16T04:30:00+00:00",
            "trailingMinutesMean": 20.0,
            "trailingOpportunityMean": 8.0,
            "direction": "expansion",
            "triggerTypes": ["minutes_jump_up"],
        }
        policy = eg.DEFAULT_POLICY.with_overrides(trigger_known_rule="timestamp")
        # H24 origin = tipoff - 24h.  A target-1 trigger game that finished at
        # 04:30Z on the origin day is NOT known at a 00:00Z origin.
        before = {
            "caseId": "c1", "playerId": "p", "targetDate": "2026-01-17",
            "origin": "2026-01-16T00:00:00+00:00", "isH24": True,
        }
        after = {
            "caseId": "c2", "playerId": "p", "targetDate": "2026-01-18",
            "origin": "2026-01-17T00:00:00+00:00", "isH24": True,
        }
        self.assertFalse(eg.origin_knows_trigger(episode, before, policy))
        self.assertTrue(eg.origin_knows_trigger(episode, after, policy))
        # Date rule would accept both because triggerDate < originDate; that is
        # why real H24 capture must use the timestamp rule / triggerKnownAt.
        date_policy = eg.DEFAULT_POLICY.with_overrides(trigger_known_rule="date")
        self.assertTrue(eg.origin_knows_trigger(episode, before, date_policy))
        # Timestamp rule refuses targets without both timestamps.
        self.assertFalse(
            eg.origin_knows_trigger(
                {"triggerDate": "2026-01-15", "playerId": "p", "trailingMinutesMean": 20.0},
                before,
                policy,
            )
        )
        # Targets on or before the trigger date are never eligible.
        same_day = {
            "caseId": "c3", "playerId": "p", "targetDate": "2026-01-15",
            "origin": "2026-01-17T00:00:00+00:00", "isH24": True,
        }
        self.assertFalse(eg.origin_knows_trigger(episode, same_day, policy))

    def test_build_alerts_from_forecasts_case_metadata(self) -> None:
        fixture = load_json("episode_fixture.json")
        episodes = [
            e for e in fixture["episodes"] if e["eventType"] == "roleExpansion"
        ]
        forecast_rows = []
        targets_by_case = {
            row["caseId"]: row for row in eg.build_episode_targets(
                episodes, fixture["targets"], policy=eg.DEFAULT_POLICY
            )
        }
        for arm, records in fixture["forecasts"].items():
            for case_id, record in records.items():
                target = targets_by_case.get(case_id)
                if target is None:
                    continue
                forecast_rows.append(
                    {
                        "arm": arm,
                        "caseId": case_id,
                        "usable": record["usable"],
                        "minutesMedian": record["minutesMedian"],
                        "meanOpportunity": record["meanOpportunity"],
                        **{
                            key: target[key]
                            for key in (
                                "playerId", "targetDate", "origin", "originDate",
                                "isH24", "leadOffsetDays", "roleForecastIndex",
                                "season",
                            )
                            if key in target
                        },
                        "block": target.get("targetBlock", target.get("block")),
                    }
                )
        # Cover every raw candidate target row without a forecast (including
        # P1's sixth target date, the pre-trigger-unknown row and the lead-3
        # row) so the forecast-row universe matches the raw case universe; a
        # missing forecast is represented by an unusable row.
        covered = {row["caseId"] for row in forecast_rows}
        for raw in fixture["targets"]:
            if raw["caseId"] in covered:
                continue
            if raw["playerId"] not in {e["playerId"] for e in episodes}:
                continue
            forecast_rows.append(
                {
                    "arm": "hmm_current",
                    "caseId": raw["caseId"],
                    "usable": False,
                    "minutesMedian": None,
                    "meanOpportunity": None,
                    **{
                        key: raw[key]
                        for key in (
                            "playerId", "targetDate", "origin", "originDate",
                            "isH24", "leadOffsetDays", "roleForecastIndex",
                            "block", "season",
                        )
                        if key in raw
                    },
                }
            )
        alerts = eg.build_alerts_from_forecasts(
            episodes, forecast_rows, policy=eg.DEFAULT_POLICY, arms=fixture["arms"]
        )
        direct = eg.build_alerts(
            episodes,
            eg.build_episode_targets(
                episodes, fixture["targets"], policy=eg.DEFAULT_POLICY
            ),
            fixture["forecasts"],
            policy=eg.DEFAULT_POLICY,
            arms=fixture["arms"],
        )
        key = lambda row: (row["episodeKey"], row["arm"])
        self.assertEqual(
            {key(row): row for row in alerts}, {key(row): row for row in direct}
        )


class LabelRevisionAndBaselineTests(unittest.TestCase):
    def test_freeze_trailing_baseline_excludes_trigger_and_later_rows(self) -> None:
        rows = []
        for index in range(10):
            day = f"2026-01-{index + 1:02d}"
            rows.append(
                {
                    "playerId": "p",
                    "targetDate": day,
                    "gameId": f"G{index}",
                    "minutes": 10.0 + index,
                    "fga": 5.0 + index,
                    "fta": 0.0,
                    "ast": 1.0,
                    "fpts": 10.0 + 2.0 * index,
                    "state": "authoritative_played",
                }
            )
        baseline = eg.freeze_trailing_baseline(
            rows, trigger_date="2026-01-09", trigger_game_id="G8"
        )
        # Prior-5 rows are 01-04..01-08 -> minutes 13..17 -> mean 15.0.
        self.assertAlmostEqual(baseline["trailingMinutesMean"], 15.0)
        # Prior-8 rows are 01-01..01-08 -> opportunities 6..13 -> mean 9.5.
        self.assertAlmostEqual(baseline["trailingOpportunityMean"], 9.5)
        # Prior-8 FPTS 10,12,...,24 -> mean 17.0.
        self.assertAlmostEqual(baseline["trailingFptsMean"], 17.0)
        self.assertEqual(baseline["priorPlayedRows"], 8)
        # The trigger row itself (01-09) and later rows never enter the baseline.
        self.assertEqual(
            baseline,
            eg.freeze_trailing_baseline(
                rows[:-1], trigger_date="2026-01-09", trigger_game_id="G8"
            ),
        )
        short = eg.freeze_trailing_baseline(rows[:4], trigger_date="2026-01-05")
        self.assertIsNone(short["trailingMinutesMean"])
        self.assertIsNone(short["trailingOpportunityMean"])
        self.assertIsNone(short["trailingFptsMean"])

    def test_label_revision_resolution(self) -> None:
        base = {
            "outcomeId": "o1",
            "playerId": "p",
            "targetDate": "2026-01-12",
            "gameId": "G1",
            "minutes": 20.0,
            "state": "provisional_played",
        }
        revised = {
            **base,
            "minutes": 28.0,
            "state": "authoritative_played",
            "labelRevisionId": "r2",
            "labelKnownFrom": "2026-01-20T00:00:00+00:00",
        }
        first = {
            **base,
            "labelRevisionId": "r1",
            "labelKnownFrom": "2026-01-16T00:00:00+00:00",
        }
        latest = eg.resolve_label_revisions([first, revised])
        self.assertEqual(len(latest["rows"]), 1)
        self.assertEqual(latest["rows"][0]["_effectiveRevisionId"], "r2")
        self.assertAlmostEqual(latest["rows"][0]["minutes"], 28.0)
        self.assertEqual(latest["provenance"]["supersededRevisions"], 1)

        old = eg.resolve_label_revisions(
            [first, revised], as_of="2026-01-18T00:00:00+00:00"
        )
        self.assertEqual(old["rows"][0]["_effectiveRevisionId"], "r1")
        self.assertAlmostEqual(old["rows"][0]["minutes"], 20.0)

        before = eg.resolve_label_revisions(
            [first], as_of="2026-01-10T00:00:00+00:00"
        )
        self.assertEqual(before["rows"], [])
        self.assertEqual(before["provenance"]["notYetKnownKeys"], 1)

        # Identical duplicate rows collapse.
        dup = eg.resolve_label_revisions([revised, dict(revised)])
        self.assertEqual(len(dup["rows"]), 1)
        self.assertEqual(dup["provenance"]["duplicateRowsCollapsed"], 1)

        # Same key and explicit revision id with different payload -> conflict.
        conflict = dict(revised)
        conflict["minutes"] = 31.0
        with self.assertRaises(eg.LabelRevisionConflict):
            eg.resolve_label_revisions([revised, conflict])

        # Implicit revisions (no revision ids) resolve by known-from/order.
        imp_a = {**base, "minutes": 20.0, "labelKnownFrom": "2026-01-16T00:00:00+00:00"}
        imp_b = {**base, "minutes": 28.0, "labelKnownFrom": "2026-01-20T00:00:00+00:00"}
        implicit = eg.resolve_label_revisions([imp_a, imp_b])
        self.assertEqual(len(implicit["rows"]), 1)
        self.assertAlmostEqual(implicit["rows"][0]["minutes"], 28.0)

        # Resolving twice is deterministic / idempotent.
        self.assertEqual(
            eg.resolve_label_revisions([first, revised]),
            eg.resolve_label_revisions([first, revised]),
        )


class CaseLevelFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = load_json("case_level_fixture.json")
        cls.policy = eg.DEFAULT_POLICY
        cls.result = eg.grade_next_game_metric(
            cls.fixture["labels"],
            cls.fixture["forecasts"],
            blocks=["confirmation"],
            arms=cls.fixture["arms"],
            policy=cls.policy,
        )
        cls.case_level = cls.result["byBlock"]["confirmation"]["caseLevel"]
        cls.early = cls.result["byBlock"]["confirmation"]["earlyResponse"]["role"]

    def _case(self, cohort, arm, subset="all", case_level=None):
        case_level = case_level or self.case_level
        return case_level[cohort]["primaryLead"][subset]["arms"][arm]

    def test_role_expansion_case_level_counts(self) -> None:
        for arm in ("hmm_current", "online_update"):
            stats = self._case("roleExpansion", arm)
            # Eligible excludes the DNP target, the provisional target, the
            # missing-baseline target and the lead-3 case (15 authoritative
            # eligible cases remain, including 5 contraction? no: contraction
            # is not in the roleExpansion cohort; 15 = E1 5 + E3 5 + R2/R4/R5
            # + W1 + X1 = 15).
            self.assertEqual(stats["eligibleCases"], 15)
        hmm = self._case("roleExpansion", "hmm_current")
        self.assertEqual(hmm["usableCases"], 15)
        self.assertEqual(hmm["upwardRevisionCases"], 10)
        self.assertEqual(hmm["falseBreakoutCases"], 3)
        self.assertEqual(hmm["minutesUpwardCases"], 8)
        self.assertEqual(hmm["opportunityUpwardCases"], 4)
        self.assertEqual(hmm["minutesBreakoutCases"], 3)
        self.assertEqual(hmm["opportunityBreakoutCases"], 2)
        self.assertAlmostEqual(hmm["upwardRevisionRateAmongUsable"], 10 / 15)
        self.assertAlmostEqual(hmm["falseBreakoutRateAmongUpward"], 0.3)
        self.assertAlmostEqual(hmm["falseBreakoutRateAmongUsable"], 0.2)
        self.assertAlmostEqual(hmm["falseBreakoutRatePerEligible"], 0.2)
        self.assertAlmostEqual(hmm["unweightedFalseBreakoutRateAmongUpward"], 0.3)

        online = self._case("roleExpansion", "online_update")
        # E1 h5 forecast is absent -> one eligible case without usable forecast.
        self.assertEqual(online["usableCases"], 14)
        self.assertEqual(online["upwardRevisionCases"], 4)
        self.assertEqual(online["falseBreakoutCases"], 2)
        self.assertAlmostEqual(online["falseBreakoutRateAmongUpward"], 0.5)

    def test_boundary_and_corrected_final_in_case_level(self) -> None:
        # R4 is at the exact +3.0 / +4.0 / +2.0 boundary: upward, not false.
        # R5 uses the corrected r2 row by default: upward, not false.
        role = self.case_level["roleExpansion"]["primaryLead"]["all"]["arms"]
        # 3 false: E1 h1 (realized minutes 22), W1 (20/9), X1 (17/9).
        # If R4 or R5 were misclassified the count would be 4 or 5.
        self.assertEqual(role["hmm_current"]["falseBreakoutCases"], 3)
        self.assertEqual(role["hmm_current"]["falseBreakoutRateAmongUpward"], 0.3)

        # label_as_of 2026-01-14 pins R5 to r1 (18 min): false breakout.
        old = eg.grade_next_game_metric(
            self.fixture["labels"],
            self.fixture["forecasts"],
            blocks=["confirmation"],
            arms=self.fixture["arms"],
            policy=self.policy.with_overrides(label_as_of="2026-01-14T00:00:00+00:00"),
        )
        old_role = old["byBlock"]["confirmation"]["caseLevel"]["roleExpansion"][
            "primaryLead"
        ]["all"]["arms"]
        self.assertEqual(old_role["hmm_current"]["falseBreakoutCases"], 4)
        self.assertEqual(old_role["online_update"]["falseBreakoutCases"], 3)
        self.assertEqual(old_role["hmm_current"]["upwardRevisionCases"], 10)
        self.assertEqual(old_role["online_update"]["upwardRevisionCases"], 4)

    def test_control_and_stable_cohorts(self) -> None:
        hmm_spike = self._case("oneGameSpike", "hmm_current")
        self.assertEqual(hmm_spike["eligibleCases"], 2)  # C1 + X1
        self.assertEqual(hmm_spike["upwardRevisionCases"], 2)
        self.assertEqual(hmm_spike["falseBreakoutCases"], 2)
        self.assertAlmostEqual(hmm_spike["falseBreakoutRateAmongUpward"], 1.0)
        # noRoleChange excludes X1 (roleChange=true) -> only C1.
        hmm_spike_no = self._case("oneGameSpike", "hmm_current", "noRoleChange")
        self.assertEqual(hmm_spike_no["eligibleCases"], 1)
        self.assertEqual(hmm_spike_no["upwardRevisionCases"], 1)
        self.assertEqual(hmm_spike_no["falseBreakoutCases"], 1)
        online_spike = self._case("oneGameSpike", "online_update")
        self.assertEqual(online_spike["eligibleCases"], 2)
        self.assertEqual(online_spike["upwardRevisionCases"], 1)
        self.assertEqual(online_spike["falseBreakoutCases"], 1)
        online_spike_no = self._case("oneGameSpike", "online_update", "noRoleChange")
        self.assertEqual(online_spike_no["upwardRevisionCases"], 0)
        self.assertIsNone(online_spike_no["falseBreakoutRateAmongUpward"])

        hmm_over = self._case("overtimeTrigger", "hmm_current")
        self.assertEqual(hmm_over["eligibleCases"], 1)
        self.assertEqual(hmm_over["upwardRevisionCases"], 1)
        self.assertEqual(hmm_over["falseBreakoutCases"], 1)
        self.assertEqual(hmm_over["minutesUpwardCases"], 1)
        self.assertEqual(hmm_over["opportunityUpwardCases"], 0)

        hmm_hot = self._case("hotShootingTrigger", "hmm_current")
        self.assertEqual(hmm_hot["upwardRevisionCases"], 0)
        self.assertEqual(hmm_hot["falseBreakoutCases"], 0)
        online_hot = self._case("hotShootingTrigger", "online_update")
        self.assertEqual(online_hot["upwardRevisionCases"], 1)
        self.assertEqual(online_hot["falseBreakoutCases"], 1)

        hmm_team = self._case("teammateAbsenceOpening", "hmm_current")
        self.assertEqual(hmm_team["eligibleCases"], 1)
        self.assertEqual(hmm_team["upwardRevisionCases"], 1)
        self.assertEqual(hmm_team["falseBreakoutCases"], 1)

        for arm in ("hmm_current", "online_update"):
            stable = self._case("stableRole", arm)
            self.assertEqual(stable["eligibleCases"], 1)
            self.assertEqual(stable["upwardRevisionCases"], 0)
            self.assertEqual(stable["falseBreakoutCases"], 0)
            self.assertIsNone(stable["falseBreakoutRateAmongUpward"])

        hmm_all = self._case("allEligible", "hmm_current")
        self.assertEqual(hmm_all["eligibleCases"], 26)
        self.assertEqual(hmm_all["usableCases"], 26)
        self.assertEqual(hmm_all["upwardRevisionCases"], 14)
        self.assertEqual(hmm_all["falseBreakoutCases"], 7)
        self.assertAlmostEqual(hmm_all["falseBreakoutRateAmongUpward"], 0.5)
        hmm_all_no = self._case("allEligible", "hmm_current", "noRoleChange")
        self.assertEqual(hmm_all_no["eligibleCases"], 6)
        self.assertEqual(hmm_all_no["upwardRevisionCases"], 4)
        self.assertEqual(hmm_all_no["falseBreakoutCases"], 4)
        online_all = self._case("allEligible", "online_update")
        self.assertEqual(online_all["eligibleCases"], 26)
        self.assertEqual(online_all["usableCases"], 25)
        self.assertEqual(online_all["upwardRevisionCases"], 8)
        self.assertEqual(online_all["falseBreakoutCases"], 6)
        online_all_no = self._case("allEligible", "online_update", "noRoleChange")
        self.assertEqual(online_all_no["eligibleCases"], 6)
        self.assertEqual(online_all_no["upwardRevisionCases"], 4)
        self.assertEqual(online_all_no["falseBreakoutCases"], 4)

    def test_early_response_expansion_and_contraction(self) -> None:
        hmm = self.early["expansion"]["arms"]["hmm_current"]
        self.assertEqual(hmm["episodesDefined"], 10)
        self.assertEqual(hmm["episodesWithUsableForecast"], 9)
        self.assertEqual(hmm["episodesMissingBaseline"], 1)  # T1
        self.assertEqual(hmm["metWithin5"], 8)
        self.assertEqual(hmm["censoredByH5"], 1)  # E3 never moves
        self.assertEqual(hmm["censoredInsufficientForecasts"], 0)
        self.assertEqual(hmm["updatesDistribution"]["1"], 8)
        self.assertAlmostEqual(hmm["medianUpdatesToCriterion"], 1.0)
        self.assertAlmostEqual(hmm["medianElapsedDays"], 1.0)
        self.assertAlmostEqual(hmm["metWithin5Rate"], 8 / 9)
        self.assertEqual(
            hmm["elapsedDaysDefinition"],
            "UTC date of the first criterion-meeting forecast origin minus "
            "the role trigger date",
        )

        online = self.early["expansion"]["arms"]["online_update"]
        self.assertEqual(online["episodesDefined"], 10)
        self.assertEqual(online["episodesWithUsableForecast"], 9)
        self.assertEqual(online["episodesMissingBaseline"], 1)
        self.assertEqual(online["metWithin5"], 7)
        self.assertEqual(online["censoredByH5"], 1)  # E3
        self.assertEqual(online["censoredInsufficientForecasts"], 1)  # P1 one-horizon
        self.assertEqual(online["updatesDistribution"]["1"], 6)
        self.assertEqual(online["updatesDistribution"]["2"], 1)  # E1 meets at h2
        self.assertAlmostEqual(online["metWithin5RateAmongCompleteEpisodes"], 7 / 8)
        self.assertAlmostEqual(online["medianUpdatesToCriterion"], 1.0)
        self.assertAlmostEqual(online["medianElapsedDays"], 1.0)

        hmm_c = self.early["contraction"]["arms"]["hmm_current"]
        self.assertEqual(hmm_c["episodesDefined"], 1)
        self.assertEqual(hmm_c["metWithin5"], 1)
        self.assertEqual(hmm_c["updatesDistribution"]["1"], 1)
        online_c = self.early["contraction"]["arms"]["online_update"]
        self.assertEqual(online_c["metWithin5"], 1)
        self.assertEqual(online_c["updatesDistribution"]["2"], 1)
        self.assertAlmostEqual(online_c["medianUpdatesToCriterion"], 2.0)
        self.assertAlmostEqual(online_c["medianElapsedDays"], 3.0)

    def test_case_weighted_rates_match_unweighted(self) -> None:
        # All fixture cases carry caseWeight 1/3, so weighted and unweighted
        # rates coincide (the same identity holds on the retained Task 2 data).
        stats = self._case("roleExpansion", "hmm_current")
        self.assertAlmostEqual(
            stats["falseBreakoutRateAmongUpward"],
            stats["unweightedFalseBreakoutRateAmongUpward"],
        )
        self.assertAlmostEqual(
            stats["upwardRevisionRateAmongUsable"],
            stats["unweightedUpwardRevisionRateAmongUsable"],
        )
        self.assertAlmostEqual(stats["eligibleWeightSum"], 15 / 3)
        self.assertAlmostEqual(stats["upwardRevisionWeightSum"], 10 / 3)
        self.assertAlmostEqual(stats["falseBreakoutWeightSum"], 3 / 3)


if __name__ == "__main__":
    unittest.main()
