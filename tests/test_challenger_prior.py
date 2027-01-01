"""Focused tests for the Part II.1 comparable-player opening-role prior.

The synthetic bundle has 26 2025 rookies (draft bands top3 / lottery /
late_first / second / undrafted, ages 19-26) with ten career games each and 12
veterans with twelve games each.  It is small, deterministic and independent of
the replay database: the real-data diagnostic lives under
``implementation/prospective-2027/part-2-task-1/`` and is not required here.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import challenger_prior as cp  # noqa: E402
from model import online_role_eval as oe  # noqa: E402
from model import prospective_eval as pe  # noqa: E402

FIXTURE_DIR = ROOT / "model/fixtures/prospective-2027/prior"
TEST_PARAMS = {
    "minutesHalfLifeDays": 45,
    "rateHalfLifeDays": 60,
    "conversionHalfLifeDays": 1000,
    "minutesPriorGames": 2,
    "ratePriorMinutes": 60,
    "conversionPriorAttempts": 100,
    "sigmaS0": 5,
    "sigmaS1": 15,
    "returnHalfLifeMultiplier": 3.0,
    "returnExtraSigma": 2.5,
    "returnSigmaDecay": 0.6,
}
FIXTURE_SHRINKAGE = {
    "kappaMinutes": 2.0,
    "kappaRateMinutes": 240.0,
    "kappaConversionAttempts": 100.0,
    "coldStartSigmaScale": 0.25,
}
FOLD_CUTOFF = "2025-11-15"
TARGET_DAY = "2025-11-22"
DATES = (
    "2025-10-21", "2025-10-23", "2025-10-25", "2025-10-27", "2025-10-29",
    "2025-10-31", "2025-11-02", "2025-11-04", "2025-11-06", "2025-11-08",
    "2025-11-10", "2025-11-12",
)
# (player, birthdate, status, draftYear, round, number, minutes, position)
ROOKIE_SPECS = [
    ("r01", "2005-06-01", "drafted", 2025, 1, 1, 30, "G"),
    ("r02", "2005-04-01", "drafted", 2025, 1, 2, 28, "G"),
    ("r03", "2005-08-01", "drafted", 2025, 1, 3, 26, "F"),
    ("r04", "2005-02-01", "drafted", 2025, 1, 4, 22, "C"),
    ("r05", "2005-05-01", "drafted", 2025, 1, 5, 26, "F"),
    ("r06", "2005-07-01", "drafted", 2025, 1, 6, 24, "F"),
    ("r07", "2005-03-01", "drafted", 2025, 1, 7, 22, "C"),
    ("r08", "2005-01-15", "drafted", 2025, 1, 8, 20, "G"),
    ("r09", "2004-03-01", "drafted", 2025, 1, 9, 24, "G"),
    ("r10", "2004-04-01", "drafted", 2025, 1, 10, 22, "G"),
    ("r11", "2004-05-01", "drafted", 2025, 1, 11, 20, "F"),
    ("r12", "2004-06-01", "drafted", 2025, 1, 12, 18, "C"),
    ("r13", "2004-01-01", "drafted", 2025, 1, 15, 18, "F"),
    ("r14", "2004-02-01", "drafted", 2025, 1, 18, 16, "G"),
    ("r15", "2004-03-15", "drafted", 2025, 1, 22, 14, "C"),
    ("r16", "2004-04-15", "drafted", 2025, 1, 28, 12, "F"),
    ("r17", "2002-03-01", "drafted", 2025, 2, 31, 14, "G"),
    ("r18", "2002-04-01", "drafted", 2025, 2, 35, 12, "F"),
    ("r19", "2002-05-01", "drafted", 2025, 2, 40, 10, "C"),
    ("r20", "2000-03-01", "drafted", 2025, 2, 45, 10, "G"),
    ("r21", "2000-04-01", "drafted", 2025, 2, 50, 8, "F"),
    ("r22", "2000-05-01", "drafted", 2025, 2, 55, 6, "F"),
    ("r23", "2002-06-01", "undrafted", None, None, None, 12, "G"),
    ("r24", "2002-07-01", "undrafted", None, None, None, 10, "F"),
    ("r25", "2002-08-01", "undrafted", None, None, None, 8, "C"),
    ("r26", "2002-09-01", "undrafted", None, None, None, 6, "G"),
]
# (player, birthdate, status, draftYear, round, number, minutes, position)
VET_SPECS = [
    ("v01", "1994-03-01", "drafted", 2014, 1, 2, 34, "F"),
    ("v02", "1994-05-01", "drafted", 2014, 1, 5, 32, "G"),
    ("v03", "1996-03-01", "drafted", 2018, 1, 20, 28, "F"),
    ("v04", "1996-04-01", "drafted", 2018, 2, 40, 26, "G"),
    ("v05", "1999-03-01", "drafted", 2021, 2, 45, 24, "F"),
    ("v06", "1999-04-01", "drafted", 2021, 2, 50, 22, "C"),
    ("v07", "2001-03-01", "drafted", 2023, 1, 8, 20, "G"),
    ("v08", "2001-04-01", "drafted", 2023, 1, 10, 18, "F"),
    ("v09", "2002-03-01", "drafted", 2024, 2, 35, 16, "G"),
    ("v10", "2002-04-01", "drafted", 2024, 2, 40, 14, "F"),
    ("v11", "2003-03-01", "undrafted", None, None, None, 12, "G"),
    ("v12", "2003-04-01", "undrafted", None, None, None, 10, "F"),
]
EXTRA_BIOS = {
    # New debut player: no personal history, static age/draft covariates.
    "n01": {"birthdate": "2006-02-01", "draftYear": 2025, "draftRound": 1,
            "draftNumber": 2, "draftStatus": "drafted"},
    # Missing bio / missing draft covariates.
    "m01": {"birthdate": None, "draftYear": None, "draftRound": None,
            "draftNumber": None, "draftStatus": None},
    # Missing draft data but known birthdate (age-only fallback).
    "nodraft": {"birthdate": "2002-02-01", "draftYear": None,
                "draftRound": None, "draftNumber": None, "draftStatus": None},
    # No comparable rookie donors for age 28+: must fall back to the parent.
    "old01": {"birthdate": "1993-01-01", "draftYear": None,
              "draftRound": None, "draftNumber": None, "draftStatus": None},
    # Age 28+ with a draft band: draft-only stratum is still supported.
    "old02": {"birthdate": "1993-01-01", "draftYear": 2015,
              "draftRound": 1, "draftNumber": 2, "draftStatus": "drafted"},
}


def _quarter():
    return [{"seconds": s, "attempts": [0, 0, 0], "makes": [0, 0, 0]}
            for s in (600.0, 600.0, 600.0, 600.0, 0.0)]


def _make_row(player, day, minutes, *, team="T1", fga2=14, fga3=4, fta=3,
              ast=4, oreb=2, dreb=6, stl=1, blk=0, tov=2):
    fgm = int(fga2 * 0.5) + int(fga3 * 0.35)
    return {
        "date": day, "game": f"{player}-{day}", "player": player,
        "team": team, "min": float(minutes), "status": "played",
        "quarter": _quarter(), "pts": int(minutes * 0.5), "fgm": fgm,
        "fga": fga2 + fga3, "fg3m": int(fga3 * 0.35), "fg3a": fga3,
        "ftm": int(fta * 0.8), "fta": fta, "ast": ast, "oreb": oreb,
        "dreb": dreb, "stl": stl, "blk": blk, "tov": tov,
        "pf": 2, "tf": 0, "ff": 0,
    }


_BUNDLE_CACHE = None


def build_synthetic_bundle():
    """Deterministic synthetic histories, final rows, static bios and artifact."""
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is not None:
        return _BUNDLE_CACHE
    bios_simple: dict[str, int] = {}
    rich_bios: dict[str, dict] = {}
    positions: dict[str, str] = {}
    histories: dict[str, list[dict]] = {}
    final_rows: dict[str, list[dict]] = {}
    for player, birth, status, year, rnd, number, minutes, position in ROOKIE_SPECS:
        bios_simple[player] = 2025
        rich_bios[player] = {
            "birthdate": birth, "draftYear": year, "draftRound": rnd,
            "draftNumber": number, "draftStatus": status,
        }
        positions[player] = position
        rows = [_make_row(player, day, minutes, team="T1") for day in DATES[:10]]
        histories[player] = rows
        final_rows[player] = rows
    for player, birth, status, year, rnd, number, minutes, position in VET_SPECS:
        bios_simple[player] = 2020
        rich_bios[player] = {
            "birthdate": birth, "draftYear": year, "draftRound": rnd,
            "draftNumber": number, "draftStatus": status,
        }
        positions[player] = position
        rows = [_make_row(player, day, minutes, team="T2", fga2=18, fga3=6,
                          fta=5, ast=6) for day in DATES]
        histories[player] = rows
        final_rows[player] = rows
    rich_bios.update(copy.deepcopy(EXTRA_BIOS))
    base = oe.fit_prior_pool(
        histories, FOLD_CUTOFF, {}, bios=bios_simple, final_rows=final_rows)
    artifact = cp.fit_challenger_prior(
        histories, FOLD_CUTOFF, {}, base_prior=base, bios_evidence=rich_bios,
        position_map=positions)
    bundle = {
        "histories": histories,
        "final_rows": final_rows,
        "bios_simple": bios_simple,
        "rich_bios": rich_bios,
        "positions": positions,
        "base": base,
        "artifact": artifact,
    }
    _BUNDLE_CACHE = bundle
    return bundle


def _target_context(**overrides):
    ctx = {
        "playerId": "n01", "target": TARGET_DAY, "team": "T1",
        "rowsAll": [], "rowsFixed": [], "cohort": None, "useRookie": True,
        "returnCase": False, "postOnline": 0, "seed": 12345,
        "game": {"gameId": "g-n01", "targetDate": TARGET_DAY},
    }
    ctx.update(overrides)
    return ctx


class HelperTests(unittest.TestCase):
    def test_age_band_boundaries(self):
        self.assertEqual(cp.age_band(None), None)
        self.assertEqual(cp.age_band(19.99), "<=20")
        self.assertEqual(cp.age_band(20.99), "<=20")
        self.assertEqual(cp.age_band(21.0), "21-22")
        self.assertEqual(cp.age_band(22.99), "21-22")
        self.assertEqual(cp.age_band(23.0), "23-24")
        self.assertEqual(cp.age_band(24.99), "23-24")
        self.assertEqual(cp.age_band(25.0), "25-27")
        self.assertEqual(cp.age_band(27.99), "25-27")
        self.assertEqual(cp.age_band(28.0), "28+")

    def test_draft_band_verification(self):
        def bio(**kw):
            payload = {"birthdate": "2005-01-01", "draftYear": 2025,
                       "draftRound": 1, "draftNumber": 1,
                       "draftStatus": "drafted"}
            payload.update(kw)
            return payload
        target = "2026-10-21"
        self.assertEqual(cp.draft_band_from_bio(bio(), target), ("top3", True))
        self.assertEqual(cp.draft_band_from_bio(bio(draftNumber=3), target),
                         ("top3", True))
        self.assertEqual(cp.draft_band_from_bio(bio(draftNumber=4), target),
                         ("lottery", True))
        self.assertEqual(cp.draft_band_from_bio(bio(draftNumber=14), target),
                         ("lottery", True))
        self.assertEqual(cp.draft_band_from_bio(bio(draftNumber=15), target),
                         ("late_first", True))
        self.assertEqual(cp.draft_band_from_bio(bio(draftNumber=30), target),
                         ("late_first", True))
        self.assertEqual(cp.draft_band_from_bio(
            bio(draftRound=2, draftNumber=31), target), ("second", True))
        self.assertEqual(cp.draft_band_from_bio(
            bio(draftRound=2, draftNumber=60), target), ("second", True))
        self.assertEqual(cp.draft_band_from_bio(
            bio(draftYear=None, draftRound=None, draftNumber=None,
                draftStatus="undrafted"), target), ("undrafted", True))
        # Missing draft data is never imputed.
        self.assertEqual(cp.draft_band_from_bio(
            bio(draftYear=None, draftRound=None, draftNumber=None,
                draftStatus=None), target), (None, False))
        # A draft class that completes after the forecast day is not pre-tip.
        self.assertEqual(cp.draft_band_from_bio(bio(draftYear=2027), target),
                         (None, False))
        self.assertEqual(cp.draft_band_from_bio(bio(draftYear=2026), "2026-06-01"),
                         (None, False))
        self.assertTrue(cp.draft_completed_before(2025, "2025-10-21"))
        self.assertFalse(cp.draft_completed_before(2025, "2025-06-01"))
        self.assertFalse(cp.draft_completed_before(2026, "2026-06-30"))

    def test_case_covariates_static_only(self):
        bundle = build_synthetic_bundle()
        artifact = bundle["artifact"]
        covs = cp.case_covariates(artifact, "r01", TARGET_DAY)
        self.assertEqual(covs["draftBand"], "top3")
        self.assertTrue(covs["draftVerifiedPreTip"])
        self.assertEqual(covs["ageBand"], "<=20")
        self.assertEqual(covs["position"], "G")
        self.assertEqual(set(covs["fieldsUsed"]),
                         {"birthdate", "draftYear", "draftRound", "draftNumber",
                          "draftStatus"})
        # Injecting later bio/career fields must not change any covariate.
        tampered = copy.deepcopy(artifact)
        tampered["bios"]["r01"].update({
            "firstSeasonYear": 2027, "toYear": 2030, "teamId": 999,
            "seasons": ["12027"], "fetchedAtUtc": "2027-01-01T00:00:00Z",
        })
        self.assertEqual(cp.case_covariates(tampered, "r01", TARGET_DAY),
                         covs)
        # Missing bio -> no covariates.
        missing = cp.case_covariates(artifact, "m01", TARGET_DAY)
        self.assertIsNone(missing["ageBand"])
        self.assertIsNone(missing["draftBand"])
        self.assertIsNone(missing["position"])
        # A future draft year is not a pre-tip band.
        future = copy.deepcopy(artifact)
        future["bios"]["n01"].update({"draftYear": 2026, "draftRound": 1,
                                      "draftNumber": 2})
        covs_future = cp.case_covariates(future, "n01", "2025-11-22")
        self.assertIsNone(covs_future["draftBand"])
        self.assertFalse(covs_future["draftVerifiedPreTip"])
        # A birthdate after the target gives no age.
        later = copy.deepcopy(artifact)
        later["bios"]["n01"]["birthdate"] = "2026-12-01"
        self.assertIsNone(cp.case_covariates(later, "n01", TARGET_DAY)["ageBand"])

    def test_rich_bio_loader_drops_career_fields(self):
        rows = [
            {"playerId": "1", "name": "A", "draftYear": 2025,
             "draftRound": 1, "draftNumber": 2, "draftStatus": "drafted",
             "birthdate": "2005-01-01", "firstSeasonYear": 2025,
             "rookieSeasonYear": 2025, "fromYear": 2025, "toYear": 2026,
             "seasons": ["12025"], "teamId": 123, "url": "x",
             "fetchedAtUtc": "2026-12-29T00:00:00Z"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bios.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                            encoding="utf-8")
            loaded = cp.load_bios_evidence(path)
        self.assertEqual(set(loaded["1"]), set(cp._STATIC_BIO_FIELDS))
        self.assertEqual(loaded["1"]["draftYear"], 2025)
        self.assertNotIn("firstSeasonYear", loaded["1"])
        self.assertNotIn("seasons", loaded["1"])


class FitResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_synthetic_bundle()
        cls.artifact = cls.bundle["artifact"]
        cls.base = cls.bundle["base"]
        cls.histories = cls.bundle["histories"]

    def test_artifact_structure_and_validation(self):
        artifact = self.artifact
        self.assertEqual(cp.validate_prior_artifact(artifact), [])
        self.assertEqual(artifact["schemaVersion"], cp.PRIOR_VERSION)
        self.assertEqual(artifact["fitCutoff"], FOLD_CUTOFF)
        for parent in ("rookie_pool", "league_pool"):
            self.assertIn(parent, artifact["parents"])
        self.assertEqual(set(artifact["parents"]["rookie_pool"]["rates"]),
                         set(cp.RATE_STATS))
        self.assertEqual(set(artifact["parents"]["rookie_pool"]["conversion"]),
                         set(cp.SHOT_TYPES))
        self.assertEqual(artifact["parents"]["rookie_pool"]["rowCount"], 260)
        self.assertEqual(artifact["parents"]["rookie_pool"]["playerCount"], 26)
        # No non-static bio fields are stored.
        for bio in artifact["bios"].values():
            self.assertLessEqual(set(bio), set(cp._STATIC_BIO_FIELDS))
        # Every artifact donor row is strictly before the fit cutoff.
        for name, parent in artifact["parents"].items():
            for row in parent["donorRows"]:
                self.assertLess(row["date"], FOLD_CUTOFF, name)
        for name, strata in artifact["strata"].items():
            for key, bucket in strata.items():
                self.assertIn("|", key)
                for row in bucket["donorRows"]:
                    self.assertLess(row["date"], FOLD_CUTOFF, (name, key))

    def test_partial_pooling_formulas(self):
        artifact = self.artifact
        parent = artifact["parents"]["rookie_pool"]
        # r01 and r02 are the two <=20 top3 guards: stratum G|<=20|top3.
        r01 = next(r for r in self.histories["r01"] if r["date"] < FOLD_CUTOFF)
        r02 = next(r for r in self.histories["r02"] if r["date"] < FOLD_CUTOFF)
        rows = [r for r in self.histories["r01"][:10]] + \
            [r for r in self.histories["r02"][:10]]
        weights = np.asarray([
            0.5 ** ((cp._date(FOLD_CUTOFF) - cp._date(row["date"])).days / 45.0)
            for row in rows])
        minutes = np.asarray([row["min"] for row in rows])
        parent_mean = parent["minutes"]["mean"]
        parent_std = parent["minutes"]["std"]

        def resolve(**shrink):
            return cp.resolve_prior(
                artifact, target_day=TARGET_DAY, player_id="r01",
                use_rookie_pool=True, shrinkage=shrink)

        zero = resolve(kappaMinutes=0.0, kappaRateMinutes=0.0,
                       kappaConversionAttempts=0.0)
        self.assertEqual(zero["parent"], "rookie_pool")
        self.assertEqual(zero["stratum"], "G|<=20|top3")
        self.assertFalse(zero["usedFallback"])
        raw_mean = float(np.dot(weights, minutes) / weights.sum())
        raw_var = float(np.dot(weights, (minutes - raw_mean) ** 2) / weights.sum())
        self.assertAlmostEqual(zero["minutes"]["mean"], raw_mean, places=6)
        self.assertAlmostEqual(zero["minutes"]["std"], math.sqrt(raw_var), places=5)
        # kappa=0 rates are the raw exposure-weighted stratum rates.
        exposure = float(np.dot(weights, minutes))
        counts = sum(float(row["fga"]) - float(row["fg3a"]) for row in rows)
        expected_fga2 = sum(float(row["fga"] - row["fg3a"]) for row in rows)
        non_three = sum(float(row["fga"] - row["fg3a"]) for row in rows)
        weighted_fga2 = float(sum(
            w * (row["fga"] - row["fg3a"]) for w, row in zip(weights, rows)))
        self.assertAlmostEqual(zero["rates"]["fga2"],
                               weighted_fga2 / exposure, places=8)
        weighted_fg2m = float(sum(w * (row["fgm"] - row["fg3m"])
                                  for w, row in zip(weights, rows)))
        weighted_fga2 = float(sum(w * (row["fga"] - row["fg3a"])
                                  for w, row in zip(weights, rows)))
        self.assertAlmostEqual(zero["conversion"]["fg2"],
                               weighted_fg2m / weighted_fga2, places=8)

        # Moderate shrinkage moves mean towards the parent; zero kappa stays
        # at the stratum value; huge kappa converges to the parent.
        k = 2.0
        expected_mean = (float(np.dot(weights, minutes)) + k * parent_mean) \
            / (weights.sum() + k)
        shrunk = resolve(kappaMinutes=k, kappaRateMinutes=240.0,
                         kappaConversionAttempts=100.0)
        self.assertAlmostEqual(shrunk["minutes"]["mean"], expected_mean,
                               places=6)
        self.assertLess(shrunk["minutes"]["mean"], raw_mean)  # parent lower
        huge = resolve(kappaMinutes=1e9, kappaRateMinutes=1e12,
                       kappaConversionAttempts=1e12)
        self.assertAlmostEqual(huge["minutes"]["mean"], parent_mean, places=4)
        self.assertAlmostEqual(huge["minutes"]["std"], parent_std, places=4)
        for stat in cp.RATE_STATS:
            self.assertAlmostEqual(huge["rates"][stat],
                                   parent["rates"][stat], places=6)
        for shot in cp.SHOT_TYPES:
            self.assertAlmostEqual(huge["conversion"][shot],
                                   parent["conversion"][shot], places=6)
        # Rates: moderate kappa moves towards the parent rate with exposure.
        kr = 240.0
        expected_rate = (weighted_fga2 + kr * parent["rates"]["fga2"]) \
            / (exposure + kr)
        self.assertAlmostEqual(
            resolve(kappaMinutes=2.0, kappaRateMinutes=kr,
                    kappaConversionAttempts=100.0)["rates"]["fga2"],
            expected_rate, places=6)
        # Conversion: attempt-weighted stratum pct shrunk with kappa attempts.
        kc = 100.0
        expected_conv = (weighted_fg2m + kc * parent["conversion"]["fg2"]) \
            / (weighted_fga2 + kc)
        self.assertAlmostEqual(
            resolve(kappaMinutes=2.0, kappaRateMinutes=240.0,
                    kappaConversionAttempts=kc)["conversion"]["fg2"],
            max(0.01, min(0.99, expected_conv)), places=6)

    def test_position_strata_and_fallbacks(self):
        artifact = self.artifact
        # Position known: G|<=20|top3 has two guards -> position stratum used.
        guard = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                 player_id="r01", use_rookie_pool=True)
        self.assertEqual(guard["stratum"], "G|<=20|top3")
        self.assertEqual(guard["covariates"]["position"], "G")
        # A forward in the same age/draft cell has only one donor; the chain
        # falls back to the position x age stratum (3 forwards under 21).
        forward = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                   player_id="r03", use_rookie_pool=True)
        self.assertEqual(forward["stratum"], "F|<=20|*")
        self.assertFalse(forward["usedFallback"])
        # Position argument overrides the origin-known map for a new player.
        new_forward = cp.resolve_prior(
            artifact, target_day=TARGET_DAY, player_id="n01",
            position="F", use_rookie_pool=True)
        self.assertEqual(new_forward["stratum"], "F|<=20|*")
        new_center = cp.resolve_prior(
            artifact, target_day=TARGET_DAY, player_id="n01",
            position="C", use_rookie_pool=True)
        self.assertEqual(new_center["stratum"], "C|<=20|*")
        # No position: position-agnostic age x draft stratum.
        no_position = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                       player_id="n01", use_rookie_pool=True)
        self.assertEqual(no_position["stratum"], "*|<=20|top3")
        self.assertTrue(no_position["covariates"]["positionCoverage"] is False)

    def test_missing_covariate_fallbacks(self):
        artifact = self.artifact
        # Missing draft data, known age: age-only stratum.
        no_draft = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                    player_id="nodraft", use_rookie_pool=True)
        self.assertEqual(no_draft["stratum"], "*|23-24|*")
        self.assertFalse(no_draft["usedFallback"])
        self.assertEqual(no_draft["covariates"]["draftBand"], None)
        # Draft-only stratum is still supported for a 28+ player when the
        # draft band has comparable donors.
        draft_only = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                      player_id="old02", use_rookie_pool=True)
        self.assertEqual(draft_only["stratum"], "*|*|top3")
        self.assertFalse(draft_only["usedFallback"])
        # No comparable donors for 28+ and no draft band: broad parent.
        parent_only = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                       player_id="old01", use_rookie_pool=True)
        self.assertIsNone(parent_only["stratum"])
        self.assertTrue(parent_only["usedFallback"])
        self.assertEqual(parent_only["parent"], "rookie_pool")
        self.assertEqual(parent_only["fallbackReason"], "no_donors_in_stratum")
        self.assertEqual(parent_only["donorRows"],
                         artifact["parents"]["rookie_pool"]["donorRows"])
        # Missing bio: no covariates at all -> broad parent.
        missing = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                   player_id="m01", use_rookie_pool=False)
        self.assertTrue(missing["usedFallback"])
        self.assertEqual(missing["parent"], "league_pool")
        self.assertEqual(missing["fallbackReason"], "no_covariates")
        self.assertEqual(missing["donorRows"],
                         artifact["parents"]["league_pool"]["donorRows"])
        # Unsupported stratum: only one donor (F|<=20|top3 would be r03 only in
        # a hypothetical universe); verify the support guard itself.
        stats = artifact["strata"]["rookie_pool"]["G|<=20|top3"]["stats"]
        self.assertTrue(stats["playerCount"] >= 2)
        one_player = {"playerCount": 1, "weightedRows": 9.0,
                      "exposureMinutes": 200.0}
        self.assertFalse(cp._supported(one_player, artifact))
        low_exposure = {"playerCount": 2, "weightedRows": 9.0,
                        "exposureMinutes": 5.0}
        self.assertFalse(cp._supported(low_exposure, artifact))

    def test_no_rookie_pool_falls_back_to_role_or_league(self):
        artifact = copy.deepcopy(self.artifact)
        artifact["parents"].pop("rookie_pool")
        artifact["strata"].pop("rookie_pool")
        self.assertEqual(cp.validate_prior_artifact(artifact), [])
        # use_rookie_pool with no rookie pool: same rule as the broad arm ->
        # league parent (cohort None) and strata built from league donors.
        resolved = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                    player_id="n01", use_rookie_pool=True,
                                    cohort=None)
        self.assertEqual(resolved["parent"], "league_pool")
        self.assertEqual(resolved["stratum"], "*|<=20|top3")
        # Missing covariates -> parent fallback.
        missing = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                   player_id="m01", use_rookie_pool=True,
                                   cohort=None)
        self.assertTrue(missing["usedFallback"])
        self.assertEqual(missing["parent"], "league_pool")
        # A cohort with a role pool selects that pool as parent.
        role_parents = sorted(name for name in artifact["parents"]
                              if name.startswith("role_pool:"))
        self.assertTrue(role_parents)
        cohort = int(role_parents[0].split(":")[1])
        role_resolved = cp.resolve_prior(artifact, target_day=TARGET_DAY,
                                         player_id="m01", use_rookie_pool=False,
                                         cohort=cohort)
        self.assertEqual(role_resolved["parent"], f"role_pool:{cohort}")


class ProfileAndSimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_synthetic_bundle()
        cls.artifact = cls.bundle["artifact"]
        cls.base = cls.bundle["base"]

    def _broad(self, ctx):
        return oe.build_pooled_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"], self.base,
            TEST_PARAMS, cohort=ctx["cohort"],
            use_rookie_pool=ctx["useRookie"], return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="broad_pool")

    def _challenger(self, ctx, shrinkage=None):
        return cp.build_challenger_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"], self.artifact,
            TEST_PARAMS, player_id=ctx["playerId"], cohort=ctx["cohort"],
            use_rookie_pool=ctx["useRookie"], return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="stratified_prior",
            shrinkage=shrinkage)

    def test_debut_zero_history_uses_resolved_prior(self):
        ctx = _target_context(playerId="n01", rowsAll=[], useRookie=True)
        shrink = {"kappaMinutes": 2.0, "kappaRateMinutes": 240.0,
                  "kappaConversionAttempts": 100.0, "coldStartSigmaScale": 0.0}
        resolved = cp.resolve_prior(
            self.artifact, target_day=TARGET_DAY, player_id="n01",
            use_rookie_pool=True, shrinkage=shrink)
        profile = self._challenger(ctx, shrink)
        self.assertIsNotNone(profile)
        metadata = profile["onlineRoleMetadata"]
        self.assertEqual(metadata["priorSource"], "rookie_pool")
        self.assertEqual(metadata["stratum"], "*|<=20|top3")
        self.assertTrue(profile["priorResolution"]["covariates"]["draftVerifiedPreTip"])
        # Zero personal history: m_hat is exactly the resolved prior mean, the
        # prior exposure is the full prior-games weight, and the prior rates
        # are the resolved rates.
        self.assertAlmostEqual(metadata["mHat"], resolved["minutes"]["mean"],
                               places=4)
        self.assertAlmostEqual(metadata["priorMinutesMean"],
                               resolved["minutes"]["mean"], places=4)
        self.assertEqual(metadata["rowsUsed"], 0)
        self.assertAlmostEqual(metadata["exposureWeight"], 0.0)
        sigma = math.sqrt(5.0 ** 2 + 15.0 ** 2 / 2.0)
        self.assertAlmostEqual(metadata["sigma"], sigma, places=4)
        # Fix 5: the shared update rule now contributes the prior exposure
        # exactly once for zero personal rows, so the debut profile's
        # per-minute rates equal the resolved prior rates (1x), and count
        # shapes are e0*prior_rate over beta=e0 (expected count mean = prior
        # rate).  ``online-role-eval-2`` is the corrected default.
        self.assertEqual(metadata["version"], oe.EVAL_VERSION)
        self.assertEqual(metadata["version"], "online-role-eval-2")
        self.assertEqual(metadata["priorUpdateRule"], oe.PRIOR_UPDATE_RULE)
        e0 = float(TEST_PARAMS["ratePriorMinutes"])
        expected_rates = np.asarray([resolved["rates"]["fga2"],
                                     resolved["rates"]["fga3"],
                                     resolved["rates"]["fta"]])
        np.testing.assert_allclose(profile["rates"][0], expected_rates,
                                   atol=1e-12)
        broad = self._broad(ctx)
        parent = self.artifact["parents"]["rookie_pool"]
        np.testing.assert_allclose(
            broad["rates"][0],
            np.asarray([parent["rates"]["fga2"],
                        parent["rates"]["fga3"],
                        parent["rates"]["fta"]]), atol=1e-12)
        self.assertEqual(broad["onlineRoleMetadata"]["version"],
                         oe.EVAL_VERSION)
        for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
            prior_rate = float(resolved["rates"][stat])
            shape, beta = profile["countParameters"][stat]
            # Non-negativity floor max(0.2, ...) applies in both rules; with
            # the fixed synthetic rates only blk (prior 0.0) hits it.
            self.assertAlmostEqual(shape, max(0.2, e0 * prior_rate),
                                   places=9, msg=f"challenger:{stat}")
            self.assertAlmostEqual(beta, e0, places=9, msg=f"challenger:{stat}")
            if e0 * prior_rate >= 0.2:
                self.assertAlmostEqual(shape / beta, prior_rate, places=12,
                                       msg=f"challenger:{stat}")
            parent_rate = float(parent["rates"][stat])
            b_shape, b_beta = broad["countParameters"][stat]
            self.assertAlmostEqual(b_shape, max(0.2, e0 * parent_rate),
                                   places=8, msg=f"broad:{stat}")
            self.assertAlmostEqual(b_beta, e0, places=9, msg=f"broad:{stat}")
        expected_conv = np.asarray([resolved["conversion"]["fg2"],
                                    resolved["conversion"]["fg3"],
                                    resolved["conversion"]["ft"]])
        np.testing.assert_allclose(profile["conversion"][0], expected_conv,
                                   atol=1e-9)
        # Archived v1 legacy rule still available explicitly: 2x prior rates
        # and 2x count shapes, conversion once, crisp metadata version.
        legacy = cp.build_challenger_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"], self.artifact,
            TEST_PARAMS, player_id=ctx["playerId"], cohort=ctx["cohort"],
            use_rookie_pool=ctx["useRookie"], return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="stratified_prior",
            shrinkage=shrink,
            prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE)
        legacy_meta = legacy["onlineRoleMetadata"]
        self.assertEqual(legacy_meta["version"], oe.LEGACY_EVAL_VERSION)
        self.assertEqual(legacy_meta["version"], "online-role-eval-1")
        self.assertEqual(legacy_meta["priorUpdateRule"],
                         oe.LEGACY_PRIOR_UPDATE_RULE)
        np.testing.assert_allclose(legacy["rates"][0], 2.0 * expected_rates,
                                   atol=1e-12)
        for stat in ("oreb", "dreb", "ast", "stl", "blk", "tov"):
            prior_rate = float(resolved["rates"][stat])
            shape, beta = legacy["countParameters"][stat]
            self.assertAlmostEqual(shape, max(0.2, 2.0 * e0 * prior_rate),
                                   places=9, msg=f"legacy:{stat}")
            self.assertAlmostEqual(beta, e0, places=9, msg=f"legacy:{stat}")
        np.testing.assert_allclose(legacy["conversion"][0], expected_conv,
                                   atol=1e-9)
        # mHat/sigma are unchanged by the prior-rule version.
        self.assertAlmostEqual(legacy_meta["mHat"], metadata["mHat"], places=8)
        self.assertAlmostEqual(legacy_meta["sigma"], metadata["sigma"],
                               places=8)
        broad_legacy = oe.build_pooled_profile(
            ctx["rowsAll"], ctx["target"], ctx["team"], self.base,
            TEST_PARAMS, cohort=ctx["cohort"],
            use_rookie_pool=ctx["useRookie"], return_case=ctx["returnCase"],
            post_return_appearances=ctx["postOnline"],
            as_of_date=ctx["target"], arm_label="broad_pool",
            prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE)
        np.testing.assert_allclose(
            broad_legacy["rates"][0],
            2.0 * np.asarray([parent["rates"]["fga2"],
                              parent["rates"]["fga3"],
                              parent["rates"]["fta"]]), atol=1e-12)
        # Debut forecast differs from the broad prior (different prior mean).
        self.assertNotAlmostEqual(broad["onlineRoleMetadata"]["mHat"],
                                  metadata["mHat"], places=3)

    def test_cold_start_sigma_scale_only_moves_dispersion(self):
        ctx = _target_context(playerId="n01", rowsAll=[], useRookie=True)
        base_shrink = {"kappaMinutes": 2.0, "kappaRateMinutes": 240.0,
                       "kappaConversionAttempts": 100.0,
                       "coldStartSigmaScale": 0.0}
        cold_shrink = dict(base_shrink, coldStartSigmaScale=0.5)
        warm = self._challenger(ctx, base_shrink)
        cold = self._challenger(ctx, cold_shrink)
        prior_std = cold["onlineRoleMetadata"]["priorMinutesMean"]
        resolved = cp.resolve_prior(
            self.artifact, target_day=TARGET_DAY, player_id="n01",
            use_rookie_pool=True, shrinkage=cold_shrink)
        self.assertAlmostEqual(cold["onlineRoleMetadata"]["mHat"],
                               warm["onlineRoleMetadata"]["mHat"], places=8)
        base_sigma = warm["onlineRoleMetadata"]["sigma"]
        expected_extra = 0.5 * resolved["minutes"]["std"]
        self.assertAlmostEqual(cold["onlineRoleMetadata"]["sigma"],
                               math.sqrt(base_sigma ** 2 + expected_extra ** 2),
                               places=4)
        self.assertGreater(cold["onlineRoleMetadata"]["sigma"], base_sigma)
        # Only the minute grid dispersion changes: rates/conversion identical.
        np.testing.assert_allclose(cold["rates"], warm["rates"])
        np.testing.assert_allclose(cold["conversion"], warm["conversion"])
        # Both simulate 320 finite, bounded draws with the same seed.
        for profile in (warm, cold):
            result = cp.simulate_challenger_profile(
                profile, player_id=ctx["playerId"], team=ctx["team"],
                game=ctx["game"], seed=ctx["seed"])
            fpts = np.asarray(result["_draws"])
            minutes = np.asarray(result["_minutesDraws"])
            self.assertEqual(fpts.shape, (oe.DRAW_COUNT,))
            self.assertEqual(minutes.shape, (oe.DRAW_COUNT,))
            self.assertTrue(np.isfinite(fpts).all())
            self.assertTrue(np.isfinite(minutes).all())
            self.assertGreaterEqual(float(minutes.min()), 0.0)
            self.assertLessEqual(float(minutes.max()), 72.0)
        # Different dispersion -> different aligned draws.
        a = cp.simulate_challenger_profile(
            warm, player_id="n01", team="T1", game=ctx["game"],
            seed=ctx["seed"])
        b = cp.simulate_challenger_profile(
            cold, player_id="n01", team="T1", game=ctx["game"],
            seed=ctx["seed"])
        self.assertFalse(np.allclose(a["_draws"], b["_draws"]))

    def test_thin_history_update_rule(self):
        rows = self.bundle["histories"]["r05"][:2]
        ctx = _target_context(playerId="r05", rowsAll=rows,
                              rowsFixed=rows, useRookie=True)
        shrink = {"kappaMinutes": 2.0, "kappaRateMinutes": 240.0,
                  "kappaConversionAttempts": 100.0, "coldStartSigmaScale": 0.0}
        profile = self._challenger(ctx, shrink)
        metadata = profile["onlineRoleMetadata"]
        resolved = cp.resolve_prior(
            self.artifact, target_day=TARGET_DAY, player_id="r05",
            use_rookie_pool=True, shrinkage=shrink)
        self.assertEqual(metadata["stratum"], "F|<=20|lottery")
        weights = np.asarray([
            0.5 ** ((cp._date(TARGET_DAY) - cp._date(row["date"])).days / 45.0)
            for row in rows])
        minutes = np.asarray([row["min"] for row in rows])
        expected_m = (float(np.dot(weights, minutes)) + 2.0
                      * resolved["minutes"]["mean"]) / (weights.sum() + 2.0)
        self.assertAlmostEqual(metadata["mHat"], expected_m, places=4)
        self.assertAlmostEqual(metadata["exposureWeight"],
                               float(weights.sum()), places=4)
        self.assertGreater(metadata["exposureWeight"], 0.0)
        self.assertEqual(metadata["rowsUsed"], 2)

    def test_populated_history_profiles_identical_under_both_rules(self):
        # Fix 5 populated-history parity: the prior exposure enters once under
        # both the corrected v2 rule and the archived v1 rule when personal
        # rows exist, so every numeric profile field and the aligned draws are
        # bit-identical; only the metadata version/rule labels differ.
        shrink = {"kappaMinutes": 2.0, "kappaRateMinutes": 240.0,
                  "kappaConversionAttempts": 100.0, "coldStartSigmaScale": 0.0}
        missing_rows = [dict(row, player="m01")
                        for row in self.bundle["histories"]["v11"][:10]]
        contexts = [
            ("thin", _target_context(
                playerId="r05", rowsAll=self.bundle["histories"]["r05"][:2],
                rowsFixed=self.bundle["histories"]["r05"][:2],
                useRookie=True)),
            ("return", _target_context(
                playerId="v01", rowsAll=self.bundle["histories"]["v01"][:10],
                rowsFixed=self.bundle["histories"]["v01"][:10],
                useRookie=False, returnCase=True, postOnline=0, team="T2",
                cohort=0)),
            ("missing_bio_populated", _target_context(
                playerId="m01", rowsAll=missing_rows,
                rowsFixed=missing_rows, useRookie=False, team="T2")),
        ]
        for name, ctx in contexts:
            current = self._challenger(ctx, shrink)
            legacy = cp.build_challenger_profile(
                ctx["rowsAll"], ctx["target"], ctx["team"], self.artifact,
                TEST_PARAMS, player_id=ctx["playerId"], cohort=ctx["cohort"],
                use_rookie_pool=ctx["useRookie"],
                return_case=ctx["returnCase"],
                post_return_appearances=ctx["postOnline"],
                as_of_date=ctx["target"], arm_label="stratified_prior",
                shrinkage=shrink,
                prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE)
            current_meta = current["onlineRoleMetadata"]
            legacy_meta = legacy["onlineRoleMetadata"]
            self.assertEqual(current_meta["version"], oe.EVAL_VERSION)
            self.assertEqual(legacy_meta["version"], oe.LEGACY_EVAL_VERSION)
            self.assertEqual(current_meta["priorUpdateRule"],
                             oe.PRIOR_UPDATE_RULE)
            self.assertEqual(legacy_meta["priorUpdateRule"],
                             oe.LEGACY_PRIOR_UPDATE_RULE)
            for key in ("rowsUsed", "mHat", "sigma", "priorMinutesMean",
                        "exposureWeight", "rateExposureMinutes",
                        "priorSource", "stratum"):
                self.assertEqual(current_meta[key], legacy_meta[key],
                                 f"{name}:{key}")
            np.testing.assert_array_equal(current["rates"], legacy["rates"],
                                          err_msg=f"{name}:rates")
            np.testing.assert_array_equal(current["conversion"],
                                          legacy["conversion"],
                                          err_msg=f"{name}:conversion")
            for stat in current["countParameters"]:
                self.assertEqual(current["countParameters"][stat],
                                 legacy["countParameters"][stat],
                                 f"{name}:{stat}")
            a = cp.simulate_challenger_profile(
                current, player_id=ctx["playerId"], team=ctx["team"],
                game=ctx["game"], seed=ctx["seed"])
            b = cp.simulate_challenger_profile(
                legacy, player_id=ctx["playerId"], team=ctx["team"],
                game=ctx["game"], seed=ctx["seed"])
            np.testing.assert_array_equal(a["_draws"], b["_draws"],
                                          err_msg=f"{name}:draws")
            np.testing.assert_array_equal(a["_minutesDraws"],
                                          b["_minutesDraws"],
                                          err_msg=f"{name}:minutes")

    def test_return_keeps_established_rates_with_exposure_shrinkage(self):
        pre = self.bundle["histories"]["v01"][:10]
        ctx = _target_context(playerId="v01", rowsAll=pre, rowsFixed=pre,
                              useRookie=False, returnCase=True, postOnline=0,
                              team="T2", cohort=0)
        shrink = {"kappaMinutes": 2.0, "kappaRateMinutes": 240.0,
                  "kappaConversionAttempts": 100.0, "coldStartSigmaScale": 0.0}
        profile = self._challenger(ctx, shrink)
        metadata = profile["onlineRoleMetadata"]
        self.assertTrue(metadata["returnCase"])
        self.assertAlmostEqual(metadata["rateHalfLifeDays"], 180.0)  # 3x 60
        self.assertEqual(metadata["priorSource"], "role_pool:0")
        resolved = cp.resolve_prior(
            self.artifact, target_day=TARGET_DAY, player_id="v01",
            cohort=0, use_rookie_pool=False, return_case=True,
            shrinkage=shrink)
        # Established per-minute rates: exposure-based personal share high.
        w_rate = np.asarray([
            0.5 ** ((cp._date(TARGET_DAY) - cp._date(row["date"])).days / 180.0)
            for row in pre])
        minutes = np.asarray([row["min"] for row in pre])
        exposure = float(np.dot(w_rate, minutes))
        personal_share = exposure / (exposure + 60.0)
        self.assertGreater(personal_share, 0.8)
        personal_rate = float(np.dot(
            w_rate, [row["fga"] - row["fg3a"] for row in pre])) / exposure
        profile_rate = float(profile["rates"][0][0])
        prior_rate = float(resolved["rates"]["fga2"])
        self.assertAlmostEqual(profile_rate,
                               (personal_rate * exposure + 60.0 * prior_rate)
                               / (exposure + 60.0), places=6)
        # The established personal rate dominates the prior target.
        self.assertLess(abs(profile_rate - personal_rate),
                        abs(profile_rate - prior_rate))
        # Return half-life multipliers lengthen the workload memory relative to
        # the identical non-return context (same prior/rows).
        non_return = self._challenger(
            _target_context(playerId="v01", rowsAll=pre, rowsFixed=pre,
                            useRookie=False, returnCase=False, postOnline=0,
                            team="T2"), shrink)
        self.assertGreater(metadata["exposureWeight"],
                           non_return["onlineRoleMetadata"]["exposureWeight"])
        self.assertAlmostEqual(
            non_return["onlineRoleMetadata"]["rateHalfLifeDays"], 60.0)

    def test_fallback_profile_matches_broad_arm_exactly(self):
        # Missing bio -> broad parent fallback for both arms.
        ctx = _target_context(playerId="n01", rowsAll=[], useRookie=True)
        context_missing = dict(ctx, playerId="m01")
        broad = self._broad(context_missing)
        challenger = self._challenger(context_missing)
        self.assertTrue(challenger["onlineRoleMetadata"]["usedFallback"])
        self.assertEqual(challenger["onlineRoleMetadata"]["priorSource"],
                         "rookie_pool")
        self.assertAlmostEqual(broad["onlineRoleMetadata"]["mHat"],
                               challenger["onlineRoleMetadata"]["mHat"],
                               places=8)
        self.assertAlmostEqual(broad["onlineRoleMetadata"]["sigma"],
                               challenger["onlineRoleMetadata"]["sigma"],
                               places=8)
        np.testing.assert_allclose(broad["rates"], challenger["rates"],
                                   atol=1e-12)
        np.testing.assert_allclose(broad["conversion"],
                                   challenger["conversion"], atol=1e-12)
        a = oe.simulate_profile(broad, player_id="m01", team="T1",
                                game=ctx["game"], weights=oe.PRIMARY_WEIGHTS,
                                seed=ctx["seed"])
        b = cp.simulate_challenger_profile(
            challenger, player_id="m01", team="T1", game=ctx["game"],
            seed=ctx["seed"])
        np.testing.assert_allclose(a["_draws"], b["_draws"], atol=1e-12)
        np.testing.assert_allclose(a["_minutesDraws"], b["_minutesDraws"],
                                   atol=1e-12)

    def test_established_missing_bio_fallback_matches_broad_arm(self):
        rows = self.bundle["histories"]["v11"][:10]
        ctx = _target_context(playerId="m01", rowsAll=rows, rowsFixed=rows,
                              useRookie=False, returnCase=False, postOnline=0,
                              team="T2")
        broad = self._broad(ctx)
        challenger = self._challenger(ctx)
        self.assertTrue(challenger["onlineRoleMetadata"]["usedFallback"])
        self.assertEqual(challenger["onlineRoleMetadata"]["priorSource"],
                         "league_pool")
        np.testing.assert_allclose(broad["rates"], challenger["rates"],
                                   atol=1e-12)
        np.testing.assert_allclose(broad["conversion"],
                                   challenger["conversion"], atol=1e-12)
        a = oe.simulate_profile(broad, player_id="m01", team="T2",
                                game=ctx["game"], weights=oe.PRIMARY_WEIGHTS,
                                seed=ctx["seed"])
        b = cp.simulate_challenger_profile(
            challenger, player_id="m01", team="T2", game=ctx["game"],
            seed=ctx["seed"])
        np.testing.assert_allclose(a["_draws"], b["_draws"], atol=1e-12)

    def test_simulator_adapter_and_aligned_draws(self):
        self.assertIs(cp.simulate_profile, oe.simulate_profile)
        ctx = _target_context(playerId="n01", rowsAll=[], useRookie=True)
        shrink = {"kappaMinutes": 2.0, "kappaRateMinutes": 240.0,
                  "kappaConversionAttempts": 100.0, "coldStartSigmaScale": 0.25}
        profile = self._challenger(ctx, shrink)
        first = cp.simulate_challenger_profile(
            profile, player_id="n01", team="T1", game=ctx["game"],
            seed=ctx["seed"])
        second = cp.simulate_challenger_profile(
            profile, player_id="n01", team="T1", game=ctx["game"],
            seed=ctx["seed"])
        direct = oe.simulate_profile(
            profile, player_id="n01", team="T1", game=ctx["game"],
            weights=oe.PRIMARY_WEIGHTS, seed=ctx["seed"], n=oe.DRAW_COUNT)
        np.testing.assert_allclose(first["_draws"], second["_draws"])
        np.testing.assert_allclose(first["_draws"], direct["_draws"])
        np.testing.assert_allclose(first["_minutesDraws"],
                                   direct["_minutesDraws"])
        other = cp.simulate_challenger_profile(
            profile, player_id="n01", team="T1", game=ctx["game"],
            seed=ctx["seed"] + 1)
        self.assertFalse(np.allclose(first["_draws"], other["_draws"]))
        self.assertEqual(len(first["_draws"]), oe.DRAW_COUNT)


class ArtifactValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = build_synthetic_bundle()
        cls.artifact = cls.bundle["artifact"]

    def test_write_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.json"
            sha = cp.write_prior_artifact(self.artifact, path)
            self.assertEqual(sha, cp.sha256_file(path))
            loaded = cp.load_prior_artifact(path)
            self.assertEqual(loaded, self.artifact)
            self.assertEqual(cp.validate_prior_artifact(loaded), [])

    def test_tamper_detection(self):
        artifact = self.artifact
        bad = copy.deepcopy(artifact)
        bad["strata"]["rookie_pool"]["G|<=20|top3"]["donorRows"][0]["date"] = \
            FOLD_CUTOFF
        self.assertTrue(any("not before fitCutoff" in error
                            for error in cp.validate_prior_artifact(bad)))
        bad = copy.deepcopy(artifact)
        bad["strata"]["rookie_pool"]["G|<=20|top3"]["donorRows"][0]["ageBand"] = \
            "28+"
        self.assertTrue(any("donor age mismatch" in error
                            for error in cp.validate_prior_artifact(bad)))
        bad = copy.deepcopy(artifact)
        bad["bios"]["r01"]["firstSeasonYear"] = 2025
        self.assertTrue(any("non-static fields" in error
                            for error in cp.validate_prior_artifact(bad)))
        bad = copy.deepcopy(artifact)
        bad["parents"].pop("league_pool")
        self.assertTrue(any("parent 'league_pool' missing" in error
                            for error in cp.validate_prior_artifact(bad)))
        bad = copy.deepcopy(artifact)
        bad["shrinkage"]["kappaMinutes"] = -1.0
        self.assertTrue(any("shrinkage.kappaMinutes invalid" in error
                            for error in cp.validate_prior_artifact(bad)))
        bad = copy.deepcopy(artifact)
        bad["schemaVersion"] = "other-1"
        self.assertTrue(any("schemaVersion" in error
                            for error in cp.validate_prior_artifact(bad)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            with self.assertRaises(ValueError):
                cp.write_prior_artifact(bad, path)
            self.assertFalse(path.exists())

    def test_invalid_shrinkage_override_rejected(self):
        with self.assertRaises(KeyError):
            cp.resolve_prior(self.artifact, target_day=TARGET_DAY,
                             player_id="n01", use_rookie_pool=True,
                             shrinkage={"notAParameter": 1.0})
        with self.assertRaises(ValueError):
            cp.resolve_prior(self.artifact, target_day=TARGET_DAY,
                             player_id="n01", use_rookie_pool=True,
                             shrinkage={"kappaMinutes": -1.0})


class FixtureTests(unittest.TestCase):
    """Round-trip the committed fixtures under model/fixtures/.../prior."""

    @classmethod
    def setUpClass(cls):
        cls.artifact = cp.load_prior_artifact(
            FIXTURE_DIR / "example-prior-artifact.json")
        cls.cases = json.loads(
            (FIXTURE_DIR / "cases.json").read_text(encoding="utf-8"))
        cls.expected = json.loads(
            (FIXTURE_DIR / "expected.json").read_text(encoding="utf-8"))
        cls.schema = json.loads(
            (FIXTURE_DIR / "prior-artifact.schema.json").read_text(
                encoding="utf-8"))

    def test_fixture_schema_describes_required_fields(self):
        self.assertEqual(self.schema.get("$id"),
                         "opening-role-prior-1.schema.json")
        required = set(self.schema.get("required") or [])
        for field in ("schemaVersion", "fitCutoff", "fit", "bios", "positions",
                      "parents", "strata", "shrinkage"):
            self.assertIn(field, required)
        self.assertIn("donorRows", self.schema["$defs"]["parent"]["properties"])
        self.assertIn("stats", self.schema["$defs"]["stratum"]["properties"])
        self.assertEqual(self.schema["properties"]["schemaVersion"]["const"],
                         cp.PRIOR_VERSION)

    def test_fixture_artifact_valid(self):
        self.assertEqual(cp.validate_prior_artifact(self.artifact), [])
        self.assertEqual(self.artifact["shrinkage"],
                         self.expected["shrinkage"])

    def test_fixture_resolution_and_forecast_match_expected(self):
        shrink = self.expected["shrinkage"]
        params = self.expected["params"]
        for name, spec in self.cases.items():
            expected = self.expected["cases"][name]
            rows = spec.get("rows") or []
            resolved = cp.resolve_prior(
                self.artifact, target_day=spec["targetDay"],
                player_id=spec["playerId"], position=spec.get("position"),
                use_rookie_pool=spec["useRookie"],
                return_case=spec["returnCase"], cohort=spec.get("cohort"),
                shrinkage=shrink)
            self.assertEqual(resolved["parent"], expected["parent"], name)
            self.assertEqual(resolved["stratum"], expected["stratum"], name)
            self.assertEqual(resolved["usedFallback"],
                             expected["usedFallback"], name)
            self.assertEqual(resolved["fallbackReason"],
                             expected["fallbackReason"], name)
            self.assertEqual(resolved["covariates"]["ageBand"],
                             expected["ageBand"], name)
            self.assertEqual(resolved["covariates"]["draftBand"],
                             expected["draftBand"], name)
            self.assertAlmostEqual(resolved["minutes"]["mean"],
                                   expected["minutes"]["mean"], places=6)
            self.assertAlmostEqual(resolved["minutes"]["std"],
                                   expected["minutes"]["std"], places=6)
            for stat in cp.RATE_STATS:
                self.assertAlmostEqual(resolved["rates"][stat],
                                       expected["rates"][stat], places=8)
            for shot in cp.SHOT_TYPES:
                self.assertAlmostEqual(resolved["conversion"][shot],
                                       expected["conversion"][shot], places=8)
            profile = cp.build_challenger_profile(
                rows, spec["targetDay"], spec["team"], self.artifact, params,
                player_id=spec["playerId"], cohort=spec.get("cohort"),
                use_rookie_pool=spec["useRookie"],
                return_case=spec["returnCase"],
                post_return_appearances=spec.get("postOnline", 0),
                as_of_date=spec["targetDay"], arm_label="stratified_prior",
                shrinkage=shrink)
            self.assertIsNotNone(profile)
            metadata = profile["onlineRoleMetadata"]
            for key in ("mHat", "sigma", "priorMinutesMean", "exposureWeight"):
                self.assertAlmostEqual(metadata[key],
                                       expected["profile"][key], places=4,
                                       msg=f"{name}:{key}")
            self.assertEqual(metadata["version"],
                             expected["profile"]["version"], name)
            self.assertEqual(metadata["priorUpdateRule"],
                             expected["profile"]["priorUpdateRule"], name)
            self.assertEqual(metadata["version"], oe.EVAL_VERSION, name)
            self.assertEqual(metadata["priorUpdateRule"],
                             oe.PRIOR_UPDATE_RULE, name)
            profile_rates = np.asarray(profile["rates"])[0]
            for index, stat in enumerate(("fga2", "fga3", "fta")):
                self.assertAlmostEqual(
                    float(profile_rates[index]),
                    expected["profile"]["ratesRow0"][stat], places=9,
                    msg=f"{name}:profileRate:{stat}")
            profile_conv = np.asarray(profile["conversion"])[0]
            for index, shot in enumerate(("fg2", "fg3", "ft")):
                self.assertAlmostEqual(
                    float(profile_conv[index]),
                    expected["profile"]["conversionRow0"][shot], places=9,
                    msg=f"{name}:profileConv:{shot}")
            for stat, values in expected["profile"]["countParameters"].items():
                shape, beta = profile["countParameters"][stat]
                self.assertAlmostEqual(shape, values[0], places=9,
                                       msg=f"{name}:shape:{stat}")
                self.assertAlmostEqual(beta, values[1], places=9,
                                       msg=f"{name}:beta:{stat}")
            result = cp.simulate_challenger_profile(
                profile, player_id=spec["playerId"], team=spec["team"],
                game={"gameId": spec["gameId"], "targetDate": spec["targetDay"]},
                seed=spec["seed"])
            fpts = np.asarray(result["_draws"], dtype=np.float64)
            minutes = np.asarray(result["_minutesDraws"], dtype=np.float64)
            self.assertEqual(len(fpts), oe.DRAW_COUNT)
            self.assertAlmostEqual(float(np.median(fpts)),
                                   expected["forecast"]["fptsMedian"], places=2)
            self.assertAlmostEqual(float(np.median(minutes)),
                                   expected["forecast"]["minutesMedian"],
                                   places=2)
            # 320 aligned draw ids are implicit in the array length; a repeated
            # call is identical (deterministic case seed).
            again = cp.simulate_challenger_profile(
                profile, player_id=spec["playerId"], team=spec["team"],
                game={"gameId": spec["gameId"], "targetDate": spec["targetDay"]},
                seed=spec["seed"])
            np.testing.assert_allclose(fpts, again["_draws"])
            # Fix 5: zero-history prior contributes exposure once.  The
            # debut case's profile rates are exactly its resolved prior rates
            # (1x), and count shapes are e0*prior_rate; populated-history
            # cases keep identical corrected/archived-v1 rates and counts.
            archived = expected["archivedV1"]
            if name == "debut_zero_history":
                e0 = float(params["ratePriorMinutes"])
                for stat in ("fga2", "fga3", "fta"):
                    self.assertAlmostEqual(
                        expected["profile"]["ratesRow0"][stat],
                        expected["rates"][stat], places=9,
                        msg=f"debut prior-once rate {stat}")
                    self.assertAlmostEqual(
                        archived["ratesRow0"][stat],
                        2.0 * expected["rates"][stat], places=9,
                        msg=f"debut archived 2x rate {stat}")
                for stat in ("oreb", "dreb", "ast", "stl", "tov"):
                    prior = float(expected["rates"][stat])
                    shape, beta = expected["profile"]["countParameters"][stat]
                    # expected rates are rounded to 10 decimals; shape uses
                    # the unrounded prior rate, so allow the rounding epsilon.
                    self.assertAlmostEqual(shape, e0 * prior, places=8)
                    self.assertAlmostEqual(beta, e0, places=9)
                    self.assertAlmostEqual(shape / beta, prior, places=8)
                    archived_shape, archived_beta = \
                        archived["countParameters"][stat]
                    self.assertAlmostEqual(archived_shape,
                                           2.0 * shape, places=9)
                    self.assertAlmostEqual(archived_beta, e0, places=9)
                self.assertNotEqual(
                    expected["forecast"]["fptsMedian"],
                    archived["forecast"]["fptsMedian"])
                self.assertEqual(
                    expected["forecast"]["minutesMedian"],
                    archived["forecast"]["minutesMedian"])
            else:
                for key in ("ratesRow0", "conversionRow0",
                            "countParameters"):
                    self.assertEqual(archived[key], expected["profile"][key],
                                     f"{name}:{key}")
                self.assertEqual(archived["forecast"]["fptsMedian"],
                                 expected["forecast"]["fptsMedian"], name)
                self.assertEqual(archived["forecast"]["minutesMedian"],
                                 expected["forecast"]["minutesMedian"], name)
            # Legacy rule path reproduces the archivedV1 block exactly.
            legacy_profile = cp.build_challenger_profile(
                rows, spec["targetDay"], spec["team"], self.artifact, params,
                player_id=spec["playerId"], cohort=spec.get("cohort"),
                use_rookie_pool=spec["useRookie"],
                return_case=spec["returnCase"],
                post_return_appearances=spec.get("postOnline", 0),
                as_of_date=spec["targetDay"], arm_label="stratified_prior",
                shrinkage=shrink,
                prior_update_rule=oe.LEGACY_PRIOR_UPDATE_RULE)
            legacy_meta = legacy_profile["onlineRoleMetadata"]
            self.assertEqual(legacy_meta["version"],
                             archived["profile"]["version"], name)
            self.assertEqual(legacy_meta["version"],
                             oe.LEGACY_EVAL_VERSION, name)
            self.assertEqual(legacy_meta["priorUpdateRule"],
                             oe.LEGACY_PRIOR_UPDATE_RULE, name)
            for key in ("mHat", "sigma", "priorMinutesMean",
                        "exposureWeight"):
                self.assertAlmostEqual(legacy_meta[key],
                                       archived["profile"][key], places=4,
                                       msg=f"{name}:legacy:{key}")
            legacy_rates = np.asarray(legacy_profile["rates"])[0]
            for index, stat in enumerate(("fga2", "fga3", "fta")):
                self.assertAlmostEqual(
                    float(legacy_rates[index]),
                    archived["ratesRow0"][stat], places=9,
                    msg=f"{name}:legacyRate:{stat}")
            for stat, values in archived["countParameters"].items():
                shape, beta = legacy_profile["countParameters"][stat]
                self.assertAlmostEqual(shape, values[0], places=9,
                                       msg=f"{name}:legacyShape:{stat}")
                self.assertAlmostEqual(beta, values[1], places=9,
                                       msg=f"{name}:legacyBeta:{stat}")
            legacy_result = cp.simulate_challenger_profile(
                legacy_profile, player_id=spec["playerId"],
                team=spec["team"],
                game={"gameId": spec["gameId"],
                      "targetDate": spec["targetDay"]},
                seed=spec["seed"])
            legacy_fpts = np.asarray(legacy_result["_draws"],
                                     dtype=np.float64)
            legacy_minutes = np.asarray(legacy_result["_minutesDraws"],
                                        dtype=np.float64)
            self.assertAlmostEqual(float(np.median(legacy_fpts)),
                                   archived["forecast"]["fptsMedian"],
                                   places=2, msg=f"{name}:legacyFpts")
            self.assertAlmostEqual(float(np.median(legacy_minutes)),
                                   archived["forecast"]["minutesMedian"],
                                   places=2, msg=f"{name}:legacyMinutes")


if __name__ == "__main__":
    unittest.main()
