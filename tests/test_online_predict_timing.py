"""Elapsed-timing and determinism regressions for the Task 2 predictor.

The Task 2 predictor originally started `_run_origin` with wall-clock
``time.time()`` and `case_loop_started` with monotonic ``time.perf_counter()``,
then reported ``elapsedSeconds``/``caseLoopSeconds`` by subtracting those starts
from a second wall-clock ``time.time()`` read.  ``caseLoopSeconds`` therefore
mixed an epoch timestamp with a process-relative monotonic counter (~1.7e9
seconds per origin group) and both fields could go negative when the wall clock
stepped backwards.  Predicted arrays never depended on those clocks.

These tests pin the repaired monotonic-only behavior without needing the large
retained replay database: `_run_origin` and `main` run with stubbed evidence
and per-case work, while the module's ``time`` object is replaced with
deterministic fake clocks.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import gzip
import importlib.util
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "implementation/scripts/eval_online_20261230_predict.py"
ARMS = ("hmm_current", "online_update")
DRAW_COUNT = 320


def _load_predictor():
    spec = importlib.util.spec_from_file_location(
        "eval_online_20261230_predict", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREDICT = _load_predictor()


def _stepping_clock(start: float, step: float):
    """Deterministic monotonic clock: every call advances by ``step``."""
    state = {"value": float(start)}

    def clock() -> float:
        value = state["value"]
        state["value"] += float(step)
        return value

    return clock


def _wall_never():
    raise AssertionError(
        "wall-clock time.time() must not be read for elapsed bookkeeping")


def _wall_jumping(values):
    """Wall clock that starts near the Unix epoch and jumps backwards."""
    sequence = iter([float(v) for v in values])

    def clock() -> float:
        try:
            return next(sequence)
        except StopIteration:
            return -1.0

    return clock


class _FakeTime:
    def __init__(self, monotonic, wall):
        self._monotonic = monotonic
        self._wall = wall
        self.monotonic_calls = 0

    def perf_counter(self) -> float:
        self.monotonic_calls += 1
        return float(self._monotonic())

    def time(self) -> float:
        return float(self._wall())


def _stub_process_case(case, evidence, prior_pool, tuning, arms):
    """Deterministic per-case work returning fixed draw arrays per arm."""
    seed = int(case.get("seed", 0))
    output = {}
    timings = {}
    for offset, arm in enumerate(arms):
        rng = np.random.default_rng(seed + 1000 + offset)
        score = rng.normal(15.0, 5.0, DRAW_COUNT).astype(np.float64)
        minutes = rng.uniform(0.0, 40.0, DRAW_COUNT).astype(np.float64)
        output[arm] = (
            True, "usable", "assumes_playing", "", score, minutes, [])
        timings[arm] = 0.25 + 0.25 * offset
    return output, timings


def _stub_evidence(origin, cases, need_hmm):
    return {"histories": {}}


def _stub_prior_pool(block):
    return {}


def _case(case_id: str, origin: str, seed: int, target: str) -> dict:
    return {
        "caseId": case_id, "block": "confirmation", "origin": origin,
        "targetDate": target, "gameId": f"game-{seed}",
        "playerId": f"player-{seed}", "team": "team-1", "seed": seed,
        "fixedThroughDate": "2026-01-08", "trueRookie": False,
        "priorVerifiedAppearances": 10, "injuryReturn": False,
        "returnHorizon": None, "league": "league-1", "season": "2025",
    }


class _InlinePool:
    """Runs submitted work in-process while satisfying the pool interface."""

    def __init__(self, *args, **kwargs):
        self.real_futures = _REAL_FUTURES

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, spec):
        future = self.real_futures.Future()
        try:
            future.set_result(fn(spec))
        except BaseException as error:  # noqa: BLE001 - mirror executor behavior
            future.set_exception(error)
        return future


_REAL_FUTURES = concurrent.futures


class OnlinePredictTimingTest(unittest.TestCase):
    def setUp(self):
        self._saved_worker = dict(PREDICT._WORKER)
        PREDICT._WORKER.clear()
        PREDICT._WORKER["tuning"] = {}
        self.addCleanup(self._restore_worker)
        for target, replacement in (
            ("_load_prior_pool", _stub_prior_pool),
            ("_evidence_for_origin", _stub_evidence),
            ("_process_case", _stub_process_case),
        ):
            patcher = mock.patch.object(PREDICT, target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.spec = {
            "origin": "2026-01-09T12:00:00+00:00",
            "block": "confirmation",
            "arms": list(ARMS),
            "cases": [
                _case("origin|2026-01-16|1|g1", "2026-01-09T12:00:00+00:00",
                      11, "2026-01-16"),
                _case("origin|2026-01-17|2|g2", "2026-01-09T12:00:00+00:00",
                      12, "2026-01-17"),
            ],
        }

    def _restore_worker(self):
        PREDICT._WORKER.clear()
        PREDICT._WORKER.update(self._saved_worker)

    def _run_origin(self, spec=None, monotonic=None, wall=None):
        fake = _FakeTime(monotonic or _stepping_clock(1000.0, 1.0),
                         wall or _wall_never)
        with mock.patch.object(PREDICT, "time", fake):
            result = PREDICT._run_origin(spec or self.spec)
        return result, fake

    def test_elapsed_fields_use_monotonic_clock_only(self):
        # time.time() raises if read; perf_counter advances by exactly 1.0 per
        # read.  The six reads are: origin start, evidence start, evidence end,
        # case-loop start, origin elapsed, case-loop end (the return dict
        # evaluates elapsedSeconds before caseLoopSeconds).
        result, fake = self._run_origin(monotonic=_stepping_clock(1000.0, 1.0))
        self.assertEqual(fake.monotonic_calls, 6)
        self.assertEqual(result["evidenceSeconds"], 1.0)
        self.assertEqual(result["elapsedSeconds"], 4.0)
        self.assertEqual(result["caseLoopSeconds"], 2.0)
        self.assertEqual(result["armCaseSeconds"],
                         {"hmm_current": 0.5, "online_update": 1.0})
        for key in ("elapsedSeconds", "evidenceSeconds", "caseLoopSeconds"):
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLess(result[key], 60.0)
        self.assertLessEqual(
            result["evidenceSeconds"] + result["caseLoopSeconds"],
            result["elapsedSeconds"] + 1e-9)

    def test_wall_clock_jump_cannot_make_timing_negative_or_epoch_sized(self):
        # A wall clock that starts at the Unix epoch and then jumps backwards by
        # billions of seconds.  The old code would report huge (or negative)
        # elapsed/caseLoop values; the repaired code ignores it entirely.
        jumping = _wall_jumping([
            1_767_000_000.0, -5_000_000_000.0, 0.0,
            1_767_000_000.0, -1.0, 1.0,
        ])
        result, fake = self._run_origin(
            monotonic=_stepping_clock(5000.0, 0.01), wall=jumping)
        self.assertEqual(fake.monotonic_calls, 6)
        self.assertGreaterEqual(result["elapsedSeconds"], 0.0)
        self.assertGreaterEqual(result["evidenceSeconds"], 0.0)
        self.assertGreaterEqual(result["caseLoopSeconds"], 0.0)
        self.assertLess(result["elapsedSeconds"], 1.0)
        self.assertLess(result["caseLoopSeconds"], 1.0)
        self.assertLess(result["evidenceSeconds"], 1.0)
        for value in result["armCaseSeconds"].values():
            self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(
            result["evidenceSeconds"] + result["caseLoopSeconds"],
            result["elapsedSeconds"] + 1e-9)

        # The same run with a monotonic wall clock must produce identical
        # elapsed bookkeeping: wall time is not an input to the timing fields.
        normal, _ = self._run_origin(
            monotonic=_stepping_clock(5000.0, 0.01),
            wall=_stepping_clock(1_767_000_000.0, 1.0))
        for key in ("elapsedSeconds", "evidenceSeconds", "caseLoopSeconds",
                    "armCaseSeconds", "statusCounts", "caseIds"):
            self.assertEqual(result[key], normal[key])

    def test_outputs_are_deterministic_for_fixed_inputs_and_seed(self):
        first, _ = self._run_origin(monotonic=_stepping_clock(100.0, 0.5))
        second, _ = self._run_origin(monotonic=_stepping_clock(200.0, 0.5))
        self.assertEqual(first["caseIds"], second["caseIds"])
        self.assertEqual(first["failures"], [])
        self.assertEqual(second["failures"], [])
        for arm in ARMS:
            self.assertEqual(first["statusCounts"][arm],
                             {"usable": len(self.spec["cases"])})
            for key in ("scoreDraws", "minutesDraws", "present", "status",
                        "forecastBasis", "reason"):
                np.testing.assert_array_equal(
                    first["arrays"][arm][key], second["arrays"][arm][key],
                    err_msg=f"{arm}.{key} changed between identical runs")
            for key, values in first["oppSummaries"][arm].items():
                np.testing.assert_array_equal(
                    values, second["oppSummaries"][arm][key],
                    err_msg=f"{arm}.{key} changed between identical runs")
            self.assertTrue(first["arrays"][arm]["present"].all())
        # Changing the case seed changes the deterministic draws.
        other_spec = dict(self.spec)
        other_spec["cases"] = [dict(self.spec["cases"][0], seed=99)]
        other, _ = self._run_origin(
            spec=other_spec, monotonic=_stepping_clock(300.0, 0.5))
        self.assertFalse(np.array_equal(
            first["arrays"]["hmm_current"]["scoreDraws"][0],
            other["arrays"]["hmm_current"]["scoreDraws"][0]))

    def test_main_reports_plausible_aggregate_timing_without_wall_clock(self):
        real_futures = concurrent.futures
        inline_pool = _InlinePool
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cases_path = tmp_path / "cases.jsonl.gz"
            tuning_path = tmp_path / "tuning.json"
            db_path = tmp_path / "coverage.sqlite3"
            priors_dir = tmp_path / "priors"
            priors_dir.mkdir()
            output_path = tmp_path / "predictions.npz"
            summary_path = tmp_path / "predictions-summary.json"
            tuning_path.write_text("{}\n", encoding="utf-8")
            db_path.write_bytes(b"sqlite-fixture")
            rows = [
                _case("origin-a|2026-01-16|1|g1",
                      "2026-01-09T12:00:00+00:00", 11, "2026-01-16"),
                _case("origin-a|2026-01-17|2|g2",
                      "2026-01-09T12:00:00+00:00", 12, "2026-01-17"),
                _case("origin-b|2026-01-18|3|g3",
                      "2026-01-10T12:00:00+00:00", 13, "2026-01-18"),
            ]
            with gzip.open(cases_path, "wt", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")

            fake_time = _FakeTime(_stepping_clock(2000.0, 0.25), _wall_never)
            fake_futures = types.SimpleNamespace(
                ProcessPoolExecutor=inline_pool,
                as_completed=real_futures.as_completed,
            )
            with mock.patch.object(PREDICT, "time", fake_time), \
                    mock.patch.object(PREDICT.concurrent, "futures",
                                      fake_futures), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = PREDICT.main([
                    "--db", str(db_path), "--cases", str(cases_path),
                    "--priors", str(priors_dir), "--tuning", str(tuning_path),
                    "--output", str(output_path),
                    "--summary", str(summary_path),
                    "--blocks", "confirmation",
                    "--arms", ",".join(ARMS), "--workers", "1",
                ])
            self.assertEqual(code, 0)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            benchmark = summary["runtimeBenchmark"]
            # 2 origin groups; each group uses 6 monotonic reads of 0.25 s:
            # evidenceSeconds=0.25 and caseLoopSeconds=0.5 per group.
            self.assertEqual(summary["caseCount"], 3)
            self.assertEqual(summary["groupCount"], 2)
            self.assertEqual(summary["armPresentCounts"],
                             {"hmm_current": 3, "online_update": 3})
            self.assertEqual(benchmark["evidenceAndModelAttachSeconds"], 0.5)
            self.assertEqual(benchmark["caseLoopSeconds"], 1.0)
            self.assertGreaterEqual(summary["elapsedSeconds"], 0.0)
            self.assertLess(summary["elapsedSeconds"], 10.0)
            # The old wall-clock/monotonic mix produced ~1.7e9 s per group.
            self.assertLess(benchmark["caseLoopSeconds"], 60.0)
            self.assertLess(benchmark["evidenceAndModelAttachSeconds"], 60.0)
            for arm, expected_ms in (("hmm_current", 250.0),
                                     ("online_update", 500.0)):
                arm_bench = benchmark["arms"][arm]
                self.assertEqual(arm_bench["caseCount"], 3)
                self.assertAlmostEqual(
                    arm_bench["millisecondsPerCase"], expected_ms, places=6)
                self.assertGreaterEqual(arm_bench["totalSeconds"], 0.0)
            with np.load(output_path, allow_pickle=False) as npz:
                self.assertEqual(list(npz["caseIds"]), [row["caseId"] for row in rows])
                self.assertTrue(npz["hmm_current_present"].all())
                self.assertTrue(npz["online_update_present"].all())


if __name__ == "__main__":
    unittest.main()
