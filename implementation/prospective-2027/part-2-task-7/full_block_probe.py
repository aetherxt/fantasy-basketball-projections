"""Persisted full-block expected-CRPS probe referenced by the II.7 report.

The bounded evaluation slice in ``evaluation/scorecard.json`` is the reported
evidence.  This probe separately evaluates the **expected** mean CRPS of the
same frozen mixture and the best fixed component on the full
``final_validation`` HMM-present authoritative-played cohort (14,497 cases /
4,856 outcomes / 9 weeks; the exact Task 2 common-matched cohort), so the
report's full-block comparison (frozen vs best component) is reproducible from
saved evidence instead of an unpersisted scratch run.

It uses the fit evidence saved in ``fit-evidence.json`` (frozen weights + hash
binding) and the retained paired Task 2 component draws read-only.  It is a
retrospective diagnostic, not a forecast store and not release evidence.

Run from the project root:

    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
        implementation/prospective-2027/part-2-task-7/full_block_probe.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OUT) not in sys.path:
    sys.path.insert(0, str(OUT))

from model import challenger_ensemble as ce  # noqa: E402
from model import prospective_contract as pc  # noqa: E402
from model import prospective_eval as pe  # noqa: E402
from run_diagnostic import (  # noqa: E402
    COMPONENTS, PLAN, extract_component_panel, labels_from_cases,
    presence_from_cases,
)

# Only the frozen positive support is needed for the expected-CRPS probe.
SUPPORT = ("hmm_dispersion", "hmm_role_off", "recent_workload")


def main():
    started = time.time()
    fit_evidence = json.loads((OUT / "fit-evidence.json").read_text(
        encoding="utf-8"))
    fit = fit_evidence["fit"]
    weights = {component: float(fit["weights"][component])
               for component in fit["components"]}
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    for component in SUPPORT:
        assert weights[component] > 0.0, (component, weights)
    assert ce.fit_evidence_sha256(fit) == fit_evidence["fitEvidenceSha256"]

    env = pe.load_retrospective_envelope(
        blocks=[PLAN["evaluationBlock"]], lead_offsets=[1, 3, 7],
        include_features=False, verify_sources=True)
    presence = presence_from_cases(env.cases)
    cases = []
    for case in env.cases:
        if (case.get("outcome") or {}).get("outcomeState") != "verified_played":
            continue
        key = case["caseKey"]
        if all(presence[component][key] for component in COMPONENTS):
            cases.append(case)
    cases.sort(key=lambda c: (c["targetDate"], c["caseKey"]))
    print(f"[probe] full-block common authoritative-played cohort: "
          f"{len(cases)} cases / "
          f"{len({c['playerGameKey'] for c in cases})} outcomes "
          f"({time.time() - started:.1f}s)", flush=True)
    forecasts = extract_component_panel(env, cases, SUPPORT)
    events = {event["playerGameKey"]: event
              for event in labels_from_cases(cases)}
    actual = np.asarray([events[case["playerGameKey"]]["actualFpts"]
                         for case in cases], dtype=np.float64)
    case_weights = np.asarray([case["caseWeight"] for case in cases],
                              dtype=np.float64)
    draw_arrays = {}
    for component in SUPPORT:
        draw_arrays[component] = np.stack([
            forecasts[component][case["caseKey"]]["fpts"] for case in cases])
    n = len(cases)
    k_count = len(SUPPORT)
    a_terms = np.empty((n, k_count), dtype=np.float64)
    for index, component in enumerate(SUPPORT):
        a_terms[:, index] = np.abs(
            draw_arrays[component] - actual[:, None]).mean(axis=1)
    b_terms = np.empty((n, k_count, k_count), dtype=np.float64)
    for first in range(k_count):
        for second in range(first, k_count):
            values = ce.case_pair_expectation(
                draw_arrays[SUPPORT[first]], draw_arrays[SUPPORT[second]])
            b_terms[:, first, second] = values
            b_terms[:, second, first] = values
    weight_fractions = case_weights / case_weights.sum()
    component_crps = {}
    for index, component in enumerate(SUPPORT):
        crps = a_terms[:, index] - 0.5 * b_terms[:, index, index]
        component_crps[component] = float((weight_fractions * crps).sum())
    vector = np.asarray([weights[component] for component in SUPPORT],
                        dtype=np.float64)
    expected = a_terms @ vector - 0.5 * np.einsum(
        "nij,i,j->n", b_terms, vector, vector)
    frozen_expected = float((weight_fractions * expected).sum())
    best_component = min(component_crps, key=lambda c: (component_crps[c], c))
    weeks = sorted({ce.iso_week(case["targetDate"]) for case in cases})
    payload = {
        "probeVersion": "part2-task7-full-block-probe-1",
        "generatedAtUtc": pc.utc_now(),
        "evidenceKind": "retrospective diagnostic probe (not forecast store)",
        "scope": (
            "full final_validation common authoritative-played cohort: all 6 "
            "retained component arms present on a verified played outcome; "
            "identical to the Task 2 final-validation common-matched cohort"),
        "evidenceBlock": PLAN["evaluationBlock"],
        "evidenceRole": "diagnostic",
        "cohort": {
            "cases": n,
            "distinctOutcomes": len({c["playerGameKey"] for c in cases}),
            "isoWeeks": len(weeks),
            "targetStart": min(c["targetDate"] for c in cases),
            "targetEnd": max(c["targetDate"] for c in cases),
            "weightSum": float(case_weights.sum()),
            "caseKeysSha256": pc.sha256_canonical(
                [c["caseKey"] for c in cases]),
        },
        "fitCutoffUtc": fit["fitCutoffUtc"],
        "fitEvidenceSha256": fit_evidence["fitEvidenceSha256"],
        "weights": weights,
        "support": list(SUPPORT),
        "metric": "expected mean CRPS of the sampled-component mixture: "
                  "w.A - 0.5 w.B w per case, weighted by caseWeight",
        "expectedCrpsFrozenMixture": frozen_expected,
        "componentCrps": component_crps,
        "bestFixedComponent": best_component,
        "bestFixedComponentCrps": component_crps[best_component],
        "frozenMinusBestDelta": frozen_expected - component_crps[best_component],
        "note": (
            "Expected (analytic) CRPS on the full block; the bounded slice "
            "scorecard is the primary reported evidence. Earlier scratch "
            "probe values 3.0697 (frozen) vs 3.0924 (recent_workload) are "
            "reproduced here; the frozen-vs-best difference is not resolvable "
            "on the 2,499-case bounded slice."),
    }
    out_path = OUT / "full-block-probe.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(f"[probe] frozen expected CRPS {frozen_expected:.6f}; "
          f"best {best_component} {component_crps[best_component]:.6f}; "
          f"delta {frozen_expected - component_crps[best_component]:+.6f} "
          f"({time.time() - started:.1f}s)", flush=True)
    print(f"[probe] wrote {out_path}")


if __name__ == "__main__":
    main()
