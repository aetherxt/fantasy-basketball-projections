# Independent audit of the merged corrective goal

Audit of the 41 integrated assignments documented in the [legacy roadmap](../plan/next-model-improvements-legacy.md#corrective-goal-archive), their [19 original specifications](../plan/corrective-audit/), the [integration handoff](merge-checkpoint-20261222T201006Z.md) and the [main merge](merge-20261222-210553.md). Tests and reproductions were performed against the main source tree; state-changing probes used temporary SQLite databases. The existing main database was inspected read-only. The active [follow-up corrective goal](../plan/next-model-improvements.md) contains executable fix specifications and integration requirements.

## Verdict

The implementation was merged successfully and much of the earlier corrective work is functioning. Several cross-module correctness defects remain, concentrated in historical availability, case and fit provenance, evidence classification and release gates. These are consequential even when synthetic happy-path tests pass. No candidate has demonstrated superior predictive performance on the requisite real matched cohort. The existing forecast stays the default and experimental models stay inactive. This audit does not claim that every possible input path has been exhausted.

## Verification performed

- Compared the current source and support files to the [integration source manifest](integration-source-manifest-20261222T201006Z.json). Of 258 recorded source paths, 257 are present; the omitted `BASELINE_PATH.txt` belonged to the integration layout. Four hashes differed for the subsequently edited two portability tests and two roadmap files. All 100 support entries matched. This supports the main merge claim; it cannot establish semantic correctness.
- Main database `PRAGMA quick_check` returned `ok`, and `foreign_key_check` had no rows. SHA-256 `cf735fab082458ae36fab7c4fb4e422d3219eb929bae6722f10d113312b62d31` matches the post-migration merge record. There are 42,546 appearances, 70,010 appearance revisions, 115,780 source revision metadata rows and ten snapshots. Latest appearance date is 2026-12-15. No refresh or main-data migration was run during audit.
- Independent targeted run from `fantasy-projections/`: `fantasy_projections/.venv/bin/python -m unittest` with module names `fantasy_projections.test_pit_cutoff_fixture`, `test_origin_feature_audit`, `test_ml_scoring_line`, `test_ml_prediction_contract`, `test_exact_weekly_probability`, `test_game_set_coverage`, `test_finalization_asof`, `test_revision_store`, `test_ml_corrected_dataset`, `test_ml_ensemble_evidence`, `test_ml_candidate_fallbacks` (each prefixed `fantasy_projections.`). **187 run, 186 pass, 1 skip**, 8.004 seconds.
- A second independent run with modules `test_ml_direct_oof`, `test_ml_forest_oof`, `test_ml_minutes_oof`, `test_ml_shooting_oof`, `test_ml_counts_oof`, `test_ml_components_a09d`, `test_ml_ensemble_a10b` (same prefix) returned **97/97 pass**, 133.205 seconds. Combined 284 tests, 283 pass, one skip. The full 1,065-test suite was reported by the implementation agent in the merge report (five skips in the main invocation, including three path-dependent optional tests); it was not rerun in this audit.
- Verified actual saved Murray ten-team-game history: ten rows, nine played, one `missing_final`; the summary and threshold history use the same game IDs and denominator. Ace Bailey has ten of ten played. Previously the history path selected ten appearances and appended schedule gaps, making an eleven-game window.
- A minutes-weighted scoring probe (`min=32.5`, `pts=10`, weights `min=1,pts=1`) yielded 42.5 from both ML and released scorers. The component replay rejected an impossible two-point shooting line. An unfitted direct quantile predictor returned `direct_gbdt_quantile_unavailable`, null draws and reason `not_fitted`.
- Exact independent weekly arithmetic for draws `[10,20,20,30]` and `[20,40]` gives probability 0.625 of the weekly maximum strictly exceeding 20. An additional unknown requested game ID yielded partial coverage with `missingGameIds`, as specified.

## Scope assessment by original brief

| Brief | Audit disposition |
| --- | --- |
| A01 origin cutoffs/partitions | Cutoff and corrected-dataset tests pass. Case authority and date-block integration failures B03/B05. |
| A02 quarter and closing | Integration present. B01 can leak later richer evidence into earlier appearances; real historical closing coverage missing. |
| A03 released comparator | Adapter code present; no genuine matched released comparator package. |
| A04 candidate fallbacks | Fallback tests pass and unfitted direct model returns explicit unavailable. |
| A05 minutes and overtime | Component minutes and scoring tests pass; real matched comparison remains pending. |
| A06 replay/checksums | Source/support manifest verified with documented differences; archived report links recovered. B09 test-path issue. |
| A07, A08 direct and forest OOF | Fold/export targeted tests pass; no authoritative complete real earlier-fold package. |
| A09 component heads and composer | Targeted minutes, shooting, count and composer tests pass; authoritative opportunity/discipline dataset and matched export missing. |
| A10 ensemble | Synthetic pipeline tests pass; fit provenance, case membership and gate fixes B03–B05. |
| A11 data readiness | Declared blockers confirmed in main; calendar, advanced and historical sources remain pending. |
| A12 origin-only team identity | Origin feature tests pass; default corrected build and classifier still need B03. |
| A13 durable revisions | Revision tests pass; independently reproduced backdated enrichment and identical-revision gap B01. |
| A14 finals and refresh | Repeated-final coverage regression and hidden injury persistence failure B02/B08. |
| A15 history window | Actual saved ten-game window and threshold consistency verified. Historical completion resolver still affected by B02. |
| A16 scoring integrity | Targeted scoring tests and independent arithmetic pass. Missing required discipline evidence is a real data limitation. |
| A17 final/scoring evidence | Grade and scoring tests pass; earlier final-completion queries affected by B02. |
| A18 decision provenance/finalization | Evidence self-attestation and duplicate historical grades B06/B07. |
| A19 weekly coverage/probability | Targeted tests and independent strict-tie/partial-coverage examples pass. Real Sleeper calendar and prospective calibration are still missing. |

## Findings (open)

Severity relates to the effect on forecast/history correctness or an eventual release decision. Links contain specific implementation instructions and acceptance tests.

| ID | Severity | Evidence / impact |
| --- | --- | --- |
| [B01](../plan/corrective-followup/b01-backdated-revisions.md) | High | Coherent 19-point Dec 13 appearance with `disciplineVerified=True, starter=True`, then verified backdated 17-point Dec 12 appearance with neither verified discipline nor starter. Dec 12 resolver incorrectly gives both `True`. An identical earlier verified observation gives `unchanged=1, duplicates=1`; earlier lookup is `future_unknown`. Historical training can use later features or omit legitimately known data. |
| [B02](../plan/corrective-followup/b02-final-completion-history.md) | High | Identical official final ingested Dec 2, query Dec 3 gives `blocksScoring=False`. Identical Dec 4 re-fetch maintains revision `nba_final_box:578653bb6134eb41`, but Dec 3 now gives `blocksScoring=True`, `verified_completion_not_yet_observed`. Historical scoring/backtesting can change on a no-op refresh. |
| [B03a](../plan/corrective-followup/b03a-case-provenance.md) / [B03b](../plan/corrective-followup/b03b-origin-universe.md) | Critical for validation | Date-level provenance with nonauthoritative input becomes `authoritative_eligible` by changing the aggregate flag alone. `_classify_case_input` calls a case authoritative when its universe says `forecastOpportunity=False` and `authoritativeActivationEligible=False`. Normal corrected builder calls `build_dataset(outcome_rows)`; the origin-universe entry point is not used by the CLI. Ensemble intake lacks per-case provenance/universe checks. |
| [B04](../plan/corrective-followup/b04-ensemble-fit-provenance.md) | Critical for validation | Direct run of the actual earlier-fold fitter with a synthetic fixture marked real at the fitter call produced a real-labelled weight manifest with `authoritative=False` and a derived cutoff bound (`2026-04-20T23:59:59.999999+00:00`). This was a fitter probe, not acceptance of a full real package. Static review shows artifact validation does not require authoritative fit evidence and pipeline accepts caller-supplied fit inputs without binding to consumed rows. |
| [B05](../plan/corrective-followup/b05-release-gates.md) | High | `_validate_activation_block_dates('development', [{'caseId':'dec1','targetDate':'2026-12-01'}])` rejects the corrected December extension. Code inspection also finds real-gate configurable minimum draws/bootstrap count and opt-in weekly evidence; these could weaken original frozen gate criteria. No real promotion was attempted. |
| [B06](../plan/corrective-followup/b06-decision-evidence.md) | High | Imported assertion-only payload with `sourceEvidenceId='unverified-manual-claim'`, no detail, yields `verified=True`; recording a decision with its evidence ID yields `independently_verified_contemporaneous`, `authoritativeProspectiveEligible=True`, no blockers. Source labels and declared timestamps do not establish independent evidence. |
| [B07](../plan/corrective-followup/b07-finalization-idempotence.md) | Medium-high | Grade Dec 12 with 20 points, correction Dec 13 with 25 points. Calling historical finalize at Dec 12 twice reports `appended=True` both times, creating four result rows overall. Latest corrected grade survives, but duplicate rows and artificial recorded timestamps distort the audit trail. |
| [B08](../plan/corrective-followup/b08-injury-refresh-evidence.md) | High for historical evidence | Exercised the normal refresh fixture with `history.ingest_edition` raising `RuntimeError('fixture persistence failure')`. Response reports `sources.injuries.status='ok'`, one live Out row in `future_injuries`, zero durable editions. Same-edition conflicts use `record_and_keep` but returned disposition is ignored. Live gating should remain available with explicit persistence status and accepted-evidence consistency. |
| [B09](../plan/corrective-followup/b09-portable-fixtures.md) | Low | `test_injury_report_history.py` still locates its baseline inside deleted `subagent_work`, causing three real parser/restore tests to skip despite a retained backup. Existing merge independently tested these using a manual override. |

## Historical report preservation

The 76 legacy assignment-report/patch links that pointed into removed temporary work directories were restored from corresponding exact content in the checksum-verified `completed-work.zip` historical archive and redirected to [durable archived handoffs](archived-corrective-handoffs/). The historical archive and inventory remain under [historical-work-archive](artifacts/historical-work-archive/). No temporary source tree was recreated.

## Real-data blockers and comparison status

Main contains no final-game/player coverage rows, closing evidence, feature revisions, schedule revisions, verified matchup week boundaries, saved scorecard records or prospective Lock-In decisions. Real historical source revisions, quarter/closing evidence and verified injury/discipline information remain missing or inadequate. Under the active league weights the documented scorable cohort excludes 13,456 of 35,084 verified played rows because required technical/flagrant discipline evidence is unverified. Historical cache coverage and live data availability do not prove those fields were known at historical origins. Genuine matched earlier-fold exports, a released comparator, corrected development evaluation and untouched confirmation/holdout blocks remain necessary before any activation. The comparison is the reviewing agent's assignment once those inputs are valid. No real performance comparison or model promotion is claimed here.
