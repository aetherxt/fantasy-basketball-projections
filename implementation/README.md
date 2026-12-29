# Implementation evidence

[Active tasks](../plan/tasks.md) · [Evaluation methodology and completed work](../plan/next-model-improvements-legacy.md)

## Model comparisons

The December 29 backtest and role HMM ablation provide the comparison evidence for the next online-model study.

- [Results and HMM ablation](evaluation-run-20261229/dec16-29/final-summary.md)
- [Evaluation design](evaluation-run-20261229/dec16-29/evaluation-plan.md) · [Frozen inputs](evaluation-run-20261229/dec16-29/freeze.json)
- [Scorecard and reproduction commands](evaluation-run-20261229/dec16-29/scorecard-report.md#reproduction) · [Scorecard JSON](evaluation-run-20261229/dec16-29/scorecard.json) · [Role HMM detail](evaluation-run-20261229/dec16-29/role-hmm-detail.json)

The retained scripts reproduce this comparison with the local inputs under `data/eval/`. The portable replay fixtures, capture helpers, historical checksum example, and the tuning input are present for the commands and tests that read them. The proposed December 28 prospective capture was closed as backtest-only. Replaying that historical preparation requires its original Git snapshot.

[Recover earlier reports and artifacts from Git](../plan/next-model-improvements-legacy.md#recover-older-reports) · [Local pre-Git archive](artifacts/historical-work-archive/README.md)
