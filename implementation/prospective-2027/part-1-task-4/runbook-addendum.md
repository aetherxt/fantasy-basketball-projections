# Runbook addendum — Part I.4 prospective H24 grading

Lead owns `plan/runbook.md`; this is the scoped addendum for the prospective
H24 comparison. All commands run from the project root with
`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python`.
The capture writer (`model.pretip_capture`, Part I.3) and the label reader
(`model.pretip_grade`, Part I.4) are separate; this grader never writes the
capture store and never writes the database.

## Inputs and paths

| Input | Path | Notes |
| --- | --- | --- |
| Frozen protocol | `implementation/prospective-2027/protocol/protocol.json` | SHA-256 `41e92e5d…`; `protocol.sha256` + `manifest.json` |
| Capture store (immutable) | `data/eval/prospective-2027/capture/store/` | `manifest.json`, `forecast-records.jsonl`, `append-log.jsonl`; written by i3 only |
| Universe export | `data/eval/prospective-2027/capture/universe.jsonl` | one row per eligible player-game per captured H24 slot |
| Slot manifest | `data/eval/prospective-2027/capture/capture-manifest.json` | protocol SHA, store manifest SHA, universe SHA, slot counts |
| Verified DB (read-only) | `data/player-projections.sqlite3` | `mode=ro`, `query_only=ON`; no writes |
| Final-label packages | `data/eval/prospective-2027/grading/final-labels/<labelRevisionKey>/` | `final-manifest.json` + `final-labels.jsonl`; `current.json` pointer |
| Grade directories | `data/eval/prospective-2027/grading/grades/<gradeKey>/` | `grade-manifest.json`, `scorecard.json`, `scorecard-tables.md`, `episode-summary.json`; `latest.json` pointer |

## First-pair grade (before finals)

After i3-capture pings that the 23:00Z slot store is published and immutable:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
PY=model/.venv/bin/python

# 1. ingest verified DB finals into a separate final-label package (idempotent;
#    re-running with the same DB state returns the stored package bytes)
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db data/player-projections.sqlite3 \
  --protocol implementation/prospective-2027/protocol/protocol.json

# 2. grade the capture store against the latest label package (auto-ingests
#    when --labels-dir is omitted; pass --labels-dir to pin a package)
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db data/player-projections.sqlite3 \
  --protocol implementation/prospective-2027/protocol/protocol.json
```

Observed for the 23:00Z first pair (final grade
`grade-d0dd6f6d3bf03bd3`, content `9c02dd89…`, label package
`lbl-53f1c103da8754a4`): the 48 target player-games are not final in the
14:16Z snapshot → `outcomeStates.pending=48`; matched pairs 0; release pairs
0; `releaseConclusion="pending_no_verified_played_outcomes"`; `comparator.valid`
null; `activationAllowed=false`; coverage full = primary: baseline 47 fallback
(`DISCIPLINE_PARTIALLY_VERIFIED`) + 1 abstained (`abstained_no_personal_history`)
= 47/48 usable, candidate 48/48 issued; `usableCoverageOverall` pass, focal
cohorts inconclusive; episode endpoint runs descriptive: 31 episodes → 31 I.2
episode targets, 62 roster rows, 13 fired alerts (baseline 8, candidate 5),
all follow-ups censored (pending), false-alert/missed rates not evaluable.
Exit code 0. Re-running the two commands on the same DB state is idempotent
(`ingest-labels replayed=true`, `grade replayed=true`, identical scorecard
bytes).

`grade` prints `gradeKey`, `gradeDir`, `contentSha256`, counts and
`releaseConclusion`. The same command twice is idempotent (`replayed=true`,
identical bytes); a different label revision produces a new `gradeKey` and a
new directory while old directories and the forecast store are untouched.

## Post-final regrade (when verified 12/31 finals are in the DB)

The regrade is the same two commands with a DB snapshot that contains the
verified finals. Label content is deterministic for an unchanged DB state, so
re-running on the same snapshot replays the same `lbl-…` package; a snapshot
with the now-verified games produces new label content/revision ids, a new
`labelRevisionKey`, and a new `gradeKey`, while the earlier pending grade
directory and label package are retained. `as_of` (or `as_of=now` with the
read-only snapshot) selects the evidence visible at grading time; `--as-of`
pins a reproducible cutoff. The grade manifest records the cutoff in
`derivation` (not in the content hash), and `grader.sourceSha256` in the
manifest/grade key so post-freeze grader patches never overwrite an earlier
grade directory.

```sh
# optional: pin the as-of cutoff explicitly for reproducibility
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db <db-snapshot-with-verified-finals.sqlite3> \
  --as-of 2027-01-01T12:00:00Z \
  --protocol implementation/prospective-2027/protocol/protocol.json
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db <db-snapshot-with-verified-finals.sqlite3> \
  --protocol implementation/prospective-2027/protocol/protocol.json
```

Corrected final after a first post-final grade: re-run `ingest-labels` with
the newer DB snapshot (new label revision), then `grade`; the previous grade
directory is preserved. Do **not** edit a label package, grade directory or
forecast record by hand.

## Inspecting evidence

```sh
$PY -m model.pretip_grade show                 # latest grade manifest
$PY -m model.pretip_grade show-labels          # current + all label packages
$PY -m model.prospective_protocol show         # frozen protocol identity + dry-run
$PY -m model.prospective_protocol validate \
  --protocol implementation/prospective-2027/protocol/protocol.json
```

`grade-manifest.json` records: grade key/content hash, protocol status/SHA/
rules hash/frozenAtUtc, labelRevisionKey/ids/labels SHA, store manifest +
records SHA, universe SHA, capture-manifest SHA, cohorts/episodes SHA, counts,
release conclusion, and `activationAllowed=false`. `scorecard.json` contains
the full deterministic scorecard (`generatedAtUtc`/`contentSha256` envelope
only).

## Tests and protocol integrity

```sh
$PY -m unittest model.test_pretip_grade
# 26 tests: protocol build/validate/freeze ordering, fixture denominators,
# strict ties, DNP/pending/missing, official zero, fallback/abstention,
# latest common origin, H24 window/secondary/stop-date rules, revised identity
# + unverified tipoff, corrected final regrade + idempotency, invalid
# comparator + diagnostic arm, pre-final pending state, leakage, duplicate
# replay, DB ingestion on an as-of synthetic snapshot, freeze flow, I.2
# episode-target/alert wiring.
```

Protocol integrity check: after the documented post-freeze grader patches
(`post-freeze-patch.md`), the pinned `sourceHashes` for
`model/pretip_grade.py` and `tests/test_pretip_grade.py` intentionally differ
from the patched working tree; contract and fixture hashes still match, and
`model/prospective_protocol.py` still matches. Expected output on the
current tree lists exactly those two source mismatches (pinned freeze-time
hash vs current patched hash); no contract/fixture mismatch. The check
command:

```sh
$PY - <<'EOF'
import json, hashlib
from pathlib import Path
p = json.load(open('implementation/prospective-2027/protocol/protocol.json'))
def sha(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
bad = [(g, f, d, sha(f)) for g in ('sourceHashes', 'contractHashes', 'fixtureHashes')
       for f, d in p['artifacts'][g].items() if not Path(f).exists() or sha(f) != d]
print('artifact mismatches:', bad or 'none')
print('protocol sha:', sha('implementation/prospective-2027/protocol/protocol.json'))
EOF
```

Any other mismatch (a contract/fixture file or `model/prospective_protocol.py`)
is an undocumented post-freeze change: investigate before trusting a grade.
The two expected source mismatches are the P1-P3 grader-only patches in
`post-freeze-patch.md`; rules are unchanged and the frozen protocol bytes
embedded by capture (`41e92e5d…`) are untouched. A rule change requires a new
protocol version and a new manifest, never an edit of the frozen file.

## Rules for operating the comparison

- Never edit `protocol.json`, `protocol.sha256`, `manifest.json` or the
  capture store after the first eligible publication; never re-freeze silently.
- Never hand-edit label packages or grade directories; regrade from a DB
  snapshot / new label revision instead.
- `activationAllowed=false` always; `releaseConclusion` is a reviewer input,
  not a release. A diagnostic or fixture comparator never qualifies release.
- H3/H48 captures (if Part I.3 adds them) stay outside H24 primary aggregates;
  they are reported under `cohort.secondaryWindows` only.
- Do not run `ingest-labels` against a writable DB path; the reader opens
  `mode=ro` and `query_only=ON`.
