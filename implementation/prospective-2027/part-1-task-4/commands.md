# Part I.4 — exact commands and outputs

Run from the project root. `PY=model/.venv/bin/python`,
`export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`.

## 1. Protocol build / validate / freeze (executed)

```sh
# draft (rules only; status=draft; sha 4628d7ef…)
$PY -m model.prospective_protocol build --stdout \
  > implementation/prospective-2027/protocol/protocol.draft.json
$PY -m model.prospective_protocol validate \
  --protocol implementation/prospective-2027/protocol/protocol.draft.json
# -> rulesSha256 11f4fd7f5f4f8c8374b45d609a762bd4bec89c078add5da8a4db2ad7772265c5, valid true

# dry-run grade on the versioned grading fixture with the draft rules
$PY -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/grading \
  --protocol implementation/prospective-2027/protocol/protocol.draft.json \
  --out-root data/eval/prospective-2027/grading/dry-run
# -> gradeKey grade-a3c8aefbf67eb588
#    contentSha256 64f222cc1b7c61524741f9a0bcc70141ea7f8ae6b0af37227ae9f3b1728b473b
#    fullEligible 8, primaryEligible 7, matchedPairs 1, releaseEligiblePairs 0,
#    releaseConclusion invalid_comparator (fixture provenance), episodeStatus ok

# tests (run before freeze; output in tests-output.txt)
$PY -m unittest model.test_pretip_grade
# -> Ran 26 tests in 0.314s - OK

# freeze (v2; capture root absent -> firstEligiblePublicationUtc null)
$PY -m model.pretip_grade freeze \
  --protocol implementation/prospective-2027/protocol/protocol.draft.json \
  --dry-run-manifest data/eval/prospective-2027/grading/dry-run/grades/grade-a3c8aefbf67eb588/grade-manifest.json \
  --capture-store data/eval/prospective-2027/capture/store \
  --fixture model/fixtures/prospective-2027/grading \
  --out implementation/prospective-2027/protocol \
  --test-result "model.test_pretip_grade: Ran 26 tests in 0.314s - OK" \
  --tests-command "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_pretip_grade"
# -> protocolPath implementation/prospective-2027/protocol/protocol.json
#    protocolSha256 41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf
#    frozenAtUtc 2026-12-30T22:06:57Z
#    manifestSha256 57c2f70c40430aec552afd91d40785893e80eb47ecce6208ad1239ad924382e6

$PY -m model.prospective_protocol validate \
  --protocol implementation/prospective-2027/protocol/protocol.json
# -> status frozen, sha256 41e92e5d…, rulesSha256 11f4fd7f…, valid true
```

The v1 freeze at 21:56:52Z (`f045959ad0e5414bb9d1121707f00c0b14126e60ec04163e7ea5bee4fbd119d0`)
was superseded before any publication by the v2 freeze above; v1 is retained
at `implementation/prospective-2027/protocol/protocol.v1-superseded-20261230T215652Z.json`.

## 2. Frozen-path rehearsal (synthetic store + real DB; labelled rehearsal)

`/tmp/rehearse_frozen.py` — same shape as the first-pair store but synthetic
forecast draws; real DB read-only for labels/cohorts/episodes; frozen protocol.
Output in `frozen-path-rehearsal.txt`; compact scorecard in `rehearsal/`.

```sh
$PY /tmp/rehearse_frozen.py
# -> FEC 10 pending, baseline 9 fallback + 1 abstained, candidate 10 issued,
#    matched 0, protocolCheck consistent=true, comparator.valid null,
#    releaseConclusion pending_no_verified_played_outcomes,
#    episodes ok (6 episodes / 12 alerts), grade wall 0.6 s
```

## 3. Real-DB probe (read-only)

`/tmp/probe_real.py` — 5 real players for game `0022600482`, main DB read-only:
ingest 0.4 s / 167 labels (58 verified_played, 41 verified_dnp, 63 unverified,
5 pending target labels); cohorts 0.1 s; episodes 0.0 s; grade 0.0 s. Target
labels pending; older archived games with unverified discipline classify as
`unverified` (`provisional_scoring_evidence`) and stay out of accuracy.

## 4. First pair (23:00Z slot, game `0022600482`) — executed

i3-capture published the immutable store at `actualIssueUtc=2026-12-30T23:01:03Z`
(96 records; baseline 47 fallback + 1 abstained, candidate 48 issued).
Commands (also in `first-pair/run_first_pair.sh`):

```sh
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db data/player-projections.sqlite3 \
  --protocol implementation/prospective-2027/protocol/protocol.json
# -> labelRevisionKey lbl-53f1c103da8754a4, labelCount 867,
#    outcomeStates {pending:48, verified_played:471, verified_dnp:117,
#    unverified:231}; replay -> replayed=true, identical bytes

$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db data/player-projections.sqlite3 \
  --protocol implementation/prospective-2027/protocol/protocol.json
# FINAL -> gradeKey grade-d0dd6f6d3bf03bd3
#   contentSha256 9c02dd89e11f9b76d2073e4e0b53cdb877a2114abf707431ed362104141e9945
#   fullEligible 48, primaryEligible 48, pending 48, matchedPairs 0,
#   releaseEligiblePairs 0, releaseConclusion pending_no_verified_played_outcomes,
#   episodeStatus ok (31 episodes, 31 episode targets, 62 roster rows,
#   13 fired alerts, 31 censored follow-ups), activationAllowed false
# Replay -> replayed=true, same gradeKey/contentSha256, scorecard bytes identical
```

Grade history (all retained under `data/eval/prospective-2027/grading/grades/`):
`grade-82b3612e7d3f091a` pre-patch (episode adapter fix pending; evidence in
`first-pair/pre-patch/`), `grade-517f937814bc138b` P1 (evidence in
`first-pair/post-episode-patch/`), `grade-576af78dd184c8d8` P2 (non-deterministic
source string; same label package as final), `grade-d0dd6f6d3bf03bd3` final
(evidence in `first-pair/`). See `post-freeze-patch.md`. Evidence:
`first-pair/first-pair-summary.json`, `first-pair/freeze-ordering.json`,
`first-pair/store-sha256-at-grade.txt`, `first-pair/replay/`; the store was
re-hashed after grading and is unchanged (manifest file `3eff6ebd…`, records
`5ec4d121…`, universe `0fb1cb67…`, capture manifest `ede0cc5a…`, DB
`ce5e85d2…`).

## 5. Artifact hash check

```sh
$PY - <<'EOF'
import json, hashlib
from pathlib import Path
p = json.load(open('implementation/prospective-2027/protocol/protocol.json'))
def sha(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
bad = [(g, f, d, sha(f)) for g in ('sourceHashes', 'contractHashes', 'fixtureHashes')
       for f, d in p['artifacts'][g].items() if not Path(f).exists() or sha(f) != d]
print('artifact mismatches:', bad or 'none')
EOF
# -> artifact mismatches: none   (at 22:10Z, 2026-12-30)
```

Full hash inventory: `source-and-artifact-hashes.txt`.
