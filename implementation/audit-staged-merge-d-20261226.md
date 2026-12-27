# Staged corrective D audit after integration fixes

The 282 manifest-tracked main source files matched the frozen baseline, the main database checksum still matched, and all 149 staged paths listed in the merge inventory matched their recorded hashes. Both findings below concern the staged composition. The main merge remains pending under the [merge checkpoint](merge-checkpoint-d-20261226T144500Z.md).

## High — A season batch discards valid starters across games

Using the D31 full-game fixture, one game with five starters per team preserved all ten flags. Passing two valid games involving those same two teams to `prepare_archive_rows` preserved zero flags and marked all 20 rows as starter conflicts. Preparation groups flags by team over the entire import. The archive service calls preparation immediately before persisting appearance rows, so game-local rotation and role data can be lost even when each box is valid. [Starter preparation](../fantasy_projections/subagent_work/fantasy-projections-track-merge-20261226-140000/fantasy_projections/final_coverage.py#L6264)

## High — A later schedule revision can create a historical verified final

A temporary database held a Dec 1 schedule observation with game status 1 and a Dec 4 update with status 3 for the same Dec 1 game. The direct schedule lookup at Dec 2 noon UTC returned status 1. At that same cutoff, recording an unrelated valid archive game reported the scheduled game as missing player coverage and created an incomplete coverage row with `verified_final=1` and `final_known_from=2026-12-02T12:00:00+00:00`. The archive coverage writer selects the latest schedule revision without a cutoff. The fixture verifies false historical final evidence and coverage classification. It does not quantify fantasy grading impact. [Schedule resolver](../fantasy_projections/subagent_work/fantasy-projections-track-merge-20261226-140000/fantasy_projections/final_coverage.py#L832)

Both cases are assigned to D31b in the [active roadmap](../plan/next-model-improvements.md). Only documentation changed during the audit.
