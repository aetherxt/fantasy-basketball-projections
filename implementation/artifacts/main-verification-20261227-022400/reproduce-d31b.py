"""Reproduce the two D31b archive failures against disposable inputs."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from fantasy_projections import final_coverage, schedule, service
from fantasy_projections.test_d31_team_participation import (
    _complete_archive_rows, _record_archive, _schedule, _team_rows,
)


def count_starters(rows):
    return sum(row.get("starter") is True for row in rows)


game, second_game, scheduled_game = "0022600001", "0022600002", "0022600010"
first_rows = _complete_archive_rows(game)
second_rows = _complete_archive_rows(second_game)
first_teams = _team_rows(game)
second_teams = _team_rows(second_game)
standalone = final_coverage.prepare_archive_rows(first_rows, first_teams)
batched = final_coverage.prepare_archive_rows(
    first_rows + second_rows, first_teams + second_teams)
print(f"Starter control: expected 10, observed {count_starters(standalone)}")
print(f"Starter batch: expected 20, observed {count_starters(batched)}")

with TemporaryDirectory() as temp, closing(service.connect(Path(temp) / "coverage.sqlite3")) as db:
    cutoff = "2026-12-02T12:00:00Z"
    for known_from, status in (("2026-12-01T12:00:00Z", 1), ("2026-12-04T12:00:00Z", 3)):
        row = _schedule(scheduled_game, status=status, home="1", away="2")
        schedule.store_schedule_revision(
            db, {"season": "2027", "games": [row]}, known_from=known_from, season="2027")
    historical = schedule.latest_schedule_revision(db, season="2027", cutoff=cutoff)
    observed_status = historical["payload"]["games"][0]["status"]
    print(f"Scheduled status at cutoff: expected 1, observed {observed_status}")
    result = _record_archive(db, 2027, first_rows, first_teams, now=cutoff)
    coverage = db.execute(
        "SELECT verified_final, final_known_from FROM final_game_coverage WHERE game=?",
        (scheduled_game,)).fetchone()
    print(f"Archive expected-game count: expected 1, observed {result['expectedGames']}")
    print("Verified final evidence at cutoff: expected None, observed",
          tuple(coverage) if coverage is not None else None)
