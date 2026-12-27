#!/usr/bin/env python3
"""Build the B03b synthetic origin-universe SQLite fixture from its JSON form.

Usage (from the integrated source root with the pinned venv):
  PYTHONPATH=. fantasy_projections/.venv/bin/python \
      <this script> <origin_universe_fixture.json> <output.sqlite3>

This writes only to the caller-provided output path; no real database or
shared state is touched.  All rows are synthetic contract fixtures.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from fantasy_projections import replay_origin as replay
from fantasy_projections import schedule, service


def build_fixture_db(path, fixture, *, omit_sources=False):
    path = Path(path)
    if path.exists():
        path.unlink()
    db = service.connect(path)
    try:
        schedule.migrate(db)
        if not omit_sources:
            snapshot = copy.deepcopy(fixture["snapshot"])
            snapshot["body"]["scoringWeights"] = copy.deepcopy(
                fixture["scoring"]["weights"])
            if fixture["scoring"].get("scoringVersion"):
                snapshot["body"]["scoringVersion"] = fixture["scoring"][
                    "scoringVersion"]
            db.execute(
                "INSERT INTO snapshots(league, roster, issued, body) "
                "VALUES (?,?,?,?)",
                (snapshot["league"], snapshot["roster"], snapshot["issued"],
                 replay.pack(snapshot["body"])))
            for revision in fixture["scheduleRevisions"]:
                schedule.store_schedule_revision(
                    db,
                    {"games": copy.deepcopy(revision["games"]),
                     "teams": copy.deepcopy(revision["teams"]),
                     "season": revision["season"],
                     "source": revision["source"]},
                    source=revision["source"],
                    known_from=revision["knownFrom"],
                    season=revision["season"],
                    recorded_at=revision["knownFrom"])
            injuries = [
                [item["game"], item["player"], copy.deepcopy(item["entry"])]
                for item in fixture.get("injuries") or ()]
            if injuries:
                db.execute(
                    "INSERT OR REPLACE INTO inputs(name, body) VALUES (?,?)",
                    ("future_injuries", replay.pack(injuries)))
        for item in fixture["appearances"]["current"]:
            body = copy.deepcopy(item["body"])
            db.execute(
                "INSERT OR REPLACE INTO appearances"
                "(game, player, date, body, known_from) VALUES (?,?,?,?,?)",
                (str(body["game"]), str(body["player"]), str(body["date"]),
                 replay.pack(body), item["known_from"]))
        for item in fixture["appearances"]["revisions"]:
            db.execute(
                "INSERT INTO appearance_revisions"
                "(game, player, date, known_from, known_until, body) "
                "VALUES (?,?,?,?,?,?)",
                (item["game"], item["player"], item["date"],
                 item["known_from"], item["known_until"],
                 replay.pack(copy.deepcopy(item["body"]))))
        db.commit()
    finally:
        db.close()
    return path


def main(argv):
    if len(argv) < 3:
        raise SystemExit(
            "usage: build_origin_universe_fixture_db.py "
            "<fixture.json> <output.sqlite3> [--omit-sources]")
    fixture = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    omit_sources = "--omit-sources" in argv[3:]
    build_fixture_db(argv[2], fixture, omit_sources=omit_sources)
    print(json.dumps({
        "output": str(Path(argv[2]).resolve()),
        "fixtureVersion": fixture["fixtureVersion"],
        "omitSources": omit_sources,
    }, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv)
