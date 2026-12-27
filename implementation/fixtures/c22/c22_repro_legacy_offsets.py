import gzip, json, sys, tempfile
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
from fantasy_projections import service, retention, revision_store
from fantasy_projections.scorecard import prune_appearance_revisions

def pack(v):
    return gzip.compress(json.dumps(v, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
def unpack(v):
    return json.loads(gzip.decompress(v))

tmp = Path(tempfile.mkdtemp(prefix="c22-repro-", dir="/tmp/opencode"))
db = service.connect(tmp / "repro.sqlite3")
try:
    older_offset = "2026-12-02T00:30:00+05:00"
    newer_utc = "2026-12-01T23:00:00+00:00"
    def snap(stamp, pid, game, forecast_id):
        body = {
            "leagueId": "1", "rosterId": "7", "issuedAt": stamp,
            "modelVersion": "m1", "scoringVersion": "s1",
            "scoringWeights": {"pts": 1},
            "roster": [{"playerId": pid}],
            "forecasts": {pid: [{
                "gameId": game, "date": "2026-12-02", "week": 8,
                "issuedAt": stamp, "tipoff": "2026-12-03T00:00:00+00:00",
                "forecastBasis": "assumes_playing", "forecastId": forecast_id,
                "_draws": [19, 20], "projectedFpts": {"p10": 15, "p25": 18, "p50": 19, "p75": 21, "p90": 24},
            }]},
        }
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", ("1", "7", stamp, pack(body)))
    snap(older_offset, "p1", "g1", "f_older")
    snap(newer_utc, "p2", "g2", "f_newer")
    # service.snapshot latest
    latest_payload = service.snapshot(db, "1", "7")
    print("latest issuedAt before prune:", latest_payload["issuedAt"])
    pruned = retention.prune_snapshots(db, "1", "7", keep=1)
    print("prune_snapshots:", {k: pruned[k] for k in ("deleted", "retained", "protectedIssued")})
    remaining = [r[0] for r in db.execute("SELECT issued FROM snapshots ORDER BY issued")]
    print("remaining snapshots:", remaining)
    after_latest = service.snapshot(db, "1", "7")
    print("latest issuedAt after prune:", after_latest["issuedAt"])
finally:
    db.close()

# appearance reproduction
db = service.connect(tmp / "appearance.sqlite3")
try:
    older_offset = "2026-12-02T00:30:00+05:00"
    newer_utc = "2026-12-01T23:00:00+00:00"
    def snap(stamp, pid, game, forecast_id):
        body = {
            "leagueId": "1", "rosterId": "7", "issuedAt": stamp,
            "modelVersion": "m1", "scoringVersion": "s1",
            "scoringWeights": {"pts": 1},
            "roster": [{"playerId": pid}],
            "forecasts": {pid: [{
                "gameId": game, "date": "2026-11-30", "week": 8,
                "issuedAt": stamp, "tipoff": "2026-12-01T00:00:00+00:00",
                "forecastBasis": "assumes_playing", "forecastId": forecast_id,
                "_draws": [19, 20], "projectedFpts": {"p10": 15, "p25": 18, "p50": 19, "p75": 21, "p90": 24},
            }]},
        }
        db.execute("INSERT INTO snapshots VALUES (?,?,?,?)", ("1", "7", stamp, pack(body)))
    snap(older_offset, "p1", "g1", "f_older")
    snap(newer_utc, "p2", "g2", "f_newer")
    body19 = {"game": "g0", "player": "p0", "date": "2026-11-30", "team": "DEN",
              "min": 32, "status": "played", "disciplineVerified": True,
              "pts": 19, "fgm": 7, "fga": 16, "fg3m": 2, "fg3a": 5,
              "ftm": 4, "fta": 4, "oreb": 1, "dreb": 4, "ast": 6,
              "stl": 1, "blk": 0, "tov": 2, "pf": 1, "tf": 0, "ff": 0}
    # raw legacy offset spellings in appearance_revisions
    db.execute("INSERT INTO appearance_revisions VALUES (?,?,?,?,?,?)",
               ("g0", "p0", "2026-11-30", "2026-12-01T18:00:00Z",
                "2026-12-01T21:00:00Z", pack(body19)))
    body17 = dict(body19, pts=17)
    db.execute("INSERT INTO appearances(game,player,date,body,known_from) VALUES (?,?,?,?,?)",
               ("g0", "p0", "2026-11-30", pack(body17), "2026-12-01T21:00:00Z"))
    db.execute("INSERT INTO appearance_coverage VALUES (?,?,?)",
               ("g0", "p0", "2026-12-01T18:00:00Z"))
    db.commit()
    before = revision_store.resolve_at(db, revision_store.APPEARANCE, "g0", "p0", "2026-12-02T00:30:00+05:00")
    print("appearance at 19:30Z before prune:", before["status"], before["body"]["pts"])
    deleted = prune_appearance_revisions(db)
    print("prune_appearance_revisions deleted:", deleted)
    after = revision_store.resolve_at(db, revision_store.APPEARANCE, "g0", "p0", "2026-12-02T00:30:00+05:00")
    print("appearance at 19:30Z after prune:", after["status"], None if not after.get("body") else after["body"]["pts"])
    print("remaining appearance revisions:", db.execute("SELECT known_from,known_until FROM appearance_revisions ORDER BY known_from").fetchall())
    print("expirations:", db.execute("SELECT kind,known_from,known_until FROM source_revision_expirations").fetchall())
finally:
    db.close()
print("tmp:", tmp)
