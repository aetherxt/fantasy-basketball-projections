import { readFile } from "node:fs/promises";
import { parseLockSnapshot } from "./lock-snapshot";

export async function localLocks(leagueId, week, teams, { allowPartial = false } = {}) {
  const file = process.env.SLEEPER_LOCAL_LOCK_SNAPSHOT;
  if (process.env.NODE_ENV !== "development" || !file) return null;
  try {
    const saved = JSON.parse(await readFile(file, "utf8"));
    const ids = teams.map((team) => team.rosterId);
    if (!allowPartial) return parseLockSnapshot(saved, leagueId, week, ids);
    return Object.assign({}, ...ids.map((id) => {
      try {
        return parseLockSnapshot(saved, leagueId, week, [id]);
      } catch {
        return {};
      }
    }));
  } catch {
    return null;
  }
}
