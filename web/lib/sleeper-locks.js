import { parseLockSnapshot } from "./lock-snapshot";

export async function sleeperLocks(leagueId, week, teams) {
  const token = process.env.SLEEPER_AUTH_TOKEN?.trim();
  if (!token || !/^\d{1,32}$/.test(leagueId) || !Number.isSafeInteger(week) || week < 1) return {};

  const query = `query matchup_legs {
    matchup_legs(league_id: ${JSON.stringify(leagueId)}, round: ${week}) {
      leg round roster_id starters_games
    }
  }`;
  try {
    const response = await fetch("https://sleeper.com/graphql", {
      method: "POST",
      headers: {"Content-Type": "application/json", Accept: "application/json", Authorization: token},
      body: JSON.stringify({query}),
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.timeout(6000),
    });
    if (!response.ok) return {};
    const {data, errors} = await response.json();
    if (errors?.length || !Array.isArray(data?.matchup_legs)) return {};

    const snapshot = {league: leagueId, week, legs: data.matchup_legs};
    return teams.reduce((picks, {rosterId}) => {
      try {
        picks[rosterId] = parseLockSnapshot(snapshot, leagueId, week, [rosterId])[rosterId];
      } catch {
        // An omitted or malformed roster is unknown. Other rosters can still be verified.
      }
      return picks;
    }, {});
  } catch {
    return {};
  }
}
