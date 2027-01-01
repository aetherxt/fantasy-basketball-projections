const EASTERN_DATE = new Intl.DateTimeFormat("en-CA", {
  timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit",
});

function effectiveWeights(weights) {
  const entries = Object.entries(weights).map(([key, weight]) => [key, Number(weight)]);
  return JSON.stringify(entries.filter(([, weight]) => weight !== 0).sort());
}

const teamAliases = {BRK: "BKN", PHO: "PHX", GS: "GSW", NO: "NOP", NY: "NYK", SA: "SAS", UTAH: "UTA", WSH: "WAS"};
const teamCode = (code) => teamAliases[code] ?? code;
const tipoffTolerance = 60 * 60 * 1000;

function displayQuantiles(summary) {
  const {p25, p50, p75} = summary ?? {};
  return [p25, p50, p75].every(Number.isFinite) && p25 <= p50 && p50 <= p75
    ? {p25, p50, p75} : null;
}

export function attachProjections(teams, snapshot, week, now) {
  const rows = new Map((snapshot?.players ?? []).map((row) => [String(row.sleeperId), row]));
  return teams.map((team) => ({
    ...team,
    players: team.players.map((player) => {
      const row = rows.get(player.id);
      const replayScores = row?.matchupReplayScores ?? [];
      if (!row?.games?.length || !row.player?.team || teamCode(row.player.team) !== teamCode(player.team)) {
        return {...player, replayScores};
      }
      const finals = new Set((row.results ?? []).map((result) => result.gameId));
      return {
        ...player,
        replayScores,
        remaining: player.remaining.map((game) => {
          if (game.status !== "remaining" || !Number.isFinite(game.start) || game.start <= now) return game;
          // The two feeds use different game IDs. Require a unique matchup across the feeds.
          const matches = row.games.filter((forecast) => forecast.date === game.date
            && teamCode(forecast.opponent) === teamCode(game.opponent)
            && Math.abs(Date.parse(forecast.tipoff) - game.start) <= tipoffTolerance);
          if (matches.length !== 1) return game;
          const [forecast] = matches;
          if ((forecast.weekAssignmentVerified && Number(forecast.week) !== week)
            || forecast.publicationAvailability?.displayEligible !== true
            || finals.has(forecast.gameId) || forecast.forecastBasis === "unavailable") return game;
          const monteCarlo = displayQuantiles(forecast.projectedFpts);
          const roleScenario = displayQuantiles(forecast.roleScenarioFpts)
            ?? (forecast.roleScenarioDraws?.length === 1 && forecast.roleScenarioDraws[0] === 0
              && forecast.forecastBasis === "official_status_zero" ? monteCarlo : null);
          if (!monteCarlo && !roleScenario) return game;
          return {
            ...game,
            projection: {
              monteCarlo, roleScenario, officialStatusZero: forecast.forecastBasis === "official_status_zero",
              matchupDraws: forecast.matchupDraws,
              roleScenarioDraws: forecast.roleScenarioDraws,
            },
          };
        }),
      };
    }),
  }));
}

export async function matchupProjections(league, teams, now, replayStart, { roleScenario = true, scheduleContext = true } = {}) {
  const ids = [...new Set(teams.flatMap((team) => team.players.map((player) => player.id)))];
  if (!ids.length) return { snapshot: null, message: null };

  try {
    const base = process.env.PROJECTIONS_API_URL || "http://127.0.0.1:8791";
    const url = new URL(
      `/api/v1/leagues/${league.league_id}/rosters/${teams[0].rosterId}/projections`, base,
    );
    if (roleScenario) url.searchParams.set("includeRoleScenario", "true");
    if (!scheduleContext) url.searchParams.set("includeScheduleContext", "false");
    url.searchParams.set("includeMatchupDraws", "true");
    if (replayStart) url.searchParams.set("matchupReplayStart", replayStart);
    url.searchParams.set("from", EASTERN_DATE.format(new Date(now)));
    let snapshot;
    const players = [];
    for (let offset = 0; offset < ids.length; offset += 100) {
      url.searchParams.set("sleeperPlayerIds", ids.slice(offset, offset + 100).join(","));
      const response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(12000) });
      if (response.status === 404) {
        return { snapshot: null, message: "There’s no saved forecast for this roster. Request a refresh from the projections service." };
      }
      if (!response.ok) throw new Error(`Projection API returned HTTP ${response.status}`);
      const batch = await response.json();
      if (String(batch.leagueId) !== league.league_id || String(batch.rosterId) !== teams[0].rosterId
        || !Array.isArray(batch.players) || (snapshot && batch.issuedAt !== snapshot.issuedAt)) {
        throw new Error("Unexpected projection snapshot");
      }
      snapshot ??= batch;
      players.push(...batch.players);
    }
    if (snapshot.season != null && String(snapshot.season) !== String(league.season)) {
      return { snapshot: null, message: "There’s no saved forecast for this roster this season." };
    }
    if (!snapshot.scoringWeights || !league.scoring_settings) {
      return { snapshot: null, message: "Fantasy-point projections are unavailable until the saved scoring rules can be checked." };
    }
    if (effectiveWeights(snapshot.scoringWeights) !== effectiveWeights(league.scoring_settings)) {
      return { snapshot: null, message: "The league’s scoring rules have changed since this forecast. Request a new forecast to see fantasy points." };
    }
    if (snapshot.unsupportedScoringKeys?.length) {
      return { snapshot: null, message: `The model does not support these scoring rules: ${snapshot.unsupportedScoringKeys.join(", ")}.` };
    }
    return { snapshot: {...snapshot, players}, message: null };
  } catch {
    return { snapshot: null, message: "The projection service is unavailable. Try reloading once it’s running." };
  }
}
