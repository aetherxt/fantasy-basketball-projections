export function parseLockSnapshot(data, leagueId, week, rosterIds) {
  if (String(data?.league) !== leagueId || Number(data?.week) !== week || !Array.isArray(data.legs)) {
    throw new Error("Choose a Sleeper lock snapshot for this league and week.");
  }
  return Object.fromEntries(rosterIds.map((id) => {
    const leg = data.legs.find((row) => String(row.roster_id) === id && Number(row.leg ?? row.round) === week);
    const picks = typeof leg?.starters_games === "string" ? JSON.parse(leg.starters_games) : leg?.starters_games;
    if (!picks || typeof picks !== "object" || Array.isArray(picks)) {
      throw new Error("The snapshot must include Sleeper lock data for both matchup rosters.");
    }
    return [id, Object.fromEntries(Object.entries(picks).map(([playerId, value]) => {
      const gameId = value && typeof value === "object" ? value.game_id ?? value.id : value;
      if (!/^\d{1,16}$/.test(playerId) || typeof gameId !== "string" || !/^\d{1,32}$/.test(gameId)) {
        throw new Error("Sleeper player and game IDs must be valid strings.");
      }
      return [playerId, gameId];
    }))];
  }));
}
