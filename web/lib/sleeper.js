import { unstable_cache } from "next/cache";
import { shareDashboardData } from "./dashboard-data";

const SLEEPER = "https://api.sleeper.app/v1";

export const USERNAME_COOKIE = "sleeper_username";
export const LEAGUE_COOKIE = "sleeper_league";

export function validUsername(value) {
  return typeof value === "string" && /^[a-zA-Z0-9_]{1,64}$/.test(value);
}

export function validLeagueId(value) {
  return typeof value === "string" && /^[0-9]{1,32}$/.test(value);
}

async function sleeper(path, { allowMissing = false } = {}) {
  const response = await fetch(`${SLEEPER}${path}`, {
    cache: "no-store",
    signal: AbortSignal.timeout(8000),
  });
  if (allowMissing && response.status === 404) return null;
  if (!response.ok) throw new Error(`Sleeper returned HTTP ${response.status}`);
  return response.json();
}

async function userFor(username) {
  if (!validUsername(username)) return null;
  return sleeper(`/user/${encodeURIComponent(username)}`, { allowMissing: true });
}

export async function discoverLeagues(username) {
  const [user, state] = await Promise.all([
    userFor(username),
    sleeper("/state/nba").catch(() => null),
  ]);
  if (!user?.user_id || !validUsername(user.username)) return null;

  const now = new Date();
  const fallback = now.getUTCFullYear() - Number(now.getUTCMonth() < 6);
  const stateSeason = String(state?.season ?? "");
  const season = /^\d{4}$/.test(stateSeason) && Math.abs(Number(stateSeason) - fallback) <= 1
    ? stateSeason
    : String(fallback);
  const leagues = await sleeper(`/user/${encodeURIComponent(user.user_id)}/leagues/nba/${season}`);
  if (!Array.isArray(leagues)) throw new Error("Invalid Sleeper leagues response");
  return {
    username: user.username,
    season,
    leagues: leagues.filter((league) => league.sport === "nba" && validLeagueId(league.league_id)),
  };
}

function matchupWeek(league, state) {
  if (!league || league.status !== "in_season") return null;
  const liveWeek = Number(league.settings?.leg);
  if (Number.isInteger(liveWeek) && liveWeek > 0) return liveWeek;
  if (String(state?.season) !== String(league.season) || state.season_type === "off") return null;
  const stateWeek = Number(state.week);
  return Number.isInteger(stateWeek) && stateWeek > 0 ? stateWeek : null;
}

function playerIds(values) {
  return (values ?? []).map(String).filter((id) => /^\d{1,16}$/.test(id) && id !== "0");
}

function teamView(entry, roster, users, positions) {
  const user = users.get(String(roster?.owner_id));
  const starterSlots = positions.filter((slot) => !["BN", "IR", "TAXI"].includes(slot));
  const lineup = entry.starters ?? roster?.starters ?? [];
  const seenSlots = new Map();
  const slots = new Map();
  lineup.forEach((value, index) => {
    const slot = starterSlots[index];
    const ordinal = (seenSlots.get(slot) ?? 0) + 1;
    seenSlots.set(slot, ordinal);
    const [id] = playerIds([value]);
    if (id) slots.set(id, {
      starting: true,
      slotIndex: index,
      position: !slot ? "Starting slot unknown"
        : starterSlots.lastIndexOf(slot) !== starterSlots.indexOf(slot) ? `${slot} ${ordinal}` : slot,
    });
  });
  const bench = playerIds(roster?.players ?? entry.players);
  const reserve = playerIds(roster?.reserve);
  const taxi = playerIds(roster?.taxi);
  const ids = new Set([...slots.keys(), ...bench, ...reserve, ...taxi, ...playerIds(entry.players)]);
  return {
    rosterId: String(entry.roster_id),
    matchupId: entry.matchup_id == null || String(entry.matchup_id) === "0" ? null : String(entry.matchup_id),
    starterSlots,
    name: user?.metadata?.team_name || user?.display_name || user?.username || `Roster ${entry.roster_id}`,
    players: [...ids].map((id) => ({
      id,
      starting: false,
      position: reserve.includes(id) ? "IR" : taxi.includes(id) ? "Taxi"
        : bench.includes(id) ? "BN" : "Matchup roster only",
      ...slots.get(id),
    })),
  };
}

export async function currentMatchup(username, leagueId, { leagueWide = false, fresh = false } = {}) {
  const path = `/league/${leagueId}`;
  const dashboardSleeper = (endpoint, options) =>
    shareDashboardData(`${SLEEPER}${endpoint}`, () => sleeper(endpoint, options), fresh);
  const [user, league, rosters] = await Promise.all([
    validUsername(username) ? dashboardSleeper(`/user/${encodeURIComponent(username)}`, { allowMissing: true }) : null,
    dashboardSleeper(path, { allowMissing: true }),
    dashboardSleeper(`${path}/rosters`, { allowMissing: true }),
  ]);
  if (!user?.user_id || league?.sport !== "nba" || !Array.isArray(rosters)) {
    return { league, message: "This Sleeper NBA league or username is no longer available." };
  }
  const userId = String(user.user_id);
  const roster = rosters.find((row) => String(row.owner_id) === userId)
    ?? rosters.find((row) => (row.co_owners ?? []).map(String).includes(userId));
  if (!roster) return { league, message: "This username has no roster in the selected league." };

  const state = league.settings?.leg > 0 ? null : await dashboardSleeper("/state/nba");
  const week = matchupWeek(league, state);
  if (!week) return { league, message: "Sleeper has no active matchup week for this league." };

  const [matchups, leagueUsers] = await Promise.all([
    dashboardSleeper(`${path}/matchups/${week}`),
    dashboardSleeper(`${path}/users`).catch(() => []),
  ]);
  if (!Array.isArray(matchups)) throw new Error("Invalid Sleeper matchups response");
  const matchupEntry = matchups.find((row) => String(row.roster_id) === String(roster.roster_id));
  const entry = matchupEntry ?? (leagueWide ? roster : null);
  if (!entry) return { league, week, message: "Sleeper has no matchup for this roster this week." };

  const teams = [entry];
  if (leagueWide) {
    teams.push(...matchups.filter((row) => row !== entry));
    const included = new Set(teams.map((row) => String(row.roster_id)));
    teams.push(...rosters.filter((row) => !included.has(String(row.roster_id))));
  } else if (entry.matchup_id != null && String(entry.matchup_id) !== "0") {
    teams.push(...matchups.filter((row) => (
      row !== entry && String(row.matchup_id) === String(entry.matchup_id)
    )));
  }
  const rostersById = new Map(rosters.map((row) => [String(row.roster_id), row]));
  const usersById = new Map((leagueUsers ?? []).map((row) => [String(row.user_id), row]));
  const views = teams.map((row) => (
    teamView(row, rostersById.get(String(row.roster_id)), usersById, league.roster_positions ?? [])
  ));
  return {
    league,
    week,
    teams: views,
    matchupTeams: matchupEntry ? views.filter((team, index) => index === 0 || (
      views[0].matchupId != null && team.matchupId === views[0].matchupId
    )) : null,
  };
}

const cachedPlayerDirectory = unstable_cache(async () => {
  // The raw feed exceeds the Next.js cache entry limit. Cache only roster display fields.
  const directory = await sleeper("/players/nba");
  if (!directory || typeof directory !== "object" || Array.isArray(directory)) {
    throw new Error("Invalid Sleeper NBA player directory");
  }
  return Object.fromEntries(Object.entries(directory).flatMap(([id, player]) => {
    if (!player || !/^\d{1,16}$/.test(id)) return [];
      const { full_name, first_name, last_name, team, team_changed_at, injury_status, fantasy_positions } = player;
      return [[id, { full_name, first_name, last_name, team, team_changed_at, injury_status, fantasy_positions }]];
  }));
}, ["sleeper-nba-directory-positions"], { revalidate: 900 });

export async function playerDirectory() {
  return cachedPlayerDirectory().catch(() => ({}));
}
