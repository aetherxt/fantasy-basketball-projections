import { shareDashboardData } from "./dashboard-data";

const STATS_API = "https://api.sleeper.com";
const COUNT_STATS = [
  "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
  "ast", "stl", "blk", "tov", "pf", "tf", "ff", "min",
];
const ALIASES = {tpm: "fg3m", tpa: "fg3a", to: "tov", trb: "reb"};
const BONUSES = {
  bonus_pt_40p: ["pts", 40], bonus_pt_50p: ["pts", 50],
  bonus_ast_15p: ["ast", 15], bonus_reb_20p: ["reb", 20],
};
const SUPPORTED = new Set([
  ...COUNT_STATS, ...Object.keys(ALIASES), ...Object.keys(BONUSES),
  "reb", "fgmi", "ftmi", "dd", "td",
]);

async function feed(path) {
  const response = await fetch(`${STATS_API}${path}`, {
    headers: {"User-Agent": "Mozilla/5.0"},
    cache: "no-store",
    signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) return null;
  const rows = await response.json();
  return Array.isArray(rows) ? rows : null;
}

function scoringRules(settings) {
  if (!settings || typeof settings !== "object") return null;
  const rules = Object.entries(settings).filter(([, weight]) => weight !== 0);
  return rules.every(([stat, weight]) => SUPPORTED.has(stat) && Number.isFinite(weight))
    ? rules : null;
}

export function scoredBox(stats, rules) {
  if (!rules || !(stats?.min > 0 || stats?.sp > 0)) return null;
  // Sleeper omits zero-count fields in completed box scores.
  const line = Object.fromEntries(COUNT_STATS.map((key) => [key, stats[key] ?? 0]));
  line.min = stats.min ?? (stats.sp / 60);
  for (const [alias, canonical] of Object.entries(ALIASES)) {
    if (canonical !== "reb") line[canonical] = stats[canonical] ?? stats[alias] ?? 0;
  }
  line.reb = stats.reb ?? (line.oreb + line.dreb);
  line.fgmi = stats.fgmi ?? (line.fga - line.fgm);
  line.ftmi = stats.ftmi ?? (line.fta - line.ftm);
  const doubles = ["pts", "reb", "ast", "stl", "blk"].filter((key) => line[key] >= 10).length;
  line.dd = Number(doubles >= 2);
  line.td = Number(doubles >= 3);
  for (const [alias, canonical] of Object.entries(ALIASES)) line[alias] = line[canonical];
  for (const [key, [stat, threshold]] of Object.entries(BONUSES)) {
    line[key] = Number(line[stat] >= threshold);
  }
  const score = rules.reduce((total, [key, weight]) => total + weight * line[key], 0);
  return Number.isFinite(score) ? Math.sign(score) * Math.round((Math.abs(score) + 1e-9) * 100) / 100 : null;
}

function gameStatus(row) {
  const status = String(row.status ?? "").toLowerCase();
  const detail = String(row.metadata?.status ?? "").toLowerCase();
  if ([status, detail].some((value) => ["canceled", "cancelled"].includes(value))) return "canceled";
  if ([status, detail].includes("postponed")) return "postponed";
  if ([status, detail].some((value) => ["closed", "complete", "final"].includes(value))) return "finished";
  if ([status, detail].some((value) => ["in_game", "inprogress", "in_progress", "halftime", "live"].includes(value))) return "live";
  return "remaining";
}

function indexByGame(rows) {
  const byGame = new Map();
  for (const row of rows ?? []) {
    if (!row.game_id || !row.player_id) continue;
    if (!byGame.has(row.game_id)) byGame.set(row.game_id, new Map());
    const players = byGame.get(row.game_id);
    const previous = players.get(row.player_id);
    if (!previous || (row.updated_at ?? 0) >= (previous.updated_at ?? 0)) players.set(row.player_id, row);
  }
  return byGame;
}

export function buildWeekGames(scoreboard, stats, weights) {
  const rules = scoringRules(weights);
  const boxes = indexByGame(stats);
  const byGame = new Map();
  for (const row of scoreboard ?? []) {
    const home = row.metadata?.home_team?.team;
    const away = row.metadata?.away_team?.team;
    if (!row.game_id || !home || !away || !/^\d{4}-\d{2}-\d{2}$/.test(row.date)) continue;
    const game = {
      id: row.game_id, home, away, date: row.date, status: gameStatus(row),
      start: Number.isFinite(row.start_time) && row.start_time > 0 ? row.start_time : null,
      boxes: boxes.get(row.game_id),
    };
    byGame.set(game.id, game);
  }
  return {
    games: [...byGame.values()].sort((a, b) => a.date.localeCompare(b.date) || (a.start ?? 0) - (b.start ?? 0)),
    scoreboardAvailable: byGame.size > 0,
    statsAvailable: Array.isArray(stats),
    rules,
  };
}

export async function loadWeekGames(league, week, { fresh = false } = {}) {
  const season = String(league.season);
  const seasonType = ["regular", "post", "pre"].includes(league.season_type) ? league.season_type : "regular";
  if (!/^\d{4}$/.test(season) || !Number.isSafeInteger(week) || week < 1) {
    return buildWeekGames(null, null, league.scoring_settings);
  }
  const [scoreboard, stats] = await Promise.all([
    `/scores/nba/${seasonType}/${season}/${week}`,
    `/stats/nba/${season}/${week}?season_type=${seasonType}`,
  ].map((path) => shareDashboardData(`${STATS_API}${path}`, () => feed(path), fresh).catch(() => null)));
  const inWeek = (row) => String(row.season) === season && Number(row.week) === week && row.sport === "nba";
  return buildWeekGames(scoreboard?.filter(inWeek), stats?.filter(inWeek), league.scoring_settings);
}

export async function liveGameIds(season, seasonType, week) {
  const rows = await feed(`/scores/nba/${seasonType}/${season}/${week}`);
  if (!rows) return null;
  return rows.filter((row) => String(row.season) === season && Number(row.week) === week
    && row.sport === "nba" && gameStatus(row) === "live").map((row) => row.game_id);
}

function lockWindow(game, laterGames, player, now) {
  if (player.position === "BN" && Number.isFinite(game.score)) return "benched";

  const active = laterGames.filter((game) => game.status !== "postponed");
  if (active.some((game) => game.status === "finished" || game.status === "live")) {
    return "closed";
  }
  if (active.some((game) => game.start != null && game.start <= now)) {
    return "likely_closed";
  }
  if (!active.length || !player.starting || active[0].start == null) return null;
  return "eligibility_unknown";
}

export function playerWeek(player, directory, feed, lockIn, now = Date.now()) {
  const latestBox = feed.games.findLast((game) => game.boxes?.has(player.id))?.boxes.get(player.id);
  const currentProfile = directory?.[player.id];
  const profile = currentProfile ?? latestBox?.player;
  const team = profile?.team;
  const changedAt = Number(profile?.team_changed_at) || Date.parse(profile?.team_changed_at);
  const games = feed.games.flatMap((game) => {
    const row = game.boxes?.get(player.id);
    const wouldPlay = team && [game.home, game.away].includes(team)
      && !(changedAt && game.start && game.start < changedAt);
    if ((!row && !wouldPlay) || game.status === "canceled") return [];
    const gameTeam = row?.team || team;
    const stats = row?.stats;
    const finished = game.status === "finished";
    return [{
      id: game.id, date: game.date, start: game.start, status: game.status,
      opponent: gameTeam === game.home ? game.away : game.home,
      away: gameTeam === game.away,
      score: finished ? scoredBox(stats, feed.rules) : null,
      didNotPlay: finished && stats != null && typeof stats === "object" && !Array.isArray(stats)
        && (Object.keys(stats).length === 0 || ((stats.min === 0 || stats.sp === 0)
          && !(stats.min > 0 || stats.sp > 0))),
    }];
  });
  const finished = games.flatMap((game, index) => game.status === "finished" ? [{
    ...game,
    lockWindow: lockIn ? lockWindow(game, games.slice(index + 1), player, now) : null,
  }] : []);
  const remaining = games.filter((game) => game.status !== "finished");
  const canSettle = lockIn && player.starting && team && feed.scoreboardAvailable
    && !remaining.length && Boolean(finished.length);
  const settled = canSettle ? finished.at(-1) : null;
  return {
    ...player,
    name: profile?.full_name || [profile?.first_name, profile?.last_name].filter(Boolean).join(" ")
      || `Sleeper player ${player.id}`,
    team,
    fantasyPositions: Array.isArray(profile?.fantasy_positions) ? profile.fantasy_positions : [],
    injuryStatus: typeof currentProfile?.injury_status === "string" ? currentProfile.injury_status.trim() : null,
    finished,
    remaining,
    settled,
  };
}
