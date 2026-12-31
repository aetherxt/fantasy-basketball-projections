import { readFile } from "node:fs/promises";
import Link from "next/link";
import { cookies } from "next/headers";
import { selectLeague } from "./actions";
import { MatchupRosters } from "./matchup-rosters";
import { parseLockSnapshot } from "../lib/lock-snapshot";
import { attachProjections, matchupProjections } from "../lib/projections";
import { loadWeekGames, playerWeek } from "../lib/week-games";
import { matchupDays } from "../lib/matchup-calendar";
import {
  currentMatchup, discoverLeagues, LEAGUE_COOKIE, playerDirectory, USERNAME_COOKIE,
  validLeagueId, validUsername,
} from "../lib/sleeper";

async function LeagueSetup({ username, searched, selectionError }) {
  let result;
  let message;
  if (searched) {
    if (!validUsername(username)) {
      message = "Enter a valid Sleeper username.";
    } else {
      try {
        result = await discoverLeagues(username);
        if (!result) message = "Sleeper couldn’t find that username.";
        else if (!result.leagues.length) message = `No Sleeper NBA leagues found for the ${result.season} season.`;
      } catch {
        message = "Sleeper league search is temporarily unavailable. Try again.";
      }
    }
  }

  return (
    <section className="setup" aria-labelledby="setup-heading">
      <h1 id="setup-heading">Find your Sleeper league</h1>
      <form action="/" className="setup-form">
        <label htmlFor="username">Sleeper username</label>
        <div className="form-row">
          <input id="username" name="username" defaultValue={username} required maxLength={64} autoCapitalize="none" />
          <button type="submit">Find leagues</button>
        </div>
      </form>
      {message && <p className="setup-status" role="status">{message}</p>}
      {selectionError && <p className="setup-status" role="status">That league couldn’t be loaded. Choose a league again.</p>}
      {result?.leagues.length > 0 && (
        <form action={selectLeague} className="setup-form">
          <input type="hidden" name="username" value={result.username} />
          <label htmlFor="league">NBA league</label>
          <div className="form-row">
            <select id="league" name="league">
              {result.leagues.map((league) => <option key={league.league_id} value={league.league_id}>{league.name}</option>)}
            </select>
            <button type="submit">Load league</button>
          </div>
        </form>
      )}
    </section>
  );
}

async function localLocks(leagueId, week, teams) {
  const file = process.env.SLEEPER_LOCAL_LOCK_SNAPSHOT;
  if (process.env.NODE_ENV !== "development" || !file) return null;
  try {
    const saved = JSON.parse(await readFile(file, "utf8"));
    return parseLockSnapshot(saved, leagueId, week, teams.map((team) => team.rosterId));
  } catch {
    return null;
  }
}

async function Matchup({ username, leagueId }) {
  let matchup;
  try {
    matchup = await currentMatchup(username, leagueId);
  } catch {
    matchup = { message: "Couldn’t load your matchup from Sleeper. Reload to try again." };
  }

  const lockIn = Number(matchup.league?.settings?.game_mode) === 1;
  const now = Date.now();
  const weekFeed = matchup.teams && loadWeekGames(matchup.league, matchup.week);
  const [feed, directory, savedLocks, forecasts] = weekFeed ? await Promise.all([
    weekFeed,
    playerDirectory(),
    lockIn ? localLocks(leagueId, matchup.week, matchup.teams) : null,
    weekFeed.then((feed) => matchupProjections(matchup.league, matchup.teams, now,
      lockIn && matchup.teams.length === 2 ? matchupDays(feed.games, false)[0] : null)),
  ]) : [null, null, null, null];
  const weeklyTeams = matchup.teams?.map((team) => ({
    ...team, players: team.players.map((player) => playerWeek(player, directory, feed, lockIn, now)),
  }));
  const teams = weeklyTeams && attachProjections(weeklyTeams, forecasts.snapshot, matchup.week, now);
  const hasUpcomingGames = feed?.games.some((game) => game.status === "remaining" && game.start > now);
  const hasProjections = teams?.some((team) => team.players.some((player) =>
    player.remaining.some((game) => game.projection)));
  const issuedAt = forecasts?.snapshot?.issuedAt;
  const issuedLabel = Number.isFinite(Date.parse(issuedAt))
    ? new Intl.DateTimeFormat("en-US", {dateStyle: "medium", timeStyle: "short", timeZone: "UTC"}).format(new Date(issuedAt))
    : null;
  const forecastNotice = hasUpcomingGames && (forecasts.message || (forecasts.snapshot && !hasProjections
    ? "The saved forecast has no matching upcoming games this week. Request a model refresh for current projections."
    : null));

  return (
    <section aria-labelledby="matchup-heading">
      <header className="matchup-header">
        <div>
          {matchup.league?.name && <p className="league-name">{matchup.league.name}</p>}
          <h1 id="matchup-heading">Current matchup{matchup.week ? ` · Week ${matchup.week}` : ""}</h1>
        </div>
        <div className="controls">
          <a href="/">Reload</a>
          <Link href="/?setup=1">Switch league</Link>
        </div>
      </header>
      {matchup.message && <p className="notice" role="status">{matchup.message}</p>}
      {feed && !feed.scoreboardAvailable && <p className="notice" role="status">Game schedule unavailable.</p>}
      {feed?.scoreboardAvailable && (!feed.statsAvailable || !feed.rules) && (
        <p className="notice" role="status">
          {!feed.statsAvailable ? "Sleeper box scores unavailable."
            : "Unsupported league scoring rules."}
        </p>
      )}
      {forecastNotice && (
        <p className="notice" role="status">{forecastNotice}{issuedLabel && <> Saved forecast issued {issuedLabel} UTC.</>}</p>
      )}
      {hasProjections && (
        <p className="muted">Forecasts{issuedLabel && <> issued <time dateTime={issuedAt}>{issuedLabel} UTC</time></>}.
          {" "}Accuracy may vary with league scoring rules.</p>
      )}
      {matchup.teams && (
        <>
          {matchup.teams.length === 1 && <p className="muted">Sleeper reports no opponent for this matchup.</p>}
          <MatchupRosters key={`${leagueId}:${matchup.week}`} leagueId={leagueId} week={matchup.week}
            teams={teams} schedule={feed.games.map(({date, start}) => ({date, start}))}
            lockIn={lockIn} savedLocks={savedLocks} observedAt={now}
            season={String(matchup.league.season)} seasonType={matchup.league.season_type}
            scoresReady={Boolean(feed.scoreboardAvailable && feed.statsAvailable && feed.rules)} />
        </>
      )}
    </section>
  );
}

export default async function Home({ searchParams }) {
  const [store, params] = await Promise.all([cookies(), searchParams]);
  const savedUsername = store.get(USERNAME_COOKIE)?.value;
  const savedLeague = store.get(LEAGUE_COOKIE)?.value;
  const searched = typeof params.username === "string";
  const setup = searched || params.setup === "1" || !validUsername(savedUsername) || !validLeagueId(savedLeague);
  return (
    <main className={setup ? "setup-page" : "matchup-page"}>
      {setup ? (
        <LeagueSetup username={searched ? params.username.trim().slice(0, 65) : savedUsername ?? ""}
          searched={searched} selectionError={params.selection === "unavailable"} />
      ) : <Matchup username={savedUsername} leagueId={savedLeague} />}
    </main>
  );
}
