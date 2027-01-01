import { MatchupRosters } from "./matchup-rosters";
import { LeagueDashboard } from "./league/league-dashboard";
import { DashboardScreen } from "./dashboard-screen";
import { localLocks } from "../lib/local-locks";
import { sleeperLocks } from "../lib/sleeper-locks";
import { attachProjections, matchupProjections } from "../lib/projections";
import { loadWeekGames, playerWeek } from "../lib/week-games";
import { matchupDays } from "../lib/matchup-calendar";
import { currentMatchup, playerDirectory } from "../lib/sleeper";

async function MatchupPanel({ matchup, leagueId, feed, directory, now, lockIn, liveLocks }) {
  if (!matchup.teams) {
    return <p className="notice" role="status">{matchup.message}</p>;
  }
  const [local, forecasts, apiPicks] = await Promise.all([
    lockIn ? localLocks(leagueId, matchup.week, matchup.teams) : null,
    matchupProjections(matchup.league, matchup.teams, now,
      lockIn && matchup.teams.length === 2 ? matchupDays(feed.games, false)[0] : null),
    liveLocks,
  ]);
  const matchedPicks = Object.fromEntries(matchup.teams.flatMap(({rosterId}) =>
    apiPicks[rosterId] == null ? [] : [[rosterId, apiPicks[rosterId]]]));
  const savedLocks = Object.keys(matchedPicks).length ? {...local, ...matchedPicks} : local;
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
    <>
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
    </>
  );
}

async function LeaguePanel({ matchup, leagueId, feed, directory, now, lockIn, liveLocks }) {
  const {league, week} = matchup;
  let dashboard;
  if (matchup.teams?.length) {
    const [forecasts, picks] = await Promise.all([
      matchupProjections(league, matchup.teams, now, null, {scheduleContext: false}),
      liveLocks,
    ]);
    const teams = attachProjections(matchup.teams.map((team) => ({
      ...team, players: team.players.map((player) => playerWeek(player, directory, feed, lockIn, now)),
    })), forecasts.snapshot, week, now);
    dashboard = <LeagueDashboard key={`${leagueId}:${week}`} teams={teams}
      lockIn={lockIn} picks={picks} observedAt={now} week={week}
      season={String(league.season)} seasonType={league.season_type}
      ready={Boolean(forecasts.snapshot && feed.scoreboardAvailable && feed.statsAvailable && feed.rules)}
      forecastNotice={forecasts.message || (!feed.scoreboardAvailable ? "Game schedule unavailable."
        : !feed.statsAvailable ? "Completed box scores unavailable." : null)} />;
  }
  return matchup.message ? <p className="notice" role="status">{matchup.message}</p> : dashboard;
}

export async function LeagueViews({ username, leagueId, fresh, initialView }) {
  const matchup = await currentMatchup(username, leagueId, {leagueWide: true, fresh}).catch(() => ({
    message: "Couldn’t load the league from Sleeper. Reload to try again.",
  }));
  const {league, week, matchupTeams} = matchup;
  const lockIn = Number(league?.settings?.game_mode) === 1;
  const liveLocks = lockIn && matchup.teams?.length ? sleeperLocks(leagueId, week, matchup.teams) : {};
  const [feed, directory] = matchup.teams?.length ? await Promise.all([
    loadWeekGames(league, week, {fresh}),
    playerDirectory(),
  ]) : [null, null];
  const shared = {leagueId, feed, directory, now: Date.now(), lockIn, liveLocks};
  const matchupProps = {
    ...shared,
    matchup: {
      ...matchup,
      teams: matchupTeams,
      message: matchup.message || (!matchupTeams && "Sleeper has no matchup for this roster this week."),
    },
  };
  const leagueProps = {...shared, matchup};

  // Stream the requested panel independently while the other panel loads in parallel.
  const panels = initialView === "league"
    ? {leaguePanel: <LeaguePanel {...leagueProps} />, matchupPanel: <MatchupPanel {...matchupProps} />}
    : {matchupPanel: <MatchupPanel {...matchupProps} />, leaguePanel: <LeaguePanel {...leagueProps} />};
  return <DashboardScreen leagueName={league?.name} week={week}
    {...panels} />;
}
