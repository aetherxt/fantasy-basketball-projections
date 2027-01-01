"use client";

import { useEffect, useMemo, useState } from "react";
import { leagueForecasts, starterLock } from "../../lib/matchup-odds";
import { LeagueDistributions, formatPoints, formatRange, projectionModels } from "./league-distributions";
import { useScoreboardRefresh } from "../scoreboard-refresh";

const percent = new Intl.NumberFormat("en-US", {style: "percent", maximumFractionDigits: 1});
const date = new Intl.DateTimeFormat("en-US", {month: "short", day: "numeric", timeZone: "UTC"});
const localTipoff = new Intl.DateTimeFormat("en-US", {
  month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
});
const reserves = [["BN", "Bench"], ["IR", "Injured reserve"], ["Taxi", "Taxi"], ["Matchup roster only", "Matchup roster only"]];

function NextGame({player, lock, now, local}) {
  if (lock) {
    const {game, confirmed} = lock;
    return <><strong>{formatPoints(game?.score)}</strong>
      <small>{confirmed ? "Locked" : "Settled"}{game && ` · ${game.away ? "@" : "vs "}${game.opponent}`}</small></>;
  }
  const game = player.remaining.find((entry) => entry.status !== "postponed");
  if (!game) return <small>No games left</small>;
  const label = game.start != null && local
    ? localTipoff.format(game.start)
    : date.format(new Date(`${game.date}T00:00:00Z`));
  const projection = game.start > now ? game.projection?.monteCarlo : null;
  const role = game.start > now ? game.projection?.roleScenario : null;
  return (
    <>
      {game.status === "live" ? <strong>Live</strong> : <>
        <strong className="projection-monte-carlo" title="Monte Carlo median">M {formatPoints(projection?.p50)}</strong>
        {projection && <small title="Monte Carlo middle 50%">{formatRange(projection.p25, projection.p75)}</small>}
        <strong className="projection-role" title="HMM median">H {formatPoints(role?.p50)}</strong>
        {role && <small title="HMM middle 50%">{formatRange(role.p25, role.p75)}</small>}
      </>}
      <small>{game.away ? "@" : "vs "}{game.opponent} · {label}</small>
    </>
  );
}

function LineupRow({player, slot, picks, now, local}) {
  return (
    <tr>
      <td><span className="position-badge" data-slot={slot.split(" ")[0]}>{slot}</span></td>
      <th scope="row">
        {player?.name ?? "Empty slot"}
        {player && (player.team || player.injuryStatus) && <small className="league-player-info">
          {player.team}{player.injuryStatus && <span className="player-status" data-status={player.injuryStatus.toUpperCase()}>
            {player.injuryStatus}
          </span>}
        </small>}
      </th>
      <td className="league-player-score">{player
        ? <NextGame player={player} lock={starterLock(player, picks)} now={now} local={local} /> : "—"}</td>
    </tr>
  );
}

function Lineup({team, picks, now, local}) {
  const starters = new Map(team.players.filter((player) => player.starting).map((player) => [player.slotIndex, player]));
  return (
    <article className="league-lineup">
      <h3>{team.name}</h3>
      <table aria-label={`${team.name} lineup and bench`}>
        <thead><tr><th scope="col">Slot</th><th scope="col">Player</th><th scope="col">Next game or locked FPTS</th></tr></thead>
        <tbody aria-label="Starters">
          <tr className="league-roster-group"><th colSpan={3} scope="rowgroup">Starters</th></tr>
          {team.starterSlots.map((slot, index) => {
            const player = starters.get(index);
            return <LineupRow key={index} slot={player?.position || slot} player={player} picks={picks} now={now} local={local} />;
          })}
        </tbody>
        {reserves.map(([position, title]) => {
          const players = team.players.filter((player) => !player.starting && player.position === position);
          if (!players.length) return null;
          return <tbody key={position} aria-label={title}>
            <tr className="league-roster-group"><th colSpan={3} scope="rowgroup">{title}</th></tr>
            {players.map((player) => <LineupRow key={player.id} slot={position === "Matchup roster only" ? "—" : position}
              player={player} picks={picks} now={now} local={local} />)}
          </tbody>;
        })}
      </table>
    </article>
  );
}

function MatchupSide({team, forecasts, side}) {
  return (
    <span className={`league-matchup-side win-side-${side}`}>
      <span className="league-team-name">{team.name}</span>
      <span className="league-matchup-metrics">
        <small>Model</small><small>Win %</small><small>Projected FPTS</small><small>Middle 50%</small>
        {projectionModels.map(({key, label, marker, style}) => {
          const score = forecasts?.models[key][team.rosterId];
          return <span className={`league-matchup-model ${style}`} key={key}>
            <strong aria-label={label} title={label}>{marker}</strong>
            <strong>{score?.win != null ? percent.format(score.win) : "—"}</strong>
            <strong>{formatPoints(score?.median)}</strong>
            <strong>{formatRange(score?.p25, score?.p75)}</strong>
          </span>;
        })}
      </span>
    </span>
  );
}

function groupMatchups(teams) {
  const groups = new Map();
  for (const team of teams) {
    const key = team.matchupId == null ? `roster:${team.rosterId}` : `matchup:${team.matchupId}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(team);
  }
  return groups;
}

export function LeagueDashboard({teams, lockIn, picks, observedAt, ready, forecastNotice, season, seasonType, week}) {
  const [local, setLocal] = useState(false);
  useEffect(() => setLocal(true), []);
  const live = useScoreboardRefresh(season, seasonType, week);
  const currentTeams = useMemo(() => live.size ? teams.map((team) => ({
    ...team, players: team.players.map((player) => ({...player, remaining: player.remaining.map((game) => (
      game.status === "remaining" && live.has(game.id) ? {...game, status: "live", projection: null} : game
    ))})),
  })) : teams, [teams, live]);
  const matchups = useMemo(() => groupMatchups(currentTeams), [currentTeams]);
  const forecasts = useMemo(() => ready && lockIn ? leagueForecasts(matchups, picks) : null,
    [ready, lockIn, matchups, picks]);

  return (
    <>
      {forecastNotice && <p className="notice" role="status">{forecastNotice}</p>}
      <section className="league-section" aria-labelledby="league-matchups">
        <div className="win-chance-header">
          <h2 id="league-matchups">Matchups</h2>
          {lockIn && <span className="league-model-legend">
            {projectionModels.map(({key, label, marker, style}) => <small key={key} className={style}>{marker} · {label}</small>)}
          </span>}
        </div>
        <div className="league-matchups">
          {[...matchups].map(([key, group]) => (
            <details className="league-matchup" key={key}>
              <summary>
                <span className="league-matchup-summary">
                  {group.map((team, index) => (
                    <span className="league-matchup-entry" key={team.rosterId}>
                      {index > 0 && <span className="league-versus" aria-hidden="true">vs</span>}
                      <MatchupSide team={team} side={index % 2} forecasts={forecasts} />
                    </span>
                  ))}
                  {group.length === 1 && <small className="league-no-opponent">No opponent this week</small>}
                </span>
                <span className="league-matchup-chevron" aria-hidden="true">⌄</span>
              </summary>
              <div className="league-lineups">
                {group.map((team) => <Lineup key={team.rosterId} team={team} picks={picks[team.rosterId]} now={observedAt} local={local} />)}
              </div>
            </details>
          ))}
        </div>
      </section>
      <LeagueDistributions teams={teams} forecasts={forecasts} lockIn={lockIn} />
    </>
  );
}
