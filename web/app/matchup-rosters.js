"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { gameDay, matchupDays, nextScoreboardCheck, scoreboardWindow } from "../lib/matchup-calendar";
import { parseLockSnapshot } from "../lib/lock-snapshot";
import { MatchupWinChance } from "./matchup-win-chance";

const points = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const dayLabel = new Intl.DateTimeFormat("en-US", {
  timeZone: "UTC", weekday: "short", day: "numeric",
});
const fullDate = new Intl.DateTimeFormat("en-US", {
  timeZone: "UTC", weekday: "long", month: "long", day: "numeric",
});
const timeLabel = new Intl.DateTimeFormat("en-US", {
  hourCycle: "h23", hour: "2-digit", minute: "2-digit",
});
const lockWindows = {
  closed: "Lock window closed",
  likely_closed: "Lock window likely closed",
  benched: "Unavailable to lock while benched",
};

function projectionLabel(name, summary) {
  return summary
    ? `${name} median ${points.format(summary.p50)} FPTS, middle 50% ${points.format(summary.p25)} to ${points.format(summary.p75)} FPTS`
    : `${name} projection unavailable`;
}

function ProjectedRange({name, marker, summary, variant}) {
  const range = summary ? `${points.format(summary.p25)}–${points.format(summary.p75)}` : "—";
  return (
    <span className={`tile-projection ${variant}${summary ? "" : " projection-missing"}`}
      role="img" aria-label={projectionLabel(name, summary)}>
      <span>{marker}</span><strong>{range}</strong>
    </span>
  );
}

function GameTile({game, local, settled, lockedGame}) {
  const finished = game.status === "finished";
  const score = Number.isFinite(game.score) ? points.format(game.score) : game.didNotPlay ? "DNP" : "—";
  const tipoff = local && game.start != null ? timeLabel.format(game.start) : "—";
  const state = game.status === "live" ? "Live" : game.status === "postponed" ? "Postponed" : null;
  const opponent = `${game.away ? "@" : "vs"} ${game.opponent}`;
  const lockLabel = game.id === lockedGame?.gameId ? "Locked" : settled ? "Settled" : null;
  const lockWindow = lockWindows[game.lockWindow];
  const outcome = finished ? Number.isFinite(game.score) ? `${score} FPTS` : game.didNotPlay ? "DNP" : "Score unavailable"
    : state || (game.start == null ? "Time TBD" : tipoff);
  const afterLock = !lockLabel && lockedGame?.date != null && (
    game.start != null && lockedGame.start != null ? game.start > lockedGame.start : game.date > lockedGame.date
  );
  const windowStatus = afterLock ? "Another game is locked" : lockWindow;
  const unavailable = !lockLabel && !afterLock && Boolean(game.didNotPlay || lockWindow);
  const showForecast = game.status === "remaining";
  const projection = game.projection;
  const monteCarloLabel = "Monte Carlo";
  const roleLabel = "HMM role scenario";
  const description = [opponent, finished ? "Final" : null, outcome, lockLabel || windowStatus,
    showForecast ? projectionLabel(monteCarloLabel, projection?.monteCarlo) : null,
    showForecast ? projectionLabel(roleLabel, projection?.roleScenario) : null,
    projection?.officialStatusZero ? "Zero forecast based on official injury status" : null].filter(Boolean).join(", ");
  const style = `matchup-tile${finished ? " tile-final" : ""}${lockLabel ? " tile-counted" : ""}${unavailable ? " tile-unavailable" : ""}${afterLock ? " tile-after-lock" : ""}`;
  return (
    <span className={style} title={description}>
      <span className={showForecast ? "tile-heading tile-heading-inline" : "tile-heading"}>
        <strong className="tile-opponent">{game.away ? "@" : ""}{game.opponent}</strong>
        {finished || state || game.start == null ? <span className="tile-value">{finished ? score : state || "TBD"}</span>
          : <time className="tile-value" dateTime={new Date(game.start).toISOString()}>{tipoff}</time>}
      </span>
      {showForecast && <span className="tile-projections">
        <ProjectedRange name={monteCarloLabel} marker="M" summary={projection?.monteCarlo} variant="projection-monte-carlo" />
        <ProjectedRange name={roleLabel} marker="H" summary={projection?.roleScenario} variant="projection-role" />
      </span>}
    </span>
  );
}

const benchGroups = [
  ["BN", "Bench"], ["Taxi", "Taxi"], ["Matchup roster only", "Matchup roster only"], ["IR", "Injured reserve"],
];

function groupRoster(roster, local, liveGameIds) {
  const players = roster.map((player) => {
    const gamesByDay = new Map();
    for (const game of [...player.finished, ...player.remaining]) {
      const day = gameDay(game, local);
      if (!gamesByDay.has(day)) gamesByDay.set(day, []);
      gamesByDay.get(day).push(game.status === "remaining" && liveGameIds.has(game.id)
        ? {...game, status: "live", projection: null} : game);
    }
    const stack = Math.max(1, ...Array.from(gamesByDay.values(), (games) => games.length));
    return {...player, gamesByDay, stack};
  });
  return [
    {title: null, players: players.filter((player) => player.starting)
      .sort((a, b) => a.slotIndex - b.slotIndex)},
    ...benchGroups.map(([position, title]) => ({
      title, players: players.filter((player) => player.position === position),
    })),
  ];
}

function RosterGroup({ players, title, days, local, playerLocks }) {
  if (!players.length) return null;

  return (
    <tbody aria-label={title || "Starters"}>
      {title && <tr className="roster-group-title"><th scope="rowgroup" colSpan={days.length + 1}>{title}</th></tr>}
      {players.map((player) => {
        const locked = playerLocks.get(player.id);
        const settled = locked ? null : player.settled;
        const hasDetails = player.team || player.injuryStatus || locked?.score === null;
        return (
          <tr className="player" key={player.id} style={{"--game-stack": player.stack}}>
            <th scope="row" className="player-column">
              <div className="player-identity">
                <span className="position-badge" data-slot={player.position.split(" ")[0]}>{player.position}</span>
                <span className="player-name">
                  <strong title={player.name}>{player.name}</strong>
                  {hasDetails && (
                    <small className="player-details">
                      {player.team && <span>{player.team}</span>}
                      {player.injuryStatus && <span className="player-status" data-status={player.injuryStatus.toUpperCase()}>{player.injuryStatus}</span>}
                      {locked?.score === null && <span title="Locked score pending">Pending</span>}
                    </small>
                  )}
                </span>
              </div>
            </th>
            {days.map((day) => (
              <td key={day}>
                {player.gamesByDay.has(day) ? player.gamesByDay.get(day).map((game) => (
                  <GameTile game={game} key={game.id} local={local} settled={game.id === settled?.id}
                    lockedGame={locked} />
                )) : <span className="off-day" title={player.team ? "No game" : "Team unavailable"}>—</span>}
              </td>
            ))}
          </tr>
        );
      })}
    </tbody>
  );
}

function Team({ team, days, local, lockIn, picks, hasTabs, selected, liveGameIds }) {
  const groups = groupRoster(team.players, local, liveGameIds);
  const playerLocks = new Map(team.players.flatMap((player) => {
    const gameId = picks?.[player.id];
    if (!gameId) return [];
    const game = [...player.finished, ...player.remaining].find((entry) => entry.id === gameId);
    return [[player.id, {gameId, score: game?.score ?? null, date: game?.date, start: game?.start}]];
  }));
  const knownScores = [...playerLocks.values()].map((lock) => lock.score).filter(Number.isFinite);
  const complete = picks != null && knownScores.length === Object.keys(picks).length;
  const showTotal = complete || knownScores.length > 0;
  const total = knownScores.reduce((sum, score) => sum + score, 0);

  return (
    <section className="team" id={`roster-panel-${team.rosterId}`} hidden={!selected}
      role={hasTabs ? "tabpanel" : undefined} tabIndex={hasTabs ? 0 : undefined}
      aria-labelledby={hasTabs ? `roster-tab-${team.rosterId}` : `team-${team.rosterId}`}>
      <header className="team-header">
        <h2 id={`team-${team.rosterId}`}>{team.name}</h2>
        {lockIn && (
          <div className="team-score">
            <strong>{showTotal ? points.format(total) : "—"}</strong>
            <small>Locked FPTS{showTotal && !complete ? " · partial" : ""}</small>
          </div>
        )}
      </header>
      {team.players.length ? (
        <div className="roster-scroll">
          <table className="roster-table" aria-label={`${team.name} weekly player schedule`} style={{"--day-count": days.length}}>
            <colgroup>
              <col className="player-track" />
              {days.length > 0 && <col span={days.length} />}
            </colgroup>
            <thead>
              <tr>
                <th scope="col" className="player-column">Player</th>
                {days.map((day) => (
                  <th scope="col" key={day}>
                    <time dateTime={day} title={fullDate.format(Date.parse(day))}>{dayLabel.format(Date.parse(day))}</time>
                  </th>
                ))}
              </tr>
            </thead>
            {groups.map(({title, players}) => (
              <RosterGroup key={title || "Starters"} title={title} players={players} days={days} local={local}
                playerLocks={playerLocks} />
            ))}
          </table>
        </div>
      ) : <p className="team-empty muted">Sleeper has no players listed.</p>}
    </section>
  );
}

export function MatchupRosters({leagueId, week, teams, schedule, lockIn, savedLocks, observedAt, scoresReady, season, seasonType}) {
  const router = useRouter();
  const [liveGameIds, setLiveGameIds] = useState(() => new Set());
  const [importedLocks, setPicks] = useState(null);
  const [locksLoaded, setLocksLoaded] = useState(false);
  const picks = savedLocks ?? importedLocks;
  const [error, setError] = useState(null);
  const [local, setLocal] = useState(false);
  const [selectedRoster, setSelectedRoster] = useState(0);
  const rosterTabs = useRef([]);
  useEffect(() => setLocal(true), []);
  const leagueDays = matchupDays(schedule, false);
  const days = local ? matchupDays(schedule, true) : leagueDays;
  const hasTabs = teams.length > 1;
  const activeTab = Math.min(selectedRoster, teams.length - 1);
  const activeGames = teams.flatMap((team) => team.players.flatMap((player) => player.remaining));
  const hasScheduledGames = activeGames.some((game) => game.status === "remaining");
  const rosterIds = teams.map((team) => team.rosterId);
  const storageKey = `sleeper-locks:${leagueId}:${week}:${rosterIds.join(":")}`;

  useEffect(() => {
    const controller = new AbortController();
    const type = ["regular", "post", "pre"].includes(seasonType) ? seasonType : "regular";
    const query = new URLSearchParams({season, seasonType: type, week: String(week)});
    let deadline = nextScoreboardCheck(Date.now());
    let timer;
    async function checkGames() {
      window.clearTimeout(timer);
      const now = Date.now();
      const due = now >= deadline;
      if (due) deadline = nextScoreboardCheck(now);
      timer = window.setTimeout(checkGames, Math.max(0, deadline - now));
      if (!due || !scoreboardWindow(now)) return;
      try {
        const response = await fetch(`/api/scoreboard?${query}`, {signal: controller.signal, cache: "no-store"});
        if (response.ok) {
          const {live} = await response.json();
          if (!controller.signal.aborted) setLiveGameIds(new Set(live.map(String)));
        }
      } catch {
        // The matchup refresh below can still retrieve scores if this request failed.
      } finally {
        if (!controller.signal.aborted) router.refresh();
      }
    }
    timer = window.setTimeout(checkGames, Math.max(0, deadline - Date.now()));
    document.addEventListener("visibilitychange", checkGames);
    window.addEventListener("focus", checkGames);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", checkGames);
      window.removeEventListener("focus", checkGames);
    };
  }, [router, season, seasonType, week]);

  useEffect(() => {
    if (!lockIn || savedLocks) return;
    try {
      const stored = localStorage.getItem(storageKey);
      if (stored) setPicks(JSON.parse(stored));
    } catch {
      setPicks(null);
    } finally {
      setLocksLoaded(true);
    }
  }, [storageKey, lockIn, savedLocks]);

  async function importLocks(event) {
    const file = event.currentTarget.files[0];
    event.currentTarget.value = "";
    if (!file) return;
    try {
      if (file.size > 262144) throw new Error("Choose the Sleeper lock JSON file.");
      const result = parseLockSnapshot(JSON.parse(await file.text()), leagueId, week, rosterIds);
      localStorage.setItem(storageKey, JSON.stringify(result));
      setPicks(result);
      setError(null);
    } catch (failure) {
      setError(failure instanceof SyntaxError ? "Couldn’t read the Sleeper lock JSON." : failure.message);
    }
  }

  function navigateRosterTabs(event, index) {
    const last = teams.length - 1;
    const targets = {
      ArrowLeft: index === 0 ? last : index - 1,
      ArrowRight: index === last ? 0 : index + 1,
      Home: 0,
      End: last,
    };
    const next = targets[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setSelectedRoster(next);
    rosterTabs.current[next]?.focus();
  }

  return (
    <>
      {lockIn && !savedLocks && (
        <div className="notice lock-import">
          <label className="lock-import-label">
            Import Sleeper locks
            <input type="file" accept=".json,application/json" onChange={importLocks} />
          </label>
          {(error || !picks) && <small role="status">{error || "No signed-in lock snapshot loaded."}</small>}
        </div>
      )}
      {teams.length === 2 && (
        <MatchupWinChance teams={teams} picks={picks} lockIn={lockIn}
          ready={scoresReady && Boolean(savedLocks || locksLoaded || !lockIn)}
          replayStart={leagueDays[0]} replayEnd={leagueDays.at(-1)} observedAt={observedAt} />
      )}
      <div className="roster-toolbar">
        {days.length > 0 && (
          <p className="schedule-legend">
            <span className="legend-final">Latest</span>
            <span className="legend-counted">Locked</span>
            <span className="legend-unavailable">Unavailable</span>
            {hasScheduledGames && <>
              <span>Middle 50% FPTS</span>
              <span className="projection-monte-carlo">M · Monte Carlo</span>
              <span className="projection-role" title="Current role with baseline shooting conversion">H · Hidden Markov Model</span>
            </>}
          </p>
        )}
        {hasTabs && (
          <div className="roster-tabs" role="tablist" aria-label="Matchup rosters">
            {teams.map((team, index) => (
              <button key={team.rosterId} id={`roster-tab-${team.rosterId}`} type="button" role="tab"
                ref={(element) => { rosterTabs.current[index] = element; }}
                aria-selected={index === activeTab} aria-controls={`roster-panel-${team.rosterId}`}
                tabIndex={index === activeTab ? 0 : -1}
                onClick={() => setSelectedRoster(index)} onKeyDown={(event) => navigateRosterTabs(event, index)}>
                {index === 0 ? "Your roster" : teams.length === 2 ? "Opponent roster" : team.name}
              </button>
            ))}
          </div>
        )}
      </div>
      <div className={hasScheduledGames ? "roster-panels has-scheduled-games" : "roster-panels"}>
        {teams.map((team, index) => (
          <Team key={team.rosterId} team={team} days={days} local={local} lockIn={lockIn}
            picks={picks?.[team.rosterId]} hasTabs={hasTabs} selected={index === activeTab} liveGameIds={liveGameIds} />
        ))}
      </div>
    </>
  );
}
