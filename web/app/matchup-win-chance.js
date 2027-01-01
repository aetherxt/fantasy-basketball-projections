"use client";

import { useMemo } from "react";
import { matchupOdds, replayWinHistory } from "../lib/matchup-odds";

const pct = new Intl.NumberFormat("en-US", {style: "percent", maximumFractionDigits: 1});
const points = new Intl.NumberFormat("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const stamp = new Intl.DateTimeFormat("en-US", {
  timeZone: "UTC", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
});
const matchupDate = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York", month: "short", day: "numeric",
});

export function ScoreDistributions({odds, names, caption = "Projected score distributions"}) {
  const {bins, low, step} = odds ?? {bins: 1, low: 0, step: 0};
  const results = odds?.results ?? [];
  const x = (bin) => 26 + bin / bins * 588;
  const plotTop = 12;
  const plotHeight = 144;
  const baseline = plotTop + plotHeight;
  const tickStride = Math.ceil(bins / 8);
  const ticks = Array.from({length: odds ? bins + 1 : 0}, (_, bin) => bin)
    .filter((bin) => bin === bins || (bin % tickStride === 0 && bins - bin >= tickStride / 2));
  // Smooth the displayed histogram with a Gaussian kernel. Odds and quantiles use the original draws.
  const curves = results.map(({histogram}) => Array.from({length: 121}, (_, index) => {
    const bin = index / 120 * bins;
    const height = histogram.reduce((total, frequency, center) =>
      total + frequency * Math.exp(-0.5 * ((bin - center - 0.5) / 0.7) ** 2), 0);
    return {bin, height};
  }));
  const peak = Math.max(0, ...curves.flatMap((curve) => curve.map(({height}) => height)));
  const lines = curves.map((curve) => curve.map(({bin, height}, index) =>
    `${index === 0 ? "M" : "L"}${x(bin).toFixed(2)},${(baseline - height / peak * plotHeight).toFixed(2)}`).join(" "));
  return (
    <figure className="win-chart score-distribution-chart">
      {caption && <figcaption>{caption}</figcaption>}
      <svg className="score-plot" viewBox="0 0 640 200" role="img" aria-label={odds ? results.map((team, i) =>
        `${names[i]} middle 50%: ${points.format(team.p25)}–${points.format(team.p75)} fantasy points`).join("; ")
        : "Projected score distributions unavailable"}>
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => plotTop + plotHeight * fraction).map((y) =>
          <line key={y} x1={x(0)} x2={x(bins)} y1={y} y2={y} />)}
        {lines.map((line, i) => <path key={i} className={`score-area win-side-${i}`}
          d={`${line} L${x(bins)},${baseline} L${x(0)},${baseline} Z`} />)}
        {lines.map((line, i) => <path key={i} className={`score-line win-side-${i}`} d={line} />)}
        {ticks.map((bin) => (
          <g key={bin}>
            <line x1={x(bin)} x2={x(bin)} y1={baseline} y2={baseline + 5} />
            <text x={x(bin)} y={baseline + 21} textAnchor="middle">{low + bin * step}</text>
          </g>
        ))}
        <text x="320" y={baseline + 39} textAnchor="middle">Fantasy points</text>
        {results[0]?.histogram.map((_, bin) => (
          <rect key={bin} x={x(bin)} y={plotTop} width={x(bin + 1) - x(bin)} height={plotHeight} fill="transparent">
            <title>{`${low + bin * step}–${low + (bin + 1) * step} FPTS · ${names.map((name, i) =>
              `${name} ${pct.format(results[i].histogram[bin])}`).join(" · ")}`}</title>
          </rect>
        ))}
      </svg>
    </figure>
  );
}

function WinHistory({history, now, current, names}) {
  const {start, end, points, dateTicks} = history;
  const series = current
    ? [...points.filter((point) => point.at < now), {at: now, win: current, live: true}]
    : [];
  const plotLeft = 91;
  const plotRight = 624;
  const baseline = 156;
  const x = (at) => plotLeft + (plotRight - plotLeft) * (Math.min(at, end) - start) / Math.max(1, end - start);
  const y = (probability) => baseline - 140 * probability;
  const latest = series.at(-1)?.win;
  return (
    <figure className="win-chart win-history-chart">
      <figcaption>Win chance over time</figcaption>
      <svg className="history-plot" viewBox="0 0 640 194" role="img"
        aria-label={latest ? `Win chance over time. Latest: ${names.map((name, i) =>
          `${name} ${pct.format(latest[i])}`).join(", ")}` : "Win chance history unavailable"}>
        {[1, 0.5, 0].map((probability) => (
          <g key={probability}>
            <text className="history-percent-label" x="66" y={y(probability)}
              textAnchor="end" dominantBaseline="middle">{pct.format(probability)}</text>
            <line x1={plotLeft} x2={plotRight} y1={y(probability)} y2={y(probability)} />
          </g>
        ))}
        {dateTicks.map((at) => (
          <g key={at}>
            <line x1={x(at)} x2={x(at)} y1={baseline} y2={baseline + 6} />
            <text className="history-date-label" x={x(at)} y={baseline + 25}
              textAnchor="middle">{matchupDate.format(at)}</text>
          </g>
        ))}
        {names.map((name, i) => (
          <g className={`win-side-${i}`} key={i}>
            {series.length > 1 && <polyline
              points={series.map((point) => `${x(point.at)},${y(point.win[i])}`).join(" ")} />}
            {series.map((point) => (
              <circle className={point.live ? undefined : "history-replay-point"} key={point.at}
                cx={x(point.at)} cy={y(point.win[i])} r={point.live ? 4 : 3.5}>
                <title>{`${stamp.format(point.at)} UTC · ${name} ${pct.format(point.win[i])} · ${point.live ? "Current estimate" : "Reconstructed"}`}</title>
              </circle>
            ))}
          </g>
        ))}
      </svg>
      {current && !points.length && <p className="win-chart-note">Preweek coverage is too sparse to reconstruct the earlier odds.</p>}
    </figure>
  );
}

export function MatchupWinChance({teams, picks, replayStart, replayEnd, observedAt, ready, lockIn}) {
  const odds = useMemo(() => ready && lockIn ? matchupOdds(teams, picks) : null, [ready, lockIn, teams, picks]);
  const history = useMemo(() => ready && lockIn ? replayWinHistory(teams, replayStart, observedAt, replayEnd)
    : {start: observedAt, end: observedAt, points: [], dateTicks: []}, [ready, lockIn, teams, replayStart, replayEnd, observedAt]);

  const names = teams.map((team) => team.name);
  const results = odds?.results;
  return (
    <section className="win-chance" aria-labelledby="win-chance-heading">
      <div className="win-chance-header">
        <h2 id="win-chance-heading">Matchup win chance</h2>
      </div>
      <div className="win-scorecards">
        {teams.map((roster, i) => {
          const team = results?.[i];
          return (
            <div className={`win-scorecard win-side-${i}`} key={roster.rosterId}>
              <div><h3>{roster.name}</h3><strong className="win-percent"
                aria-label={team ? undefined : "Win chance unavailable"}>{team ? pct.format(team.win) : "—"}</strong></div>
              <p>{team ? points.format(team.median) : "—"} median FPTS <span>·</span> {team
                ? `${points.format(team.p25)}–${points.format(team.p75)}` : "—"} middle 50%</p>
              <small>{team ? points.format(team.locked) : "—"} locked or settled FPTS <span>·</span> {team
                ? team.projected : "—"} projected slots</small>
            </div>
          );
        })}
      </div>
      <div className="win-charts">
        <ScoreDistributions odds={results ? odds : null} names={names} />
        <WinHistory history={history} now={observedAt} current={results?.map((team) => team.win)} names={names} />
      </div>
      {results && !odds.locksKnown && <p className="win-coverage">Sleeper locks are unavailable for at least one roster.</p>}
      {!results && odds?.status !== "insufficient_coverage" && <p className="win-method">{odds?.error || (lockIn ? "Waiting for the current matchup schedule and scoring data."
        : "Win forecasts are available for Lock-In matchups.")}</p>}
    </section>
  );
}
