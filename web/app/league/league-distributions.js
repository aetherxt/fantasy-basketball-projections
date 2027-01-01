"use client";

import { useState } from "react";

export const projectionModels = [
  {key: "monteCarlo", label: "Monte Carlo", marker: "M", style: "projection-monte-carlo"},
  {key: "roleScenario", label: "HMM", marker: "H", style: "projection-role"},
];

const points = new Intl.NumberFormat("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2});
export const formatPoints = (value) => Number.isFinite(value) ? points.format(value) : "—";
export const formatRange = (low, high) => Number.isFinite(low) && Number.isFinite(high)
  ? `${formatPoints(low)}–${formatPoints(high)}` : "—";

function DistributionStack({teams, forecasts, active, select}) {
  const axis = forecasts?.axis;
  const left = 155;
  const right = 700;
  const row = 42;
  const bottom = teams.length * row + 12;
  const x = (bin) => left + (right - left) * bin / axis.bins;
  const ticks = axis ? Array.from({length: axis.bins + 1}, (_, bin) => bin)
    .filter((bin) => bin === axis.bins || (bin % Math.ceil(axis.bins / 8) === 0 && axis.bins - bin > 1)) : [];
  const curves = teams.map(({rosterId}) => projectionModels.flatMap((model) => {
    const histogram = forecasts?.models[model.key][rosterId]?.histogram;
    if (!histogram?.length) return [];
    const heights = Array.from({length: 91}, (_, index) => histogram.reduce((sum, mass, bin) => (
      sum + mass * Math.exp(-0.5 * ((index / 90 * axis.bins - bin - 0.5) / 0.7) ** 2)
    ), 0));
    return [{...model, heights}];
  }));
  const peak = Math.max(0, ...curves.flat(1).flatMap(({heights}) => heights));
  return (
    <div className="league-stack-scroll">
      <svg className="league-stack" viewBox={`0 0 724 ${bottom + 39}`} role="group" aria-label="Weekly score distributions by team">
        {ticks.map((bin) => <g key={bin} className="league-stack-tick">
          <line x1={x(bin)} y1="8" x2={x(bin)} y2={bottom} />
          <text x={x(bin)} y={bottom + 17} textAnchor="middle">{axis.low + bin * axis.step}</text>
        </g>)}
        {teams.map((team, index) => {
          const baseline = (index + 1) * row + 4;
          const paths = curves[index].map(({heights, ...model}) => {
            const line = heights.map((height, sample) => {
              const left = x(sample / 90 * axis.bins).toFixed(1);
              const top = (baseline - 30 * height / peak).toFixed(1);
              return `${sample ? "L" : "M"}${left},${top}`;
            }).join(" ");
            return {...model, line};
          });
          const selected = team.rosterId === active;
          return <g key={team.rosterId} className="league-stack-row" role="button" tabIndex={0} aria-pressed={selected}
            aria-label={`Select ${team.name}`} onClick={() => select(team.rosterId)} onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                select(team.rosterId);
              }
            }}>
            <title>{team.name}</title>
            <rect x="2" y={baseline - 37} width="718" height="41" rx="5" className="league-stack-target" />
            <text x="12" y={baseline - 10}>{team.name.length > 17 ? `${team.name.slice(0, 16)}…` : team.name}</text>
            <line className="league-stack-baseline" x1={left} x2={right} y1={baseline} y2={baseline} />
            {paths.length ? <>
              {paths.map(({key, style, line}) => <path key={key} className={`league-stack-area ${style}`}
                d={`${line} L${right},${baseline} L${left},${baseline} Z`} />)}
              {paths.map(({key, label, style, line}) => <path key={key} className={`league-stack-curve ${style}`} d={line}>
                <title>{team.name} · {label}</title>
              </path>)}
            </> : <text className="league-stack-empty" x={left + 10} y={baseline - 10}>No projection</text>}
          </g>;
        })}
        {axis && <text x={(left + right) / 2} y={bottom + 34} textAnchor="middle">Fantasy points</text>}
      </svg>
    </div>
  );
}

export function LeagueDistributions({teams, forecasts, lockIn}) {
  const [selection, select] = useState(teams[0]?.rosterId);
  const activeIndex = Math.max(0, teams.findIndex((team) => team.rosterId === selection));
  const active = teams[activeIndex];
  if (!active) return null;

  const scores = projectionModels.map(({key}) => forecasts?.models[key][active.rosterId]);
  const move = (step) => select(teams[(activeIndex + step + teams.length) % teams.length].rosterId);
  const stats = [
    ["Mean", (score) => formatPoints(score?.mean)],
    ["Median", (score) => formatPoints(score?.median)],
    ["Middle 50%", (score) => formatRange(score?.p25, score?.p75)],
    ["Middle 80%", (score) => formatRange(score?.p10, score?.p90)],
    ["IQR", (score) => formatPoints(score ? score.p75 - score.p25 : null)],
    ["Std. deviation", (score) => formatPoints(score?.deviation)],
  ];
  return (
    <section className="league-section" aria-labelledby="league-distributions">
      <h2 id="league-distributions">Projected weekly score distributions</h2>
      {!lockIn && <p className="muted">Weekly projections are available for Lock-In matchups.</p>}
      <div className="league-distributions">
        <DistributionStack teams={teams} forecasts={forecasts} active={active.rosterId} select={select} />
        <aside className="league-distribution-stats" aria-label="Selected team statistics">
          <div className="league-carousel">
            <button type="button" aria-label="Previous team" disabled={teams.length < 2} onClick={() => move(-1)}>‹</button>
            <div aria-live="polite"><h3>{active.name}</h3><small>{activeIndex + 1} / {teams.length}</small></div>
            <button type="button" aria-label="Next team" disabled={teams.length < 2} onClick={() => move(1)}>›</button>
          </div>
          <table aria-label={`${active.name} forecast statistics`}>
            <thead><tr><th scope="col">Stat</th>{projectionModels.map(({key, label, style}) =>
              <th scope="col" key={key} className={style}>{label}</th>)}</tr></thead>
            <tbody>{stats.map(([label, value]) => <tr key={label}><th scope="row">{label}</th>
              {scores.map((score, index) => <td key={projectionModels[index].key}>{value(score)}</td>)}
            </tr>)}</tbody>
          </table>
        </aside>
      </div>
    </section>
  );
}
