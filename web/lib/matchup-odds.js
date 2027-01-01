const simulations = 4096;
const flexPositions = { G: ["PG", "SG"], F: ["SF", "PF"], UTIL: ["PG", "SG", "SF", "PF", "C", "G", "F"] };
const zero = [0];
const cents = (score) => Math.sign(score) * Math.round((Math.abs(score) + 1e-9) * 100);
const easternOffset = new Intl.DateTimeFormat("en-US", {timeZone: "America/New_York", timeZoneName: "longOffset"});
const dayMs = 86400000;

function eligible(player, slot, index) {
  return (player.starting && player.slotIndex === index) || player.fantasyPositions.includes(slot)
    || (flexPositions[slot] ?? []).some((position) => player.fantasyPositions.includes(position));
}

function bestLineup(candidates, slots) {
  if (slots.length > candidates.length) return null;
  // Minimum-cost bipartite assignment. A cost of Infinity bars an ineligible slot.
  const costs = slots.map(({slot, index}) => candidates.map((player) =>
    eligible(player, slot, index) ? -player.median : Infinity));
  const playerCount = candidates.length + 1;
  const slotPotential = new Array(slots.length + 1).fill(0);
  const playerPotential = new Array(playerCount).fill(0);
  const assignedSlot = new Array(playerCount).fill(0);
  for (let slot = 1; slot <= slots.length; slot++) {
    assignedSlot[0] = slot;
    const previous = new Array(playerCount).fill(0);
    const distance = new Array(playerCount).fill(Infinity);
    const visited = new Array(playerCount).fill(false);
    let player = 0;
    do {
      visited[player] = true;
      const activeSlot = assignedSlot[player];
      let step = Infinity;
      let next = 0;
      for (let candidate = 1; candidate < playerCount; candidate++) {
        if (visited[candidate]) continue;
        const cost = costs[activeSlot - 1][candidate - 1] - slotPotential[activeSlot] - playerPotential[candidate];
        if (cost < distance[candidate]) {
          distance[candidate] = cost;
          previous[candidate] = player;
        }
        if (distance[candidate] < step) {
          step = distance[candidate];
          next = candidate;
        }
      }
      if (!Number.isFinite(step)) return null;
      for (let candidate = 0; candidate < playerCount; candidate++) {
        if (visited[candidate]) {
          slotPotential[assignedSlot[candidate]] += step;
          playerPotential[candidate] -= step;
        } else distance[candidate] -= step;
      }
      player = next;
    } while (assignedSlot[player]);
    while (player) {
      const prior = previous[player];
      assignedSlot[player] = assignedSlot[prior];
      player = prior;
    }
  }
  return candidates.filter((_, index) => assignedSlot[index + 1] !== 0);
}

export function starterLock(player, picks) {
  if (!player.starting) return null;
  const lockId = picks?.[player.id];
  if (lockId) return {game: player.finished.find((game) => game.id === lockId), confirmed: true};
  return player.settled ? {game: player.settled, confirmed: false} : null;
}

function teamInputs(team, picks, model = "monteCarlo") {
  const fixed = [];
  const slots = team.starterSlots.map((slot, index) => ({slot, index}));
  let missing = 0;
  const candidates = [];
  const drawKey = model === "roleScenario" ? "roleScenarioDraws" : "matchupDraws";
  for (const player of team.players) {
    if (["IR", "Taxi", "Matchup roster only"].includes(player.position)) continue;
    const lock = starterLock(player, picks);
    if (lock) {
      const {game} = lock;
      if (!Number.isFinite(game?.score)) {
        return {error: `${team.name} has a locked or settled starter whose final score is pending.`};
      }
      fixed.push({id: player.id, slot: player.slotIndex, game: game.id, score: cents(game.score)});
      continue;
    }
    const projected = player.remaining.filter((game) => game.projection?.[drawKey]?.length
      && game.projection[model]);
    if (!player.team || projected.length < player.remaining.length) missing++;
    const best = projected.reduce((choice, game) => !choice
      || game.projection[model].p50 > choice.projection[model].p50 ? game : choice, null);
    if (best) {
      candidates.push({...player, median: cents(best.projection[model].p50),
        draws: best.projection[drawKey].map(cents), game: best.id});
    } else if (player.team && player.remaining.length === 0) {
      candidates.push({...player, median: 0, draws: zero});
    }
  }
  const used = new Set(fixed.map((player) => player.slot));
  const open = slots.filter(({index}) => !used.has(index));
  const lineup = slots.length && bestLineup(candidates, open);
  if (!lineup || (missing && !lineup.some((player) => player.game))) {
    return {status: "insufficient_coverage"};
  }
  return {
    fixed, lineup, missing,
    lockedPoints: fixed.reduce((total, player) => total + player.score, 0),
    projected: lineup.filter((player) => player.game).length,
  };
}

function quantile(sorted, probability) {
  const index = (sorted.length - 1) * probability;
  const floor = Math.floor(index);
  return (sorted[floor] + (index - floor) * (sorted[Math.ceil(index)] - sorted[floor])) / 100;
}

function scoreAxis(totals) {
  const low = Math.floor(Math.min(...totals.map((scores) => Math.min(...scores))) / 500) * 5;
  const high = Math.ceil(Math.max(...totals.map((scores) => Math.max(...scores))) / 500) * 5;
  const step = Math.max(1, Math.ceil((high - low) / 18 / 5)) * 5;
  return {low, step, bins: Math.max(1, Math.ceil((high - low) / step))};
}

function scoreSummary(sampled, {low, step, bins}) {
  const histogram = new Array(bins).fill(0);
  for (const value of sampled) histogram[Math.min(bins - 1, Math.floor((value / 100 - low) / step))]++;
  const mean = sampled.reduce((total, score) => total + score, 0) / sampled.length;
  const variance = sampled.reduce((total, score) => total + (score - mean) ** 2, 0) / sampled.length;
  const sorted = [...sampled].sort((a, b) => a - b);
  return {mean: mean / 100, deviation: Math.sqrt(variance) / 100, median: quantile(sorted, 0.5),
    p10: quantile(sorted, 0.1), p25: quantile(sorted, 0.25),
    p75: quantile(sorted, 0.75), p90: quantile(sorted, 0.9),
    histogram: histogram.map((count) => count / sampled.length)};
}

function sampler(seed) {
  return (values) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return values[Math.floor(seed / 4294967296 * values.length)];
  };
}

function sampleTotal({lockedPoints, lineup}, sample) {
  return lineup.reduce((total, player) => total + sample(player.draws), lockedPoints);
}

function sampleTotals(inputs) {
  const sample = sampler(737493);
  const totals = inputs.map(() => []);
  for (let draw = 0; draw < simulations; draw++) {
    inputs.forEach((input, index) => totals[index].push(sampleTotal(input, sample)));
  }
  return totals;
}

export function matchupOdds(teams, picks) {
  const inputs = teams.map((team) => teamInputs(team, picks?.[team.rosterId]));
  const failed = inputs.find((team) => team.error || team.status === "insufficient_coverage");
  if (failed) return failed;
  const totals = sampleTotals(inputs);
  const wins = [0, 0];
  let ties = 0;
  for (let index = 0; index < simulations; index++) {
    const left = totals[0][index];
    const right = totals[1][index];
    if (left === right) ties++;
    else wins[left > right ? 0 : 1]++;
  }
  const axis = scoreAxis(totals);
  const results = totals.map((sampled, index) => {
    const {missing, projected, lockedPoints} = inputs[index];
    return {...scoreSummary(sampled, axis), win: wins[index] / simulations, missing, projected, locked: lockedPoints / 100};
  });
  return {results, tie: ties / simulations, simulations, ...axis,
    locksKnown: teams.every((team) => picks?.[team.rosterId] != null)};
}

export const leagueProjectionModels = ["monteCarlo", "roleScenario"];

function leagueTotals(groups, picks, model) {
  const totals = new Map();
  for (const group of groups.values()) {
    const usable = group.map((team) => ({team, input: teamInputs(team, picks?.[team.rosterId], model)}))
      .filter(({input}) => input.lineup);
    const sampled = sampleTotals(usable.map(({input}) => input));
    usable.forEach(({team, input}, index) => {
      const opponent = group.length === 2 ? sampled[1 - index] : null;
      const wins = opponent ? sampled[index].filter((score, draw) => score > opponent[draw]).length : null;
      totals.set(team.rosterId, {scores: sampled[index], wins, input});
    });
  }
  return totals;
}

export function leagueForecasts(groups, picks) {
  const totals = leagueProjectionModels.map((model) => leagueTotals(groups, picks, model));
  const scores = totals.flatMap((model) => [...model.values()].map((team) => team.scores));
  const axis = scores.length ? scoreAxis(scores) : null;
  const models = Object.fromEntries(leagueProjectionModels.map((model, index) => [model,
    Object.fromEntries([...totals[index]].map(([id, {scores, wins, input}]) => [id, {
      ...scoreSummary(scores, axis), win: wins === null ? null : wins / simulations,
      locked: input.lockedPoints / 100, missing: input.missing,
    }])),
  ]));
  return {axis, models};
}

function easternTime(date, hour) {
  const clock = `${date}T${hour}:00:00`;
  const probe = new Date(`${date}T${hour === "00" ? "05" : "12"}:00:00Z`);
  const offset = easternOffset.formatToParts(probe).find((part) => part.type === "timeZoneName").value.slice(3);
  return Date.parse(clock + offset);
}

function nextDate(date) {
  return new Date(Date.parse(date) + dayMs).toISOString().slice(0, 10);
}

function slateEnd(date) {
  // Sleeper's update timestamp changes long after a final. Use a daily boundary after late games.
  return easternTime(nextDate(date), "06");
}

function replayGame(game, draws, median) {
  return {...game, projection: {matchupDraws: draws, monteCarlo: {p50: median}}};
}

export function replayWinHistory(teams, firstDate, now, lastDate) {
  if (!firstDate) return {start: now, end: now, points: [], dateTicks: []};
  const start = Math.min(easternTime(firstDate, "00"), now);
  const end = lastDate ? easternTime(nextDate(lastDate), "00") : now;
  const firstDay = Date.parse(firstDate);
  const dayCount = lastDate ? (Date.parse(lastDate) - firstDay) / dayMs + 1 : 1;
  const tickStride = Math.max(1, Math.ceil(dayCount / 8));
  const dateTicks = Array.from({length: dayCount}, (_, index) => index)
    .filter((index) => index % tickStride === 0)
    .map((index) => easternTime(new Date(firstDay + index * dayMs).toISOString().slice(0, 10), "00"));
  const prepared = teams.map((team) => ({
    ...team,
    players: team.players.map((player) => {
      const draws = (player.replayScores ?? []).filter(Number.isFinite);
      const median = draws.length ? quantile(draws.map(cents).sort((a, b) => a - b), 0.5) : null;
      const games = [...player.finished, ...player.remaining].filter((game) => game.status !== "postponed")
        .sort((a, b) => a.date.localeCompare(b.date) || (a.start ?? 0) - (b.start ?? 0))
        .map((game) => ({
          ...game, reveal: slateEnd(game.date),
          hasResult: game.status === "finished" && (Number.isFinite(game.score) || game.didNotPlay),
        }));
      return {...player, games, draws, median};
    }),
  }));
  const slates = new Set(prepared.flatMap((team) => team.players.flatMap((player) =>
    player.games.filter((game) => game.hasResult && game.reveal > start && game.reveal < now).map((game) => game.reveal))));
  const checkpoints = [...new Set([start, ...slates, now])].sort((a, b) => a - b);
  const points = checkpoints.flatMap((at) => {
    const asOf = prepared.map((team) => ({
      ...team,
      players: team.players.map((player) => {
        const {games, draws, median} = player;
        const revealed = (game) => game.hasResult && (game.reveal <= at || at === now);
        const last = games.at(-1);
        const settled = player.starting && last && games.every(revealed) && Number.isFinite(last.score) ? last : null;
        // A final can be selected only until this player's next game starts.
        const remaining = games.flatMap((game, index) => {
          if (!revealed(game)) return [replayGame(game, draws, median)];
          const next = games[index + 1];
          return Number.isFinite(game.score) && !(next?.start != null && next.start <= at)
            ? [replayGame(game, [game.score], game.score)] : [];
        });
        return {...player, remaining, settled};
      }),
    }));
    const odds = matchupOdds(asOf, null);
    return odds.results ? [{at, win: odds.results.map((team) => team.win)}] : [];
  });
  return {start, end, points, dateTicks};
}
