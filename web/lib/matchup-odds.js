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

function teamInputs(team, picks) {
  const fixed = [];
  const slots = team.starterSlots.map((slot, index) => ({slot, index}));
  let missing = 0;
  const candidates = [];
  for (const player of team.players) {
    if (["IR", "Taxi", "Matchup roster only"].includes(player.position)) continue;
    const lockId = picks?.[player.id];
    const settled = player.starting && player.settled;
    if (player.starting && (lockId || settled)) {
      const game = lockId ? player.finished.find((entry) => entry.id === lockId) : settled;
      if (!Number.isFinite(game?.score)) {
        return {error: `${team.name} has a locked or settled starter whose final score is pending.`};
      }
      fixed.push({id: player.id, slot: player.slotIndex, game: game.id, score: cents(game.score)});
      continue;
    }
    const projected = player.remaining.filter((game) => game.projection?.matchupDraws?.length
      && game.projection.monteCarlo);
    if (!player.team || projected.length < player.remaining.length) missing++;
    const best = projected.reduce((choice, game) => !choice
      || game.projection.monteCarlo.p50 > choice.projection.monteCarlo.p50 ? game : choice, null);
    if (best) {
      candidates.push({...player, median: cents(best.projection.monteCarlo.p50),
        draws: best.projection.matchupDraws.map(cents), game: best.id});
    } else if (player.team && player.remaining.length === 0) {
      candidates.push({...player, median: 0, draws: zero});
    }
  }
  const used = new Set(fixed.map((player) => player.slot));
  const open = slots.filter(({index}) => !used.has(index));
  const lineup = slots.length && bestLineup(candidates, open);
  if (!lineup || (missing && !lineup.some((player) => player.game))) {
    return {error: `There isn’t enough coverage to forecast ${team.name}’s legal lineup.`};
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

export function matchupOdds(teams, picks) {
  const inputs = teams.map((team) => teamInputs(team, picks?.[team.rosterId]));
  const failed = inputs.find((team) => team.error);
  if (failed) return {error: failed.error};
  let seed = 737493;
  const sample = (values) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return values[Math.floor(seed / 4294967296 * values.length)];
  };
  const totals = [[], []];
  const wins = [0, 0];
  let ties = 0;
  for (let index = 0; index < simulations; index++) {
    const [left, right] = inputs.map(({lockedPoints, lineup}) =>
      lineup.reduce((total, player) => total + sample(player.draws), lockedPoints));
    totals[0].push(left);
    totals[1].push(right);
    if (left === right) ties++;
    else wins[left > right ? 0 : 1]++;
  }
  const low = Math.floor(Math.min(...totals[0], ...totals[1]) / 500) * 5;
  const high = Math.ceil(Math.max(...totals[0], ...totals[1]) / 500) * 5;
  const step = Math.max(1, Math.ceil((high - low) / 18 / 5)) * 5;
  const bins = Math.max(1, Math.ceil((high - low) / step));
  const results = totals.map((sampled, index) => {
    const histogram = new Array(bins).fill(0);
    for (const value of sampled) histogram[Math.min(bins - 1, Math.floor((value / 100 - low) / step))]++;
    sampled.sort((a, b) => a - b);
    const {missing, projected, lockedPoints} = inputs[index];
    return {win: wins[index] / simulations, median: quantile(sampled, 0.5),
      p25: quantile(sampled, 0.25), p75: quantile(sampled, 0.75),
      histogram: histogram.map((count) => count / simulations), missing, projected, locked: lockedPoints / 100};
  });
  return {results, tie: ties / simulations, simulations, bins, low, step,
    locksKnown: teams.every((team) => picks?.[team.rosterId] != null)};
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
