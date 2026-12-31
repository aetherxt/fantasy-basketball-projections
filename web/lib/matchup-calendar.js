const DAY = 24 * 60 * 60 * 1000;
const scoreboardHour = new Intl.DateTimeFormat("en-US", {
  timeZone: "America/New_York", hour: "2-digit", hourCycle: "h23",
});

export function scoreboardWindow(at) {
  return Number(scoreboardHour.format(at)) >= 12;
}

export function nextScoreboardCheck(now) {
  const offset = 5 * 60_000;
  const halfHour = 30 * 60_000;
  let next = (Math.floor((now - offset) / halfHour) + 1) * halfHour + offset;
  while (!scoreboardWindow(next)) next += halfHour;
  return next;
}

export function gameDay(game, local) {
  if (!local || game.start == null) return game.date;
  const date = new Date(game.start);
  return new Date(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()))
    .toISOString().slice(0, 10);
}

export function matchupDays(schedule, local) {
  if (!schedule.length) return [];

  const dates = schedule.map((game) => Date.parse(game.date));
  const first = Math.min(...dates);
  const last = Math.max(...dates);
  const monday = first - ((new Date(first).getUTCDay() + 6) % 7) * DAY;
  const sunday = monday + 6 * DAY;
  const localDates = schedule.map((game) => Date.parse(gameDay(game, local)));
  let from = Math.min(...localDates);
  let to = Math.max(...localDates);

  // Keep the off days at either end of a standard Monday–Sunday matchup week.
  // An extended week uses the span supplied by its own schedule.
  if (last <= sunday) {
    from -= first - monday;
    to += sunday - last;
  }

  return Array.from({length: (to - from) / DAY + 1}, (_, index) => (
    new Date(from + index * DAY).toISOString().slice(0, 10)
  ));
}
