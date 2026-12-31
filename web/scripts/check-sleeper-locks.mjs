const [league, weekText] = process.argv.slice(2);
const week = Number(weekText);
if (!/^\d{1,32}$/.test(league) || !Number.isSafeInteger(week) || week < 1) {
  console.error("Usage: node scripts/check-sleeper-locks.mjs LEAGUE_ID WEEK");
  process.exit(2);
}

const headers = {"Content-Type": "application/json", Accept: "application/json"};
const token = process.env.SLEEPER_AUTH_TOKEN?.trim();
if (token) headers.Authorization = token;

try {
  const query = `query matchup_legs {
    matchup_legs(league_id: ${JSON.stringify(league)}, round: ${week}) {
      leg matchup_id roster_id round starters points max_points custom_points starters_games subs
    }
  }`;
  const response = await fetch("https://sleeper.com/graphql", {
    method: "POST",
    headers,
    body: JSON.stringify({query}),
    signal: AbortSignal.timeout(10000),
    redirect: "error",
    cache: "no-store",
  });
  const body = response.ok ? await response.json() : null;
  if (!Array.isArray(body?.data?.matchup_legs) || body.errors?.length) {
    const unauthorized = response.status === 401
      || body?.errors?.some((error) => error.message === "Unauthorized");
    console.error(unauthorized ? "Sleeper declined the matchup read. A valid signed-in session is required."
      : `Sleeper did not return matchup legs (HTTP ${response.status}).`);
    process.exitCode = 1;
  } else {
    const legs = body.data.matchup_legs.map(({roster_id, leg, round, starters, starters_games}) => (
      {roster_id, leg, round, starters, starters_games}
    ));
    console.log(JSON.stringify({league, week, legs}, null, 2));
  }
} catch {
  console.error("Could not complete the Sleeper matchup read.");
  process.exitCode = 1;
}
