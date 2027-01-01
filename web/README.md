# Fantasy Basketball Projections Web

Standalone Sleeper dashboard. Search by Sleeper username, select an NBA league, and view lineup slots and each player's finished and remaining games for the current matchup. The browser displays tipoffs in its local time zone. Completed box scores use the selected league’s scoring. When an unlocked starter has no games left and the last game has a box score, the dashboard shows that score as settled. The dashboard saves your selection in cookies.

Run the web app from `fantasy-projections/web` with Node.js 20.9 or later:

```sh
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). The matchup opens to your roster. Use the roster tabs to switch sides. Reload reads the current matchup, scoreboard, and game stats from Sleeper and the latest saved forecast from the projection API. Upcoming tiles show the middle 50% of projected fantasy points from the released Monte Carlo forecast (M) and the HMM current-role scenario with baseline shooting conversion (H). The tile description includes both medians. Finished tiles show actual scores. A dash marks a missing estimate.

The matchup win view assigns the best legal lineup by projected median and simulates both team totals from saved Monte Carlo draws. It includes known locked and settled scores. The timeline spans the full matchup week. Hollow points reconstruct earlier odds from preweek scoring samples and completed slates. Filled points mark the current forecast.

From the project root, run `model/.venv/bin/python -m model serve` to serve forecasts. The dashboard uses `http://127.0.0.1:8791` by default. Set the server-side `PROJECTIONS_API_URL` if the service runs elsewhere. Page loads only read snapshots. See the [Projection API usage](../usage.md) for the on-demand refresh command. Run `npm run build` from `web/` to verify the production build.

## League view and Sleeper locks

League view groups teams by their current matchup. Expand a matchup to see both starting lineups and benches. Select a row in the weekly score distribution chart or use the arrow buttons to see another team’s statistics. The middle 50% spans the 25th to 75th percentiles, and the middle 80% spans the 10th to 90th percentiles.

League view stacks win odds, projected weekly medians, and middle-50% ranges for the released Monte Carlo forecast and the HMM current-role scenario with baseline shooting conversion. Both use the best legal lineup across the eligible roster, including confirmed locks and settled scores. The distribution chart overlays the models on a shared fantasy-points axis. Older snapshots can show individual HMM quantiles and need a new projection refresh to supply weekly HMM samples.

Both views read confirmed locks directly from Sleeper’s signed-in API when `SLEEPER_AUTH_TOKEN` is available on the server. Use an ignored local environment file or your host’s secret settings.

### Import a snapshot for Current matchup

From the browser console on the signed-in `https://sleeper.com` tab, run this read-only query with your league ID and matchup week. Save the printed JSON to a file and choose **Import Sleeper locks** on the dashboard. Import a new snapshot after locks change. The dashboard keeps each imported snapshot in that browser for its league and week.

For automatic loading on this machine, set `SLEEPER_LOCAL_LOCK_SNAPSHOT` in `web/.env.development.local` to the snapshot file path and run `npm run dev`. This command binds to `127.0.0.1`. Replace the snapshot file when locks change, then reload. Hosted builds use the browser import.

```js
await (async () => {
  if (location.origin !== "https://sleeper.com") throw new Error("Open Sleeper first.");
  const session = localStorage.getItem("token");
  if (!session) throw new Error("Sign in to Sleeper first.");
  const league = "1411448359499075584";
  const week = 11;
  const response = await fetch("/graphql", {
    method: "POST",
    headers: {"Content-Type": "application/json", Authorization: session},
    body: JSON.stringify({
      query: `query matchup_legs {
        matchup_legs(league_id: ${JSON.stringify(league)}, round: ${week}) {
          leg matchup_id roster_id round starters points max_points custom_points starters_games subs
        }
      }`,
    }),
    redirect: "error",
    cache: "no-store",
  });
  const payload = await response.json();
  const legs = payload.data?.matchup_legs;
  if (!response.ok || payload.errors?.length || !Array.isArray(legs)) {
    throw new Error("Sleeper did not return signed-in lock data.");
  }
  console.log(JSON.stringify({league, week, legs: legs.map(({roster_id, leg, round, starters_games}) => ({
    roster_id, leg, round, starters_games,
  }))}, null, 2));
})();
```

If you already have a session configured in the local shell as `SLEEPER_AUTH_TOKEN`, the equivalent read is `node scripts/check-sleeper-locks.mjs LEAGUE_ID WEEK` from `web/`.

[Dashboard roadmap](../plan/plan.md#dashboard-roadmap) · [Projection API usage](../usage.md)
