import { cookies } from "next/headers";
import { selectLeague } from "./actions";
import { LeagueViews } from "./league-views";
import {
  discoverLeagues, LEAGUE_COOKIE, USERNAME_COOKIE, validLeagueId, validUsername,
} from "../lib/sleeper";

async function LeagueSetup({ username, searched, selectionError }) {
  let result;
  let message;
  if (searched) {
    if (!validUsername(username)) {
      message = "Enter a valid Sleeper username.";
    } else {
      try {
        result = await discoverLeagues(username);
        if (!result) message = "Sleeper couldn’t find that username.";
        else if (!result.leagues.length) message = `No Sleeper NBA leagues found for the ${result.season} season.`;
      } catch {
        message = "Sleeper league search is temporarily unavailable. Try again.";
      }
    }
  }

  return (
    <section className="setup" aria-labelledby="setup-heading">
      <h1 id="setup-heading">Find your Sleeper league</h1>
      <form action="/" className="setup-form">
        <label htmlFor="username">Sleeper username</label>
        <div className="form-row">
          <input id="username" name="username" defaultValue={username} required maxLength={64} autoCapitalize="none" />
          <button type="submit">Find leagues</button>
        </div>
      </form>
      {message && <p className="setup-status" role="status">{message}</p>}
      {selectionError && <p className="setup-status" role="status">That league couldn’t be loaded. Choose a league again.</p>}
      {result?.leagues.length > 0 && (
        <form action={selectLeague} className="setup-form">
          <input type="hidden" name="username" value={result.username} />
          <label htmlFor="league">NBA league</label>
          <div className="form-row">
            <select id="league" name="league">
              {result.leagues.map((league) => <option key={league.league_id} value={league.league_id}>{league.name}</option>)}
            </select>
            <button type="submit">Load league</button>
          </div>
        </form>
      )}
    </section>
  );
}

export default async function Home({ searchParams }) {
  const [store, params] = await Promise.all([cookies(), searchParams]);
  const savedUsername = store.get(USERNAME_COOKIE)?.value;
  const savedLeague = store.get(LEAGUE_COOKIE)?.value;
  const searched = typeof params.username === "string";
  const setup = searched || params.setup === "1" || !validUsername(savedUsername) || !validLeagueId(savedLeague);
  if (!setup) return <LeagueViews username={savedUsername} leagueId={savedLeague}
    fresh={params.fresh === "1"} initialView="matchup" />;
  return (
    <main className="setup-page">
      <LeagueSetup username={searched ? params.username.trim().slice(0, 65) : savedUsername ?? ""}
        searched={searched} selectionError={params.selection === "unavailable"} />
    </main>
  );
}
