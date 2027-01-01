import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import { LEAGUE_COOKIE, USERNAME_COOKIE, validLeagueId, validUsername } from "../../lib/sleeper";
import { LeagueViews } from "../league-views";

export default async function LeaguePage({ searchParams }) {
  const [store, params] = await Promise.all([cookies(), searchParams]);
  const username = store.get(USERNAME_COOKIE)?.value;
  const leagueId = store.get(LEAGUE_COOKIE)?.value;
  if (!validUsername(username) || !validLeagueId(leagueId)) redirect("/?setup=1");

  return <LeagueViews username={username} leagueId={leagueId}
    fresh={params.fresh === "1"} initialView="league" />;
}
