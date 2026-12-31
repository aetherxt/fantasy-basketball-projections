"use server";

import { cookies, headers } from "next/headers";
import { redirect } from "next/navigation";
import { discoverLeagues, LEAGUE_COOKIE, USERNAME_COOKIE, validLeagueId, validUsername } from "../lib/sleeper";

export async function selectLeague(form) {
  const username = form.get("username");
  const leagueId = form.get("league");
  if (!validUsername(username) || !validLeagueId(leagueId)) redirect("/");

  const result = await discoverLeagues(username).catch(() => null);
  if (!result?.leagues.some((league) => league.league_id === leagueId)) {
    redirect(`/?username=${encodeURIComponent(username)}&selection=unavailable`);
  }

  const store = await cookies();
  const requestHeaders = await headers();
  const options = {
    httpOnly: true,
    sameSite: "lax",
    secure: requestHeaders.get("x-forwarded-proto") === "https",
    path: "/",
    maxAge: 60 * 60 * 24 * 365,
  };
  store.set(USERNAME_COOKIE, result.username, options);
  store.set(LEAGUE_COOKIE, leagueId, options);
  redirect("/");
}

