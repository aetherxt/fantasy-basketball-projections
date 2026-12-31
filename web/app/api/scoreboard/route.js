import { liveGameIds } from "../../../lib/week-games";

export async function GET(request) {
  const query = request.nextUrl.searchParams;
  const season = query.get("season");
  const seasonType = query.get("seasonType");
  const week = Number(query.get("week"));
  if (!/^\d{4}$/.test(season) || !["regular", "post", "pre"].includes(seasonType)
    || !Number.isSafeInteger(week) || week < 1) {
    return Response.json({error: "Invalid Sleeper matchup week"}, {status: 400});
  }

  const live = await liveGameIds(season, seasonType, week).catch(() => null);
  if (!live) return Response.json({error: "Sleeper scoreboard unavailable"}, {status: 502});
  return Response.json({live}, {headers: {"Cache-Control": "no-store"}});
}
