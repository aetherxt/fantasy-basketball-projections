"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { nextScoreboardCheck, scoreboardWindow } from "../lib/matchup-calendar";

export function useScoreboardRefresh(season, seasonType, week) {
  const router = useRouter();
  const [liveGameIds, setLiveGameIds] = useState(() => new Set());
  useEffect(() => {
    const controller = new AbortController();
    const type = ["regular", "post", "pre"].includes(seasonType) ? seasonType : "regular";
    const query = new URLSearchParams({season, seasonType: type, week: String(week)});
    let deadline = nextScoreboardCheck(Date.now());
    let timer;
    async function checkGames() {
      window.clearTimeout(timer);
      const now = Date.now();
      const due = now >= deadline;
      if (due) deadline = nextScoreboardCheck(now);
      timer = window.setTimeout(checkGames, Math.max(0, deadline - now));
      if (!due || !scoreboardWindow(now)) return;
      try {
        const response = await fetch(`/api/scoreboard?${query}`, {signal: controller.signal, cache: "no-store"});
        if (response.ok) {
          const {live} = await response.json();
          if (!controller.signal.aborted) setLiveGameIds(new Set(live.map(String)));
        }
      } catch {
        // The matchup refresh below can still retrieve scores if this request failed.
      } finally {
        if (!controller.signal.aborted) router.refresh();
      }
    }
    timer = window.setTimeout(checkGames, Math.max(0, deadline - Date.now()));
    document.addEventListener("visibilitychange", checkGames);
    window.addEventListener("focus", checkGames);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", checkGames);
      window.removeEventListener("focus", checkGames);
    };
  }, [router, season, seasonType, week]);

  return liveGameIds;
}
