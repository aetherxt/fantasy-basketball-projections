"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense } from "react";
import { DashboardHeading } from "./dashboard-heading";

export function DashboardScreen({ leagueName, week, matchupPanel, leaguePanel }) {
  const isLeague = usePathname() === "/league";
  return (
    <main className="matchup-page" aria-labelledby="dashboard-heading">
      <header className="matchup-header">
        <div>
          {leagueName && <p className="league-name">{leagueName}</p>}
          <DashboardHeading id="dashboard-heading" view={isLeague ? "league" : "matchup"} week={week} />
        </div>
        <nav className="controls" aria-label="Dashboard">
          <a href={isLeague ? "/league?fresh=1" : "/?fresh=1"}>Reload</a>
          <Link href="/?setup=1">Switch league</Link>
        </nav>
      </header>
      <Suspense key={isLeague ? "league" : "matchup"}
        fallback={<p className="muted" role="status">Loading {isLeague ? "league" : "matchup"} projections…</p>}>
        {isLeague ? leaguePanel : matchupPanel}
      </Suspense>
    </main>
  );
}
