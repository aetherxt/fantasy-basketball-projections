"use client";

import Link from "next/link";
import { useEffect, useRef } from "react";

const views = [
  { id: "matchup", label: "Current matchup", href: "/" },
  { id: "league", label: "League view", href: "/league" },
];
export function DashboardHeading({ view, week, id }) {
  const dropdown = useRef(null);
  const trigger = useRef(null);
  const title = views.find(({ id }) => id === view).label;
  const weekLabel = week ? `Week ${week}` : "";

  useEffect(() => {
    function closeOnOutsidePress(event) {
      const details = dropdown.current;
      if (details?.open && !details.contains(event.target)) details.open = false;
    }

    document.addEventListener("pointerdown", closeOnOutsidePress);
    return () => document.removeEventListener("pointerdown", closeOnOutsidePress);
  }, []);

  return (
    <div className="dashboard-heading">
      <h1 id={id} className="dashboard-heading-title">{title}{weekLabel && ` · ${weekLabel}`}</h1>
      <details ref={dropdown} className="dashboard-view" onBlur={(event) => {
        if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) {
          event.currentTarget.open = false;
        }
      }} onKeyDown={(event) => {
        if (event.key === "Escape" && event.currentTarget.open) {
          event.stopPropagation();
          event.currentTarget.open = false;
          trigger.current.focus();
        }
      }}>
        <summary ref={trigger} aria-label={`Dashboard view: ${title}`}>
          {title}<span className="dashboard-view-chevron" aria-hidden="true" />
        </summary>
        <nav className="dashboard-view-options" aria-label="Dashboard views">
          {views.map(({ id, label, href }) => {
            const current = view === id;
            const close = () => {
              dropdown.current.open = false;
              trigger.current.focus();
            };
            return <Link key={id} href={href} prefetch={false} aria-current={current ? "page" : undefined}
              onClick={close} onNavigate={(event) => {
                event.preventDefault();
                if (!current) window.history.pushState(null, "", href);
              }}>{label}</Link>;
          })}
        </nav>
      </details>
      {weekLabel && <span className="dashboard-week">{weekLabel}</span>}
    </div>
  );
}
