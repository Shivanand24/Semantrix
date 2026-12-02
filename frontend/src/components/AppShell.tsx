"use client";

import { useQuery } from "@tanstack/react-query";
import { Activity, BarChart3, Layers, PlayCircle } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { fetchHealth } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Clusters", icon: Layers },
  { href: "/replay", label: "Live Replay", icon: PlayCircle },
  { href: "/analytics", label: "Analytics", icon: BarChart3 },
];

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const { data: health, isError, isLoading } = useQuery({
    queryKey: ["health-pill"],
    queryFn: fetchHealth,
    refetchInterval: 30000,
  });

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-6">
            <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight text-slate-100">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-emerald-500/20 text-xs font-bold text-emerald-300 ring-1 ring-emerald-500/40">
                Sx
              </span>
              <span>Semantrix</span>
            </Link>

            <nav aria-label="Primary navigation" className="flex items-center gap-1">
              {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
                const active = href === "/" ? pathname === "/" || pathname.startsWith("/clusters") : pathname.startsWith(href);
                return (
                  <Link
                    key={href}
                    href={href}
                    className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors sm:text-sm ${
                      active
                        ? "bg-slate-800 text-emerald-300"
                        : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{label}</span>
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <Activity className="h-3.5 w-3.5 text-slate-400" />
            {isLoading ? (
              <span className="text-slate-400">Checking API...</span>
            ) : isError ? (
              <span className="rounded-full border border-rose-500/40 bg-rose-500/10 px-2.5 py-0.5 text-rose-300">
                API Offline
              </span>
            ) : (
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-emerald-300">
                API Online · {health?.sqlite_journal_mode?.toUpperCase()} · {health?.centroid_backend ?? "Ready"}
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6">{children}</main>

      <footer className="border-t border-slate-900 px-4 py-4 text-center text-xs text-slate-500">
        Semantrix — Incremental Semantic Deduplication. Only ambiguous records (0.32 ≤ sim &lt; 0.46) leave the machine when a hosted LLM provider is enabled.
      </footer>
    </div>
  );
}
