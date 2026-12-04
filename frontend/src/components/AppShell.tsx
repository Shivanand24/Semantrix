"use client";

import { useQuery } from "@tanstack/react-query";
import { BarChart3, FileText, Layers, PlayCircle } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { fetchHealth } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Clusters", icon: Layers },
  { href: "/custom", label: "Custom Input", icon: FileText },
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
    <div className="flex min-h-screen flex-col bg-[#f4f6f9] text-[#0f1d2c]">
      <header className="sticky top-0 z-20 border-b border-[#d6dfe8] bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 sm:px-8">
          <div className="flex items-center gap-8">
            <Link
              href="/"
              className="group flex items-center gap-2.5 py-3.5 text-[#0f1d2c] focus-visible:rounded"
            >
              <svg
                aria-hidden="true"
                viewBox="0 0 28 28"
                className="h-7 w-7 shrink-0 text-[#0f1d2c]"
                fill="none"
              >
                <rect
                  x="1.5"
                  y="1.5"
                  width="25"
                  height="25"
                  rx="4"
                  className="fill-[#f4f6f9] stroke-[#b4c2d0]"
                  strokeWidth="1.5"
                />
                <circle cx="10.5" cy="11.5" r="4.5" className="stroke-[#1e40af]" strokeWidth="1.75" />
                <circle cx="17.5" cy="16.5" r="4.5" className="stroke-[#0f766e]" strokeWidth="1.75" />
                <circle cx="14" cy="14" r="1.5" className="fill-[#b45309]" />
              </svg>
              <span className="font-display text-lg font-semibold tracking-tight">Semantrix</span>
            </Link>

            <nav aria-label="Primary navigation" className="flex items-center gap-1 sm:gap-2">
              {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
                const active =
                  href === "/" ? pathname === "/" || pathname.startsWith("/clusters") : pathname.startsWith(href);
                return (
                  <Link
                    key={href}
                    href={href}
                    aria-current={active ? "page" : undefined}
                    className={`relative inline-flex items-center gap-1.5 px-3 py-4 text-xs font-medium transition-colors sm:text-sm ${
                      active
                        ? "text-[#1e40af]"
                        : "text-[#526375] hover:text-[#0f1d2c]"
                    }`}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{label}</span>
                    {active && (
                      <span
                        aria-hidden="true"
                        className="absolute inset-x-2 bottom-0 h-0.5 bg-[#1e40af]"
                      />
                    )}
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2.5 py-2 text-xs">
            {isLoading ? (
              <span className="inline-flex items-center gap-2 text-[#526375]">
                <span className="h-2 w-2 animate-pulse rounded-full bg-[#b4c2d0]" />
                Checking backend status
              </span>
            ) : isError ? (
              <span className="inline-flex items-center gap-2 rounded border border-[#b91c1c]/30 bg-[#fef2f2] px-2.5 py-1 font-medium text-[#b91c1c]">
                <span className="h-2 w-2 rounded-full bg-[#b91c1c]" />
                Backend offline
              </span>
            ) : (
              <span className="inline-flex items-center gap-2 text-[#334455]">
                <span className="h-2 w-2 rounded-full bg-[#0f766e]" />
                <span className="font-medium text-[#0f1d2c]">API online</span>
                <span className="font-mono text-[11px] text-[#526375]">
                  {health?.sqlite_journal_mode?.toUpperCase()} / {health?.centroid_backend ?? "Ready"}
                </span>
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-8">{children}</main>

      <footer className="border-t border-[#d6dfe8] bg-white px-4 py-4 text-xs text-[#526375] sm:px-8">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-2 sm:flex-row sm:items-center">
          <p>Semantrix — Incremental semantic clustering and duplicate adjudication.</p>
          <p className="font-mono text-[11px]">
            External LLM boundary: only ambiguous matches (0.32 ≤ cos &lt; 0.46) leave local compute when enabled.
          </p>
        </div>
      </footer>
    </div>
  );
}
