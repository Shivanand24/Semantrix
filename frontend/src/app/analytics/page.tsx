"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";

import { AssignmentDistributionChart, EvaluationProgressionChart } from "@/components/AnalyticsCharts";
import { ErrorBanner, LoadingCard } from "@/components/QueryState";
import { fetchEvents, fetchStats } from "@/lib/api";

export default function AnalyticsPage() {
  const [eventType, setEventType] = useState("");

  const statsQuery = useQuery({
    queryKey: ["system-stats"],
    queryFn: fetchStats,
  });

  const eventsQuery = useQuery({
    queryKey: ["lifecycle-events", eventType],
    queryFn: () => fetchEvents(30, eventType || undefined),
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Analytics &amp; Evaluation Benchmarks</h1>
        <p className="text-sm text-slate-400">
          Held-out precision/recall progression alongside live SQLite assignment and lifecycle telemetry.
        </p>
      </div>

      <EvaluationProgressionChart />

      {statsQuery.isLoading ? (
        <LoadingCard label="Loading live assignment distribution..." />
      ) : statsQuery.isError ? (
        <ErrorBanner title="Failed to load live stats" error={statsQuery.error} onRetry={() => statsQuery.refetch()} />
      ) : (
        <AssignmentDistributionChart methodCounts={statsQuery.data?.assignment_method_counts ?? {}} />
      )}

      {/* Lifecycle Event Log Feed */}
      <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold">Recent Lifecycle Events</h2>
            <p className="text-xs text-slate-400">Append-only audit trail from SQLite `cluster_events`.</p>
          </div>
          <select
            aria-label="Filter lifecycle events"
            value={eventType}
            onChange={(e) => setEventType(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200"
          >
            <option value="">All event types</option>
            <option value="cluster_merged">cluster_merged</option>
            <option value="cluster_split">cluster_split</option>
            <option value="emerging_issue_flagged">emerging_issue_flagged</option>
            <option value="confidence_updated">confidence_updated</option>
            <option value="record_assigned">record_assigned</option>
          </select>
        </div>

        {eventsQuery.isLoading ? (
          <LoadingCard label="Loading lifecycle events..." />
        ) : eventsQuery.isError ? (
          <ErrorBanner title="Could not load lifecycle events" error={eventsQuery.error} onRetry={() => eventsQuery.refetch()} />
        ) : (eventsQuery.data?.items.length ?? 0) === 0 ? (
          <p className="text-xs text-slate-400">No lifecycle events recorded for this filter yet.</p>
        ) : (
          <div className="space-y-2">
            {eventsQuery.data?.items.map((ev) => (
              <div
                key={ev.id}
                className="flex flex-col justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs sm:flex-row sm:items-center"
              >
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                      {ev.event_type}
                    </span>
                    <Link
                      href={`/clusters/${encodeURIComponent(ev.cluster_id)}`}
                      className="font-mono text-emerald-300 hover:underline"
                    >
                      {ev.cluster_id}
                    </Link>
                  </div>
                  <p className="text-slate-200">{ev.reason}</p>
                </div>
                <span className="shrink-0 text-[11px] text-slate-500">
                  {new Date(ev.created_at).toLocaleString()}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
