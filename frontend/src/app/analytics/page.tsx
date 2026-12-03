"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";

import { ClusterScatterMap } from "@/components/ClusterScatterMap";
import { ErrorBanner, LoadingCard } from "@/components/QueryState";
import { fetchClusterMap, fetchEvents } from "@/lib/api";

export default function AnalyticsPage() {
  const [method, setMethod] = useState<"tsne" | "pca">("tsne");
  const [eventType, setEventType] = useState("");

  const mapQuery = useQuery({
    queryKey: ["cluster-map", method],
    queryFn: () => fetchClusterMap(method, 300),
  });

  const eventsQuery = useQuery({
    queryKey: ["lifecycle-events", eventType],
    queryFn: () => fetchEvents(30, eventType || undefined),
  });

  return (
    <div className="space-y-6">
      <div className="max-w-3xl space-y-1">
        <h1 className="font-display text-3xl font-semibold tracking-tight text-[#0f1d2c]">
          Analytics &amp; Cluster Map
        </h1>
        <p className="text-sm leading-relaxed text-[#526375]">
          Visual 2D map of every ingested request projected from its 384-dimensional embedding, colored and grouped by assigned cluster.
        </p>
      </div>

      {mapQuery.isLoading ? (
        <LoadingCard label="Projecting record embeddings into 2D cluster map..." />
      ) : mapQuery.isError ? (
        <ErrorBanner
          title="Could not build 2D cluster map"
          error={mapQuery.error}
          onRetry={() => mapQuery.refetch()}
        />
      ) : mapQuery.data ? (
        <ClusterScatterMap data={mapQuery.data} method={method} onMethodChange={setMethod} />
      ) : null}

      {/* Lifecycle Event Audit Ledger */}
      <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3.5">
          <div>
            <h2 className="font-display text-base font-semibold text-[#0f1d2c]">Recent Lifecycle Events</h2>
            <p className="text-xs text-[#526375]">
              Append-only audit trail from SQLite <code className="text-[#0f1d2c]">cluster_events</code>.
            </p>
          </div>
          <select
            aria-label="Filter lifecycle events"
            value={eventType}
            onChange={(e) => setEventType(e.target.value)}
            className="rounded border border-[#d6dfe8] bg-white px-3 py-1.5 text-xs font-medium text-[#0f1d2c] focus:border-[#1e40af] focus:outline-none"
          >
            <option value="">All event types</option>
            <option value="cluster_merged">cluster_merged</option>
            <option value="cluster_split">cluster_split</option>
            <option value="emerging_issue_flagged">emerging_issue_flagged</option>
            <option value="confidence_updated">confidence_updated</option>
            <option value="record_assigned">record_assigned</option>
          </select>
        </div>

        <div className="p-5">
          {eventsQuery.isLoading ? (
            <LoadingCard label="Loading lifecycle events..." />
          ) : eventsQuery.isError ? (
            <ErrorBanner
              title="Could not load lifecycle events"
              error={eventsQuery.error}
              onRetry={() => eventsQuery.refetch()}
            />
          ) : (eventsQuery.data?.items.length ?? 0) === 0 ? (
            <p className="py-4 text-center text-xs text-[#526375]">
              No lifecycle events recorded for this filter yet.
            </p>
          ) : (
            <div className="divide-y divide-[#edf1f6]">
              {eventsQuery.data?.items.map((ev) => (
                <div
                  key={ev.id}
                  className="flex flex-col justify-between gap-2 py-3 text-xs first:pt-0 last:pb-0 sm:flex-row sm:items-center"
                >
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded border border-[#b45309]/30 bg-[#fffbeb] px-2 py-0.5 font-mono text-[11px] font-medium text-[#b45309]">
                        {ev.event_type}
                      </span>
                      <Link
                        href={`/clusters/${encodeURIComponent(ev.cluster_id)}`}
                        className="font-mono font-medium text-[#1e40af] hover:underline"
                      >
                        {ev.cluster_id}
                      </Link>
                    </div>
                    <p className="text-[#0f1d2c]">{ev.reason}</p>
                  </div>
                  <span className="shrink-0 font-mono text-[11px] text-[#526375]">
                    {new Date(ev.created_at).toLocaleString()}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
