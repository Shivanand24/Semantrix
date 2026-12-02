"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowRight, ChevronLeft, ChevronRight, PlayCircle, Search } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { ErrorBanner, LoadingCard } from "@/components/QueryState";
import { fetchClusters, fetchStats } from "@/lib/api";

const STATUS_BADGE: Record<string, string> = {
  active: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  merged: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  split: "border-amber-500/30 bg-amber-500/10 text-amber-300",
};

export default function ClusterBrowserPage() {
  const [page, setPage] = useState(1);
  const [status, setStatus] = useState("active");
  const [search, setSearch] = useState("");
  const [minSize, setMinSize] = useState(1);
  const [sortBy, setSortBy] = useState("size");
  const pageSize = 15;

  const statsQuery = useQuery({
    queryKey: ["system-stats"],
    queryFn: fetchStats,
  });

  const clustersQuery = useQuery({
    queryKey: ["clusters", page, status, search, minSize, sortBy],
    queryFn: () =>
      fetchClusters({
        page,
        pageSize,
        status,
        search: search.trim() || undefined,
        minSize,
        sortBy,
        sortOrder: "desc",
      }),
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Cluster Browser</h1>
          <p className="text-sm text-slate-400">
            Inspect live semantic clusters, confidence scores, and decision evidence.
          </p>
        </div>
        <Link
          href="/replay"
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-sm font-medium text-slate-950 hover:bg-emerald-400"
        >
          <PlayCircle className="h-4 w-4" />
          Open Live Replay Demo
        </Link>
      </div>

      {/* KPI Strip */}
      {statsQuery.isLoading ? (
        <LoadingCard label="Loading system metrics..." />
      ) : statsQuery.isError ? (
        <ErrorBanner title="Failed to load system stats" error={statsQuery.error} onRetry={() => statsQuery.refetch()} />
      ) : (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <p className="text-xs text-slate-400">Active Clusters</p>
            <p className="mt-1 text-2xl font-semibold text-emerald-300">{statsQuery.data?.active_clusters ?? 0}</p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {statsQuery.data?.merged_clusters ?? 0} merged · {statsQuery.data?.split_clusters ?? 0} split
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <p className="text-xs text-slate-400">Ingested Records</p>
            <p className="mt-1 text-2xl font-semibold">{statsQuery.data?.total_records ?? 0}</p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {statsQuery.data?.emerging_events_count ?? 0} emerging spikes
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <p className="text-xs text-slate-400">Avg Confidence</p>
            <p className="mt-1 text-2xl font-semibold text-sky-300">
              {((statsQuery.data?.avg_cluster_confidence ?? 0) * 100).toFixed(1)}%
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">0.6·sim + 0.4·agreement</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <p className="text-xs text-slate-400">LLM Calls ({statsQuery.data?.llm_provider})</p>
            <p className="mt-1 text-2xl font-semibold text-violet-300">{statsQuery.data?.llm_total_calls ?? 0}</p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              ${(statsQuery.data?.llm_total_estimated_cost_usd ?? 0).toFixed(4)} est. spend
            </p>
          </div>
        </section>
      )}

      {/* Filters */}
      <section className="flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-900/50 p-4 sm:flex-row sm:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="search"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search cluster labels..."
            aria-label="Search cluster labels"
            className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap gap-2">
          <select
            aria-label="Filter by status"
            value={status}
            onChange={(e) => {
              setStatus(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
          >
            <option value="active">Active</option>
            <option value="merged">Merged</option>
            <option value="split">Split</option>
            <option value="all">All Statuses</option>
          </select>

          <select
            aria-label="Filter by minimum size"
            value={minSize}
            onChange={(e) => {
              setMinSize(Number(e.target.value));
              setPage(1);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
          >
            <option value={1}>Size ≥ 1</option>
            <option value={2}>Size ≥ 2</option>
            <option value={5}>Size ≥ 5</option>
          </select>

          <select
            aria-label="Sort clusters"
            value={sortBy}
            onChange={(e) => {
              setSortBy(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200"
          >
            <option value="size">Sort: Size</option>
            <option value="confidence">Sort: Confidence</option>
            <option value="updated_at">Sort: Last Updated</option>
          </select>
        </div>
      </section>

      {/* Cluster List */}
      {clustersQuery.isLoading ? (
        <LoadingCard label="Fetching clusters from SQLite..." />
      ) : clustersQuery.isError ? (
        <ErrorBanner title="Could not load clusters" error={clustersQuery.error} onRetry={() => clustersQuery.refetch()} />
      ) : (clustersQuery.data?.items.length ?? 0) === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-700 bg-slate-900/40 p-10 text-center">
          <p className="text-sm font-medium text-slate-200">No clusters match the current filters.</p>
          <p className="mt-1 text-xs text-slate-400">
            Start a live chronological replay or ingest custom questions on the Live Replay page.
          </p>
          <Link
            href="/replay"
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-xs font-medium text-emerald-300 hover:bg-emerald-500/20"
          >
            Go to Live Replay
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      ) : (
        <div className="space-y-3">
          {clustersQuery.data?.items.map((cluster) => (
            <Link
              key={cluster.id}
              href={`/clusters/${encodeURIComponent(cluster.id)}`}
              className="block rounded-xl border border-slate-800 bg-slate-900/70 p-4 transition-colors hover:border-emerald-500/50 hover:bg-slate-900"
            >
              <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                        STATUS_BADGE[cluster.status] ?? "border-slate-700 bg-slate-800 text-slate-300"
                      }`}
                    >
                      {cluster.status}
                    </span>
                    <span className="font-mono text-xs text-slate-500">{cluster.id}</span>
                  </div>
                  <h2 className="truncate text-base font-medium text-slate-100">
                    {cluster.label || "(Unlabeled cluster)"}
                  </h2>
                  {cluster.summary && <p className="line-clamp-1 text-xs text-slate-400">{cluster.summary}</p>}
                </div>

                <div className="flex shrink-0 items-center gap-4 text-xs sm:text-right">
                  <div>
                    <p className="text-slate-400">Size</p>
                    <p className="font-mono text-sm font-semibold text-slate-100">{cluster.size}</p>
                  </div>
                  <div>
                    <p className="text-slate-400">Confidence</p>
                    <p className="font-mono text-sm font-semibold text-emerald-300">
                      {(cluster.confidence * 100).toFixed(0)}%
                    </p>
                  </div>
                  <ArrowRight className="h-4 w-4 text-slate-500" />
                </div>
              </div>
            </Link>
          ))}

          {/* Pagination */}
          <div className="flex items-center justify-between pt-2 text-xs text-slate-400">
            <span>
              Page {clustersQuery.data?.page} · Showing {clustersQuery.data?.items.length} of {clustersQuery.data?.total} clusters
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Prev
              </button>
              <button
                type="button"
                disabled={!clustersQuery.data?.has_next}
                onClick={() => setPage((p) => p + 1)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
