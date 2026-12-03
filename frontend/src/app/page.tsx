"use client";

import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, PlayCircle, Search } from "lucide-react";
import Link from "next/link";
import { useState } from "react";

import { ErrorBanner, LoadingCard } from "@/components/QueryState";
import { fetchClusters, fetchStats } from "@/lib/api";

const STATUS_BADGE: Record<string, string> = {
  active: "border-[#0f766e]/30 bg-[#ecfdf8] text-[#0f766e]",
  merged: "border-[#1e40af]/30 bg-[#eff4ff] text-[#1e40af]",
  split: "border-[#b45309]/30 bg-[#fffbeb] text-[#b45309]",
};

function confidenceBarColor(confidence: number): string {
  if (confidence >= 0.7) return "bg-[#0f766e]";
  if (confidence >= 0.45) return "bg-[#1e40af]";
  return "bg-[#b45309]";
}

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

  const hasFilters = Boolean(search.trim()) || status !== "active" || minSize !== 1;

  return (
    <div className="space-y-6">
      {/* Masthead Title Row */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div className="max-w-2xl space-y-1">
          <h1 className="font-display text-3xl font-semibold tracking-tight text-[#0f1d2c]">
            Cluster Registry
          </h1>
          <p className="text-sm leading-relaxed text-[#526375]">
            Browse evolving semantic clusters, verify medoid cohesion scores, and audit assignment evidence.
          </p>
        </div>
        <Link
          href="/replay"
          className="inline-flex shrink-0 items-center justify-center gap-2 rounded bg-[#1e40af] px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#1e3a8a]"
        >
          <PlayCircle className="h-4 w-4" />
          Open live replay
        </Link>
      </div>

      {/* Unified Telemetry Ledger Strip */}
      {statsQuery.isLoading ? (
        <LoadingCard label="Loading system metrics..." />
      ) : statsQuery.isError ? (
        <ErrorBanner
          title="Could not load system metrics"
          error={statsQuery.error}
          onRetry={() => statsQuery.refetch()}
        />
      ) : (
        <section
          aria-label="System summary metrics"
          className="grid grid-cols-2 divide-y divide-[#d6dfe8] rounded border border-[#d6dfe8] bg-white sm:grid-cols-4 sm:divide-x sm:divide-y-0"
        >
          <div className="p-4 sm:px-5">
            <p className="text-xs font-medium text-[#526375]">Active clusters</p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#0f766e]">
              {statsQuery.data?.active_clusters ?? 0}
            </p>
            <p className="mt-1 text-xs text-[#526375]">
              {statsQuery.data?.merged_clusters ?? 0} merged, {statsQuery.data?.split_clusters ?? 0} split
            </p>
          </div>
          <div className="p-4 sm:px-5">
            <p className="text-xs font-medium text-[#526375]">Ingested records</p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#0f1d2c]">
              {statsQuery.data?.total_records ?? 0}
            </p>
            <p className="mt-1 text-xs text-[#526375]">
              {statsQuery.data?.emerging_events_count ?? 0} emerging spikes
            </p>
          </div>
          <div className="p-4 sm:px-5">
            <p className="text-xs font-medium text-[#526375]">Mean confidence</p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#1e40af]">
              {((statsQuery.data?.avg_cluster_confidence ?? 0) * 100).toFixed(1)}%
            </p>
            <p className="mt-1 font-mono text-[11px] text-[#526375]">0.6 sim + 0.4 agreement</p>
          </div>
          <div className="p-4 sm:px-5">
            <p className="text-xs font-medium text-[#526375]">
              LLM adjudications ({statsQuery.data?.llm_provider ?? "none"})
            </p>
            <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#b45309]">
              {statsQuery.data?.llm_total_calls ?? 0}
            </p>
            <p className="mt-1 font-mono text-[11px] text-[#526375]">
              ${(statsQuery.data?.llm_total_estimated_cost_usd ?? 0).toFixed(4)} est. spend
            </p>
          </div>
        </section>
      )}

      {/* Search & Filter Toolbar */}
      <section className="flex flex-col gap-3 rounded border border-[#d6dfe8] bg-white p-3.5 sm:flex-row sm:items-center">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[#526375]" />
          <input
            type="search"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search cluster labels or topics..."
            aria-label="Search cluster labels"
            className="w-full rounded border border-[#d6dfe8] bg-[#f4f6f9] py-2 pl-9 pr-3 text-sm text-[#0f1d2c] placeholder:text-[#526375] focus:border-[#1e40af] focus:bg-white focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter by status"
            value={status}
            onChange={(e) => {
              setStatus(e.target.value);
              setPage(1);
            }}
            className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-2 text-xs font-medium text-[#0f1d2c] focus:border-[#1e40af] focus:bg-white focus:outline-none"
          >
            <option value="active">Status: Active</option>
            <option value="merged">Status: Merged</option>
            <option value="split">Status: Split</option>
            <option value="all">Status: All</option>
          </select>

          <select
            aria-label="Filter by minimum size"
            value={minSize}
            onChange={(e) => {
              setMinSize(Number(e.target.value));
              setPage(1);
            }}
            className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-2 text-xs font-medium text-[#0f1d2c] focus:border-[#1e40af] focus:bg-white focus:outline-none"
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
            className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-2 text-xs font-medium text-[#0f1d2c] focus:border-[#1e40af] focus:bg-white focus:outline-none"
          >
            <option value="size">Sort: Largest first</option>
            <option value="confidence">Sort: Highest confidence</option>
            <option value="updated_at">Sort: Recently updated</option>
          </select>
        </div>
      </section>

      {/* Cluster Ledger */}
      {clustersQuery.isLoading ? (
        <LoadingCard label="Fetching clusters from SQLite..." />
      ) : clustersQuery.isError ? (
        <ErrorBanner
          title="Could not load cluster registry"
          error={clustersQuery.error}
          onRetry={() => clustersQuery.refetch()}
        />
      ) : (clustersQuery.data?.items.length ?? 0) === 0 ? (
        <div className="rounded border border-dashed border-[#b4c2d0] bg-white p-10 text-center">
          <p className="font-display text-lg font-semibold text-[#0f1d2c]">
            No clusters match the current filters
          </p>
          <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed text-[#526375]">
            Adjust the search or status filters, or start a chronological replay to stream records into the cluster store.
          </p>
          <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
            {hasFilters && (
              <button
                type="button"
                onClick={() => {
                  setSearch("");
                  setStatus("active");
                  setMinSize(1);
                  setPage(1);
                }}
                className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-4 py-2 text-xs font-medium text-[#0f1d2c] hover:bg-[#edf1f6]"
              >
                Reset filters
              </button>
            )}
            <Link
              href="/replay"
              className="inline-flex items-center gap-1.5 rounded bg-[#1e40af] px-4 py-2 text-xs font-medium text-white hover:bg-[#1e3a8a]"
            >
              Open live replay
            </Link>
          </div>
        </div>
      ) : (
        <div className="space-y-3">
          <div className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
            <div className="hidden grid-cols-12 border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-2.5 text-xs font-medium text-[#526375] sm:grid">
              <div className="col-span-7">Cluster label &amp; summary</div>
              <div className="col-span-2 text-center">Status</div>
              <div className="col-span-1 text-right">Size</div>
              <div className="col-span-2 text-right">Confidence</div>
            </div>

            <div className="divide-y divide-[#edf1f6]">
              {clustersQuery.data?.items.map((cluster) => {
                const pct = Math.round(cluster.confidence * 100);
                return (
                  <Link
                    key={cluster.id}
                    href={`/clusters/${encodeURIComponent(cluster.id)}`}
                    className="group grid grid-cols-1 gap-3 border-l-2 border-l-transparent px-4 py-4 transition-colors hover:border-l-[#1e40af] hover:bg-[#f9fbfd] sm:grid-cols-12 sm:items-center sm:px-5"
                  >
                    <div className="min-w-0 space-y-1 sm:col-span-7">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-[11px] text-[#526375]">{cluster.id}</span>
                      </div>
                      <h2 className="truncate text-[15px] font-semibold text-[#0f1d2c] group-hover:text-[#1e40af]">
                        {cluster.label || "(Unlabeled cluster)"}
                      </h2>
                      {cluster.summary && (
                        <p className="line-clamp-1 max-w-[68ch] text-xs leading-relaxed text-[#526375]">
                          {cluster.summary}
                        </p>
                      )}
                    </div>

                    <div className="flex items-center sm:col-span-2 sm:justify-center">
                      <span
                        className={`rounded border px-2 py-0.5 text-[11px] font-medium capitalize ${
                          STATUS_BADGE[cluster.status] ?? "border-[#d6dfe8] bg-[#f4f6f9] text-[#334455]"
                        }`}
                      >
                        {cluster.status}
                      </span>
                    </div>

                    <div className="flex items-baseline justify-between sm:col-span-1 sm:block sm:text-right">
                      <span className="text-xs text-[#526375] sm:hidden">Size</span>
                      <span className="font-mono text-sm font-semibold tabular-nums text-[#0f1d2c]">
                        {cluster.size}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-3 sm:col-span-2 sm:flex-col sm:items-end sm:gap-1">
                      <span className="text-xs text-[#526375] sm:hidden">Confidence</span>
                      <div className="flex items-center gap-2.5 sm:w-full sm:justify-end">
                        <div className="h-1.5 w-20 overflow-hidden rounded-full bg-[#edf1f6]">
                          <div
                            className={`h-full rounded-full ${confidenceBarColor(cluster.confidence)}`}
                            style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                          />
                        </div>
                        <span className="w-10 text-right font-mono text-xs font-semibold tabular-nums text-[#0f1d2c]">
                          {pct}%
                        </span>
                      </div>
                    </div>
                  </Link>
                );
              })}
            </div>
          </div>

          {/* Pagination */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-xs text-[#526375]">
            <span className="tabular-nums">
              Page {clustersQuery.data?.page} — showing {clustersQuery.data?.items.length} of{" "}
              {clustersQuery.data?.total} clusters
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded border border-[#d6dfe8] bg-white px-3 py-1.5 font-medium text-[#0f1d2c] transition-colors hover:bg-[#edf1f6] disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Previous
              </button>
              <button
                type="button"
                disabled={!clustersQuery.data?.has_next}
                onClick={() => setPage((p) => p + 1)}
                className="inline-flex items-center gap-1 rounded border border-[#d6dfe8] bg-white px-3 py-1.5 font-medium text-[#0f1d2c] transition-colors hover:bg-[#edf1f6] disabled:opacity-40"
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
