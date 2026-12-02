"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, Play, RotateCcw, Send, Square } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { ErrorBanner } from "@/components/QueryState";
import { API_URL, ingestRecord, resetDemoState, type IngestRecordResponse, type SystemStats } from "@/lib/api";

interface ReplayEventEntry {
  sequence: number;
  record: { id: string; title: string; creation_date?: string | null };
  assignment: IngestRecordResponse;
  stats: SystemStats;
}

const DECISION_STYLE: Record<string, string> = {
  assigned: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  llm_assigned: "border-violet-500/30 bg-violet-500/10 text-violet-300",
  ambiguous_new: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  new_cluster: "border-sky-500/30 bg-sky-500/10 text-sky-300",
  duplicate_idempotent: "border-slate-600 bg-slate-800 text-slate-300",
};

export default function LiveReplayPage() {
  const queryClient = useQueryClient();
  const sourceRef = useRef<EventSource | null>(null);

  const [limit, setLimit] = useState(50);
  const [delayMs, setDelayMs] = useState(120);
  const [resetFirst, setResetFirst] = useState(true);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [feed, setFeed] = useState<ReplayEventEntry[]>([]);
  const [liveStats, setLiveStats] = useState<SystemStats | null>(null);
  const [completedCount, setCompletedCount] = useState<number | null>(null);

  // Custom record ingestion form
  const [customTitle, setCustomTitle] = useState("");
  const [customBody, setCustomBody] = useState("");

  useEffect(() => {
    return () => {
      sourceRef.current?.close();
    };
  }, []);

  function stopReplay() {
    sourceRef.current?.close();
    sourceRef.current = null;
    setIsStreaming(false);
  }

  function startReplay() {
    stopReplay();
    setStreamError(null);
    setCompletedCount(null);
    if (resetFirst) {
      setFeed([]);
      setLiveStats(null);
    }

    const url = `${API_URL}/api/v1/replay/stream?limit=${limit}&delay_ms=${delayMs}&reset=${resetFirst}`;
    const es = new EventSource(url);
    sourceRef.current = es;
    setIsStreaming(true);

    es.addEventListener("record_ingested", (evt) => {
      try {
        const parsed = JSON.parse((evt as MessageEvent).data) as ReplayEventEntry;
        setLiveStats(parsed.stats);
        setFeed((prev) => [parsed, ...prev].slice(0, 120));
      } catch {
        // Ignore malformed frame
      }
    });

    es.addEventListener("replay_complete", (evt) => {
      try {
        const parsed = JSON.parse((evt as MessageEvent).data) as { processed: number; stats: SystemStats };
        setLiveStats(parsed.stats);
        setCompletedCount(parsed.processed);
      } finally {
        es.close();
        sourceRef.current = null;
        setIsStreaming(false);
        queryClient.invalidateQueries({ queryKey: ["clusters"] });
        queryClient.invalidateQueries({ queryKey: ["system-stats"] });
      }
    });

    es.onerror = () => {
      setStreamError("Live SSE connection lost or backend unreachable. Check that FastAPI is running on " + API_URL);
      es.close();
      sourceRef.current = null;
      setIsStreaming(false);
    };
  }

  const resetMutation = useMutation({
    mutationFn: resetDemoState,
    onSuccess: () => {
      setFeed([]);
      setLiveStats(null);
      setCompletedCount(null);
      queryClient.invalidateQueries({ queryKey: ["clusters"] });
      queryClient.invalidateQueries({ queryKey: ["system-stats"] });
    },
  });

  const ingestMutation = useMutation({
    mutationFn: () => ingestRecord({ title: customTitle, body: customBody }),
    onSuccess: () => {
      setCustomTitle("");
      setCustomBody("");
      queryClient.invalidateQueries({ queryKey: ["clusters"] });
      queryClient.invalidateQueries({ queryKey: ["system-stats"] });
    },
  });

  return (
    <div className="space-y-6">
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">Live Chronological Ingestion &amp; Replay</h1>
        <p className="text-sm text-slate-400">
          Stream Stack Exchange questions chronologically over Server-Sent Events (SSE) and watch clusters form, merge, split, and escalate ambiguous cases.
        </p>
      </div>

      {/* Controls */}
      <section className="flex flex-col gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex flex-wrap items-end gap-4">
          <label className="flex flex-col gap-1 text-xs text-slate-300">
            <span>Batch Size</span>
            <select
              value={limit}
              disabled={isStreaming}
              onChange={(e) => setLimit(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
            >
              <option value={25}>25 records</option>
              <option value={50}>50 records</option>
              <option value={100}>100 records</option>
              <option value={200}>200 records</option>
            </select>
          </label>

          <label className="flex flex-col gap-1 text-xs text-slate-300">
            <span>Pace (Delay)</span>
            <select
              value={delayMs}
              disabled={isStreaming}
              onChange={(e) => setDelayMs(Number(e.target.value))}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
            >
              <option value={40}>Fast (40ms)</option>
              <option value={120}>Demo (120ms)</option>
              <option value={350}>Slow (350ms)</option>
            </select>
          </label>

          <label className="inline-flex items-center gap-2 pb-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={resetFirst}
              disabled={isStreaming}
              onChange={(e) => setResetFirst(e.target.checked)}
              className="h-4 w-4 rounded border-slate-700 bg-slate-950 accent-emerald-500"
            />
            Reset state before replay
          </label>

          <div className="flex flex-wrap items-center gap-2 sm:ml-auto">
            {!isStreaming ? (
              <button
                type="button"
                onClick={startReplay}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-emerald-400"
              >
                <Play className="h-3.5 w-3.5" />
                Start Replay
              </button>
            ) : (
              <button
                type="button"
                onClick={stopReplay}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-amber-400"
              >
                <Square className="h-3.5 w-3.5" />
                Stop Stream
              </button>
            )}

            <button
              type="button"
              disabled={isStreaming || resetMutation.isPending}
              onClick={() => resetMutation.mutate()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset DB
            </button>
          </div>
        </div>

        {streamError && <ErrorBanner title="Replay stream error" error={new Error(streamError)} onRetry={startReplay} />}
        {resetMutation.isError && <ErrorBanner title="Reset failed" error={resetMutation.error} />}
        {completedCount !== null && (
          <p className="text-xs text-emerald-300">
            Replay complete: processed {completedCount} chronological records.
          </p>
        )}
      </section>

      {/* Live Counters */}
      {liveStats && (
        <section className="grid grid-cols-2 gap-3 sm:grid-cols-5">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
            <p className="text-[11px] text-slate-400">Records</p>
            <p className="mt-0.5 text-xl font-semibold">{liveStats.total_records}</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
            <p className="text-[11px] text-slate-400">Active Clusters</p>
            <p className="mt-0.5 text-xl font-semibold text-emerald-300">{liveStats.active_clusters}</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
            <p className="text-[11px] text-slate-400">Merges / Splits</p>
            <p className="mt-0.5 text-xl font-semibold text-sky-300">
              {liveStats.merged_clusters} / {liveStats.split_clusters}
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
            <p className="text-[11px] text-slate-400">LLM Calls</p>
            <p className="mt-0.5 text-xl font-semibold text-violet-300">{liveStats.llm_total_calls}</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
            <p className="text-[11px] text-slate-400">Est. LLM Cost</p>
            <p className="mt-0.5 text-xl font-semibold text-amber-300">
              ${liveStats.llm_total_estimated_cost_usd.toFixed(4)}
            </p>
          </div>
        </section>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Live Stream Feed */}
        <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold">Incoming Stream Decisions</h2>
            {isStreaming && (
              <span className="inline-flex items-center gap-1.5 text-xs text-emerald-300">
                <span className="h-2 w-2 animate-ping rounded-full bg-emerald-400" />
                Streaming live
              </span>
            )}
          </div>

          {feed.length === 0 ? (
            <p className="rounded-lg border border-dashed border-slate-800 p-8 text-center text-xs text-slate-400">
              Press <strong>Start Replay</strong> to watch records arrive and cluster in real time.
            </p>
          ) : (
            <div className="max-h-[460px] space-y-2 overflow-y-auto pr-1">
              {feed.map((entry) => {
                const lc = entry.assignment.lifecycle;
                return (
                  <div
                    key={`${entry.sequence}-${entry.record.id}`}
                    className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-slate-500">#{entry.sequence}</span>
                        <span
                          className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                            DECISION_STYLE[entry.assignment.decision] ?? "border-slate-700 text-slate-300"
                          }`}
                        >
                          {entry.assignment.decision}
                        </span>
                        <span className="font-mono text-slate-400">
                          sim={entry.assignment.top_similarity.toFixed(3)}
                        </span>
                      </div>
                      <Link
                        href={`/clusters/${encodeURIComponent(entry.assignment.cluster_id)}`}
                        className="inline-flex items-center gap-1 font-mono text-emerald-300 hover:underline"
                      >
                        {entry.assignment.cluster_id}
                        <ArrowRight className="h-3 w-3" />
                      </Link>
                    </div>
                    <p className="mt-1.5 text-sm font-medium text-slate-100">{entry.record.title}</p>
                    {entry.assignment.llm_explanation && (
                      <p className="mt-1 text-violet-300">LLM: {entry.assignment.llm_explanation}</p>
                    )}
                    {lc?.merged_into_cluster_id && (
                      <p className="mt-1 font-medium text-sky-300">
                        Lifecycle Merge: {lc.retired_merged_cluster_id} → {lc.merged_into_cluster_id}
                      </p>
                    )}
                    {lc?.split_origin_cluster_id && (
                      <p className="mt-1 font-medium text-amber-300">
                        Lifecycle Split: {lc.split_origin_cluster_id} → {lc.split_child_ids?.join(" & ")}
                      </p>
                    )}
                    {lc?.emerging_flagged_cluster_id && (
                      <p className="mt-1 font-medium text-rose-300">
                        Emerging Spike Flagged on {lc.emerging_flagged_cluster_id}
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Custom Question Ingestion */}
        <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div>
            <h2 className="text-base font-semibold">Test Custom Question</h2>
            <p className="text-xs text-slate-400">
              Submit any new question to test live embedding + incremental assignment.
            </p>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (customTitle.trim()) ingestMutation.mutate();
            }}
            className="space-y-3"
          >
            <input
              type="text"
              required
              value={customTitle}
              onChange={(e) => setCustomTitle(e.target.value)}
              placeholder="e.g., How do I choose between composition and inheritance?"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
            />
            <textarea
              rows={4}
              value={customBody}
              onChange={(e) => setCustomBody(e.target.value)}
              placeholder="Optional question body..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={ingestMutation.isPending || !customTitle.trim()}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" />
              {ingestMutation.isPending ? "Embedding & Clustering..." : "Ingest Record"}
            </button>
          </form>

          {ingestMutation.isError && <ErrorBanner title="Ingestion failed" error={ingestMutation.error} />}
          {ingestMutation.data && (
            <div className="space-y-1.5 rounded-lg border border-emerald-500/30 bg-emerald-950/20 p-3 text-xs">
              <p className="font-semibold text-emerald-300">Decision: {ingestMutation.data.decision}</p>
              <p className="font-mono text-slate-300">
                Top cosine similarity: {ingestMutation.data.top_similarity.toFixed(4)}
              </p>
              <Link
                href={`/clusters/${encodeURIComponent(ingestMutation.data.cluster_id)}`}
                className="inline-flex items-center gap-1 font-mono text-sky-300 hover:underline"
              >
                Inspect cluster {ingestMutation.data.cluster_id}
                <ArrowRight className="h-3 w-3" />
              </Link>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
