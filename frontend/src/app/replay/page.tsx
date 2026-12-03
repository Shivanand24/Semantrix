"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Play, RotateCcw, Send, Square } from "lucide-react";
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
  assigned: "border-[#0f766e]/30 bg-[#ecfdf8] text-[#0f766e]",
  llm_assigned: "border-[#1e40af]/30 bg-[#eff4ff] text-[#1e40af]",
  ambiguous_new: "border-[#b45309]/30 bg-[#fffbeb] text-[#b45309]",
  new_cluster: "border-[#334455]/30 bg-[#f4f6f9] text-[#334455]",
  duplicate_idempotent: "border-[#d6dfe8] bg-[#edf1f6] text-[#526375]",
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
      setStreamError(
        "Live SSE connection lost or backend unreachable. Check that FastAPI is running on " + API_URL
      );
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
      <div className="max-w-3xl space-y-1">
        <h1 className="font-display text-3xl font-semibold tracking-tight text-[#0f1d2c]">
          Live Chronological Replay
        </h1>
        <p className="text-sm leading-relaxed text-[#526375]">
          Stream Stack Exchange records in chronological order over Server-Sent Events and observe cluster formation, merges, splits, and ambiguous LLM escalations as they happen.
        </p>
      </div>

      {/* Replay Control Deck */}
      <section className="space-y-4 rounded border border-[#d6dfe8] bg-white p-5">
        <div className="flex flex-wrap items-end gap-4">
          <label className="flex flex-col gap-1.5 text-xs font-medium text-[#334455]">
            <span>Batch size</span>
            <select
              value={limit}
              disabled={isStreaming}
              onChange={(e) => setLimit(Number(e.target.value))}
              className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-2 text-xs text-[#0f1d2c] focus:border-[#1e40af] focus:bg-white focus:outline-none disabled:opacity-50"
            >
              <option value={25}>25 records</option>
              <option value={50}>50 records</option>
              <option value={100}>100 records</option>
              <option value={200}>200 records</option>
            </select>
          </label>

          <label className="flex flex-col gap-1.5 text-xs font-medium text-[#334455]">
            <span>Stream pace</span>
            <select
              value={delayMs}
              disabled={isStreaming}
              onChange={(e) => setDelayMs(Number(e.target.value))}
              className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-2 text-xs text-[#0f1d2c] focus:border-[#1e40af] focus:bg-white focus:outline-none disabled:opacity-50"
            >
              <option value={40}>Fast (40 ms)</option>
              <option value={120}>Demo (120 ms)</option>
              <option value={350}>Slow (350 ms)</option>
            </select>
          </label>

          <label className="inline-flex items-center gap-2 pb-2 text-xs font-medium text-[#334455]">
            <input
              type="checkbox"
              checked={resetFirst}
              disabled={isStreaming}
              onChange={(e) => setResetFirst(e.target.checked)}
              className="h-4 w-4 rounded border-[#b4c2d0] accent-[#1e40af]"
            />
            Reset state before replay
          </label>

          <div className="flex flex-wrap items-center gap-2 sm:ml-auto">
            {!isStreaming ? (
              <button
                type="button"
                onClick={startReplay}
                className="inline-flex items-center gap-1.5 rounded bg-[#1e40af] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#1e3a8a]"
              >
                <Play className="h-3.5 w-3.5" />
                Start replay
              </button>
            ) : (
              <button
                type="button"
                onClick={stopReplay}
                className="inline-flex items-center gap-1.5 rounded bg-[#b45309] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#92400e]"
              >
                <Square className="h-3.5 w-3.5" />
                Stop stream
              </button>
            )}

            <button
              type="button"
              disabled={isStreaming || resetMutation.isPending}
              onClick={() => resetMutation.mutate()}
              className="inline-flex items-center gap-1.5 rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3.5 py-2 text-xs font-medium text-[#0f1d2c] transition-colors hover:bg-[#edf1f6] disabled:opacity-40"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset database
            </button>
          </div>
        </div>

        {streamError && (
          <ErrorBanner title="Replay stream interrupted" error={new Error(streamError)} onRetry={startReplay} />
        )}
        {resetMutation.isError && <ErrorBanner title="Database reset failed" error={resetMutation.error} />}
        {completedCount !== null && (
          <p className="rounded border border-[#0f766e]/30 bg-[#ecfdf8] px-3.5 py-2 text-xs font-medium text-[#0f766e]">
            Replay finished: processed {completedCount} chronological records.
          </p>
        )}
      </section>

      {/* Unified Live Counters Strip */}
      {liveStats && (
        <section
          aria-label="Live stream telemetry"
          className="grid grid-cols-2 divide-y divide-[#d6dfe8] rounded border border-[#d6dfe8] bg-white sm:grid-cols-5 sm:divide-x sm:divide-y-0"
        >
          <div className="p-4">
            <p className="text-xs text-[#526375]">Records</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#0f1d2c]">
              {liveStats.total_records}
            </p>
          </div>
          <div className="p-4">
            <p className="text-xs text-[#526375]">Active clusters</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#0f766e]">
              {liveStats.active_clusters}
            </p>
          </div>
          <div className="p-4">
            <p className="text-xs text-[#526375]">Merges / Splits</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#1e40af]">
              {liveStats.merged_clusters} / {liveStats.split_clusters}
            </p>
          </div>
          <div className="p-4">
            <p className="text-xs text-[#526375]">LLM calls</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#b45309]">
              {liveStats.llm_total_calls}
            </p>
          </div>
          <div className="p-4">
            <p className="text-xs text-[#526375]">Est. LLM spend</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#0f1d2c]">
              ${liveStats.llm_total_estimated_cost_usd.toFixed(4)}
            </p>
          </div>
        </section>
      )}

      {/* Workbench Grid: Stream Feed + Custom Probe */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white lg:col-span-2">
          <div className="flex items-center justify-between border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3.5">
            <h2 className="font-display text-base font-semibold text-[#0f1d2c]">
              Incoming Stream Decisions
            </h2>
            {isStreaming && (
              <span className="inline-flex items-center gap-2 text-xs font-medium text-[#0f766e]">
                <span className="h-2 w-2 animate-ping rounded-full bg-[#0f766e]" />
                Streaming live
              </span>
            )}
          </div>

          {feed.length === 0 ? (
            <div className="p-10 text-center">
              <p className="text-sm font-medium text-[#0f1d2c]">Waiting to stream records</p>
              <p className="mt-1 text-xs text-[#526375]">
                Choose <strong>Start replay</strong> above to watch chronological questions arrive and cluster.
              </p>
            </div>
          ) : (
            <div className="max-h-[500px] divide-y divide-[#edf1f6] overflow-y-auto">
              {feed.map((entry) => {
                const lc = entry.assignment.lifecycle;
                return (
                  <div key={`${entry.sequence}-${entry.record.id}`} className="px-5 py-3.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-[#526375]">#{entry.sequence}</span>
                        <span
                          className={`rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${
                            DECISION_STYLE[entry.assignment.decision] ??
                            "border-[#d6dfe8] bg-[#f4f6f9] text-[#334455]"
                          }`}
                        >
                          {entry.assignment.decision}
                        </span>
                        <span className="font-mono text-[#334455]">
                          cos={entry.assignment.top_similarity.toFixed(3)}
                        </span>
                      </div>
                      <Link
                        href={`/clusters/${encodeURIComponent(entry.assignment.cluster_id)}`}
                        className="font-mono font-medium text-[#1e40af] hover:underline"
                      >
                        {entry.assignment.cluster_id}
                      </Link>
                    </div>
                    <p className="mt-1.5 text-sm font-medium text-[#0f1d2c]">{entry.record.title}</p>
                    {entry.assignment.llm_explanation && (
                      <p className="mt-1 rounded border-l-2 border-l-[#1e40af] bg-[#eff4ff]/50 px-2.5 py-1 text-[#334455]">
                        LLM rationale: {entry.assignment.llm_explanation}
                      </p>
                    )}
                    {lc?.merged_into_cluster_id && (
                      <p className="mt-1 font-medium text-[#0f766e]">
                        Lifecycle merge: {lc.retired_merged_cluster_id} into {lc.merged_into_cluster_id}
                      </p>
                    )}
                    {lc?.split_origin_cluster_id && (
                      <p className="mt-1 font-medium text-[#b45309]">
                        Lifecycle split: {lc.split_origin_cluster_id} into {lc.split_child_ids?.join(" and ")}
                      </p>
                    )}
                    {lc?.emerging_flagged_cluster_id && (
                      <p className="mt-1 font-medium text-[#b91c1c]">
                        Emerging spike flagged on {lc.emerging_flagged_cluster_id}
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Custom Question Probe */}
        <section className="h-fit overflow-hidden rounded border border-[#d6dfe8] bg-white">
          <div className="border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3.5">
            <h2 className="font-display text-base font-semibold text-[#0f1d2c]">Probe Custom Record</h2>
            <p className="text-xs text-[#526375]">
              Test live ONNX embedding and incremental assignment.
            </p>
          </div>

          <div className="space-y-4 p-5">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (customTitle.trim()) ingestMutation.mutate();
              }}
              className="space-y-3"
            >
              <label className="block space-y-1 text-xs font-medium text-[#334455]">
                <span>Record title</span>
                <input
                  type="text"
                  required
                  value={customTitle}
                  onChange={(e) => setCustomTitle(e.target.value)}
                  placeholder="How do I choose between composition and inheritance?"
                  className="w-full rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-2 text-xs text-[#0f1d2c] placeholder:text-[#526375] focus:border-[#1e40af] focus:bg-white focus:outline-none"
                />
              </label>

              <label className="block space-y-1 text-xs font-medium text-[#334455]">
                <span>Optional context body</span>
                <textarea
                  rows={4}
                  value={customBody}
                  onChange={(e) => setCustomBody(e.target.value)}
                  placeholder="Provide additional technical context..."
                  className="w-full rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-2 text-xs text-[#0f1d2c] placeholder:text-[#526375] focus:border-[#1e40af] focus:bg-white focus:outline-none"
                />
              </label>

              <button
                type="submit"
                disabled={ingestMutation.isPending || !customTitle.trim()}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded bg-[#0f1d2c] px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-[#1e293b] disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" />
                {ingestMutation.isPending ? "Embedding and clustering..." : "Ingest record"}
              </button>
            </form>

            {ingestMutation.isError && <ErrorBanner title="Ingestion failed" error={ingestMutation.error} />}
            {ingestMutation.data && (
              <div className="space-y-1.5 rounded border border-[#0f766e]/30 bg-[#ecfdf8] p-3.5 text-xs">
                <p className="font-semibold text-[#0f766e]">
                  Decision: {ingestMutation.data.decision}
                </p>
                <p className="font-mono text-[#0f1d2c]">
                  Top cosine similarity: {ingestMutation.data.top_similarity.toFixed(4)}
                </p>
                <Link
                  href={`/clusters/${encodeURIComponent(ingestMutation.data.cluster_id)}`}
                  className="inline-block font-mono font-medium text-[#1e40af] hover:underline"
                >
                  Inspect cluster {ingestMutation.data.cluster_id}
                </Link>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
