"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ExternalLink, Sparkles, Trash2, Upload } from "lucide-react";
import Link from "next/link";
import { type ChangeEvent, useMemo, useState } from "react";

import { ErrorBanner } from "@/components/QueryState";
import {
  ingestRecordBatch,
  summarizeCluster,
  type BatchClusterGroup,
  type BatchIngestItem,
} from "@/lib/api";

const HR_SAMPLE_TEXT = [
  "I want to join because your team builds scalable backend systems and I love Python microservices.",
  "Looking to work here as I enjoy designing distributed APIs and backend services in Python.",
  "Excited to apply since I want hands-on experience building reliable backend infrastructure.",
  "My strongest experience is optimizing React dashboards, TypeScript UIs, and web accessibility.",
  "I specialize in frontend engineering with React, Next.js, and responsive design systems.",
  "I am most experienced in building interactive React web interfaces and frontend performance.",
  "I am available to start immediately after graduation next month and can relocate to Bengaluru.",
  "Ready to join full-time from June once my final exams wrap up, open to relocation.",
  "I built an automated resume parser using SQLite, FastAPI, and vector embeddings for my capstone.",
  "My final-year project was a semantic search tool built with FastAPI and sentence embeddings.",
  "I prefer working remotely from Pune due to family commitments and cannot relocate right now.",
  "Seeking a remote-only software role as I am currently unable to move cities.",
].join("\n");

function parseEntries(raw: string, splitMode: "lines" | "paragraphs"): BatchIngestItem[] {
  const chunks =
    splitMode === "paragraphs"
      ? raw.split(/\r?\n\s*\r?\n/)
      : raw.split(/\r?\n/);

  const items: BatchIngestItem[] = [];
  for (const chunk of chunks) {
    const cleaned = chunk.trim();
    if (!cleaned) continue;
    const firstBreak = cleaned.indexOf("\n");
    if (firstBreak > 0 && splitMode === "paragraphs") {
      items.push({
        title: cleaned.slice(0, firstBreak).trim().slice(0, 2000),
        body: cleaned.slice(firstBreak + 1).trim(),
      });
    } else {
      items.push({
        title: cleaned.slice(0, 2000),
        body: "",
      });
    }
  }
  return items.slice(0, 500);
}

function parseUploadedFile(content: string, filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".jsonl")) {
    const lines: string[] = [];
    for (const line of content.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const obj = JSON.parse(trimmed) as { title?: string; body?: string; text?: string };
        const text = [obj.title, obj.body, obj.text].filter(Boolean).join(" — ").trim();
        if (text) lines.push(text);
      } catch {
        lines.push(trimmed);
      }
    }
    return lines.join("\n");
  }

  if (lower.endsWith(".csv")) {
    const rows = content.split(/\r?\n/).map((r) => r.trim()).filter(Boolean);
    if (rows.length > 1 && /^(id|question|answer|response|text|title)/i.test(rows[0])) {
      rows.shift();
    }
    return rows
      .map((row) => row.replace(/^"(.*)"$/, "$1").replace(/""/g, '"'))
      .join("\n");
  }

  return content;
}

function methodLabel(method: string | null): string {
  switch (method) {
    case "centroid_direct":
      return "Auto-matched";
    case "llm_duplicate":
      return "LLM matched";
    case "llm_related_distinct":
      return "LLM kept separate";
    case "llm_new_topic":
      return "LLM new group";
    case "llm_fallback_new":
      return "Fallback new group";
    case "new_cluster":
      return "Cluster anchor";
    default:
      return method ?? "Clustered";
  }
}

export default function CustomInputPage() {
  const queryClient = useQueryClient();
  const [rawInput, setRawInput] = useState("");
  const [splitMode, setSplitMode] = useState<"lines" | "paragraphs">("lines");
  const [resetBefore, setResetBefore] = useState(true);
  const [uploadedName, setUploadedName] = useState<string | null>(null);
  const [summarizingId, setSummarizingId] = useState<string | null>(null);
  const [clustersResult, setClustersResult] = useState<BatchClusterGroup[] | null>(null);
  const [lastStats, setLastStats] = useState<{ processed: number; total_clusters: number; llm_calls_made: number } | null>(null);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);

  const parsedItems = useMemo(() => parseEntries(rawInput, splitMode), [rawInput, splitMode]);

  const batchMutation = useMutation({
    mutationFn: async () => {
      const CHUNK_SIZE = 25;
      const total = parsedItems.length;
      let totalProcessed = 0;
      let totalLlmCalls = 0;
      let latestClusters: BatchClusterGroup[] = [];
      let latestClusterCount = 0;

      setProgress({ done: 0, total });
      try {
        for (let offset = 0; offset < total; offset += CHUNK_SIZE) {
          const chunk = parsedItems.slice(offset, offset + CHUNK_SIZE);
          const res = await ingestRecordBatch({
            items: chunk,
            reset_before: offset === 0 ? resetBefore : false,
            source: "custom_user_input",
          });
          totalProcessed += res.processed;
          totalLlmCalls += res.llm_calls_made;
          latestClusters = res.clusters;
          latestClusterCount = res.total_clusters;

          setProgress({ done: totalProcessed, total });
          setClustersResult(latestClusters);
          setLastStats({
            processed: totalProcessed,
            total_clusters: latestClusterCount,
            llm_calls_made: totalLlmCalls,
          });
        }
      } finally {
        setProgress(null);
      }

      return {
        processed: totalProcessed,
        total_clusters: latestClusterCount,
        llm_calls_made: totalLlmCalls,
        clusters: latestClusters,
      };
    },
    onSuccess: (res) => {
      setClustersResult(res.clusters);
      setLastStats({
        processed: res.processed,
        total_clusters: res.total_clusters,
        llm_calls_made: res.llm_calls_made,
      });
      queryClient.invalidateQueries({ queryKey: ["clusters"] });
      queryClient.invalidateQueries({ queryKey: ["system-stats"] });
      queryClient.invalidateQueries({ queryKey: ["cluster-map"] });
    },
  });

  const summarizeMutation = useMutation({
    mutationFn: (clusterId: string) => summarizeCluster(clusterId),
    onMutate: (clusterId) => setSummarizingId(clusterId),
    onSettled: () => setSummarizingId(null),
    onSuccess: (updated) => {
      setClustersResult((prev) =>
        prev
          ? prev.map((c) =>
              c.cluster_id === updated.cluster_id
                ? { ...c, label: updated.label, summary: updated.summary }
                : c
            )
          : prev
      );
      queryClient.invalidateQueries({ queryKey: ["clusters"] });
      queryClient.invalidateQueries({ queryKey: ["cluster-map"] });
    },
  });

  async function handleFileUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const formatted = parseUploadedFile(text, file.name);
    setRawInput(formatted);
    setUploadedName(file.name);
    e.target.value = "";
  }

  const groupedCount = clustersResult ? clustersResult.filter((c) => c.size >= 2).length : 0;
  const singletonCount = clustersResult ? clustersResult.filter((c) => c.size === 1).length : 0;

  return (
    <div className="space-y-6">
      <div className="max-w-3xl space-y-1">
        <h1 className="font-display text-3xl font-semibold tracking-tight text-[#0f1d2c]">
          Custom Input &amp; Batch Clustering
        </h1>
        <p className="text-sm leading-relaxed text-[#526375]">
          Paste your own questions, student answers, or support responses (or upload a file). Semantrix groups entries with the same meaning into clusters and displays every response together.
        </p>
      </div>

      {/* Empty Custom Input Workspace */}
      <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3.5">
          <div>
            <h2 className="font-display text-base font-semibold text-[#0f1d2c]">
              Input Responses or Questions
            </h2>
            <p className="text-xs text-[#526375]">
              {parsedItems.length} {parsedItems.length === 1 ? "entry" : "entries"} ready (max 500 per batch)
              {uploadedName ? ` · loaded from ${uploadedName}` : ""}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-[#d6dfe8] bg-white px-3 py-1.5 text-xs font-medium text-[#0f1d2c] transition-colors hover:bg-[#edf1f6]">
              <Upload className="h-3.5 w-3.5 text-[#1e40af]" />
              <span>Upload .txt / .csv / .jsonl</span>
              <input
                type="file"
                accept=".txt,.csv,.jsonl,text/plain,text/csv"
                onChange={handleFileUpload}
                className="sr-only"
              />
            </label>

            <button
              type="button"
              onClick={() => {
                setRawInput(HR_SAMPLE_TEXT);
                setUploadedName("HR student answers sample");
              }}
              className="rounded border border-[#d6dfe8] bg-white px-3 py-1.5 text-xs font-medium text-[#334455] transition-colors hover:bg-[#edf1f6]"
            >
              Load HR sample
            </button>

            {rawInput && (
              <button
                type="button"
                onClick={() => {
                  setRawInput("");
                  setUploadedName(null);
                }}
                className="inline-flex items-center gap-1 rounded border border-[#d6dfe8] bg-white px-2.5 py-1.5 text-xs text-[#526375] hover:bg-[#edf1f6]"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear
              </button>
            )}
          </div>
        </div>

        <div className="space-y-4 p-5">
          <textarea
            rows={9}
            value={rawInput}
            onChange={(e) => setRawInput(e.target.value)}
            aria-label="Paste custom questions or answers, one per line"
            placeholder="Paste one response or question per line...&#10;&#10;Example:&#10;I enjoy building backend APIs with Python and FastAPI.&#10;My core strength is designing Python microservices and REST backends.&#10;I specialize in React dashboards and frontend design systems."
            className="w-full rounded border border-[#d6dfe8] bg-[#f4f6f9] p-3.5 font-sans text-sm leading-relaxed text-[#0f1d2c] placeholder:text-[#526375] focus:border-[#1e40af] focus:bg-white focus:outline-none"
          />

          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-4 text-xs text-[#334455]">
              <label className="inline-flex items-center gap-2 font-medium">
                <span>Split entries by:</span>
                <select
                  value={splitMode}
                  onChange={(e) => setSplitMode(e.target.value as "lines" | "paragraphs")}
                  className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-2.5 py-1.5 text-xs text-[#0f1d2c]"
                >
                  <option value="lines">One per line</option>
                  <option value="paragraphs">Blank line (multi-line paragraphs)</option>
                </select>
              </label>

              <label className="inline-flex items-center gap-2 font-medium">
                <input
                  type="checkbox"
                  checked={resetBefore}
                  onChange={(e) => setResetBefore(e.target.checked)}
                  className="h-4 w-4 rounded border-[#b4c2d0] accent-[#1e40af]"
                />
                Start fresh (replace previous clusters)
              </label>
            </div>

            <button
              type="button"
              disabled={batchMutation.isPending || parsedItems.length === 0}
              onClick={() => batchMutation.mutate()}
              className="inline-flex items-center gap-2 rounded bg-[#1e40af] px-5 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-[#1e3a8a] disabled:opacity-45"
            >
              {batchMutation.isPending && progress
                ? `Clustering ${progress.done} / ${progress.total} entries...`
                : batchMutation.isPending
                  ? `Clustering ${parsedItems.length} entries...`
                  : `Cluster ${parsedItems.length} ${parsedItems.length === 1 ? "entry" : "entries"}`}
            </button>
          </div>

          {batchMutation.isError && (
            <ErrorBanner title="Batch clustering failed" error={batchMutation.error} />
          )}
          {summarizeMutation.isError && (
            <ErrorBanner title="Cluster summarization failed" error={summarizeMutation.error} />
          )}
        </div>
      </section>

      {/* Clustered Output Section */}
      {clustersResult && lastStats && (
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded border border-[#0f766e]/30 bg-[#ecfdf8] px-5 py-3.5 text-xs">
            <div className="space-y-0.5">
              <p className="font-semibold text-[#0f766e]">
                Clustered {lastStats.processed} responses into {lastStats.total_clusters} groups (
                {groupedCount} shared groups, {singletonCount} unique)
              </p>
              <p className="text-[#334455]">
                {lastStats.llm_calls_made} ambiguous borderline matches checked with LLM. All responses are also visible in the 2D dot graph and Cluster Registry.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Link
                href="/analytics"
                className="rounded border border-[#0f766e]/40 bg-white px-3 py-1.5 font-medium text-[#0f766e] hover:bg-[#f0fdf4]"
              >
                View 2D dot graph
              </Link>
              <Link
                href="/"
                className="rounded border border-[#d6dfe8] bg-white px-3 py-1.5 font-medium text-[#0f1d2c] hover:bg-[#edf1f6]"
              >
                Open Cluster Registry
              </Link>
            </div>
          </div>

          <div className="space-y-4">
            {clustersResult.map((group, idx) => (
              <article
                key={group.cluster_id}
                className="overflow-hidden rounded border border-[#d6dfe8] bg-white"
              >
                <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3.5">
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="font-mono font-semibold text-[#526375]">Group #{idx + 1}</span>
                      <span
                        className={`rounded border px-2 py-0.5 font-medium ${
                          group.size >= 2
                            ? "border-[#0f766e]/30 bg-[#ecfdf8] text-[#0f766e]"
                            : "border-[#d6dfe8] bg-white text-[#526375]"
                        }`}
                      >
                        {group.size >= 2 ? `${group.size} similar responses` : "1 unique response"}
                      </span>
                      <span className="font-mono text-[#1e40af]">
                        {(group.confidence * 100).toFixed(0)}% confidence
                      </span>
                    </div>
                    <h3 className="font-display text-base font-semibold text-[#0f1d2c]">
                      {group.label || group.members[0]?.title || group.cluster_id}
                    </h3>
                    {group.summary && (
                      <p className="max-w-[78ch] text-xs leading-relaxed text-[#334455]">
                        {group.summary}
                      </p>
                    )}
                  </div>

                  <div className="flex shrink-0 items-center gap-2">
                    {group.size >= 2 && (
                      <button
                        type="button"
                        disabled={summarizingId === group.cluster_id}
                        onClick={() => summarizeMutation.mutate(group.cluster_id)}
                        className="inline-flex items-center gap-1 rounded border border-[#d6dfe8] bg-white px-2.5 py-1.5 text-xs font-medium text-[#0f1d2c] hover:bg-[#edf1f6] disabled:opacity-50"
                      >
                        <Sparkles className="h-3.5 w-3.5 text-[#1e40af]" />
                        {summarizingId === group.cluster_id ? "Summarizing..." : "Summarize"}
                      </button>
                    )}
                    <Link
                      href={`/clusters/${encodeURIComponent(group.cluster_id)}`}
                      className="inline-flex items-center gap-1 rounded border border-[#1e40af]/40 bg-white px-2.5 py-1.5 text-xs font-medium text-[#1e40af] hover:bg-[#eff4ff]"
                    >
                      Inspect
                      <ExternalLink className="h-3 w-3" />
                    </Link>
                  </div>
                </div>

                <div className="divide-y divide-[#edf1f6]">
                  {group.members.map((member) => (
                    <div
                      key={member.id}
                      className="flex flex-col justify-between gap-2 px-5 py-3 text-xs sm:flex-row sm:items-center"
                    >
                      <p className="max-w-[78ch] text-sm leading-relaxed text-[#0f1d2c]">
                        {member.clean_text}
                      </p>
                      <div className="flex shrink-0 items-center gap-2 font-mono text-[11px] text-[#526375]">
                        <span className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-2 py-0.5 text-[#334455]">
                          {methodLabel(member.assignment_method)}
                        </span>
                        {member.similarity_score !== null && (
                          <span>cos={member.similarity_score.toFixed(3)}</span>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </article>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
