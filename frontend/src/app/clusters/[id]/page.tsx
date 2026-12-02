"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Sparkles } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";

import { EvidenceViewer } from "@/components/EvidenceViewer";
import { ErrorBanner, LoadingCard } from "@/components/QueryState";
import { fetchClusterDetail, summarizeCluster } from "@/lib/api";

export default function ClusterDetailPage() {
  const params = useParams<{ id: string }>();
  const clusterId = decodeURIComponent(params.id);
  const queryClient = useQueryClient();
  const [selectedMemberId, setSelectedMemberId] = useState<string | null>(null);

  const detailQuery = useQuery({
    queryKey: ["cluster-detail", clusterId],
    queryFn: () => fetchClusterDetail(clusterId),
  });

  const summarizeMutation = useMutation({
    mutationFn: () => summarizeCluster(clusterId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["cluster-detail", clusterId] });
      queryClient.invalidateQueries({ queryKey: ["clusters"] });
    },
  });

  if (detailQuery.isLoading) {
    return <LoadingCard label={`Loading cluster ${clusterId}...`} />;
  }

  if (detailQuery.isError || !detailQuery.data) {
    return (
      <div className="space-y-4">
        <Link href="/" className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-slate-200">
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Cluster Browser
        </Link>
        <ErrorBanner
          title={`Failed to load cluster ${clusterId}`}
          error={detailQuery.error}
          onRetry={() => detailQuery.refetch()}
        />
      </div>
    );
  }

  const { cluster, members, events, llm_calls } = detailQuery.data;
  const medoid = members.find((m) => m.id === cluster.medoid_record_id) ?? members[0] ?? null;
  const defaultMember = members.find((m) => m.id !== medoid?.id) ?? members[0] ?? null;
  const activeMember = members.find((m) => m.id === selectedMemberId) ?? defaultMember;
  const matchingLlm = activeMember ? llm_calls.find((c) => c.record_id === activeMember.id) ?? null : null;

  return (
    <div className="space-y-6">
      <Link href="/" className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-slate-200">
        <ArrowLeft className="h-3.5 w-3.5" />
        Back to Cluster Browser
      </Link>

      {/* Cluster Header */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-emerald-300">
                {cluster.status}
              </span>
              <span className="font-mono text-slate-400">{cluster.id}</span>
              <span className="text-slate-500">·</span>
              <span className="text-slate-300">Size: {cluster.size}</span>
              <span className="text-slate-500">·</span>
              <span className="text-emerald-300">Confidence: {(cluster.confidence * 100).toFixed(1)}%</span>
            </div>
            <h1 className="text-xl font-semibold text-slate-100">{cluster.label || "(Unlabeled cluster)"}</h1>
            {cluster.summary && <p className="text-sm text-slate-300">{cluster.summary}</p>}
          </div>

          <button
            type="button"
            disabled={summarizeMutation.isPending || members.length === 0}
            onClick={() => summarizeMutation.mutate()}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3.5 py-2 text-xs font-medium text-violet-200 hover:bg-violet-500/25 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {summarizeMutation.isPending ? "Summarizing..." : "Summarize with LLM"}
          </button>
        </div>

        {summarizeMutation.isError && (
          <div className="mt-4">
            <ErrorBanner title="Summarization failed" error={summarizeMutation.error} />
          </div>
        )}
      </section>

      {/* Side-by-Side Evidence Viewer */}
      <EvidenceViewer medoid={medoid} selectedMember={activeMember} llmCall={matchingLlm} />

      {/* Members + Lifecycle Timeline */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-base font-semibold">Member Records ({members.length})</h2>
          <div className="space-y-2">
            {members.map((m) => {
              const isSelected = activeMember?.id === m.id;
              const isMedoid = medoid?.id === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedMemberId(m.id)}
                  className={`w-full rounded-lg border p-3 text-left transition-colors ${
                    isSelected
                      ? "border-emerald-500/60 bg-emerald-950/20"
                      : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-mono text-slate-400">
                      {m.id} {isMedoid && <span className="ml-1 text-emerald-300">(Medoid)</span>}
                    </span>
                    <span className="font-mono text-slate-300">
                      {m.assignment_method} · cos={m.similarity_score !== null ? m.similarity_score.toFixed(3) : "—"}
                    </span>
                  </div>
                  <p className="mt-1 text-sm font-medium text-slate-100">{m.title}</p>
                </button>
              );
            })}
          </div>
        </section>

        <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-base font-semibold">Lifecycle Event Log ({events.length})</h2>
          <div className="space-y-2">
            {events.map((ev) => (
              <div key={ev.id} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                    {ev.event_type}
                  </span>
                  <span className="text-slate-500">{new Date(ev.created_at).toLocaleString()}</span>
                </div>
                <p className="mt-1.5 text-slate-200">{ev.reason}</p>
                {ev.evidence && (
                  <pre className="mt-2 overflow-x-auto rounded bg-slate-900 p-2 font-mono text-[11px] text-slate-400">
                    {JSON.stringify(ev.evidence, null, 2)}
                  </pre>
                )}
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
