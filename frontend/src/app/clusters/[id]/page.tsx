"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, GitMerge, Scissors, Sparkles } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useState } from "react";

import { EvidenceViewer } from "@/components/EvidenceViewer";
import { ErrorBanner, LoadingCard } from "@/components/QueryState";
import {
  fetchClusterDetail,
  manualMergeCluster,
  manualSplitCluster,
  summarizeCluster,
} from "@/lib/api";

const STATUS_BADGE: Record<string, string> = {
  active: "border-[#0f766e]/30 bg-[#ecfdf8] text-[#0f766e]",
  merged: "border-[#1e40af]/30 bg-[#eff4ff] text-[#1e40af]",
  split: "border-[#b45309]/30 bg-[#fffbeb] text-[#b45309]",
};

export default function ClusterDetailPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const clusterId = decodeURIComponent(params.id);
  const queryClient = useQueryClient();
  const [selectedMemberId, setSelectedMemberId] = useState<string | null>(null);
  const [customTargetId, setCustomTargetId] = useState("");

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

  const mergeMutation = useMutation({
    mutationFn: (targetId: string) => manualMergeCluster(clusterId, targetId),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["clusters"] });
      queryClient.invalidateQueries({ queryKey: ["system-stats"] });
      if (res.merged_into_cluster_id) {
        router.push(`/clusters/${encodeURIComponent(res.merged_into_cluster_id)}`);
      } else {
        queryClient.invalidateQueries({ queryKey: ["cluster-detail", clusterId] });
      }
    },
  });

  const splitMutation = useMutation({
    mutationFn: () => manualSplitCluster(clusterId),
    onSuccess: (res) => {
      queryClient.invalidateQueries({ queryKey: ["clusters"] });
      queryClient.invalidateQueries({ queryKey: ["system-stats"] });
      if (res.split_child_ids && res.split_child_ids.length > 0) {
        router.push(`/clusters/${encodeURIComponent(res.split_child_ids[0])}`);
      } else {
        queryClient.invalidateQueries({ queryKey: ["cluster-detail", clusterId] });
      }
    },
  });

  if (detailQuery.isLoading) {
    return <LoadingCard label={`Loading cluster ${clusterId}...`} />;
  }

  if (detailQuery.isError || !detailQuery.data) {
    return (
      <div className="space-y-4">
        <Link href="/" className="inline-flex items-center gap-1.5 text-xs font-medium text-[#526375] hover:text-[#0f1d2c]">
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to cluster registry
        </Link>
        <ErrorBanner
          title={`Failed to load cluster ${clusterId}`}
          error={detailQuery.error}
          onRetry={() => detailQuery.refetch()}
        />
      </div>
    );
  }

  const { cluster, members, events, llm_calls, suggested_merges } = detailQuery.data;
  const medoid = members.find((m) => m.id === cluster.medoid_record_id) ?? members[0] ?? null;
  const defaultMember = members.find((m) => m.id !== medoid?.id) ?? members[0] ?? null;
  const activeMember = members.find((m) => m.id === selectedMemberId) ?? defaultMember;
  const matchingLlm = activeMember ? llm_calls.find((c) => c.record_id === activeMember.id) ?? null : null;

  return (
    <div className="space-y-6">
      <Link
        href="/"
        className="inline-flex items-center gap-1.5 text-xs font-medium text-[#526375] transition-colors hover:text-[#1e40af]"
      >
        <ArrowLeft className="h-3.5 w-3.5" />
        Back to cluster registry
      </Link>

      {/* Cluster Specimen Header */}
      <section className="rounded border border-[#d6dfe8] bg-white p-6">
        <div className="flex flex-col justify-between gap-5 sm:flex-row sm:items-start">
          <div className="max-w-3xl space-y-2.5">
            <div className="flex flex-wrap items-center gap-2.5 text-xs">
              <span
                className={`rounded border px-2 py-0.5 font-medium capitalize ${
                  STATUS_BADGE[cluster.status] ?? "border-[#d6dfe8] bg-[#f4f6f9] text-[#334455]"
                }`}
              >
                {cluster.status}
              </span>
              <span className="font-mono text-[#526375]">{cluster.id}</span>
              <span className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-2 py-0.5 font-mono text-[#0f1d2c]">
                {cluster.size} records
              </span>
              <span className="rounded border border-[#d6dfe8] bg-[#f4f6f9] px-2 py-0.5 font-mono text-[#0f766e]">
                {(cluster.confidence * 100).toFixed(1)}% confidence
              </span>
            </div>

            <h1 className="font-display text-2xl font-semibold leading-snug text-[#0f1d2c]">
              {cluster.label || "(Unlabeled cluster)"}
            </h1>
            {cluster.summary && (
              <p className="max-w-[74ch] text-sm leading-relaxed text-[#334455]">{cluster.summary}</p>
            )}
          </div>

          <button
            type="button"
            disabled={summarizeMutation.isPending || members.length === 0}
            onClick={() => summarizeMutation.mutate()}
            className="inline-flex shrink-0 items-center gap-1.5 rounded bg-[#1e40af] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#1e3a8a] disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {summarizeMutation.isPending ? "Summarizing cluster..." : "Summarize with LLM"}
          </button>
        </div>

        {summarizeMutation.isError && (
          <div className="mt-4">
            <ErrorBanner title="Summarization failed" error={summarizeMutation.error} />
          </div>
        )}
      </section>

      {/* Primary Visual Stage: Cosine Threshold & Side-by-Side Evidence */}
      <EvidenceViewer medoid={medoid} selectedMember={activeMember} llmCall={matchingLlm} />

      {/* Human-in-the-Loop Boundary Controls */}
      {cluster.status === "active" && (
        <section className="space-y-4 rounded border border-[#d6dfe8] bg-white p-5">
          <div className="flex flex-col justify-between gap-3 border-b border-[#edf1f6] pb-4 sm:flex-row sm:items-center">
            <div>
              <h2 className="font-display text-lg font-semibold text-[#0f1d2c]">Boundary Overrides</h2>
              <p className="text-xs text-[#526375]">
                Review nearest centroid merge candidates or manually adjust boundaries. Actions are logged in{" "}
                <code className="text-[#0f1d2c]">cluster_events</code>.
              </p>
            </div>
            <button
              type="button"
              disabled={splitMutation.isPending || cluster.size < 2}
              onClick={() => splitMutation.mutate()}
              className="inline-flex shrink-0 items-center gap-1.5 rounded border border-[#b45309]/40 bg-[#fffbeb] px-3.5 py-2 text-xs font-medium text-[#b45309] transition-colors hover:bg-[#fef3c7] disabled:opacity-40"
            >
              <Scissors className="h-3.5 w-3.5" />
              {splitMutation.isPending ? "Splitting cluster..." : "Split cluster (2-means)"}
            </button>
          </div>

          {suggested_merges.length > 0 && (
            <div className="space-y-2.5">
              <p className="text-xs font-medium text-[#334455]">Nearest centroid merge candidates</p>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                {suggested_merges.map((cand) => (
                  <div
                    key={cand.cluster_id}
                    className="flex flex-col justify-between gap-3 rounded border border-[#d6dfe8] bg-[#f4f6f9] p-3.5 text-xs"
                  >
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[#526375]">{cand.cluster_id}</span>
                        <span
                          className={`rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${
                            cand.recommended
                              ? "border-[#0f766e]/30 bg-[#ecfdf8] text-[#0f766e]"
                              : "border-[#d6dfe8] bg-white text-[#334455]"
                          }`}
                        >
                          cos={cand.similarity.toFixed(3)}
                        </span>
                      </div>
                      <p className="line-clamp-2 font-medium text-[#0f1d2c]">
                        {cand.label || "(Unlabeled)"}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={mergeMutation.isPending}
                      onClick={() => mergeMutation.mutate(cand.cluster_id)}
                      className="inline-flex items-center justify-center gap-1.5 rounded border border-[#1e40af]/40 bg-white px-3 py-1.5 text-xs font-medium text-[#1e40af] transition-colors hover:bg-[#eff4ff] disabled:opacity-40"
                    >
                      <GitMerge className="h-3.5 w-3.5" />
                      Merge into candidate
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (customTargetId.trim()) mergeMutation.mutate(customTargetId.trim());
            }}
            className="flex flex-wrap items-center gap-2 pt-1"
          >
            <input
              type="text"
              value={customTargetId}
              onChange={(e) => setCustomTargetId(e.target.value)}
              placeholder="Target cluster ID (e.g. cl_...)"
              aria-label="Target cluster ID for manual merge"
              className="w-64 rounded border border-[#d6dfe8] bg-[#f4f6f9] px-3 py-1.5 font-mono text-xs text-[#0f1d2c] placeholder:text-[#526375] focus:border-[#1e40af] focus:bg-white focus:outline-none"
            />
            <button
              type="submit"
              disabled={mergeMutation.isPending || !customTargetId.trim()}
              className="inline-flex items-center gap-1.5 rounded border border-[#1e40af]/40 bg-[#eff4ff] px-3.5 py-1.5 text-xs font-medium text-[#1e40af] transition-colors hover:bg-[#dbeafe] disabled:opacity-40"
            >
              <GitMerge className="h-3.5 w-3.5" />
              {mergeMutation.isPending ? "Merging..." : "Merge into target"}
            </button>
          </form>

          {mergeMutation.isError && <ErrorBanner title="Manual merge failed" error={mergeMutation.error} />}
          {splitMutation.isError && <ErrorBanner title="Manual split failed" error={splitMutation.error} />}
        </section>
      )}

      {/* Member Records & Lifecycle Audit Ledger */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
          <div className="border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3">
            <h2 className="font-display text-base font-semibold text-[#0f1d2c]">
              Member records ({members.length})
            </h2>
          </div>
          <div className="divide-y divide-[#edf1f6]">
            {members.map((m) => {
              const isSelected = activeMember?.id === m.id;
              const isMedoid = medoid?.id === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedMemberId(m.id)}
                  className={`w-full border-l-3 px-5 py-3.5 text-left transition-colors ${
                    isSelected
                      ? "border-l-[#1e40af] bg-[#eff4ff]/50"
                      : "border-l-transparent hover:bg-[#f9fbfd]"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-mono text-[#526375]">
                      {m.id}
                      {isMedoid && (
                        <span className="ml-2 rounded border border-[#0f766e]/30 bg-[#ecfdf8] px-1.5 py-0.5 text-[10px] font-medium text-[#0f766e]">
                          Medoid
                        </span>
                      )}
                    </span>
                    <span className="font-mono text-[#334455]">
                      {m.assignment_method} | cos={m.similarity_score !== null ? m.similarity_score.toFixed(3) : "—"}
                    </span>
                  </div>
                  <p className="mt-1 text-sm font-medium text-[#0f1d2c]">{m.title}</p>
                </button>
              );
            })}
          </div>
        </section>

        <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
          <div className="border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3">
            <h2 className="font-display text-base font-semibold text-[#0f1d2c]">
              Lifecycle event log ({events.length})
            </h2>
          </div>
          <div className="divide-y divide-[#edf1f6]">
            {events.map((ev) => (
              <div key={ev.id} className="px-5 py-3.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="rounded border border-[#b45309]/30 bg-[#fffbeb] px-2 py-0.5 font-mono text-[11px] font-medium text-[#b45309]">
                    {ev.event_type}
                  </span>
                  <span className="font-mono text-[11px] text-[#526375]">
                    {new Date(ev.created_at).toLocaleString()}
                  </span>
                </div>
                <p className="mt-2 leading-relaxed text-[#0f1d2c]">{ev.reason}</p>
                {ev.evidence && (
                  <pre className="mt-2 overflow-x-auto rounded border border-[#d6dfe8] bg-[#f4f6f9] p-2.5 font-mono text-[11px] text-[#334455]">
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
