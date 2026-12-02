"use client";

import type { LLMCallItem, RecordItem } from "@/lib/api";

export function EvidenceViewer({
  medoid,
  selectedMember,
  llmCall,
}: {
  medoid: RecordItem | null;
  selectedMember: RecordItem | null;
  llmCall: LLMCallItem | null;
}) {
  if (!selectedMember) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 text-xs text-slate-400">
        Select any member record below to compare its text and decision evidence side by side against the cluster medoid.
      </div>
    );
  }

  return (
    <section className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-100">Side-by-Side Decision Evidence</h2>
          <p className="text-xs text-slate-400">
            Comparing cluster medoid against incoming record <span className="font-mono">{selectedMember.id}</span>
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-emerald-300">
            cos = {selectedMember.similarity_score !== null ? selectedMember.similarity_score.toFixed(4) : "N/A"}
          </span>
          <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-sky-300">
            {selectedMember.assignment_method ?? "unknown"}
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="font-semibold text-emerald-300">Cluster Medoid (Anchor)</span>
            <span className="font-mono text-slate-500">{medoid?.id ?? "—"}</span>
          </div>
          <h3 className="text-sm font-medium text-slate-100">{medoid?.title ?? "No medoid recorded"}</h3>
          <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-300">
            {medoid?.clean_text ?? "—"}
          </p>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-4">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="font-semibold text-sky-300">Selected Member Record</span>
            <span className="font-mono text-slate-500">{selectedMember.id}</span>
          </div>
          <h3 className="text-sm font-medium text-slate-100">{selectedMember.title}</h3>
          <p className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-slate-300">
            {selectedMember.clean_text}
          </p>
        </div>
      </div>

      {llmCall && (
        <div className="rounded-lg border border-violet-500/30 bg-violet-950/20 p-4 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 text-violet-200">
            <span className="font-semibold">
              LLM Adjudication ({llmCall.provider} / {llmCall.model}) → {llmCall.decision}
            </span>
            <span className="font-mono text-violet-300/80">
              {llmCall.latency_ms.toFixed(0)}ms · ${llmCall.estimated_cost_usd.toFixed(6)}
            </span>
          </div>
          <p className="mt-1.5 text-slate-200">{llmCall.explanation}</p>
        </div>
      )}
    </section>
  );
}
