"use client";

import type { LLMCallItem, RecordItem } from "@/lib/api";

const LOW_THRESHOLD = 0.32;
const HIGH_THRESHOLD = 0.46;

function bandSummary(score: number | null): { label: string; badgeClass: string } {
  if (score === null) {
    return {
      label: "No score recorded",
      badgeClass: "border-[#d6dfe8] bg-[#f4f6f9] text-[#526375]",
    };
  }
  if (score >= HIGH_THRESHOLD) {
    return {
      label: "High-confidence band (≥ 0.46)",
      badgeClass: "border-[#0f766e]/30 bg-[#ecfdf8] text-[#0f766e]",
    };
  }
  if (score >= LOW_THRESHOLD) {
    return {
      label: "Ambiguous escalation band (0.32–0.46)",
      badgeClass: "border-[#b45309]/30 bg-[#fffbeb] text-[#b45309]",
    };
  }
  return {
    label: "Below merge floor (< 0.32)",
    badgeClass: "border-[#d6dfe8] bg-[#f4f6f9] text-[#334455]",
  };
}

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
      <div className="rounded border border-dashed border-[#b4c2d0] bg-white p-6 text-xs text-[#526375]">
        Select any member record below to inspect its cosine position and decision evidence against the cluster medoid.
      </div>
    );
  }

  const score = selectedMember.similarity_score;
  const clampedPct = score !== null ? Math.min(100, Math.max(0, score * 100)) : null;
  const band = bandSummary(score);

  return (
    <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
      <div className="border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-lg font-semibold text-[#0f1d2c]">
              Side-by-Side Decision Evidence
            </h2>
            <p className="text-xs text-[#526375]">
              Comparing cluster anchor against record{" "}
              <span className="font-mono text-[#0f1d2c]">{selectedMember.id}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className={`rounded border px-2.5 py-1 font-medium ${band.badgeClass}`}>
              {band.label}
            </span>
            <span className="rounded border border-[#1e40af]/30 bg-[#eff4ff] px-2.5 py-1 font-mono font-medium text-[#1e40af]">
              cos = {score !== null ? score.toFixed(4) : "N/A"}
            </span>
            <span className="rounded border border-[#d6dfe8] bg-white px-2.5 py-1 font-mono text-[#334455]">
              {selectedMember.assignment_method ?? "unknown"}
            </span>
          </div>
        </div>

        {/* Cosine Threshold Spectrum Gauge */}
        <div className="mt-4 space-y-1.5">
          <div className="relative h-3 w-full overflow-hidden rounded-sm border border-[#d6dfe8] bg-white">
            <div
              className="absolute inset-y-0 left-0 bg-[#edf1f6]"
              style={{ width: "32%" }}
              title="Distinct (< 0.32)"
            />
            <div
              className="absolute inset-y-0 bg-[#fef3c7]"
              style={{ left: "32%", width: "14%" }}
              title="Ambiguous LLM band (0.32 to 0.46)"
            />
            <div
              className="absolute inset-y-0 right-0 bg-[#d1fae5]"
              style={{ left: "46%" }}
              title="Direct assignment (≥ 0.46)"
            />
            {/* Threshold tick lines */}
            <div className="absolute inset-y-0 w-px bg-[#b45309]" style={{ left: "32%" }} />
            <div className="absolute inset-y-0 w-px bg-[#0f766e]" style={{ left: "46%" }} />
            {clampedPct !== null && (
              <div
                aria-label={`Cosine score ${score?.toFixed(4)}`}
                className="absolute inset-y-0 w-1 -translate-x-1/2 bg-[#0f1d2c]"
                style={{ left: `${clampedPct}%` }}
              />
            )}
          </div>
          <div className="relative flex justify-between font-mono text-[10px] text-[#526375]">
            <span>0.00</span>
            <span className="absolute -translate-x-1/2 text-[#b45309]" style={{ left: "32%" }}>
              0.32 low
            </span>
            <span className="absolute -translate-x-1/2 text-[#0f766e]" style={{ left: "46%" }}>
              0.46 high
            </span>
            <span>1.00</span>
          </div>
        </div>
      </div>

      {/* Side-by-Side Text Specimens */}
      <div className="grid grid-cols-1 divide-y divide-[#d6dfe8] md:grid-cols-2 md:divide-x md:divide-y-0">
        <article className="p-5">
          <div className="mb-2.5 flex items-center justify-between text-xs">
            <span className="font-semibold text-[#0f766e]">Cluster medoid (anchor)</span>
            <span className="font-mono text-[#526375]">{medoid?.id ?? "—"}</span>
          </div>
          <h3 className="text-sm font-semibold leading-snug text-[#0f1d2c]">
            {medoid?.title ?? "No medoid recorded"}
          </h3>
          <p className="mt-2.5 max-w-[70ch] whitespace-pre-wrap text-xs leading-relaxed text-[#334455]">
            {medoid?.clean_text ?? "—"}
          </p>
        </article>

        <article className="p-5">
          <div className="mb-2.5 flex items-center justify-between text-xs">
            <span className="font-semibold text-[#1e40af]">Selected member record</span>
            <span className="font-mono text-[#526375]">{selectedMember.id}</span>
          </div>
          <h3 className="text-sm font-semibold leading-snug text-[#0f1d2c]">{selectedMember.title}</h3>
          <p className="mt-2.5 max-w-[70ch] whitespace-pre-wrap text-xs leading-relaxed text-[#334455]">
            {selectedMember.clean_text}
          </p>
        </article>
      </div>

      {llmCall && (
        <div className="border-t border-[#d6dfe8] border-l-4 border-l-[#b45309] bg-[#fffbeb] px-5 py-3.5 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-[#0f1d2c]">
              LLM Adjudication ({llmCall.provider} / {llmCall.model}) — Decision: {llmCall.decision}
            </span>
            <span className="font-mono text-[#b45309]">
              {llmCall.latency_ms.toFixed(0)} ms / ${llmCall.estimated_cost_usd.toFixed(6)}
            </span>
          </div>
          <p className="mt-1.5 max-w-[78ch] leading-relaxed text-[#334455]">{llmCall.explanation}</p>
        </div>
      )}
    </section>
  );
}
