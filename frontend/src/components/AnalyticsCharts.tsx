"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { HELD_OUT_BENCHMARKS } from "@/lib/benchmarks";

export function EvaluationProgressionChart() {
  return (
    <div className="rounded border border-[#d6dfe8] bg-white p-5">
      <div className="mb-4 max-w-3xl space-y-1">
        <h2 className="font-display text-lg font-semibold text-[#0f1d2c]">
          Held-Out Evaluation Progression (eval_set_v1.json, 300 Pairs)
        </h2>
        <p className="text-xs leading-relaxed text-[#526375]">
          Percentage metrics across pipeline versions. Incremental clustering (P3) lowers hard-negative false positives to 34.4% while isolating 13.8% ambiguous records for LLM adjudication.
        </p>
      </div>
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={HELD_OUT_BENCHMARKS} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="stage" tick={{ fill: "#526375", fontSize: 11 }} />
            <YAxis domain={[0, 100]} tick={{ fill: "#526375", fontSize: 11 }} unit="%" />
            <Tooltip
              contentStyle={{
                backgroundColor: "#ffffff",
                borderColor: "#d6dfe8",
                borderRadius: "4px",
                color: "#0f1d2c",
                fontSize: "12px",
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px", color: "#334455" }} />
            <Bar dataKey="precision" name="Precision %" fill="#0f766e" radius={[3, 3, 0, 0]} />
            <Bar dataKey="recall" name="Recall %" fill="#1e40af" radius={[3, 3, 0, 0]} />
            <Bar dataKey="f1" name="F1 %" fill="#4338ca" radius={[3, 3, 0, 0]} />
            <Bar dataKey="hardNegFpr" name="Hard-Neg FPR %" fill="#b91c1c" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function AssignmentDistributionChart({ methodCounts }: { methodCounts: Record<string, number> }) {
  const rows = Object.entries(methodCounts).map(([method, count]) => ({
    method,
    count,
  }));

  return (
    <div className="rounded border border-[#d6dfe8] bg-white p-5">
      <div className="mb-4 space-y-1">
        <h2 className="font-display text-lg font-semibold text-[#0f1d2c]">
          Live Record Assignment Breakdown
        </h2>
        <p className="text-xs text-[#526375]">Counts by decision path from the active SQLite store.</p>
      </div>

      {rows.length === 0 ? (
        <p className="flex h-60 items-center justify-center rounded border border-dashed border-[#d6dfe8] bg-[#f4f6f9] text-xs text-[#526375]">
          No records ingested yet. Start a replay to populate live assignment counts.
        </p>
      ) : (
        <div className="h-60 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="method" tick={{ fill: "#526375", fontSize: 11 }} />
              <YAxis allowDecimals={false} tick={{ fill: "#526375", fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#ffffff",
                  borderColor: "#d6dfe8",
                  borderRadius: "4px",
                  color: "#0f1d2c",
                  fontSize: "12px",
                }}
              />
              <Bar dataKey="count" name="Records" fill="#1e40af" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
