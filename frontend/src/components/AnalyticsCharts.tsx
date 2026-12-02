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
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
      <div className="mb-4">
        <h2 className="text-base font-semibold text-slate-100">
          Held-Out Evaluation Progression (`eval_set_v1.json`, 300 Pairs)
        </h2>
        <p className="text-xs text-slate-400">
          Percentage metrics (%) across pipeline versions. Clustering-only (P3) lowers hard-negative false positives to 34.4% while isolating 13.8% ambiguous records for LLM adjudication.
        </p>
      </div>
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={HELD_OUT_BENCHMARKS} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="stage" tick={{ fill: "#94a3b8", fontSize: 11 }} />
            <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0f172a",
                borderColor: "#334155",
                borderRadius: "8px",
                fontSize: "12px",
              }}
            />
            <Legend wrapperStyle={{ fontSize: "12px" }} />
            <Bar dataKey="precision" name="Precision %" fill="#34d399" radius={[4, 4, 0, 0]} />
            <Bar dataKey="recall" name="Recall %" fill="#38bdf8" radius={[4, 4, 0, 0]} />
            <Bar dataKey="f1" name="F1 %" fill="#a78bfa" radius={[4, 4, 0, 0]} />
            <Bar dataKey="hardNegFpr" name="Hard-Neg FPR %" fill="#fb7185" radius={[4, 4, 0, 0]} />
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
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
      <div className="mb-4">
        <h2 className="text-base font-semibold text-slate-100">Live Record Assignment Breakdown</h2>
        <p className="text-xs text-slate-400">Counts by decision path from the active SQLite store.</p>
      </div>

      {rows.length === 0 ? (
        <p className="flex h-60 items-center justify-center text-xs text-slate-400">
          No records ingested yet. Start a replay to populate live assignment counts.
        </p>
      ) : (
        <div className="h-60 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="method" tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <YAxis allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0f172a",
                  borderColor: "#334155",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
              />
              <Bar dataKey="count" name="Records" fill="#38bdf8" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
