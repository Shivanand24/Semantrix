"use client";

import { useQuery } from "@tanstack/react-query";

interface HealthResponse {
  status: string;
  service: string;
  environment: string;
  sqlite_journal_mode: string;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_URL}/health`);
  if (!response.ok) {
    throw new Error(`Backend responded with status ${response.status}`);
  }
  return response.json();
}

export default function HomePage() {
  const { data, isLoading, isError, error, refetch } = useQuery({
    queryKey: ["backend-health"],
    queryFn: fetchHealth,
  });

  return (
    <main className="mx-auto flex max-w-3xl flex-col gap-6 px-6 py-12">
      <header className="space-y-2">
        <span className="inline-block rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
          Phase 0 Scaffold
        </span>
        <h1 className="text-3xl font-semibold tracking-tight">Semantrix Dashboard</h1>
        <p className="text-sm text-slate-400">
          Incremental semantic deduplication and explainable clustering.
        </p>
      </header>

      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-medium">Backend Connectivity ({API_URL})</h2>
          <button
            type="button"
            onClick={() => refetch()}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            Refresh
          </button>
        </div>

        <div className="mt-4 text-sm">
          {isLoading && <p className="text-slate-400">Checking FastAPI backend...</p>}
          {isError && (
            <p className="text-rose-400">
              Connection failed: {error instanceof Error ? error.message : "Unknown error"}
            </p>
          )}
          {data && (
            <dl className="grid grid-cols-2 gap-3 rounded-lg border border-slate-800 bg-slate-950/60 p-4">
              <div>
                <dt className="text-xs text-slate-400">Status</dt>
                <dd className="font-mono text-emerald-400">{data.status}</dd>
              </div>
              <div>
                <dt className="text-xs text-slate-400">Service</dt>
                <dd className="font-mono text-slate-200">{data.service}</dd>
              </div>
              <div>
                <dt className="text-xs text-slate-400">Environment</dt>
                <dd className="font-mono text-slate-200">{data.environment}</dd>
              </div>
              <div>
                <dt className="text-xs text-slate-400">SQLite Mode</dt>
                <dd className="font-mono text-emerald-300">{data.sqlite_journal_mode}</dd>
              </div>
            </dl>
          )}
        </div>
      </section>
    </main>
  );
}
