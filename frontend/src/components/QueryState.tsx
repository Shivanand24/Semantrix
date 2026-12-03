"use client";

import { AlertTriangle, RefreshCw } from "lucide-react";

export function LoadingCard({ label = "Loading data..." }: { label?: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="space-y-3 rounded border border-[#d6dfe8] bg-white p-6"
    >
      <div className="flex items-center gap-2.5 text-sm text-[#526375]">
        <span className="h-2 w-2 animate-pulse rounded-full bg-[#1e40af]" />
        <span>{label}</span>
      </div>
      <div className="h-3.5 w-2/3 animate-pulse rounded-sm bg-[#edf1f6]" />
      <div className="h-3.5 w-1/2 animate-pulse rounded-sm bg-[#edf1f6]" />
    </div>
  );
}

export function ErrorBanner({
  title = "Unable to reach Semantrix backend",
  error,
  onRetry,
}: {
  title?: string;
  error: unknown;
  onRetry?: () => void;
}) {
  const message = error instanceof Error ? error.message : "Unexpected network or backend error";
  return (
    <div
      role="alert"
      className="flex flex-col justify-between gap-4 rounded border border-[#b91c1c]/30 border-l-4 border-l-[#b91c1c] bg-[#fef2f2] p-4 sm:flex-row sm:items-center"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#b91c1c]" />
        <div className="space-y-1">
          <h3 className="text-sm font-semibold text-[#0f1d2c]">{title}</h3>
          <p className="text-xs text-[#7f1d1d]">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex shrink-0 items-center gap-1.5 rounded border border-[#b91c1c]/40 bg-white px-3 py-1.5 text-xs font-medium text-[#b91c1c] transition-colors hover:bg-[#fee2e2]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry request
        </button>
      )}
    </div>
  );
}
