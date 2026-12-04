export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface HealthResponse {
  status: string;
  service: string;
  environment: string;
  sqlite_journal_mode: string;
  centroid_backend?: string;
}

export interface ClusterSummary {
  id: string;
  label: string | null;
  summary: string | null;
  size: number;
  confidence: number;
  medoid_record_id: string | null;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface ClusterListResponse {
  items: ClusterSummary[];
  total: number;
  page: number;
  page_size: number;
  has_next: boolean;
}

export interface RecordItem {
  id: string;
  source: string;
  title: string;
  body: string;
  clean_text: string;
  cluster_id: string | null;
  assignment_method: string | null;
  similarity_score: number | null;
  source_created_at: string | null;
  ingested_at: string;
}

export interface ClusterEventItem {
  id: number;
  cluster_id: string;
  event_type: string;
  reason: string;
  evidence: Record<string, unknown> | null;
  created_at: string;
}

export interface LLMCallItem {
  id: number;
  record_id: string | null;
  candidate_cluster_id: string | null;
  provider: string;
  model: string;
  purpose: string;
  decision: string | null;
  explanation: string | null;
  prompt_tokens: number;
  completion_tokens: number;
  latency_ms: number;
  estimated_cost_usd: number;
  status: string;
  created_at: string;
}

export interface MergeSuggestion {
  cluster_id: string;
  label: string | null;
  size: number;
  similarity: number;
  recommended: boolean;
}

export interface ClusterDetailResponse {
  cluster: ClusterSummary;
  members: RecordItem[];
  events: ClusterEventItem[];
  llm_calls: LLMCallItem[];
  suggested_merges: MergeSuggestion[];
}

export interface SystemStats {
  total_records: number;
  total_clusters: number;
  active_clusters: number;
  merged_clusters: number;
  split_clusters: number;
  avg_cluster_confidence: number;
  emerging_events_count: number;
  assignment_method_counts: Record<string, number>;
  llm_total_calls: number;
  llm_fallback_calls: number;
  llm_total_prompt_tokens: number;
  llm_total_completion_tokens: number;
  llm_total_estimated_cost_usd: number;
  llm_provider: string;
}

export interface LifecycleActionOut {
  merged_into_cluster_id: string | null;
  retired_merged_cluster_id: string | null;
  split_origin_cluster_id: string | null;
  split_child_ids: string[] | null;
  emerging_flagged_cluster_id: string | null;
}

export interface IngestRecordResponse {
  record_id: string;
  cluster_id: string;
  decision: string;
  top_similarity: number;
  candidate_cluster_id: string | null;
  candidates: { cluster_id: string; similarity: number }[];
  was_ambiguous: boolean;
  skipped_idempotent: boolean;
  llm_decision: string | null;
  llm_explanation: string | null;
  llm_status: string | null;
  lifecycle: LifecycleActionOut | null;
}

export interface SummarizeClusterResponse {
  cluster_id: string;
  label: string;
  summary: string;
  provider: string;
  model: string;
  status: string;
  estimated_cost_usd: number;
}

export interface EventFeedResponse {
  items: ClusterEventItem[];
  total: number;
}

export interface ClusterMapPoint {
  record_id: string;
  title: string;
  cluster_id: string;
  cluster_label: string | null;
  cluster_size: number;
  cluster_status: string;
  is_medoid: boolean;
  assignment_method: string | null;
  similarity_score: number | null;
  x: number;
  y: number;
}

export interface ClusterMapCluster {
  cluster_id: string;
  label: string | null;
  size: number;
  confidence: number;
  status: string;
  center_x: number;
  center_y: number;
  radius: number;
}

export interface ClusterMapResponse {
  method: string;
  total_points: number;
  points: ClusterMapPoint[];
  clusters: ClusterMapCluster[];
}

export interface BatchIngestItem {
  record_id?: string;
  title: string;
  body?: string;
}

export interface BatchClusterGroup {
  cluster_id: string;
  label: string | null;
  summary: string | null;
  size: number;
  confidence: number;
  members: RecordItem[];
}

export interface BatchIngestResponse {
  processed: number;
  total_clusters: number;
  llm_calls_made: number;
  clusters: BatchClusterGroup[];
}

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status: number, code = "api_error") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

export async function apiFetch<T>(path: string, init?: RequestInit, timeoutMs = 15000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
    });

    if (!response.ok) {
      let msg = `Request failed with status ${response.status}`;
      let code = `http_${response.status}`;
      try {
        const body = await response.json();
        if (body?.error?.message) {
          msg = body.error.message;
          code = body.error.code ?? code;
        } else if (body?.detail) {
          msg = String(body.detail);
        }
      } catch {
        // Ignore non-JSON error body
      }
      throw new ApiError(msg, response.status, code);
    }

    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(`Backend request timed out after ${timeoutMs / 1000}s`, 408, "timeout");
    }
    throw new ApiError(
      err instanceof Error ? err.message : "Unable to reach Semantrix backend",
      0,
      "network_error"
    );
  } finally {
    clearTimeout(timer);
  }
}

export function fetchHealth() {
  return apiFetch<HealthResponse>("/health", undefined, 5000);
}

export function fetchStats() {
  return apiFetch<SystemStats>("/api/v1/stats");
}

export function fetchClusters(params: {
  page?: number;
  pageSize?: number;
  status?: string;
  search?: string;
  minSize?: number;
  sortBy?: string;
  sortOrder?: string;
}) {
  const qs = new URLSearchParams();
  if (params.page) qs.set("page", String(params.page));
  if (params.pageSize) qs.set("page_size", String(params.pageSize));
  if (params.status) qs.set("status", params.status);
  if (params.search) qs.set("search", params.search);
  if (params.minSize !== undefined) qs.set("min_size", String(params.minSize));
  if (params.sortBy) qs.set("sort_by", params.sortBy);
  if (params.sortOrder) qs.set("sort_order", params.sortOrder);
  return apiFetch<ClusterListResponse>(`/api/v1/clusters?${qs.toString()}`);
}

export function fetchClusterDetail(clusterId: string) {
  return apiFetch<ClusterDetailResponse>(`/api/v1/clusters/${encodeURIComponent(clusterId)}`);
}

export function summarizeCluster(clusterId: string) {
  return apiFetch<SummarizeClusterResponse>(
    `/api/v1/clusters/${encodeURIComponent(clusterId)}/summarize`,
    { method: "POST" },
    30000
  );
}

export function manualMergeCluster(sourceClusterId: string, targetClusterId: string) {
  return apiFetch<LifecycleActionOut>(
    `/api/v1/clusters/${encodeURIComponent(sourceClusterId)}/merge`,
    {
      method: "POST",
      body: JSON.stringify({ target_cluster_id: targetClusterId }),
    }
  );
}

export function manualSplitCluster(clusterId: string) {
  return apiFetch<LifecycleActionOut>(
    `/api/v1/clusters/${encodeURIComponent(clusterId)}/split`,
    { method: "POST" }
  );
}

export function ingestRecord(payload: { record_id?: string; title: string; body: string }) {
  return apiFetch<IngestRecordResponse>("/api/v1/records/ingest", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchEvents(limit = 40, eventType?: string) {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (eventType) qs.set("event_type", eventType);
  return apiFetch<EventFeedResponse>(`/api/v1/events?${qs.toString()}`);
}

export function resetDemoState() {
  return apiFetch<{ status: string; cleared_records: number; cleared_clusters: number }>(
    "/api/v1/replay/reset",
    { method: "POST" }
  );
}

export function fetchClusterMap(method: "tsne" | "pca" = "tsne", limit = 300) {
  const qs = new URLSearchParams({ method, limit: String(limit) });
  return apiFetch<ClusterMapResponse>(`/api/v1/analytics/cluster-map?${qs.toString()}`, undefined, 30000);
}

export function ingestRecordBatch(payload: {
  items: BatchIngestItem[];
  reset_before?: boolean;
  source?: string;
}) {
  return apiFetch<BatchIngestResponse>(
    "/api/v1/records/ingest-batch",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    120000
  );
}
