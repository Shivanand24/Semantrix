"use client";

import { ExternalLink, Filter, RotateCcw } from "lucide-react";
import Link from "next/link";
import { useMemo, useState } from "react";

import type { ClusterMapCluster, ClusterMapPoint, ClusterMapResponse } from "@/lib/api";

const CLUSTER_COLORS = [
  "#1e40af", // cobalt
  "#0f766e", // pine teal
  "#b45309", // ochre
  "#b91c1c", // crimson
  "#4338ca", // indigo
  "#0e7490", // cyan-slate
  "#7e22ce", // plum
  "#15803d", // forest
  "#9a3412", // burnt sienna
  "#1d4ed8", // royal blue
];

type MarkerShape = "circle" | "square" | "triangle" | "diamond" | "hexagon";
const SHAPES: MarkerShape[] = ["circle", "square", "triangle", "diamond", "hexagon"];

function renderShape(
  shape: MarkerShape,
  cx: number,
  cy: number,
  r: number,
  props: { fill: string; stroke: string; strokeWidth: number; fillOpacity?: number }
) {
  switch (shape) {
    case "circle":
      return <circle cx={cx} cy={cy} r={r} {...props} />;
    case "square":
      return (
        <rect
          x={cx - r * 0.85}
          y={cy - r * 0.85}
          width={r * 1.7}
          height={r * 1.7}
          rx={0.25}
          {...props}
        />
      );
    case "triangle": {
      const h = r * 1.1;
      const pts = `${cx},${cy - h} ${cx + h},${cy + h * 0.85} ${cx - h},${cy + h * 0.85}`;
      return <polygon points={pts} {...props} />;
    }
    case "diamond": {
      const d = r * 1.18;
      const pts = `${cx},${cy - d} ${cx + d},${cy} ${cx},${cy + d} ${cx - d},${cy}`;
      return <polygon points={pts} {...props} />;
    }
    case "hexagon": {
      const pts = Array.from({ length: 6 }, (_, i) => {
        const angle = (Math.PI / 3) * i - Math.PI / 6;
        return `${cx + r * 1.05 * Math.cos(angle)},${cy + r * 1.05 * Math.sin(angle)}`;
      }).join(" ");
      return <polygon points={pts} {...props} />;
    }
  }
}

export function ClusterScatterMap({
  data,
  method,
  onMethodChange,
}: {
  data: ClusterMapResponse;
  method: "tsne" | "pca";
  onMethodChange: (m: "tsne" | "pca") => void;
}) {
  const [groupedOnly, setGroupedOnly] = useState(false);
  const [selectedClusterId, setSelectedClusterId] = useState<string | null>(null);
  const [hoveredPoint, setHoveredPoint] = useState<ClusterMapPoint | null>(null);
  const [lockedPoint, setLockedPoint] = useState<ClusterMapPoint | null>(null);

  // Assign stable color + shape to every cluster with size >= 2; singletons use muted slate
  const clusterStyleMap = useMemo(() => {
    const map = new Map<string, { color: string; shape: MarkerShape; isGrouped: boolean }>();
    let groupIdx = 0;
    for (const cl of data.clusters) {
      if (cl.size >= 2) {
        map.set(cl.cluster_id, {
          color: CLUSTER_COLORS[groupIdx % CLUSTER_COLORS.length],
          shape: SHAPES[groupIdx % SHAPES.length],
          isGrouped: true,
        });
        groupIdx += 1;
      } else {
        map.set(cl.cluster_id, {
          color: "#64748b",
          shape: "circle",
          isGrouped: false,
        });
      }
    }
    return map;
  }, [data.clusters]);

  const visiblePoints = useMemo(() => {
    if (!groupedOnly) return data.points;
    return data.points.filter((p) => p.cluster_size >= 2);
  }, [data.points, groupedOnly]);

  const visibleClusters = useMemo(() => {
    if (!groupedOnly) return data.clusters;
    return data.clusters.filter((c) => c.size >= 2);
  }, [data.clusters, groupedOnly]);

  const groupedClusters = useMemo(
    () => data.clusters.filter((c) => c.size >= 2),
    [data.clusters]
  );

  const activePoint = hoveredPoint ?? lockedPoint;
  const activeClusterId = selectedClusterId ?? activePoint?.cluster_id ?? null;

  const clusterById = useMemo(() => {
    const m = new Map<string, ClusterMapCluster>();
    for (const c of data.clusters) m.set(c.cluster_id, c);
    return m;
  }, [data.clusters]);

  const groupedCount = groupedClusters.length;
  const singletonCount = data.clusters.length - groupedCount;

  return (
    <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3.5">
        <div>
          <h2 className="font-display text-lg font-semibold text-[#0f1d2c]">
            2D Semantic Request &amp; Cluster Map
          </h2>
          <p className="text-xs text-[#526375]">
            Each dot is an ingested request or question. Grouped requests share a color, shape, and dashed cluster ring.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Projection method"
            className="inline-flex overflow-hidden rounded border border-[#d6dfe8] bg-white text-xs"
          >
            <button
              type="button"
              onClick={() => onMethodChange("tsne")}
              className={`px-3 py-1.5 font-medium transition-colors ${
                method === "tsne" ? "bg-[#1e40af] text-white" : "text-[#334455] hover:bg-[#edf1f6]"
              }`}
            >
              t-SNE (Clustered)
            </button>
            <button
              type="button"
              onClick={() => onMethodChange("pca")}
              className={`px-3 py-1.5 font-medium transition-colors ${
                method === "pca" ? "bg-[#1e40af] text-white" : "text-[#334455] hover:bg-[#edf1f6]"
              }`}
            >
              PCA (Global)
            </button>
          </div>

          <button
            type="button"
            onClick={() => setGroupedOnly((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded border px-3 py-1.5 text-xs font-medium transition-colors ${
              groupedOnly
                ? "border-[#0f766e] bg-[#ecfdf8] text-[#0f766e]"
                : "border-[#d6dfe8] bg-white text-[#334455] hover:bg-[#edf1f6]"
            }`}
          >
            <Filter className="h-3.5 w-3.5" />
            {groupedOnly ? "Showing grouped only" : "Hide singletons"}
          </button>

          {(selectedClusterId || lockedPoint) && (
            <button
              type="button"
              onClick={() => {
                setSelectedClusterId(null);
                setLockedPoint(null);
              }}
              className="inline-flex items-center gap-1 rounded border border-[#d6dfe8] bg-white px-2.5 py-1.5 text-xs text-[#334455] hover:bg-[#edf1f6]"
            >
              <RotateCcw className="h-3 w-3" />
              Clear focus
            </button>
          )}
        </div>
      </div>

      {data.total_points === 0 ? (
        <div className="p-12 text-center">
          <p className="font-display text-base font-semibold text-[#0f1d2c]">
            No ingested requests to plot yet
          </p>
          <p className="mt-1 text-xs text-[#526375]">
            Run a Live Replay or ingest custom questions on{" "}
            <Link href="/replay" className="font-medium text-[#1e40af] hover:underline">
              Live Replay
            </Link>{" "}
            to populate the 2D cluster map.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 divide-y divide-[#d6dfe8] lg:grid-cols-12 lg:divide-x lg:divide-y-0">
          {/* 2D SVG Scatter Canvas */}
          <div className="flex flex-col lg:col-span-8">
            <div className="relative aspect-[16/10] w-full bg-white p-2 sm:p-4">
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="xMidYMid meet"
                className="h-full w-full select-none overflow-visible"
                role="img"
                aria-label="2D scatter graph of semantic requests grouped into clusters"
              >
                {/* Drafting Gridlines */}
                {[20, 40, 60, 80].map((pos) => (
                  <g key={pos}>
                    <line x1={pos} y1={4} x2={pos} y2={96} stroke="#edf1f6" strokeWidth={0.25} />
                    <line x1={4} y1={pos} x2={96} y2={pos} stroke="#edf1f6" strokeWidth={0.25} />
                  </g>
                ))}
                <rect
                  x={4}
                  y={4}
                  width={92}
                  height={92}
                  fill="none"
                  stroke="#d6dfe8"
                  strokeWidth={0.35}
                />

                {/* Cluster Boundary Halos for multi-record clusters */}
                {visibleClusters
                  .filter((cl) => cl.size >= 2)
                  .map((cl) => {
                    const style = clusterStyleMap.get(cl.cluster_id)!;
                    const dimmed = activeClusterId !== null && activeClusterId !== cl.cluster_id;
                    const isFocused = activeClusterId === cl.cluster_id;
                    const ringRadius = Math.min(22, Math.max(3.6, cl.radius));
                    return (
                      <g
                        key={`hull-${cl.cluster_id}`}
                        style={{ opacity: dimmed ? 0.16 : 1 }}
                        className="cursor-pointer transition-opacity"
                        onClick={() =>
                          setSelectedClusterId((cur) =>
                            cur === cl.cluster_id ? null : cl.cluster_id
                          )
                        }
                      >
                        <circle
                          cx={cl.center_x}
                          cy={cl.center_y}
                          r={ringRadius}
                          fill={style.color}
                          fillOpacity={isFocused ? 0.12 : 0.06}
                          stroke={style.color}
                          strokeOpacity={isFocused ? 0.9 : 0.45}
                          strokeWidth={isFocused ? 0.45 : 0.3}
                          strokeDasharray="1.1 0.8"
                        />
                      </g>
                    );
                  })}

                {/* Spokes linking members to cluster center when cluster is active */}
                {activeClusterId &&
                  (() => {
                    const cl = clusterById.get(activeClusterId);
                    const style = clusterStyleMap.get(activeClusterId);
                    if (!cl || !style || cl.size < 2) return null;
                    return visiblePoints
                      .filter((p) => p.cluster_id === activeClusterId)
                      .map((p) => (
                        <line
                          key={`spoke-${p.record_id}`}
                          x1={cl.center_x}
                          y1={cl.center_y}
                          x2={p.x}
                          y2={p.y}
                          stroke={style.color}
                          strokeOpacity={0.35}
                          strokeWidth={0.28}
                        />
                      ));
                  })()}

                {/* Individual Request / Question Dots */}
                {visiblePoints.map((pt) => {
                  const style = clusterStyleMap.get(pt.cluster_id) ?? {
                    color: "#64748b",
                    shape: "circle" as MarkerShape,
                    isGrouped: false,
                  };
                  const isDimmed = activeClusterId !== null && activeClusterId !== pt.cluster_id;
                  const isHighlighted = activePoint?.record_id === pt.record_id;
                  const radius = isHighlighted ? 1.85 : style.isGrouped ? 1.35 : 0.95;

                  return (
                    <g
                      key={pt.record_id}
                      className="cursor-pointer transition-opacity"
                      style={{ opacity: isDimmed ? 0.18 : 1 }}
                      onMouseEnter={() => setHoveredPoint(pt)}
                      onMouseLeave={() => setHoveredPoint(null)}
                      onClick={() => {
                        setLockedPoint(pt);
                        setSelectedClusterId(pt.cluster_id);
                      }}
                    >
                      {renderShape(style.shape, pt.x, pt.y, radius, {
                        fill: style.isGrouped ? style.color : "#ffffff",
                        fillOpacity: style.isGrouped ? 0.9 : 1,
                        stroke: isHighlighted ? "#0f1d2c" : style.color,
                        strokeWidth: isHighlighted ? 0.55 : style.isGrouped ? 0.3 : 0.35,
                      })}
                      {pt.is_medoid && style.isGrouped && (
                        <circle
                          cx={pt.x}
                          cy={pt.y}
                          r={radius + 0.65}
                          fill="none"
                          stroke="#0f1d2c"
                          strokeWidth={0.25}
                        />
                      )}
                    </g>
                  );
                })}

                {/* Axis caption cues */}
                <text x={5} y={98.8} fontSize={2.3} fill="#526375">
                  {method === "tsne" ? "Semantic neighborhood (t-SNE 1)" : "Principal component 1"}
                </text>
                <text x={95} y={98.8} fontSize={2.3} fill="#526375" textAnchor="end">
                  {visiblePoints.length} dots / {groupedCount} multi-item clusters / {singletonCount} singletons
                </text>
              </svg>
            </div>

            {/* Selected / Hovered Dot Readout Bar */}
            <div className="border-t border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3 text-xs">
              {activePoint ? (
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-[#526375]">{activePoint.record_id}</span>
                      <span className="rounded border border-[#d6dfe8] bg-white px-2 py-0.5 font-mono text-[11px] text-[#0f1d2c]">
                        {activePoint.assignment_method ?? "unknown"}
                      </span>
                      {activePoint.similarity_score !== null && (
                        <span className="font-mono text-[11px] text-[#1e40af]">
                          cos={activePoint.similarity_score.toFixed(3)}
                        </span>
                      )}
                      {activePoint.is_medoid && (
                        <span className="rounded border border-[#0f766e]/30 bg-[#ecfdf8] px-1.5 py-0.5 text-[10px] font-medium text-[#0f766e]">
                          Cluster anchor
                        </span>
                      )}
                    </div>
                    <p className="truncate font-medium text-[#0f1d2c]">{activePoint.title}</p>
                    <p className="truncate text-[#526375]">
                      Cluster: {activePoint.cluster_label || activePoint.cluster_id} ({activePoint.cluster_size}{" "}
                      {activePoint.cluster_size === 1 ? "request" : "requests"})
                    </p>
                  </div>
                  <Link
                    href={`/clusters/${encodeURIComponent(activePoint.cluster_id)}`}
                    className="inline-flex shrink-0 items-center gap-1 rounded border border-[#1e40af]/40 bg-white px-3 py-1.5 font-medium text-[#1e40af] hover:bg-[#eff4ff]"
                  >
                    Open cluster
                    <ExternalLink className="h-3 w-3" />
                  </Link>
                </div>
              ) : (
                <p className="text-[#526375]">
                  Hover or click any dot on the map to inspect the request text, its assigned cluster, and similarity score.
                </p>
              )}
            </div>
          </div>

          {/* Interactive Cluster Legend Sidebar */}
          <aside className="flex flex-col lg:col-span-4">
            <div className="border-b border-[#d6dfe8] bg-[#f4f6f9] px-4 py-2.5 text-xs font-medium text-[#334455]">
              Discovered Clusters ({visibleClusters.length})
            </div>
            <div className="max-h-[460px] divide-y divide-[#edf1f6] overflow-y-auto">
              {visibleClusters.map((cl) => {
                const style = clusterStyleMap.get(cl.cluster_id) ?? {
                  color: "#64748b",
                  shape: "circle" as MarkerShape,
                  isGrouped: false,
                };
                const isSelected = selectedClusterId === cl.cluster_id;
                return (
                  <div
                    key={cl.cluster_id}
                    className={`flex items-center justify-between gap-2 px-4 py-2.5 text-xs transition-colors ${
                      isSelected ? "bg-[#eff4ff]" : "hover:bg-[#f9fbfd]"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedClusterId((cur) =>
                          cur === cl.cluster_id ? null : cl.cluster_id
                        )
                      }
                      className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
                    >
                      <svg viewBox="0 0 12 12" className="h-3.5 w-3.5 shrink-0" aria-hidden="true">
                        {renderShape(style.shape, 6, 6, 4.2, {
                          fill: style.isGrouped ? style.color : "#ffffff",
                          stroke: style.color,
                          strokeWidth: 1.4,
                        })}
                      </svg>
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-medium text-[#0f1d2c]">
                          {cl.label || cl.cluster_id}
                        </p>
                        <p className="font-mono text-[11px] text-[#526375]">
                          {cl.size} {cl.size === 1 ? "dot" : "dots"} · {(cl.confidence * 100).toFixed(0)}% conf
                        </p>
                      </div>
                    </button>
                    <Link
                      href={`/clusters/${encodeURIComponent(cl.cluster_id)}`}
                      aria-label={`Inspect cluster ${cl.cluster_id}`}
                      className="shrink-0 rounded p-1 text-[#526375] hover:bg-[#edf1f6] hover:text-[#1e40af]"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                    </Link>
                  </div>
                );
              })}
            </div>
          </aside>
        </div>
      )}
    </section>
  );
}
