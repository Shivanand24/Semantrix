"use client";

import { ExternalLink, Filter, RotateCcw } from "lucide-react";
import Link from "next/link";
import { useMemo, useState } from "react";

import type { ClusterMapCluster, ClusterMapPoint, ClusterMapResponse } from "@/lib/api";

// Simple, clean scatter colors matching the reference plot style
const CLUSTER_COLORS = [
  "#e8483c", // coral red
  "#2aa15c", // emerald green
  "#f5b800", // amber gold
  "#3b82f6", // sky blue
  "#8b5cf6", // violet
  "#0d9488", // teal
  "#ea580c", // orange
  "#db2777", // rose
  "#4f46e5", // indigo
  "#65a30d", // lime
];

const UNLABELED_DOT_COLOR = "#4a8df7";
const SINGLETON_DOT_COLOR = "#94a3b8";

function hashString(input: string): number {
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function seededUnit(seed: number): number {
  let t = (seed + 0x6d2b79f5) >>> 0;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function PlotGridFrame({ yAxisLabel }: { yAxisLabel?: string }) {
  const ticks = [1, 2, 3, 4, 5, 6, 7, 8];
  const plotLeft = 10;
  const plotTop = 6;
  const plotSize = 84; // 10..94 in X, 6..90 in Y

  return (
    <g aria-hidden="true">
      {/* Subtle seaborn/matplotlib style plot background */}
      <rect x={plotLeft} y={plotTop} width={plotSize} height={plotSize} fill="#f1f3f6" />

      {/* Crisp white gridlines + numeric axis ticks */}
      {ticks.map((t, idx) => {
        const posX = plotLeft + ((idx + 0.5) / ticks.length) * plotSize;
        const posY = plotTop + plotSize - ((idx + 0.5) / ticks.length) * plotSize;
        return (
          <g key={t}>
            <line x1={posX} y1={plotTop} x2={posX} y2={plotTop + plotSize} stroke="#ffffff" strokeWidth={0.45} />
            <line x1={plotLeft} y1={posY} x2={plotLeft + plotSize} y2={posY} stroke="#ffffff" strokeWidth={0.45} />

            {/* Tick marks */}
            <line
              x1={posX}
              y1={plotTop + plotSize}
              x2={posX}
              y2={plotTop + plotSize + 1.2}
              stroke="#334155"
              strokeWidth={0.35}
            />
            <text
              x={posX}
              y={plotTop + plotSize + 3.8}
              fontSize={2.4}
              fill="#334155"
              textAnchor="middle"
            >
              {t}
            </text>

            <line
              x1={plotLeft - 1.2}
              y1={posY}
              x2={plotLeft}
              y2={posY}
              stroke="#334155"
              strokeWidth={0.35}
            />
            <text
              x={plotLeft - 2.2}
              y={posY + 0.8}
              fontSize={2.4}
              fill="#334155"
              textAnchor="end"
            >
              {t}
            </text>
          </g>
        );
      })}

      {/* Outer box border */}
      <rect
        x={plotLeft}
        y={plotTop}
        width={plotSize}
        height={plotSize}
        fill="none"
        stroke="#334155"
        strokeWidth={0.45}
      />

      {yAxisLabel && (
        <text
          x={2.8}
          y={plotTop + plotSize / 2}
          fontSize={2.45}
          fill="#1e293b"
          textAnchor="middle"
          transform={`rotate(-90 2.8 ${plotTop + plotSize / 2})`}
        >
          {yAxisLabel}
        </text>
      )}
    </g>
  );
}

interface PositionedPoint extends ClusterMapPoint {
  beforeX: number;
  beforeY: number;
  afterX: number;
  afterY: number;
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
  const [hoveredPoint, setHoveredPoint] = useState<PositionedPoint | null>(null);
  const [lockedPointId, setLockedPointId] = useState<string | null>(null);

  // Simple color per multi-record cluster; singletons share muted gray
  const clusterColorMap = useMemo(() => {
    const map = new Map<string, { color: string; isGrouped: boolean }>();
    let groupIdx = 0;
    for (const cl of data.clusters) {
      if (cl.size >= 2) {
        map.set(cl.cluster_id, {
          color: CLUSTER_COLORS[groupIdx % CLUSTER_COLORS.length],
          isGrouped: true,
        });
        groupIdx += 1;
      } else {
        map.set(cl.cluster_id, {
          color: SINGLETON_DOT_COLOR,
          isGrouped: false,
        });
      }
    }
    return map;
  }, [data.clusters]);

  // Compute mixed "Unlabeled data" dots on the left and well-spaced grouped cluster dots on the right
  const { positionedPoints, visibleClusters } = useMemo(() => {
    const filteredClusters = groupedOnly
      ? data.clusters.filter((c) => c.size >= 2)
      : data.clusters;

    const multiClusters = filteredClusters.filter((c) => c.size >= 2);
    const singleClusters = filteredClusters.filter((c) => c.size < 2);

    // Order multi-clusters roughly by their real 2D projection, then space centers cleanly apart
    const orderedMulti = [...multiClusters].sort((a, b) =>
      Math.abs(a.center_y - b.center_y) > 12 ? a.center_y - b.center_y : a.center_x - b.center_x
    );

    const clusterCenters = new Map<string, { cx: number; cy: number; spread: number }>();

    const cols = Math.max(1, Math.ceil(Math.sqrt(Math.max(1, orderedMulti.length))));
    const rows = Math.max(1, Math.ceil(orderedMulti.length / cols));

    const xMin = 20;
    const xMax = singleClusters.length > 0 ? 70 : 84;
    const yMin = 16;
    const yMax = 80;

    orderedMulti.forEach((cl, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const cellW = cols > 1 ? (xMax - xMin) / (cols - 1) : 0;
      const cellH = rows > 1 ? (yMax - yMin) / (rows - 1) : 0;

      const baseX = cols === 1 ? (xMin + xMax) / 2 : xMin + col * cellW;
      const baseY = rows === 1 ? (yMin + yMax) / 2 : yMin + row * cellH;
      const h = hashString(cl.cluster_id);
      const jitterX = cellW > 0 ? (seededUnit(h) - 0.5) * Math.min(4, cellW * 0.18) : 0;
      const jitterY = cellH > 0 ? (seededUnit(h + 13) - 0.5) * Math.min(4, cellH * 0.18) : 0;

      // Keep tight dot cloud radius so clear open space separates neighboring clusters
      const maxAllowableSpread = Math.min(
        cellW > 0 ? cellW * 0.24 : 8,
        cellH > 0 ? cellH * 0.24 : 8,
        6.2
      );
      const spread = Math.max(2.6, Math.min(maxAllowableSpread, 2.2 + Math.sqrt(cl.size) * 0.95));

      clusterCenters.set(cl.cluster_id, {
        cx: Math.max(16, Math.min(86, baseX + jitterX)),
        cy: Math.max(13, Math.min(83, baseY + jitterY)),
        spread,
      });
    });

    // Place singletons cleanly spaced along the right column when visible
    singleClusters.forEach((cl, idx) => {
      const h = hashString(cl.cluster_id);
      const colX = multiClusters.length > 0 ? 80 + (seededUnit(h) - 0.5) * 8 : 20 + seededUnit(h) * 64;
      const rowY =
        13 + ((idx + 0.5) / Math.max(1, singleClusters.length)) * 70 + (seededUnit(h + 5) - 0.5) * 2.5;
      clusterCenters.set(cl.cluster_id, {
        cx: Math.max(15, Math.min(89, colX)),
        cy: Math.max(11, Math.min(85, rowY)),
        spread: 0,
      });
    });

    const membersByCluster = new Map<string, ClusterMapPoint[]>();
    for (const pt of data.points) {
      if (groupedOnly && pt.cluster_size < 2) continue;
      const list = membersByCluster.get(pt.cluster_id) ?? [];
      list.push(pt);
      membersByCluster.set(pt.cluster_id, list);
    }

    const out: PositionedPoint[] = [];
    for (const [cid, members] of membersByCluster.entries()) {
      const center = clusterCenters.get(cid);
      if (!center) continue;

      members.forEach((pt, memberIdx) => {
        const h = hashString(pt.record_id);
        // Before clustering: mixed evenly across the plot area
        const beforeX = 14 + seededUnit(h ^ 0x9e3779b9) * 76;
        const beforeY = 10 + seededUnit(h ^ 0x85ebca6b) * 76;

        // After clustering: clustered together in one tight dot cloud with open space between clusters
        let afterX = center.cx;
        let afterY = center.cy;
        if (members.length > 1) {
          const angle = (2 * Math.PI * memberIdx) / members.length + seededUnit(h) * 0.5;
          const dist = center.spread * (0.35 + 0.55 * seededUnit(h + 29));
          afterX = center.cx + Math.cos(angle) * dist;
          afterY = center.cy + Math.sin(angle) * dist;
        }

        out.push({
          ...pt,
          beforeX,
          beforeY,
          afterX,
          afterY,
        });
      });
    }

    return {
      positionedPoints: out,
      visibleClusters: filteredClusters,
    };
  }, [data.clusters, data.points, groupedOnly]);

  const lockedPoint = useMemo(
    () => positionedPoints.find((p) => p.record_id === lockedPointId) ?? null,
    [positionedPoints, lockedPointId]
  );

  const activePoint = hoveredPoint ?? lockedPoint;
  const activeClusterId = selectedClusterId ?? activePoint?.cluster_id ?? null;

  return (
    <section className="overflow-hidden rounded border border-[#d6dfe8] bg-white">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#d6dfe8] bg-[#f4f6f9] px-5 py-3.5">
        <div>
          <h2 className="font-display text-lg font-semibold text-[#0f1d2c]">
            Unlabeled Data vs. Clustered Data
          </h2>
          <p className="text-xs text-[#526375]">
            Simple dot plot comparing raw incoming requests (left) against clustered groups separated with open space (right).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Embedding layout order"
            className="inline-flex overflow-hidden rounded border border-[#d6dfe8] bg-white text-xs"
          >
            <button
              type="button"
              onClick={() => onMethodChange("tsne")}
              className={`px-3 py-1.5 font-medium transition-colors ${
                method === "tsne" ? "bg-[#1e40af] text-white" : "text-[#334455] hover:bg-[#edf1f6]"
              }`}
            >
              t-SNE order
            </button>
            <button
              type="button"
              onClick={() => onMethodChange("pca")}
              className={`px-3 py-1.5 font-medium transition-colors ${
                method === "pca" ? "bg-[#1e40af] text-white" : "text-[#334455] hover:bg-[#edf1f6]"
              }`}
            >
              PCA order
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
            {groupedOnly ? "Grouped clusters only" : "Hide singletons"}
          </button>

          {(selectedClusterId || lockedPointId) && (
            <button
              type="button"
              onClick={() => {
                setSelectedClusterId(null);
                setLockedPointId(null);
              }}
              className="inline-flex items-center gap-1 rounded border border-[#d6dfe8] bg-white px-2.5 py-1.5 text-xs text-[#334455] hover:bg-[#edf1f6]"
            >
              <RotateCcw className="h-3 w-3" />
              Clear selection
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
            to populate the scatter plots.
          </p>
        </div>
      ) : (
        <div className="divide-y divide-[#d6dfe8]">
          {/* Dual Matplotlib-Style Dot Plots */}
          <div className="p-4 sm:p-6">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {/* LEFT: Unlabeled data (mixed single-color dots) */}
              <div className="flex flex-col items-center">
                <h3 className="mb-1.5 text-sm font-medium text-[#0f1d2c]">Unlabeled data</h3>
                <div className="aspect-square w-full max-w-[460px]">
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="xMidYMid meet"
                    className="h-full w-full select-none"
                    role="img"
                    aria-label="Unlabeled data scatter plot before clustering"
                  >
                    <PlotGridFrame yAxisLabel="Axis 2: Raw Spread (Y)" />

                    {positionedPoints.map((pt) => {
                      const isActive = activePoint?.record_id === pt.record_id;
                      const isSameCluster =
                        activeClusterId !== null && pt.cluster_id === activeClusterId;
                      const dimmed = activeClusterId !== null && !isSameCluster;

                      return (
                        <circle
                          key={`before-${pt.record_id}`}
                          cx={pt.beforeX}
                          cy={pt.beforeY}
                          r={isActive ? 1.8 : 1.15}
                          fill={UNLABELED_DOT_COLOR}
                          fillOpacity={dimmed ? 0.2 : 0.92}
                          stroke={isActive ? "#0f1d2c" : "none"}
                          strokeWidth={isActive ? 0.45 : 0}
                          className="cursor-pointer transition-opacity"
                          onMouseEnter={() => setHoveredPoint(pt)}
                          onMouseLeave={() => setHoveredPoint(null)}
                          onClick={() => {
                            setLockedPointId(pt.record_id);
                            setSelectedClusterId(pt.cluster_id);
                          }}
                        />
                      );
                    })}
                  </svg>
                </div>
                <p className="mt-1 text-center text-xs text-[#334155]">
                  Axis 1: Raw Arrival Spread (X)
                </p>
              </div>

              {/* RIGHT: Clustered data (simple colored dots grouped into separated clusters) */}
              <div className="flex flex-col items-center">
                <h3 className="mb-1.5 text-sm font-medium text-[#0f1d2c]">Clustered data</h3>
                <div className="aspect-square w-full max-w-[460px]">
                  <svg
                    viewBox="0 0 100 100"
                    preserveAspectRatio="xMidYMid meet"
                    className="h-full w-full select-none"
                    role="img"
                    aria-label="Clustered data scatter plot with separated groups of simple dots"
                  >
                    <PlotGridFrame yAxisLabel="Axis 2: Semantic Space (Y)" />

                    {positionedPoints.map((pt) => {
                      const style = clusterColorMap.get(pt.cluster_id) ?? {
                        color: SINGLETON_DOT_COLOR,
                        isGrouped: false,
                      };
                      const isActive = activePoint?.record_id === pt.record_id;
                      const dimmed =
                        activeClusterId !== null && activeClusterId !== pt.cluster_id;

                      return (
                        <circle
                          key={`after-${pt.record_id}`}
                          cx={pt.afterX}
                          cy={pt.afterY}
                          r={isActive ? 1.85 : style.isGrouped ? 1.2 : 1.0}
                          fill={style.color}
                          fillOpacity={dimmed ? 0.18 : 0.95}
                          stroke={isActive ? "#0f1d2c" : "none"}
                          strokeWidth={isActive ? 0.45 : 0}
                          className="cursor-pointer transition-opacity"
                          onMouseEnter={() => setHoveredPoint(pt)}
                          onMouseLeave={() => setHoveredPoint(null)}
                          onClick={() => {
                            setLockedPointId(pt.record_id);
                            setSelectedClusterId(pt.cluster_id);
                          }}
                        />
                      );
                    })}
                  </svg>
                </div>
                <p className="mt-1 text-center text-xs text-[#334155]">
                  Axis 1: Semantic Space (X — {method === "tsne" ? "t-SNE" : "PCA"})
                </p>
              </div>
            </div>

            {/* Axis 1 & Axis 2 Explanation Guide */}
            <div className="mt-5 grid grid-cols-1 gap-3 rounded border border-[#d6dfe8] bg-[#f4f6f9] p-4 text-xs md:grid-cols-2">
              <div className="space-y-1">
                <p className="font-semibold text-[#0f1d2c]">
                  Unlabeled Data — Axis 1 &amp; Axis 2
                </p>
                <p className="leading-relaxed text-[#334455]">
                  <strong>Axis 1 (X)</strong> and <strong>Axis 2 (Y)</strong> denote an arbitrary, unorganized 2D spread (scale 1–8) of incoming requests before clustering. Dots of similar meaning sit mixed together with no topic separation.
                </p>
              </div>
              <div className="space-y-1">
                <p className="font-semibold text-[#0f1d2c]">
                  Clustered Data — Axis 1 &amp; Axis 2
                </p>
                <p className="leading-relaxed text-[#334455]">
                  <strong>Axis 1 (X)</strong> and <strong>Axis 2 (Y)</strong> denote the two compressed semantic dimensions (from 384-d embeddings via {method === "tsne" ? "t-SNE" : "PCA"} ordering, spaced by cluster). Distance along either axis separates distinct topics while pulling matching requests into one colored cluster.
                </p>
              </div>
            </div>
          </div>

          {/* Selected / Hovered Dot Readout */}
          <div className="bg-[#f4f6f9] px-5 py-3 text-xs">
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
                  </div>
                  <p className="truncate font-medium text-[#0f1d2c]">{activePoint.title}</p>
                  <p className="truncate text-[#526375]">
                    Cluster: {activePoint.cluster_label || activePoint.cluster_id} ({activePoint.cluster_size}{" "}
                    {activePoint.cluster_size === 1 ? "dot" : "dots"})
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
                Hover or click any dot on either graph to trace its request text and see how it moved from Unlabeled data into Clustered data.
              </p>
            )}
          </div>

          {/* Simple Dot Cluster Key */}
          <div className="p-5">
            <p className="mb-3 text-xs font-medium text-[#334455]">
              Clusters ({visibleClusters.length}) — click to highlight its dots in both plots
            </p>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {visibleClusters.map((cl: ClusterMapCluster) => {
                const style = clusterColorMap.get(cl.cluster_id) ?? {
                  color: SINGLETON_DOT_COLOR,
                  isGrouped: false,
                };
                const isSelected = selectedClusterId === cl.cluster_id;
                return (
                  <div
                    key={cl.cluster_id}
                    className={`flex items-center justify-between gap-2 rounded border px-3 py-2 text-xs transition-colors ${
                      isSelected
                        ? "border-[#1e40af] bg-[#eff4ff]"
                        : "border-[#d6dfe8] bg-white hover:bg-[#f9fbfd]"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedClusterId((cur) =>
                          cur === cl.cluster_id ? null : cl.cluster_id
                        )
                      }
                      className="flex min-w-0 flex-1 items-center gap-2 text-left"
                    >
                      <span
                        aria-hidden="true"
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: style.color }}
                      />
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
          </div>
        </div>
      )}
    </section>
  );
}
