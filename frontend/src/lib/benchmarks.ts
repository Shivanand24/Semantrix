export interface BenchmarkPoint {
  stage: string;
  precision: number;
  recall: number;
  f1: number;
  hardNegFpr: number;
  oppIntentFpr: number;
  llmEscalationPct: number;
}

// Verified metrics from eval/phase2_results.json and eval/phase3_results.json on eval_set_v1.json (300 pairs)
export const HELD_OUT_BENCHMARKS: BenchmarkPoint[] = [
  {
    stage: "TF-IDF (1-2gram)",
    precision: 54.6,
    recall: 84.2,
    f1: 66.2,
    hardNegFpr: 87.8,
    oppIntentFpr: 79.3,
    llmEscalationPct: 0,
  },
  {
    stage: "bge-small-en-v1.5",
    precision: 61.0,
    recall: 85.8,
    f1: 71.3,
    hardNegFpr: 72.2,
    oppIntentFpr: 51.7,
    llmEscalationPct: 0,
  },
  {
    stage: "all-MiniLM (Flat)",
    precision: 71.2,
    recall: 74.2,
    f1: 72.7,
    hardNegFpr: 40.0,
    oppIntentFpr: 27.6,
    llmEscalationPct: 0,
  },
  {
    stage: "Incremental (P3)",
    precision: 67.7,
    recall: 55.8,
    f1: 61.2,
    hardNegFpr: 34.4,
    oppIntentFpr: 27.6,
    llmEscalationPct: 13.8,
  },
];
