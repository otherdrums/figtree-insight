/**
 * figtree-insight Pi extension (scaffold)
 *
 * Responsibilities:
 * - retrieve top-k insights for a task from the local insight store/API
 * - attach insight_ids to model requests (treatment mode)
 * - record per-turn trajectories (tokens, wall time, compile/test outcomes)
 * - export successful multi-turn trajectories for shortcut distillation
 *
 * This is a minimal integration scaffold; wire into Pi's extension API
 * as documented by the pinned Pi version.
 */

export type InsightMode = "baseline" | "treatment" | "learn";

export interface InsightConfig {
  endpoint: string;      // llama-server-insights endpoint
  storePath: string;     // local insight store path
  mode: InsightMode;
  topK: number;
  maxTurns: number;
}

export interface TurnLog {
  turnIdx: number;
  loopIdx: number;
  promptRef?: string;
  responseText: string;
  toolResults: unknown[];
  insightIds: string[];
  tokenIn: number;
  tokenOut: number;
  wallMs: number;
  compileOk?: boolean;
  testsPassed?: number;
  testsTotal?: number;
  pivotal: boolean;
  successAfterTurn: boolean;
}

export interface Trajectory {
  trajectoryId: string;
  taskId: string;
  runId: string;
  mode: InsightMode;
  startedAt: string;
  endedAt?: string;
  turns: TurnLog[];
  success: boolean;
  failureMode?: string;
}

export async function retrieveInsights(_taskPrompt: string, _cfg: InsightConfig): Promise<string[]> {
  // v1: read top-k from local store via a small CLI/API bridge.
  // v2: semantic retrieval by task embedding + tags + utility.
  return [];
}

export function attachInsightsToRequest(request: Record<string, unknown>, insightIds: string[], mode: InsightMode): Record<string, unknown> {
  if (mode !== "treatment" || insightIds.length === 0) return request;
  return { ...request, insight_ids: insightIds, insight_mode: "suffix_replay" };
}

export function markPivotalTurn(turns: TurnLog[]): TurnLog[] {
  // mark first successful turn as pivotal when success happened after turn 0
  const firstSuccess = turns.findIndex(t => t.successAfterTurn);
  return turns.map((t, i) => ({ ...t, pivotal: firstSuccess > 0 && i === firstSuccess }));
}

export function summarizeTrajectory(t: Trajectory) {
  const tokensIn = t.turns.reduce((a, b) => a + b.tokenIn, 0);
  const tokensOut = t.turns.reduce((a, b) => a + b.tokenOut, 0);
  const wallMs = t.turns.reduce((a, b) => a + b.wallMs, 0);
  return {
    taskId: t.taskId,
    runId: t.runId,
    mode: t.mode,
    success: t.success,
    turns: t.turns.length,
    tokensIn,
    tokensOut,
    tokensTotal: tokensIn + tokensOut,
    wallMs,
    insightIds: [...new Set(t.turns.flatMap(x => x.insightIds))],
  };
}

// Pi extension entrypoint shape will depend on pinned Pi version.
// Exported helpers above are the stable core used by tests/harness.
export default {
  name: "figtree-insights",
  version: "0.1.0",
  retrieveInsights,
  attachInsightsToRequest,
  markPivotalTurn,
  summarizeTrajectory,
};
