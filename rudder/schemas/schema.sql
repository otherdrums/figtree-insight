PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS insights (
  insight_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'boundary',        -- boundary|shortcut|kv_prefix
  model_id TEXT NOT NULL,
  layer INTEGER NOT NULL,
  dim INTEGER NOT NULL,
  tensor_path TEXT NOT NULL,
  norm REAL,
  source TEXT NOT NULL,                         -- train|distill|manual|import
  status TEXT NOT NULL DEFAULT 'active',        -- active|candidate|rejected|retired
  tags_json TEXT NOT NULL DEFAULT '[]',
  meta_json TEXT NOT NULL DEFAULT '{}',
  utility_score REAL NOT NULL DEFAULT 0.0,
  use_count INTEGER NOT NULL DEFAULT 0,
  success_count INTEGER NOT NULL DEFAULT 0,
  failure_count INTEGER NOT NULL DEFAULT 0,
  mean_steps_saved REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS trajectories (
  trajectory_id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  mode TEXT NOT NULL,                           -- baseline|treatment|distill
  model_id TEXT NOT NULL,
  started_at TEXT NOT NULL,
  ended_at TEXT NOT NULL,
  success INTEGER NOT NULL,
  turns_to_solution INTEGER,
  loops_to_solution INTEGER,
  model_calls INTEGER NOT NULL,
  tokens_in_total INTEGER NOT NULL,
  tokens_out_total INTEGER NOT NULL,
  wall_ms_total INTEGER NOT NULL,
  compile_ok INTEGER,
  tests_passed INTEGER,
  tests_total INTEGER,
  failure_mode TEXT,
  insight_ids_json TEXT NOT NULL DEFAULT '[]',
  meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS turns (
  turn_id TEXT PRIMARY KEY,
  trajectory_id TEXT NOT NULL REFERENCES trajectories(trajectory_id) ON DELETE CASCADE,
  turn_idx INTEGER NOT NULL,
  loop_idx INTEGER NOT NULL,
  prompt_ref TEXT,
  response_text TEXT,
  tool_results_json TEXT NOT NULL DEFAULT '[]',
  insight_ids_json TEXT NOT NULL DEFAULT '[]',
  residual_snapshot_ref TEXT,
  token_in INTEGER NOT NULL DEFAULT 0,
  token_out INTEGER NOT NULL DEFAULT 0,
  wall_ms INTEGER NOT NULL DEFAULT 0,
  compile_ok INTEGER,
  tests_passed INTEGER,
  tests_total INTEGER,
  pivotal INTEGER NOT NULL DEFAULT 0,
  success_after_turn INTEGER NOT NULL DEFAULT 0,
  meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_turns_traj ON turns(trajectory_id, turn_idx);

CREATE TABLE IF NOT EXISTS edges (
  edge_id TEXT PRIMARY KEY,
  src_id TEXT NOT NULL,
  dst_id TEXT NOT NULL,
  edge_type TEXT NOT NULL,                      -- shortcut_for|derived_from|supports_task|near_duplicate_of|promoted_from
  weight REAL NOT NULL DEFAULT 1.0,
  meta_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id, edge_type);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id, edge_type);

CREATE TABLE IF NOT EXISTS metrics (
  metric_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  task_id TEXT,
  mode TEXT NOT NULL,
  name TEXT NOT NULL,
  value REAL NOT NULL,
  unit TEXT,
  meta_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id, name);

CREATE TABLE IF NOT EXISTS failures (
  failure_id TEXT PRIMARY KEY,                  -- crc32 of task_id|response_text
  task_id TEXT NOT NULL,
  response_text TEXT NOT NULL,
  failure_mode TEXT,
  source TEXT NOT NULL DEFAULT 'baseline',      -- baseline|treatment|distill|pool
  site_id TEXT NOT NULL DEFAULT 'local',
  seed INTEGER,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_failures_task ON failures(task_id);
