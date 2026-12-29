# Pi insights extension (scaffold)

Minimal Pi extension scaffold for figtree-insight.

## What it does
- Retrieves top-k insight IDs for a task (from local store/API)
- Attaches `insight_ids` / `insight_mode` to model requests in treatment mode
- Logs per-turn trajectory records (tokens, wall time, compile/test outcomes)
- Marks pivotal turns and exports successful multi-turn trajectories for shortcut distillation

## Status
Scaffold: core types/helpers implemented in `src/index.ts`. Wire to the pinned Pi extension API version before use.

## Config
- `endpoint` — llama-server-insights endpoint
- `storePath` — local insight store
- `mode` — `baseline | treatment | learn`
- `topK` — number of insights to attach
- `maxTurns` — max solve/repair turns
