# Pi insights extension (scaffold)

Minimal Pi extension scaffold for figtree-insight.

## What it does (target behavior)

- Retrieves top-k insight IDs for a task (from local store/API)
- Attaches `insight_ids` / `insight_mode` to model requests in treatment mode
- Logs per-turn trajectory records (tokens, wall time, compile/test outcomes)
- Marks pivotal turns and exports successful multi-turn trajectories for
  shortcut distillation

## Status

Scaffold only: core types/helpers are stubbed in `src/index.ts`. It is **not
wired** to the live insight API yet (the live control plane is
`/insights/{capabilities,register,apply,clear,logprob}`; see the top-level
`ARCHITECTURE.md`). The working harness today is the Python `bench/` package.
Wire this to the pinned Pi extension API version before use.

Note the live API `apply`s a boundary server-wide; per-request `insight_ids`
fields are bookkeeping only (see `ARCHITECTURE.md` for the operational caveat).

## Config

- `endpoint` — llama-server-insights endpoint
- `storePath` — local insight store
- `mode` — `baseline | treatment | learn`
- `topK` — number of insights to attach
- `maxTurns` — max solve/repair turns
