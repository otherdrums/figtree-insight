# Architecture

## Overview

```
                 (training/control host)                                      (inference server / Radeon VII)
┌──────────────────────────────────────────────────────┐      ┌──────────────────────────────────────┐
│  Pi (pi.dev) + insights extension                    │      │  llama-server-insights (base fork + patch)│
│    - retrieves top-k insight ids                     │ HTTP │    - frozen Qwen GGUF (no weight updates)        │
│    - attaches insight_ids to requests                │─────>│    - /v1/chat/completions (+insights) │
│    - logs turns/loops/tokens/time                    │      │    - /insights/register               │
│    - exports trajectories on success                 │      │    - /insights/logprob (teacher-forced)│
│                                                      │      │    - /insights/loss (scalar NLL)      │
│  Bench runner (bench/)                               │      │    - /insights/capabilities           │
│    - compile+test C tasks                            │      │    - injection at crystal layer       │
│    - emits JSONL/JSON/MD/CSV stats                   │      └──────────────────────────────────────┘
│                                                      │                      ^
│  Insight store (SQLite + tensors)                   │                      | no weight updates
│    - insights, trajectories, turns, edges, metrics   │                      |
│    - dedupe / utility / shortcut_for promotion       │                      |
│                                                      │                      |
│  JEPA trainer (insight/trainer.py)                   │  HTTP /insights/loss |
│    - context encoder + boundary head                 │──────────────────────┘
│    - through-model NLL (primary)                     │  (low-bandwidth scalar loss/logp)
│    - shortcut distillation objective                 │
│    - checkpoint/resume (training/control host only)                 │
└──────────────────────────────────────────────────────┘
```

## Components

### 1) Frozen inference server
- Base: `sixvolts/llamacpp-gfx906-furnace` @ `6546e4a` (`gfx906-perf`), built for Radeon VII.
- Our overlay adds a small insight subsystem (separate patch, separate binary name).
- **No model weight mutation.** Model file hash recorded in run manifest.

#### API contract (overlay)

`GET /insights/capabilities`
```json
{"model_id":"...","n_embd":2048,"n_layers":<N>,"crystal_layer_default":<int>,"supports":["register","logprob","loss","inject"],"furnace_commit":"6546e4a","patch_hash":"..."}
```

`POST /insights/register`
```json
{"insight_id":"ins_...","layer":<int>,"dtype":"f32","vector_b64":"...","norm":<float>,"meta":{...}}
```
Response: `{"ok":true,"insight_id":"...","dim":2048}`

`POST /insights/logprob` (teacher-forced; low bandwidth)
```json
{"prompt":"...","continuation":"...","insight_ids":["ins_..."],"layer":null}
```
Response: `{"logprob":-12.34,"n_tokens":42,"tokens":[...optional...],"baseline_logprob":-14.0}`

`POST /insights/loss` (training convenience)
```json
{"prompt":"...","gold_continuation":"...","insight_ids":["ins_..."],"objective":"nll"}
```
Response: `{"loss":3.21,"logprob":-12.34,"n_tokens":42}`

Chat/completion extension (backward compatible):
```json
{"messages":[...],"insight_ids":["ins_..."],"insight_mode":"suffix_replay"}
```
When `insight_ids` empty/missing or `insight_mode="off"`, behavior is identical to baseline.

### 2) Injection mechanism (design)
- **Mode:** suffix replay at crystal layer (mathdb-evidenced mode). A registered boundary vector is prepended as a residual row at layer `L = crystal_layer` (default ~60% depth). Prompt positions/masks are shifted accordingly; RoPE/position IDs handled as in mathdb replay.
- **Zero boundary:** produces baseline-equivalent output (within fp tolerance) — required test.
- **Multi-row (future):** allow N boundary rows (per-sentence/distilled multi-step) when single-row capacity is insufficient.
- **K/V prefix control mode:** optional exact replay control for measurement (not the learned-insight path).

### 3) Insight store (training/control host)
- `insights.sqlite` + `tensors/<insight_id>.npy`.
- Tables: `insights`, `trajectories`, `turns`, `edges`, `metrics` (see `insight/schema.sql`).
- Edge types: `shortcut_for`, `derived_from`, `supports_task`, `near_duplicate_of`, `promoted_from`.
- Retrieval: tag/keyword + utility score + cosine dedupe (v0.1); embedding-based retrieval later.

### 4) JEPA trainer (training/control host)
- Inputs: (prompt, gold continuation) pairs; successful trajectories.
- Model: small context encoder + MLP boundary head -> vector of `n_embd` (2048 for Qwen4-35B-A3B).
- Loss: through-model NLL/CE from `/insights/loss` (primary). Optional cosine warm-start to captured residuals (offline only).
- Shortcut distillation: for a multi-turn success, train on `(original_prompt -> accepted_solution)` so the boundary compresses the successful path.
- Promotion gate: candidate insight must improve heldout logp or reduce turns/tokens on similar tasks; else keep as candidate.

### 5) Pi extension (training/control host)
- TypeScript extension (`pi-extension/insights/`).
- Hooks: before model call (retrieve+attach insight IDs), after turn (log tokens/time/response), on task end (compile/test, trajectory export).
- Config: endpoint, mode (`baseline|treatment|learn`), top-k, store path, max turns.

### 6) Benchmark runner
- Loads `data/tasks/*.jsonl`.
- Runs compile+tests per attempt in temp dir.
- Records full stats per task/turn: pass, tokens in/out, turns/loops, wall/model/compile-test ms, failure mode, insight IDs.
- Writes `events.jsonl`, `per_task.csv`, `summary.json`, `summary.md`.

## Data flow

1. **Ingest**: curate C tasks with prompt+gold+tests (`data/tasks`).
2. **Baseline**: run tasks with `insight_mode=off`; log trajectories/stats.
3. **Train**: JEPA predicts boundary; server returns through-model logprob/loss; update JEPA/head only.
4. **Register**: store boundary tensor + metadata + tags; dedupe by cosine.
5. **Treat**: retrieve top-k insights for task; send `insight_ids`; run same tasks.
6. **Distill**: for successes with >1 turn, train shortcut boundary from original prompt to accepted solution; promote if heldout improves.
7. **Re-benchmark**: compare A/B/C/E.

## Correctness conditions (injection)

- Inject only at/after crystal layer; lower layers see original prompt.
- Boundary row gets valid position encoding; prompt tokens shifted.
- Attention mask covers boundary row consistently.
- Norm/scale: record and match boundary norm (mathdb notes norm mismatch failure mode).
- Zero vector => baseline behavior.
- No writes to model weights; no persistent KV mutation across unrelated requests.

## Observability

Every run records: git commits (figtree-insight + furnace base + patch hash), model id/path/hash, endpoint/mode, task manifest hash, config, per-turn events, aggregate summary.
