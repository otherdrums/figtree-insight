# Furnace overlay patch (insight injection)

Target base: `sixvolts/llamacpp-gfx906-furnace` (pinned commit recorded in the
run manifest / local runtime record; the reference deployment pins `6546e4a`,
branch `gfx906-perf`).

## Goal

A minimal, auditable overlay that adds a residual-insight control plane on top
of the stock server, without touching the frozen model or the base fork:

- register named boundary vectors (`/insights/register`)
- apply one boundary as a llama.cpp **control vector** at the crystal layer (`/insights/apply`)
- clear back to baseline (`/insights/clear`)
- measure the teacher-forced logprob of a continuation under the applied
  boundary (`/insights/logprob`) — the dense training reward
- report model + patch capabilities (`/insights/capabilities`)

No model weight updates. No base-fork commits. The stock chat/completion API
behaves exactly as before.

## Current state: v2 (control-vector overlay)

**Canonical combined patch: `insight-v2.diff`** (full tree diff against the
pinned base). It contains:

1. `server-insight.h` — in-process insight registry (id → vector, thread-safe).
2. Control-vector endpoints bound in `server-context.cpp` + routes in
   `server.cpp` (calls `llama_set_adapter_cvec` with a flat
   `n_embd · n_layer` buffer, vector placed at the requested layer).
3. `SERVER_TASK_TYPE_LOGPROB` — the `/insights/logprob` dense-reward task,
   running on the server's main loop (handlers never touch the GPU directly).

Reproducible application scripts (apply in order on a base-fork build tree):

```bash
python3 rudder_server/patch/patch_cvec.py          # 1) overlay: registry + endpoints
python3 rudder_server/patch/patch_logprob_task.py  # 2) on top: SERVER_TASK_TYPE_LOGPROB
# or apply the canonical diff in one step:
git apply /path/to/figtree-insight/rudder_server/patch/insight-v2.diff
```

> The v1 design (embedding-prefix rows at the input layer) is **superseded**
> — see `insight_v1_reference.md` for background.

### v1 (historical, superseded)

The first attempt prepended insight vectors as embedding rows to the prompt
(`inp_embd`). It was abandoned: llama.cpp rejects mixed embd+token batches and
the embd-input path is wired for vision inputs. Control vectors achieve the
actual goal (mid-network injection at the crystal layer) with existing
llama.cpp machinery. `insight-v1.patch` is retained only as history.

## Build

```bash
# in a clean build tree copied from the base-fork checkout (never modify the base in place)
bash server/scripts/apply_patch.sh \
  --furnace <furnace-checkout> \
  --build <build-dir> \
  --patch rudder_server/patch/insight-v2.diff
cd <build-dir>
# configure with the same HIP flags as your base gfx906 build, plus the FA quants fix:
#   GGML_CUDA_FA_QUANTS must include "q8_0-q5_0" (launcher uses -ctk q8_0 -ctv q5_0)
cmake -B build-hip -S . <same flags as base build>
cmake --build build-hip -j --target llama-server
# run on a dev port, MTP spec decode OFF:
build-hip/bin/llama-server -m <model.gguf> --host 0.0.0.0 --port <dev-port> \
  -fa on -ctk q8_0 -ctv q5_0 --no-mtp <usual flags>
```

Why the exact flags matter: without the `q8_0-q5_0` FA vector kernel,
FlashAttention falls back to f16 K/V conversion — slower **and different
numerics** (it invalidated all earlier baselines). Without `--no-mtp`, the
control-vector path conflicts with MTP spec decode.

## Endpoints (live, verified)

```
GET  /insights/capabilities         -> {ok, patch, supports, n_layer, n_embd, crystal_layer_default, insights_registered}
POST /insights/register  {insight_id, layer?, vector_b64}            -> {ok, insight_id, dim}
POST /insights/apply     {insight_id} | {vector_b64, layer}          -> {ok, layer, n_embd, n_layer}
POST /insights/clear     {}                                          -> {ok}
POST /insights/logprob   {pairs:[{prompt, continuation}, ...]}       -> {logprobs:[{index, logprob, n_scored, per_token}, ...]}
```

- `crystal_layer_default = round(0.6 · n_layer)`.
- `apply` validates vector dim == `n_embd` and layer ∈ [1, n_layer−1] and
  builds the flat cvec buffer (see STATUS.md for the offset gotcha).
- `logprob` decodes prompt+continuation in one teacher-forced pass and sums
  logsoftmax over continuation tokens; continuation capped at 480 tokens.
- `apply` is **global** server state: one active boundary at a time; `clear`
  (or applying a zero vector) restores stock.

## Verification

1. `/health` ok on the dev port; stock `/v1/chat/completions` unchanged.
2. `/insights/capabilities` reports `n_layer=40`, `n_embd=2048`,
   `crystal_layer_default=24`, supports `["register","apply","clear","logprob"]`.
3. Zero-vector apply ⇒ completion/logprob **bit-identical** to baseline;
   `/insights/clear` after a random vector restores baseline.
4. Random non-zero vector changes logits (steers; used as the ablation control
   against trained vectors).
5. `/insights/logprob` sanity: " Paris" ≫ " London" for
   "The capital of France is".
6. Production port untouched until a planned cutover; restore baseline after.
