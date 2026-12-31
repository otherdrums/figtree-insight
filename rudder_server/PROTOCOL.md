# rudder-server — protocol

The versioned wire contract between a rudder backend (the patched
`llama-server`) and any rudder client/library. Additive to the stock
chat/completion API; nothing else changes. The only model-touching primitive
in the whole system is residual addition: `h_L ← h_L + v` (llama.cpp control
vectors). Base model weights are frozen; the protocol only ever applies
runtime overlays (control vectors; future: adapter scales, projectors).

- Route prefix: `/insights`
- Layer convention: **1-based**, valid range `[1, n_layer)`. `crystal_layer_default
  = round(0.6 · n_layer)`. A flat multi-layer buffer is `n_embd · (n_layer − 1)`
  floats, indexed at `(il − 1) · n_embd` (no data for layer 0).
- Identity gate (required of every built server): applying a zero vector, on
  any single layer or as a multi-layer chain, must reproduce the cleared
  baseline **bit-identically** (logprob anchors and same-seed generation).
- Vector data is process-global state on the server context (one active
  intervention at a time); isolation between tenants is provided by the v3
  per-sequence mask — see below.

## Versioning

`GET /insights/capabilities` returns `patch_version`; a client library
declares the versions it speaks and must fail loudly on mismatch.

## v2 (current)

| endpoint | request | response |
|---|---|---|
| `GET /insights/capabilities` | — | `{ok, patch, patch_version: 2, supports: ["register","apply","apply-multi","clear","logprob"], n_layer, n_embd, crystal_layer_default, insights_registered}` |
| `POST /insights/register` | `{insight_id, layer?, vector_b64}` (float32-le, dim `n_embd`) or `{insight_id, layer?, vector: [...]}` | `{ok, insight_id, dim}` |
| `POST /insights/apply` | `{insight_id, layer?}` or `{vector_b64, layer}` or `{vector: [...], layer}` | `{ok, layer, n_embd, n_layer}` |
| `POST /insights/apply` (multi) | `{vectors: [{layer, vector_b64}, ...]}` — summed into one flat buffer, ONE control vector over `[min_layer, max_layer]`. The no-cancellation composition: all slots trained/applied as a unit | `{ok, layers: [lo, hi], n_embd, n_layer}` |
| `POST /insights/clear` | `{}` | `{ok}` |
| `POST /insights/logprob` | `{pairs: [{prompt, continuation}, ...]}` | `{logprobs: [{index, logprob, n_scored, per_token}]}` — teacher-forced logsoftmax over continuation tokens, under the **currently applied** boundary; prompt tokenized with the model's real template (parse_special=true), no trailing newline after the assistant marker; continuation = the exact text the model is asked to emit (fenced code included) |
| | | |

Limits (v2): continuation ≤ 992 tokens (`FIGTREE_LOGPROB_MAX_OUTPUTS = 1024`);
output rows capped accordingly. Errors: `{error: {code, message, type}}`,
HTTP 400 for invalid requests.

## v3 (current)

**Per-sequence steering.** `apply`/`apply-multi`/`clear` keep their v2 shapes
and semantics, but the installed vector is **masked at the op level**: the
crystal-layer add is `h += mask ⊗ v`, where `mask` marks only the sequences of
requests that opted in. An empty mark set makes the vector **inert** (safe by
default — a tenant that never opts in cannot be affected, by construction).
Consequently:

- every steerable request type takes an opt-in field: **`"steer": true`** on
  `POST /completion`, `POST /v1/chat/completions`, and `POST /insights/logprob`;
- marks are set when the task's sequence starts processing and dropped on slot
  release and on `/insights/clear` (all mutation on the slot-processing
  thread — race-free against graph builds);
- the v3 identity gate is unchanged (zero vector == cleared, bit-identical);
  the new **isolation gate** is: with a nonzero vector applied, an unsteered
  request is bit-identical to the cleared baseline while a steered one differs
  (`SteeringBackend.isolation_gate()` in `rudder/backends/base.py`);
- v2 clients cannot steer a v3 server (their requests never carry the flag) —
  the `patch_version: 3` handshake is what tells them;
- cvec data is still process-global (one installed vector); the per-sequence
  mask is the isolation mechanism. Only one vector can be active at a time,
  shared across different steering clients.

| endpoint | request delta vs v2 |
|---|---|
| `GET /insights/capabilities` | `patch_version: 3`, `supports` gains `"steer"` |
| `POST /insights/logprob` | `{pairs, steer?}` — `steer: false` (default) scores the UNsteered path even while a vector is applied; `steer: true` scores under it |
| `POST /completion` / `POST /v1/chat/completions` | `steer?: bool` (default false) opts that request's sequences into the active vector |
| other insight endpoints | unchanged |

Known v3 limits: `apply` still holds the vector for all steering clients
simultaneously (marks decide who *receives* it); per-client vectors,
per-slot slides, and adapter/projector channels are v4 material. Slot-count
provisioning (2 × 256K on 17 GB) is an operator concern, not protocol.

## v4 (planned)

- Per-client/per-slot vector isolation + admission lists (register + apply by
  id with coeffs).
- `kind: conditional` artifacts (context → vector) via a serialized model blob.
- Adapter scales and projector ops as first-class channels.
