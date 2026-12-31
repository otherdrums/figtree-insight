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

**Steering-window exclusion (gatekeeper).** `apply`/`apply-multi`/`clear`
keep their v2 shapes, but a **steering session** is now tracked server-side:
while one is active, every request that did NOT opt in
(`"steer": true`) **waits at task creation** and decodes only after the
session ends. Contamination becomes impossible by construction — an
unsteered request never decodes while a vector is held.

- `POST /completion`, `POST /v1/chat/completions`, and `POST
  /insights/logprob` take the opt-in field `"steer": true`; opt-in requests
  proceed immediately and carry the active vector; everyone else waits
  (20 ms poll, transparent at the HTTP level — requests queue, not fail).
- `/insights/apply` (and `apply-multi`) marks the session active and
  refreshes its timestamp; `/insights/clear` ends it. A session whose client
  vanished is auto-cleared by any later waiter after **120 s** of apply
  inactivity (vector removed, session closed) — crashed learners cannot
  wedge the box.
- Gates: the identity gate is unchanged (zero vector == cleared,
  bit-identical). The **isolation gate** (`SteeringBackend.isolation_gate()`):
  with a nonzero vector applied, an unsteered request equals the cleared
  baseline bit-identically (it waits, then decodes unsteered), and a steered
  request differs.
- v2 clients cannot opt in, so they always wait during steering sessions and
  otherwise behave exactly as before — the `patch_version: 3` handshake is
  what tells clients the flag exists.
- Cost model: no exclusion when learning is idle (agents run untouched);
  during dense-reward training windows are ~1–3 s (agents pause briefly);
  during generation-based verification (focus/sweep) windows span one
  generation each (~1 min) — schedule those in agreed quiet windows.
  Capacity in slots/KV is unchanged from v2.

| endpoint | request delta vs v2 |
|---|---|
| `GET /insights/capabilities` | `patch_version: 3`, `supports` gains `"steer"` |
| `POST /insights/logprob` | `{pairs, steer?}` — `steer: false` (default) waits out any active session and scores unsteered; `steer: true` scores under it |
| `POST /completion` / `POST /v1/chat/completions` | `steer?: bool` (default false) — opts the request into the active session |
| other insight endpoints | unchanged |

## v4 (planned)

- **Per-sequence masks** (true parallel overlap): the crystal-layer add
  becomes `cur += dir ⊗ mask` where the mask marks only the opting-in
  sequences' token rows — an mctx-level graph input filled from ubatch seq
  ids at compute time. Fully designed; the v3 gatekeeper is the safe interim
  because the naive build-time mask write segfaults in the graph
  measurement pass (see `patch_perslot_cvec.py` header notes).
- Per-client/per-slot vector isolation + admission lists (register + apply
  by id with coeffs).
- `kind: conditional` artifacts (context → vector) via a serialized model
  blob.
- Adapter scales and projector ops as first-class channels.
