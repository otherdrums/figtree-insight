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
- Apply/clear are process-global state on the server context. Sequential
  clients (apply → run → clear) are safe; concurrent decode with different
  boundaries races (documented in `patch/STATUS.md`).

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

## v3 (planned)

- Per-slot/per-request steering (no process-global race).
- Insight admission in one call: register + apply by id list with coeffs.
- `kind: conditional` artifacts (context → vector) via a serialized model blob.
