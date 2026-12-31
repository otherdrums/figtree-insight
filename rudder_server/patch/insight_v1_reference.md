# v1 reference patch (furnace/llama.cpp server) — SUPERSEDED

> **Superseded by v2.** This design (embedding-prefix rows at the input layer)
> was abandoned: llama.cpp rejects mixed embd+token batches and the embd-input
> path is wired for vision inputs only. The working overlay uses llama.cpp
> **control vectors** at the crystal layer instead — see
> `rudder_server/patch/README.md`, `rudder_server/patch/STATUS.md`, and the canonical
> `insight-v2.diff`. This file is kept only as a historical record of the
> request-surface thinking; the endpoint shapes below are *not* the live API
> (notably `/insights/loss` never shipped — the teacher-forced logprob endpoint
> is `/insights/logprob`, which returns `{logprobs:[{index, logprob, n_scored}]}`
> for batched `pairs`).

## Historical design (v1, rejected)

### 1) Request fields

Add to completion request parsing:

- `insight_ids: string[]` — registered insight IDs
- `insight_embd: float[] | base64` — inline embedding vector (dim == n_embd)
- `insight_mode: "off"|"embd_prefix_v1"|"suffix_replay_v2"`

### 2) Registry

`tools/server/server-insight.h`

- `struct insight_record { std::string id; int layer; std::vector<float> vec; };`
- thread-safe registry: register/get/list (this file did ship and is still used
  by v2 — the registry concept survived; the injection design did not).

### 3) Injection (v1, embd prefix — why it failed)

The plan: prepend insight vectors as embedding rows to the prompt input
embeddings, shifting prompt positions. Two blockers:

- llama.cpp rejects **mixed embd+token batches**;
- the embd-input path is a **vision-only** input channel.

Zero-vector skip and "no weight changes" were fine, but there was no clean way
to place a residual vector at a deep layer through the input path. Control
vectors (`llama_adapter_cvec`, applied at any layer via `h_L += v`) are the
correct mechanism and are what v2 uses.

### 4) Endpoints (as originally planned)

- `GET /insights/capabilities` → model_id, n_embd, n_layers,
  crystal_layer_default, patch hash (shipped in v2 with measured values).
- `POST /insights/register` → store vector by id (shipped in v2).
- `POST /insights/logprob` → teacher-forced logprob for a
  (prompt, continuation) pair (shipped in v2 with a different, batched shape).
- `POST /insights/loss` → NLL/CE from logprob — **never implemented**; dropped
  in favor of the logprob endpoint, which returns scores directly.

### 5) Teacher-forced logprob (carried into v2)

The v2 task does exactly what this sketched: tokenize prompt + continuation,
decode the full sequence in one pass, sum logprob of continuation tokens under
the applied boundary — but implemented as `SERVER_TASK_TYPE_LOGPROB` on the
main loop (handler-thread forward passes crash the server; see STATUS.md).

### 6) Safety checks (still apply in v2)

- reject wrong-dimension vectors (v2: dim must equal `n_embd`)
- zero vector ⇒ baseline (verified bit-identical in v2)
- record patch + base commit (v2 records patch hash in capabilities + run manifests)
- no weight file writes
