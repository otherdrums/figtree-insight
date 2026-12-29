# v1 reference patch (furnace/llama.cpp server)

This is a reference for the minimal overlay patch. Adapt paths/struct names to the pinned base fork.

## 1) Request fields

Add to completion request parsing:
- `insight_ids: string[]` — registered insight IDs
- `insight_embd: float[] | base64` — inline embedding vector (dim == n_embd)
- `insight_mode: "off"|"embd_prefix_v1"|"suffix_replay_v2"`

## 2) Registry (new)

`tools/server/server-insight.h`
- `struct insight_record { std::string id; int layer; std::vector<float> vec; };`
- thread-safe registry: register/get/list
- load/save from JSON (optional)

## 3) Injection (v1, embd prefix)

In the server slot/task setup (where prompt tokens are turned into a batch / `inp_embd` is prepared):
- if insight vector present: prepend `n_insight_rows` embedding rows to the prompt input embeddings
- set positions so prompt tokens follow the insight rows
- do **not** change model weights
- if zero vector: skip (baseline path)

Pseudocode:
```cpp
if (!task.insight_vec.empty()) {
    // task.insight_vec.size() must be multiple of n_embd_inp
    slot.inp_embd_prefix = task.insight_vec; // prepend before prompt eval
    slot.insight_mode = INSIGHT_EMBD_PREFIX_V1;
}
```

## 4) Endpoints

- `GET /insights/capabilities` -> model_id, n_embd, n_layers, crystal_layer_default, patch hash
- `POST /insights/register` -> store vector by id
- `POST /insights/logprob` -> teacher-forced logprob for (prompt, continuation, insight_ids)
- `POST /insights/loss` -> NLL/CE from logprob

## 5) Teacher-forced logprob

Use the model's own tokenizer and a single eval pass:
- tokenize prompt + continuation
- eval prompt prefix with/without insight
- sum logprobs of continuation tokens

Return `{logprob, n_tokens, baseline_logprob, delta}`.

## 6) Safety checks

- reject wrong-dimension vectors
- zero vector => baseline
- record patch hash + base commit in capabilities
- no weight file writes
