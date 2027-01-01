# rudder — design notes (forward-looking)

Live decisions and design material for work not yet implemented. Frozen in
this file so the fork-session discussion survives; individual items graduate
into ARCHITECTURE.md / PROTOCOL.md / results when they land.

**Policy (adopted 2026-12-30):** base model weights are frozen on disk and
never trained; all learning lives in **overlay artifacts** — residual
steering vectors (shipped), adapter scales (probed, not yet), projector ops
(future). Docs may no longer claim "weights are never modified" without the
overlay qualifier.

## 1. Context as an insight — three separable kinds

| context carries | insight kind | channel |
|---|---|---|
| behavior (style, conventions, solution pattern) | `static` / `chain` vector | cvec `h += v` (live) |
| facts (APIs, names, content) | `memory` (KV prefix / retrieval index) | new; vectors can't hold facts (measured: cross-task transfer 0) |
| procedure (multi-step solved trajectory) | `conditional` / JEPA latent | `rudder/learners/jepa.py` scaffold |

A codebase is a *subgraph* of insights (facts index + per-module style
vectors + procedure latents), not one node. The graph/store already model
composition; `memory` is the missing kind for facts.

### Context distillation (next cheap experiment, zero server changes)

Teacher = prompt WITH context, per-token logprobs from the existing
`/insights/logprob` endpoint. Student = bare prompt + trained vector. SPSA on
the per-token logprob gap (KL-style) — the contrast reward in
`rudder/learners/spsa.py` is already this shape.

- Shape the gap by **worst-10% tokens**, not mean (mean is swamped by
  already-certain tokens — same reason worst-shape exists).
- **Behavioral arms required**: logprob-fit rewards have overfit for us
  before (gold-only 200 iters → comp02 0/12). Validate with-context vs
  vector-only vs context+vector on *pass rates*, not KL.
- **Prerequisite**: a context-dependent task suite (does not exist yet).

## 2. Adapter (LoRA) overlay — context without KV

Verified read-only in the furnace tree on synapse-2: `/lora-adapters`
GET+POST, `--lora` + `--lora-init-without-apply`, runtime
`llama_adapter_lora_*`, `convert_lora_to_gguf.py`.

Design: `Insight.kind = "adapter"` (GGUF path, base fingerprint, rank,
license, per-task utility) + backend channel `apply_adapter(id, scale)` /
`clear_adapters()`; combo apply = adapter scales + cvec chain in one
apply→run→clear transaction; identity gate: scale 0 + zero chain == baseline
bit-identical (the gate decides — scale-0 on quantized kernels is a numerical
question, not a given).

**Make-or-break (hour-one probe):** this base is **MoE (A3B) + GSQ-RCO +
IQ3_XXS**; llama.cpp LoRA runtime targeting MoE tensors on this quant is not
an established path. Test: convert a trivial rank-2 adapter → load → scale-0
gate → measure tok/s. If it fails, the track pivots to adapters trained by us
on a small HF model (weaker claim: "adapters someone made", not "the
community's adapters").

Known constraints:
- Quadro T1000 (4 GB) cannot train a 35B LoRA → HF backend + small-model demo
  first, or rented GPU (QLoRA).
- LoRA-on-GGUF may cost 1.5–3× tok/s — measure.
- VRAM headroom at NCMOE=12 is ~0.6 GB; resident adapters may force a
  placement change → **re-baseline rule applies**.
- Licensed community adapters for this exact base essentially don't exist;
  pool artifacts must carry license metadata (MIT repo does not make
  third-party adapters MIT).

### Adapter pool + per-task switching

Pool of adapters with utility earned per task; routing table (task/skill →
adapter + scale + vector); `compose_of` edges linking combo nodes to
(adapter, vector) constituents; utility propagation. Scales are
process-global like cvec → same single-tenant apply/run/clear discipline;
per-request per-slot selection is protocol-v3+ work.

Coupling is nonlinear (adapter changes weights; vector adds residual):
expect partial transfer of existing vectors; retrain the vector on top of the
active adapter via the existing SPSA `--base` loop; new (base+adapter)
fingerprint. Honest framing: this is the first **capacity-increasing** move —
everything shipped so far is error reduction (shaping p(completion|prompt)).

## 3. Runtime abliteration (projector) — DEMOTED, future-proofing

Abliteration is a **projection** (h ← h − λ(h·r̂)r̂), not an addition; cvec
can only nudge against a refusal direction, not ablate it. Design: new
`projector` insight kind (unit direction r̂ + layer range + λ) + a cvec-handler
op (few ggml ops); composes with vectors as "project, then add"; λ=0 must be
bit-identical baseline (gate); λ=1 ≠ exact weight-orthogonalized model —
measure equivalence on a refusal set, don't assume. Known capability cost —
verify on our suite (lost passes on tasks that never refused).

**Status: demoted.** Our suites never refuse; no measured need today. Keep
the design; implement only when a policy-gated task set appears.

## Sprint order (agreed 2026-12-30)

1. ~~Verify `--layer-owns` live~~ **CLOSED** (Sprint 1 verdict recorded): mechanism
   verified (hybrid chain = best-ever joint hard11 3/5), head-to-head bar not met;
   M2 balanced remains suite-first (+12.0 pt, zero collateral).
2. Context-dependent task suite + context-distillation experiment (zero
   server changes; behavioral arms) — **CLOSED 2026-12-31 (honest negative)**:
   suite + teacher + arms done (bare 0/30 vs context 29/30 — context carries
   all); distill gap-reward trained 2 vectors but the 4-arm acceptance was
   2/2 negative (vector-only 0/5). Logprob-gap shaping does not behaviorally
   recover output conventions; context-in-system is the only working channel.
3. Adapter feasibility probe — hour-one MoE/quant test, license source,
   speed/VRAM, scale-0 gate. Kill cheaply if it fails. **Done 2026-12-31:
   verdict PASS.** Scale-0 identity gate passed (bit-identical, reversible),
   nonzero scales act, ~0.97x at rank 2. Target-family quirks recorded in
   HANDOFF + notebook (gate_inp valid; shexp/down/prism-attn reject; 3D
   experts out of scope). No community adapters exist — authored/trained
   only. Adapter pool + routing = future work, but the make-or-break gate
   passed (it stays on the roadmap rather than being killed).
4. ~~HF/transformers backend~~ **SHIPPED** (2026-12-31): `rudder/backends/hf.py`
   (HFLocalBackend, implementation #2 of the contract; 9/9 offline tests) —
   pulled ahead of the adapter probe because the probe needs the furnace tree
   while the server serves tenants. Enabler: LoRA training demo, distillation
   on small models, reward surrogate.
5. Conditional/JEPA predictor (existing plan, unchanged).
6. Reward surrogate on the Quadro (existing plan).
7. Projector op — only with a real refusal task set.

## Open items

- Protocol v3 scope: per-slot steering + insight admission lists first;
  whether per-slot adapter/projector selection belongs in v3 or v4
  (single-tenant apply/run/clear suffices until concurrent serving is real).
- Adapter sourcing: find-or-train story unresolved (see make-or-break above).

## Coexistence + isolation (learned 2026-12-30, being fixed in v3)

Measured on the live box: llama-server here is the single-context design
(ctx_tgt + unified KV; all slots decode as sequences in ONE batch), and
`llama_set_adapter_cvec` attaches the vector to that shared context — the
v2 apply/clear is **process-global**, not per-request. Concurrent steering
while other tenants decode contaminates their batches (small windows, real
effect). Two consequences:
- **Rule:** never overlap steering with other tenants until v3 ships.
- **v3 design (in progress):** per-sequence masking on the cvec add —
  `cur += mask ⊗ v` built inside `build_cvec` from the ubatch's per-token
  seq ids, where the server marks only sequences launched from requests
  carrying an opt-in `steer` flag (completion AND logprob tasks). A
  `steered-set` on the llama_context + a pointer in llm_graph_params.
  Unmarked tenants are untouched by construction. Gate: zero vector + no
  marks == bit-identical baseline (existing identity gate, per-slot).
  Patch: `rudder_server/patch/patch_perslot_cvec.py` (in progress);
  protocol bump `patch_version: 3`.
- **VRAM ceiling (also learned):** 3 × 256K slots overprovision 17.2 GB at
  this quant; co-resident giant sequences cause "failed attention ubatches"
  spirals reported as a phony "context exceeded". Server relaunch (B)
  goes to `--parallel 2`; stress-test 2×150K before handover.
