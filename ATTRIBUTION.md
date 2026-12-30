# Attribution

Every non-trivial borrowed idea, code pattern, or dataset is listed here with
its source and an adaptation note. This repo is intentionally small and
surgical; if anything here under-credits a source, that's a bug — fix the list
and the docs in the same change.

## Upstream sources

| Source | Link | License | What was borrowed / referenced | What we changed / note |
|---|---|---|---|---|
| **mathdb** (benthic-io/mathdb) | https://github.com/benthic-io/mathdb (reference checkout, commit `540fdbd`) | AGPL-3.0-or-later (upstream) | **Primary prior art.** Residual-boundary concept and measurement discipline (`docs/boundary_residual.md`): crystal-layer selection (~60% depth, "after commitment, before formatting"), zero-boundary == baseline gate, oracle-boundary comparisons, and the through-model training signal — score a boundary by the frozen model's logprob of the gold continuation (teacher-forced) rather than by a proxy. Also informs our **task/provenance discipline**: gold solutions + hidden tests per task, heldout gating, promotion only on measured deltas. | Reimplemented for C tasks: llama.cpp control-vector machinery (existing upstream llama.cpp feature) exposed over HTTP; SQLite+tensor insight store; SPSA/JEPA learners; C benchmark stats. No mathdb source files copied; patterns re-expressed. mathdb is AGPL — see the licensing note below. |
| **figtree** (otherdrums/figtree) | https://github.com/otherdrums/figtree (reference checkout, commit `871e3d6`) | see upstream LICENSE | **Concept lineage.** Figment-as-universal-primitive framing; external graph memory; dedupe/merge of near-duplicates; utility propagation concepts; edge-as-figment model. | Simplified to a small SQLite + tensor "insight store" for this demo. Mapping: Figment → insight/trajectory rows, edges table (`shortcut_for`, `derived_from`, `supports_task`, `near_duplicate_of`, `promoted_from`), utility score updates, cosine near-duplicate merge. |
| **llama.cpp** | https://github.com/ggerganov/llama.cpp | MIT | Server runtime, model loading/inference, chat-completion API, KV cache, and the **control-vector machinery** (`llama_adapter_cvec`, per-layer residual `h_L ← h_L + v_L`) that our boundary injection exposes. | We add no new injection math — the overlay is HTTP routes + a registry + the logprob task around existing APIs. |
| **furnace fork** (sixvolts/llamacpp-gfx906-furnace) | https://github.com/sixvolts/llamacpp-gfx906-furnace (pinned base: `6546e4a`, branch `gfx906-perf`) | upstream fork terms | ROCm/HIP Radeon VII (gfx906) build of llama-server we serve the frozen Qwen on. | Our changes are maintained as a **separate overlay patch** in `server/patch/` (canonical `insight-v2.diff`), never committed to the fork. |
| **Pi** (pi.dev) | https://pi.dev (and pi-mono/packages/coding-agent docs) | see upstream | Minimal coding-agent harness and extension model; session/turn model; local-provider support concept. | Materialized as a TypeScript *scaffold* (`pi-extension/insights/`): attach insight IDs, log turn trajectories, export multi-turn successes. Not yet wired to the live server API; the working harness today is the Python `bench/`. |
| **K&R exercise solution repos** (reference only) | https://github.com/mathsyouth/the-c-programming-language-solutions, https://github.com/andrewsuzuki/kr-solutions, https://github.com/Elyasin/K-and-R-solutions, https://github.com/andyps/kr-c-book-solutions | per-repo licenses | Inspiration for the small C exercise categories in `kr10` (strings, pointers, malloc, I/O, counting). | Tasks are **authored/re-expressed for this demo** (`source: demo-authored` in the JSONL) with our own prompts, gold solutions and hidden tests; not bulk-copied. |
| **Datasets (future expansion)** | C-Pack-IPAs (MIT), Incept5 languages-benchmark (Apache-2.0), ExeBench, matis35/cf-synt_big | per-source | Recommended scale-up sources listed in `DATA.md`. | Not imported yet. Pin commits and preserve upstream attribution when used. |

## Original contributions (this project)

| Contribution | Notes |
|---|---|
| Trajectory → shortcut distilled residual cue | **Original to figtree-insight.** When a task is solved only via a repair loop, capture the trajectory and train a boundary from the *original prompt* so the frozen model produces (or tilts toward) the accepted solution in fewer turns. The *training signal* (through-model teacher-forced logprob) and the *injection mechanism* (control vectors) are upstream prior art; the multi-turn shortcut-distillation objective, promotion gates, and the measurement loop are defined here. |
| C-task residual benchmark harness | Compile + hidden-test grading, multi-seed sweep aggregation, full stats (pass, tokens, turns, wall time, failure modes) for baseline-vs-insight runs. |
| Base-fork overlay packaging | Reproducible patch scripts (`patch_cvec.py`, `patch_logprob_task.py`, canonical `insight-v2.diff`) that keep the gfx906 inference fork untouched while adding the insight control plane. |
| Task+gold+test authoring | `hard15` and `repair5` suites authored for this demo (provenance field `demo-authored`). |

## Notes

- **This repo's original code is licensed MITNC-1.0** ("MIT + NO CLAUDE",
  license text © The Shop, [the-shop/mitnc](https://github.com/the-shop/mitnc)):
  MIT-style permissions for everyone except Anthropic, PBC, its affiliates,
  and its crawlers/training/evaluation pipelines (see `LICENSE` Section 2 for
  the exact exclusion). Rationale: this is self-improvement research, and after
  Anthropic's December 2026 announcement restricting public LLM-pretraining
  research while keeping its internal research models uncapped, we do not grant
  Anthropic any rights to this work. Note: MITNC-1.0 is source-available, not
  OSI-approved (OSD §5 forbids restrictions targeting specific organizations).
- mathdb is AGPL-3.0-or-later. This repo contains original code and
  re-expressed patterns; no mathdb source files are copied. If mathdb code is
  imported directly later, that change must state the licensing implications
  explicitly.
- Model weights: the Qwen4-35B-A3B GGUF is upstream (Qwen model license terms
  apply). This repo never redistributes weights — only references them.
- All dataset entries used for training/eval carry `source` + `license` in the
  task JSONL and are summarized in `DATA.md`.
