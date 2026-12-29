# Attribution

Every non-trivial borrowed idea or code pattern must be listed here with source and adaptation note. This file is updated as implementation proceeds.

## Upstream sources

| Source | Link | License | What was borrowed / referenced | What we changed |
|---|---|---|---|---|
| mathdb (benthic-io/mathdb) | https://github.com/benthic-io/mathdb (reference checkout, commit `540fdbd`) | AGPL-3.0-or-later (upstream) | **Primary prior art.** Boundary residual concept + replay design (`docs/boundary_residual.md`); through-model boundary training (`scripts/boundary_through_model.py`); fair/oracle/logprob evaluation patterns (`scripts/*boundary*`); boundary model/head/dataset/train abstractions (`src/mathdb/boundary/*`); crystal-layer selection (~60% depth, "after commitment, before formatting"); suffix-replay injection; async trainer/checkpoint pattern; admission/figment discipline (admit only verified/useful/non-duplicate). | Reimplemented for C-task insight setting; SQLite+tensor store instead of mathdb KB; added trajectory/shortcut-distillation objective and C benchmark stats. No AGPL code copied verbatim; patterns re-expressed. If substantial code is imported later, revisit licensing/attribution explicitly. |
| figtree (otherdrums/figtree) | https://github.com/otherdrums/figtree (reference checkout, commit `871e3d6`) | See upstream LICENSE | Figment-as-universal-primitive framing; boundary/KV memory ideas; dedupe/merge; trust/utility propagation concepts; edge-as-figment / graph-as-figments mental model. | Simplified to a small SQLite+tensor "insight store" for the demo (no LanceDB/KV-blob/object-store dependency). Mapped: Figment->insight/trajectory row, edges table, utility score updates, near-duplicate merge. |
| llama.cpp / furnace fork | https://github.com/ggerganov/llama.cpp and https://github.com/sixvolts/llamacpp-gfx906-furnace (pinned base example: `6546e4a`, branch `gfx906-perf`) | MIT (llama.cpp upstream) / upstream fork terms | Server runtime, model loading/inference, chat completion API, KV cache infrastructure. The gfx906 fork provides Radeon VII support. | Our changes are maintained as a **separate overlay patch** in this repo (`server/patch/`), not committed to furnace. Patch adds insight registry/injection/logprob endpoints. |
| Pi (pi.dev) | https://pi.dev (and pi-mono/packages/coding-agent docs) | see upstream | Minimal four-tool coding-agent harness; TypeScript extension model; session/turn model; local provider support concept. | We implement a small `insights` extension that retrieves/attaches insight IDs and logs trajectories/stats; no fork of Pi. |
| K&R exercise solution repos (reference) | https://github.com/mathsyouth/the-c-programming-language-solutions, https://github.com/andrewsuzuki/kr-solutions, https://github.com/Elyasin/K-and-R-solutions, https://github.com/andyps/kr-c-book-solutions | per-repo licenses | Inspiration for small C exercise selection (pointers, strings, malloc, I/O). | Demo tasks are authored/re-expressed in `data/tasks/kr10.jsonl` with explicit prompts/tests; not bulk-copied. Provenance recorded per task. |
| C-Pack-IPAs | https://github.com/pmorvalho/C-Pack-IPAs (paper: https://arxiv.org/abs/2206.08768) | MIT | Recommended benchmark source: 25 introductory C programming assignments, in/out tests, reference implementations, correct/incorrect submissions. | Not imported into v0.1 demo set yet; adapter planned. Pin commit + preserve license when used. |
| Incept5 languages-benchmark | https://github.com/Incept5-AI/languages-benchmark | Apache-2.0 | Recommended C benchmark source with challenges/reference solutions/tests (C included among 6 languages). | Not imported into v0.1 demo set yet; adapter planned. Pin commit + preserve license when used. |
| ExeBench | https://github.com/facebookresearch/ExeBench (and HF dataset) | see upstream | Recommended scale-up source of real-world compilable/executable C functions with I/O examples. | Not imported in v0.1; planned filtered subset only. |

## Original contributions (this project)

| Contribution | Notes |
|---|---|
| Trajectory -> shortcut distilled residual cue | **Original to this project (figtree-insight).** When a task is solved only after many turns/loops, capture the trajectory and train/distill an insight that makes the frozen model solve similar tasks in fewer turns next time. The *training signal* (through-model NLL / boundary replay) is borrowed from mathdb; the *multi-turn shortcut distillation objective and promotion/measurement loop* is defined here. |
| C-task self-improvement benchmark harness | Full baseline-vs-insights stats (pass, tokens, turns/loops, wall time, failure modes, insight-use rate) for C compile+test tasks. |
| Base-fork overlay packaging | Patch/build workflow that keeps the gfx906 inference fork untouched while adding insight endpoints. |

## Notes

- mathdb is AGPL-3.0-or-later. This repo currently contains original code and references; avoid copying mathdb source files verbatim. If we import mathdb code directly, we must make the licensing implications explicit.
- All dataset entries used for training/eval must carry source+license in `DATA.md` and per-task manifest fields.
