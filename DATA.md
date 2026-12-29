# Data

## v0.1 demo set

### `data/tasks/kr10.jsonl`

- 10 small C tasks inspired by classic K&R-style exercises.
- Fields: `id, prompt, gold_solution, tests[{stdin,stdout}], compile_cmd, tags, source, license, split`.
- Splits: `train` (2) / `heldout` (8) in the initial file (small; adjust as needed, but keep heldout fixed for reported runs).
- Validation: every gold solution compiles with `gcc -Wall -Wextra -Werror -O2 -pipe` and passes its tests (`python3 -m bench.validate --tasks data/tasks/kr10.jsonl`).

Provenance: prompts and tests authored for this demo; problem forms inspired by common K&R exercises. Reference solution repos consulted for exercise selection (see ATTRIBUTION): mathsyouth/the-c-programming-language-solutions, andrewsuzuki/kr-solutions, Elyasin/K-and-R-solutions, andyps/kr-c-book-solutions.

## Recommended expansion sources

| Source | Why useful | License | How to use |
|---|---|---|---|
| Incept5-AI/languages-benchmark | C challenges with reference solutions/tests; easy pass-rate scoring | Apache-2.0 | Import C subset; pin commit; keep upstream tests/solutions attributed |
| pmorvalho/C-Pack-IPAs | 25 intro C IPAs, in/out tests, reference implementations, correct/incorrect submissions | MIT | Start Lab02/Lab03; use tests + reference implementations; useful for repair trajectories |
| facebookresearch/ExeBench | Real-world compilable/executable C functions with I/O examples | see upstream | Filter to small self-contained functions after core loop works |
| matis35/cf-synt_big (HF) | Synthetic C functions with intentional bugs+fixes | see HF card | Repair/distillation pairs |

## Data hygiene rules

- Every training/eval example has prompt + gold solution + automated check (compile + tests).
- Prefer self-contained single-file programs (`gcc` one-liner).
- Pin upstream dataset commits/hashes in manifests.
- Hold out test tasks never seen during insight training/distillation.
- Record source/license per task in manifest.
