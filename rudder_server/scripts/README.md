# Server scripts (base-fork overlay)

These scripts keep figtree-insight changes separate from the base inference fork.

- `apply_patch.sh` — copies the pinned base-fork checkout to a clean build
  tree, applies an overlay diff, and prints the cmake/build steps. Use
  `--patch server/patch/insight-v2.diff` (the canonical overlay) or apply the
  reproducible scripts `patch_cvec.py` + `patch_logprob_task.py` by hand:

  ```bash
  bash server/scripts/apply_patch.sh \
    --furnace <furnace-checkout> \
    --build <new-build-dir> \
    --patch server/patch/insight-v2.diff
  ```

  Then configure the build with the same HIP flags as the base gfx906 build
  and make sure `GGML_CUDA_FA_QUANTS` includes `q8_0-q5_0` (launcher runs
  `-ctk q8_0 -ctv q5_0`). See `server/patch/README.md` and `STATUS.md`.
- `run_insights_server.sh` — runs the patched binary on a DEV port. Pass the
  usual flags via and remember `--no-mtp`:

  ```bash
  MODEL=<model.gguf> PORT=8082 bash server/scripts/run_insights_server.sh \
    --bin <build-dir>/build-hip/bin/llama-server \
    -fa on -ctk q8_0 -ctv q5_0 --no-mtp
  ```

- `env_report.sh` — portable environment report (local host + optional remote
  inference-server check via env vars). Handy for run-manifest provenance.

Safety: never modify the base fork checkout in place; build in a separate dir;
dev ports only, and restore baseline on the production port after any planned
demo window.
