# Server scripts (base-fork overlay)

These scripts keep figtree-insight changes separate from the base inference fork.

- `apply_patch.sh` — clone/copy pinned base-fork checkout, apply `server/patch/*.patch`, configure build.
- `run_insights_server.sh` — run the patched binary on a dev port (or production port for demo cutover).

TODO (implementation): generate patch against the pinned base-fork commit after adding:
- insight registry
- crystal-layer suffix replay injection
- `/insights/capabilities`, `/insights/register`, `/insights/logprob`, `/insights/loss`

Safety: never modify the base fork checkout in place; build in a separate dir.
