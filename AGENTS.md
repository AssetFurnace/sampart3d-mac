# sampart3d-mac repo rules

- Keep upstream `SAMPart3D/` untracked (cloned by `setup_mac.sh` at pinned commit) and store all upstream changes as clean unified diffs under `patches/`.
- Small, reversible commits; update `CHANGELOG.md` under `## [Unreleased]` in every commit.
- Keep `sampart3d_runner.py` and `render_16views.py` device-agnostic (`cuda` / `mps` / `cpu`) with explicit `weights_dir` so they can be reused cleanly in Cloud and the local free app.
