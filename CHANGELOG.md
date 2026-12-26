# Changelog

## [Unreleased]
- Gemini Neon: Add Apple Silicon MPS compatibility patch (`patches/sampart3d-mps.patch`) and unit tests (`tests/test_mps_compat.py`): pure-PyTorch `SubMConv3d`, `segment_csr`, `PyTorchMLP`, SciPy `knn_query`, fused SDPA attention, `sklearn.cluster.HDBSCAN`, and `trimesh` point-cloud export. Verified `PTv3-object` forward on MPS (`N=15000` in `3.30s`, `0` NaNs).
- Gemini Neon: Add zero-Blender ModernGL 16-view RGB + float32 Z-depth renderer (`render_16views.py`, verified median 3D depth error `0.0011` on Paladin).
- Gemini Neon: Initialize `sampart3d-mac` repo scaffold (`LICENSE`, `.gitignore`, `AGENTS.md`, `CHANGELOG.md`).
