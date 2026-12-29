# Changelog

## [Unreleased]
- Gemini Neon: Tighten `README.md` for first-time readers (remove A40 comparison, state download sizes upfront, explain `--scales`, fix `.venv/bin/python` in recluster snippet, add Windows/Linux CUDA note).
- Gemini Neon: Add 4-character hero showcase image (`assets/hero.png`) showing input GLBs and split parts for Viking, Ranger, Healer, and Paladin in `README.md`.
- Gemini Neon: Polish `README.md` for public release with updated `bfloat16` MLX benchmarks, selectable `parts_<scale>.glb` output docs, SEO keywords, and AssetFurnace links.
- Gemini Neon: Export textured multi-node `parts_<scale>.glb` (`part_00`, `part_01`, ...) alongside `mesh_<scale>.glb` in `sampart3d_runner.py` so every segmented part is directly selectable and movable in Blender / game engines.
- Gemini Neon: Enable mixed-precision `bfloat16` matmuls (with `float32` master weights + loss) in `mlx_mlp.py` (~38% faster MLX MLP loop on Apple Silicon M5: `4.97s -> 3.60s` per 50 iters).
- Gemini Neon: Update `README.md` with verified MLX + `--fast` Paladin benchmark (`3.9 min` core total, matching A40 `4.2 min`).
- Gemini Neon: Enable multi-core `n_jobs=-1` for `sklearn.cluster.HDBSCAN` (with clean fallback for `cuML` on CUDA).
- Gemini Neon: Pass `inputs=state, outputs=state` to `mx.compile` in `mlx_mlp.py` and add compiled `train_step` unit test in `tests/test_mlx_mlp.py`.
- Gemini Neon: Add `--sam-points` and `--fast` (`points_per_side=24`) CLI/API options to `sampart3d_runner.py` for ~40% faster SAM mask extraction while keeping `sam-vit-huge`.
- Gemini Neon: Wire compiled MLX MLP trainer (`mlx_mlp.py`) into `sampart3d_runner.py` (auto-enabled on Apple Silicon MPS, `--no-mlx` fallback) and add `mlx` to `setup_mac.sh`.
- Gemini Neon: Add compiled Apple MLX per-object MLP trainer (`mlx_mlp.py`) and parity unit tests (`tests/test_mlx_mlp.py`) with fast NumPy pixel sampling, 1D quantile LUT, `mx.compile` AdamW + OneCycleLR, and exact PyTorch `state_dict` weight round-trip.
- Gemini Neon: Add `README.md` with Quickstart, verified Apple Silicon benchmark table, patch breakdown, and reusable Python API docs.
- Gemini Neon: Handle scikit-learn `HDBSCAN` + NumPy 2.x `traverse_upwards` `TypeError` fallback when `cluster_selection_epsilon` merges to root, and set `copy=True`.
- Gemini Neon: Cache valid pixel coordinates per view in `SAMPart3DDataset16Views` and batch host-to-device transfer in `get_data` (eliminates 90x `torch.nonzero` GPU scans and 270 tiny transfers per training iteration).
- Gemini Neon: Replace `(num_pairs, 384)` pair gathers (~6 GB/iter) in `SAMPart3D.get_loss` with batched `torch.bmm` pairwise Euclidean distances (`23 MB/iter`, zero dynamic `torch.where` syncs on MPS); verified `< 1e-5` parity in `tests/test_mps_compat.py`.
- Gemini Neon: Normalize SAM `mask-generation` outputs across `transformers 4.x` (`np.ndarray`) and `5.x` (`torch.Tensor`).
- Gemini Neon: Patch `torchvision.ops.nms` dtype mismatch (`boxes` float32 vs `scores` float16) when running Hugging Face SAM in float16 on MPS/CUDA.
- Gemini Neon: Cast `float64` tensors to `float32` before `.to(mps)` in `dataset_render_16views.py` and `SAMPart3D.py` to avoid MPS float64 conversion errors.
- Gemini Neon: Add one-command macOS wrapper scripts (`setup_mac.sh`, `run_mac.sh`) matching `squadgen-mac` conventions.
- Gemini Neon: Add device-agnostic `sampart3d_runner.py` Python API & CLI (`segment_mesh`, `recluster_scales`, `download_weights`) supporting MPS, CUDA, and CPU with explicit `weights_dir` for standalone, Cloud, and local free app reuse.
- Gemini Neon: Enable `float16` SAM mask generation on MPS/CUDA by default (`SAMPART3D_SAM_FP16`, configurable `SAMPART3D_SAM_POINTS_PER_SIDE`) and log SAM exceptions instead of silently swallowing them.
- Gemini Neon: Optimize `SAMPart3D.get_loss` by replacing the `(B*P, B*P)` `torch.kron` mask with a mathematically identical batched `(B, P, P)` block mask (90x less memory & pair compute) and reusing `instance_base` across `loss_1` and `loss_3` (33% fewer MLP passes); verified `< 1e-6` parity in `tests/test_mps_compat.py`.
- Gemini Neon: Add Apple Silicon MPS compatibility patch (`patches/sampart3d-mps.patch`) and unit tests (`tests/test_mps_compat.py`): pure-PyTorch `SubMConv3d`, `segment_csr`, `PyTorchMLP`, SciPy `knn_query`, fused SDPA attention, `sklearn.cluster.HDBSCAN`, and `trimesh` point-cloud export. Verified `PTv3-object` forward on MPS (`N=15000` in `3.30s`, `0` NaNs).
- Gemini Neon: Add zero-Blender ModernGL 16-view RGB + float32 Z-depth renderer (`render_16views.py`, verified median 3D depth error `0.0011` on Paladin).
- Gemini Neon: Initialize `sampart3d-mac` repo scaffold (`LICENSE`, `.gitignore`, `AGENTS.md`, `CHANGELOG.md`).
