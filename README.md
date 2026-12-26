# SAMPart3D on Apple Silicon (macOS MPS + ModernGL)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/EuY9cQTRUt)

Native **Apple Silicon (macOS MPS + ModernGL)** port and device-agnostic runner for [`Pointcept/SAMPart3D`](https://github.com/Pointcept/SAMPart3D) with **zero CUDA dependencies and zero Blender requirement**.

Upstream SAMPart3D targets Linux + NVIDIA CUDA (`spconv`, `pointops`, `tiny-cuda-nn`, `flash-attn`, `cuML`, `open3d`) plus a local Blender 4.0 install for 16-view rendering. This repo automates cloning upstream, applying clean unified diffs under [`patches/`](patches/), rendering 16 textured RGB + exact linear Z-depth views via ModernGL in ~1 second, and running full 3D semantic part segmentation locally on Apple Silicon unified memory (or CUDA/CPU via the same Python API).

## Quickstart

**Prerequisites:** macOS on Apple Silicon, `git`, and `uv` (or `python3.11`).

```bash
git clone https://github.com/AssetFurnace/sampart3d-mac.git
cd sampart3d-mac

# Clones upstream Pointcept/SAMPart3D, applies Mac/MPS patches, creates .venv,
# and downloads ptv3-object.pth (~452 MB, MIT).
./setup_mac.sh

# Segment any .glb, .obj, or .ply mesh (downloads facebook/sam-vit-huge on first run)
./run_mac.sh /path/to/model.glb my_model --iters 500 --scales 0.0 0.5 1.0 --fast

# Re-cluster at any new scale in seconds (no retraining!)
python sampart3d_runner.py --recluster --out results/my_model --scales 0.2 0.35 0.75
```

Outputs land under `results/<run_name>/`:
- `results/mesh_<scale>.npy`: per-face integer part IDs (`len == len(mesh.faces)`)
- `results/mesh_<scale>.glb`: color-coded segmented 3D mesh
- `model/mlp.pth`: trained per-object MLP checkpoint (enables fast `--recluster`)
- `timing.json`: per-stage timings and part counts

## Verified Apple Silicon Benchmark

Tested on a 32 GB Apple Silicon Mac (`torch 2.16.0` MPS + `mlx 0.33.0`, `iters=500`, `facebook/sam-vit-huge` FP16):

| Stage | Baseline (MPS) | Optimized (MLX + `--fast`) | Notes |
|---|---:|---:|---|
| 16-view RGB + linear Z-depth | 1.0 s | **0.9 s** | ModernGL (zero Blender; `0.0011` median 3D depth error) |
| SAM 2D masks (`16` views) | 160.4 s | **119.4 s** | FP16 on MPS (`points_per_side=24` vs `32`, same `347` 3D masks) |
| `PTv3-object` backbone (`15k` pts) | 2.95 s | **2.06 s** | Pure-PyTorch `SubMConv3d` + fused SDPA |
| Per-object MLP (`500` iters) | 192.1 s | **111.4 s** | Compiled `mlx` (`mx.compile`) AdamW; loss `0.631 -> 0.034` |
| **Core total (before HDBSCAN)** | **5.9 min** | **3.9 min** | Matches cloud A40 (`4.2 min`) locally on a Mac |
| HDBSCAN (`scale 0.0 / 0.5 / 1.0`) | 16–36 s/scale | **multi-core (`n_jobs=-1`)** | `17 / 10 / 8` clean semantic parts on Paladin |

## What Changed for macOS

All upstream modifications live as clean, inspectable unified diffs under [`patches/sampart3d-mps.patch`](patches/sampart3d-mps.patch):

| Component | Upstream Requirement | macOS Apple Silicon Solution |
|---|---|---|
| Sparse 3D Conv | `spconv.pytorch.SubMConv3d` (CUDA) | Pure-PyTorch `SubMConv3d` with exact `spconv 2.x` `(out_c, kD, kH, kW, in_c)` weights (`< 1e-5` vs dense `conv3d`) |
| Attention | `flash_attn` (CUDA) | PyTorch fused `F.scaled_dot_product_attention` on MPS |
| Point KNN | `pointops.knn_query` (CUDA/C++) | `scipy.spatial.cKDTree` drop-in (`workers=-1`) |
| Scatter Reduce | `torch_scatter.segment_csr` (C++/CUDA) | Pure-PyTorch `segment_csr` (`min/max/mean/sum`) |
| Per-Object MLP | `tinycudann.Network` (`CutlassMLP`) | Pure-PyTorch `PyTorchMLP` (auto-uses `tcnn` on CUDA if installed) |
| Clustering | `cuml.cluster.hdbscan.HDBSCAN` | `sklearn.cluster.HDBSCAN` (with NumPy 2.x root-merge fallback) |
| 16-View Render | Blender 4.0 + `OpenEXR` | Built-in `render_16views.py` via ModernGL (RGBA `.webp` + float32 `.npy` depth) |
| Contrastive Loss | `(B*P, B*P)` `torch.kron` + pair gathers | Batched `(B, P, P)` `torch.bmm` pairwise L2 (90x smaller mask, avoids ~6 GB/iter gathers) |
| Point Cloud I/O | `open3d` | `trimesh.PointCloud` fallback (zero `open3d` dependency) |

## Python API (Reusable in Apps & Cloud Workers)

```python
from sampart3d_runner import download_weights, segment_mesh, recluster_scales

download_weights("./ckpts")
timing = segment_mesh(
    mesh_path="character.glb",
    out_dir="results/character",
    weights_dir="./ckpts",
    scales=(0.0, 0.5, 1.0),
    iters=500,
    device=None,  # auto-selects cuda -> mps -> cpu
)
```

## Credits & License

- **Upstream Paper & Code:** [SAMPart3D: Segment Any Part in 3D Objects](https://arxiv.org/abs/2411.07184) (`Pointcept/SAMPart3D`, MIT License).
- **Pretrained Backbone:** `yhyang-myron/SAMPart3D` (`ptv3-object.pth`, MIT License).
- **2D Masks:** Meta `facebook/sam-vit-huge` (Apache 2.0).
- **macOS Port & Runner:** [AssetFurnace](https://github.com/AssetFurnace) (MIT License, see [LICENSE](LICENSE)).
