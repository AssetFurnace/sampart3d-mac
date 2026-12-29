# SAMPart3D on Apple Silicon (macOS MLX + MPS + ModernGL)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/EuY9cQTRUt)

Run **[`Pointcept/SAMPart3D`](https://github.com/Pointcept/SAMPart3D)** natively on **Apple Silicon Macs (M1/M2/M3/M4/M5)** using **Apple MLX + PyTorch MPS + ModernGL** — with **zero CUDA extensions to compile and zero Blender installation required**.

![SAMPart3D on Apple Silicon — Viking, Ranger, Healer, Paladin](assets/hero.png)

Split any textured **`.glb`, `.obj`, or `.ply`** 3D mesh into clean, selectable semantic parts (`parts_<scale>.glb` with original UVs & textures preserved) ready for **Blender, Godot, Unity, and Unreal Engine**. The same runner is device-agnostic (`cuda` → `mps` → `cpu`), so it also works on **Windows and Linux NVIDIA GPUs** without compiling `spconv`, `pointops`, `tiny-cuda-nn`, `flash-attn`, or `cuML`.

## Why This Port Exists

Upstream SAMPart3D targets Linux + NVIDIA CUDA (`spconv`, `pointops`, `tiny-cuda-nn`, `flash-attn`, `cuML`, `open3d`) plus a local Blender 4.0 + `OpenEXR` install for 16-view rendering.

This repo automates cloning upstream at a pinned commit, applying clean unified diffs under [`patches/`](patches/), rendering 16 textured RGB + exact linear Z-depth views via **ModernGL** in **~0.9 s**, and training the per-object scale-conditioned MLP in compiled **Apple MLX (`bfloat16`)** — running faster on an Apple Silicon Mac (~3.3 min core) than an NVIDIA A40 running upstream (~4.2 min).

## Quickstart

**Prerequisites:** macOS on Apple Silicon (16 GB+ unified memory recommended), `git`, and `uv` (or `python3.11`).

```bash
git clone https://github.com/AssetFurnace/sampart3d-mac.git
cd sampart3d-mac

# Clones upstream Pointcept/SAMPart3D, applies portable MPS/MLX patches, creates .venv,
# and downloads ptv3-object.pth (~452 MB, MIT).
./setup_mac.sh

# Split any .glb, .obj, or .ply mesh into selectable textured parts
# (downloads facebook/sam-vit-huge on first run)
./run_mac.sh /path/to/model.glb my_model --iters 500 --scales 0.0 0.5 1.0 --fast

# Re-cluster at any new granularity (coarse <-> fine) in seconds — no retraining!
python sampart3d_runner.py --recluster --out results/my_model --scales 0.2 0.35 0.75
```

Outputs land under `results/<run_name>/`:
- `results/parts_<scale>.glb`: **multi-node `.glb`** (`part_00`, `part_01`, …) with **original UVs and textures preserved** — import directly into Blender, Godot, Unity, or Unreal to select, hide, move, or re-material individual parts
- `results/mesh_<scale>.glb`: color-coded 3D inspection mesh
- `results/mesh_<scale>.npy`: per-face integer part IDs (`len == len(mesh.faces)`)
- `model/mlp.pth`: saved per-object MLP checkpoint (enables fast `--recluster`)
- `timing.json`: per-stage timings and part counts

## Verified Apple Silicon Benchmarks

Tested on a 32 GB Apple Silicon Mac (`torch` MPS + `mlx` `bfloat16`, `--iters 500 --scales 0.0 0.5 1.0 --fast`, `facebook/sam-vit-huge` FP16, zero CUDA, zero Blender):

| Model | Input Faces | 16-View Render | SAM (`16` views, FP16) | `PTv3` + `500`-iter MLX MLP | Core Total | Parts (`s0.0 / 0.5 / 1.0`) |
|---|---:|---:|---:|---:|---:|---|
| Viking | 990,340 | 0.8 s | 120.7 s | 79.5 s | **3.35 min** | `17 / 15 / 15` |
| Ranger | 19,230 | 0.9 s | 125.1 s | 84.9 s | **3.51 min** | `11 / 6 / 5` |
| Healer | 968,426 | 1.0 s | 116.3 s | 74.8 s | **3.20 min** | `17 / 11 / 9` |
| Paladin *(fp32)* | ~974k | 0.9 s | 119.4 s | 111.4 s | **3.90 min** | `17 / 10 / 8` |

- **Beats cloud A40 baseline:** Upstream 500-iter run on an NVIDIA A40 took **4.2 min**; Apple Silicon `bfloat16` MLX completes the core pipeline in **3.20–3.51 min**.
- **Polycount-independent speed:** Both a 19k-face game mesh and a 990k-face sculpt take ~3.4 min core.
- **Fast granularity slider:** `--recluster` generates any new coarse-to-fine split in seconds using `model/mlp.pth`.

## What Changed for macOS & Portable CUDA

All upstream modifications live as clean, inspectable unified diffs under [`patches/sampart3d-mps.patch`](patches/sampart3d-mps.patch):

| Component | Upstream Requirement | Portable Mac / No-Compile Solution |
|---|---|---|
| Sparse 3D Conv | `spconv.pytorch.SubMConv3d` (CUDA) | Pure-PyTorch `SubMConv3d` with exact `spconv 2.x` `(out_c, kD, kH, kW, in_c)` weights (`< 1e-5` vs dense `conv3d`) |
| Attention | `flash_attn` (CUDA) | PyTorch fused `F.scaled_dot_product_attention` on MPS/CUDA |
| Point KNN | `pointops.knn_query` (CUDA/C++) | `scipy.spatial.cKDTree` drop-in (`workers=-1`) |
| Scatter Reduce | `torch_scatter.segment_csr` (C++/CUDA) | Pure-PyTorch `segment_csr` (`min/max/mean/sum`) |
| Per-Object MLP | `tinycudann.Network` (`CutlassMLP`) | Compiled **Apple MLX** (`mlx_mlp.py`, `mx.compile` + `bfloat16`) on Mac; pure-PyTorch `PyTorchMLP` (or `tcnn` if installed) on CUDA |
| Clustering | `cuml.cluster.hdbscan.HDBSCAN` | Multi-core `sklearn.cluster.HDBSCAN(n_jobs=-1)` with NumPy 2.x root-merge fallback (auto-uses `cuML` if installed) |
| 16-View Render | Blender 4.0 + `OpenEXR` | Built-in [`render_16views.py`](render_16views.py) via ModernGL (CGL on macOS, EGL on headless Linux; `0.0011` median 3D depth error) |
| Contrastive Loss | `(B*P, B*P)` `torch.kron` + pair gathers | Batched `(B, P, P)` `torch.bmm` pairwise L2 (90× smaller mask, avoids ~6 GB/iter gathers — speeds up CUDA too) |
| Point Cloud I/O | `open3d` | `trimesh.PointCloud` (drops 200 MB+ wheel) |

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
    sam_points_per_side=24,
    device=None,  # auto-selects cuda -> mps -> cpu
)

# Later: generate new coarse/fine part splits without retraining
recluster_scales(out_dir="results/character", scales=(0.25, 0.75))
```

## More from AssetFurnace

- **[AssetFurnace (`image-to-3dlab`)](https://github.com/Bingeljell/image-to-3dlab):** open-source local app that turns a picture into a game-ready 3D model, rigged and animated, on your own Mac or PC.
- **[`squadgen-mac`](https://github.com/AssetFurnace/squadgen-mac):** native Apple Silicon port of Microsoft SQuadGen for pure-quad remeshing.
- **Follow along:** join the [Discord](https://discord.gg/EuY9cQTRUt) or follow [@bingeljell on X](https://x.com/bingeljell).

## Credits & License

- **Upstream Paper & Code:** [SAMPart3D: Segment Any Part in 3D Objects](https://arxiv.org/abs/2411.07184) (`Pointcept/SAMPart3D`, MIT License).
- **Pretrained Backbone:** `yhyang-myron/SAMPart3D` (`ptv3-object.pth`, MIT License).
- **2D Masks:** Meta `facebook/sam-vit-huge` (Apache 2.0).
- **Apple Silicon Port & Runner:** [AssetFurnace](https://github.com/AssetFurnace) (MIT License, see [LICENSE](LICENSE)).
