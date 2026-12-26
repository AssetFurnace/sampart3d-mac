"""
Clean, device-agnostic SAMPart3D runner (Apple Silicon MPS / CUDA / CPU).

Designed for 3 targets:
  1. Standalone Mac CLI (`./run_mac.sh` / `python sampart3d_runner.py`)
  2. AssetFurnace Cloud GPU workers (auto-uses CUDA if available)
  3. AssetFurnace local free app (explicit `weights_dir`, zero Blender required)

Outputs under `<out_dir>`:
  - `renders/`              16 RGBA views + float32 depth + meta.json
  - `model/mlp.pth`         trained per-object MLP + scale statistics (for ~5s re-clustering)
  - `results/mesh_<s >.npy` per-face integer part labels (length == len(mesh.faces))
  - `results/mesh_<s >.glb` colored part-segmented mesh
  - `timing.json`           per-stage timings & part counts
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Union

# Ensure vendored SAMPart3D is importable
_ROOT = Path(__file__).resolve().parent
_SAMPART_DIR = _ROOT / "SAMPart3D"
if str(_SAMPART_DIR) not in sys.path:
    sys.path.insert(0, str(_SAMPART_DIR))

import matplotlib.colors as mcolors
import numpy as np
from sklearn.preprocessing import QuantileTransformer
import torch
import torch.nn as nn
import trimesh

try:
    from cuml.cluster.hdbscan import HDBSCAN
except ImportError:
    from sklearn.cluster import HDBSCAN

from pointcept.datasets.dataset_render_16views import SAMPart3DDataset16Views
from pointcept.models.SAMPart3D import SAMPart3D
from pointcept.models.utils.mps_compat import get_device, knn_query
from render_16views import render_16views
try:
    from mlx_mlp import MLX_AVAILABLE, train_mlp_mlx
except ImportError:
    MLX_AVAILABLE = False
    train_mlp_mlx = None


DEFAULT_PTV3_REPO = "yhyang-myron/SAMPart3D"
DEFAULT_PTV3_FILE = "ptv3-object.pth"
DEFAULT_SAM_MODEL = "facebook/sam-vit-huge"


def download_weights(
    weights_dir: Union[str, Path],
    sam_model: str = DEFAULT_SAM_MODEL,
    include_sam: bool = False,
) -> Path:
    """Download pretrained PTv3-object weights (432 MB, MIT) into weights_dir."""
    from huggingface_hub import hf_hub_download, snapshot_download

    wdir = Path(weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    ptv3_path = wdir / DEFAULT_PTV3_FILE
    if not ptv3_path.is_file():
        hf_hub_download(
            repo_id=DEFAULT_PTV3_REPO,
            filename=DEFAULT_PTV3_FILE,
            local_dir=str(wdir),
        )
    if include_sam:
        snapshot_download(repo_id=sam_model)
    return ptv3_path


def _make_quantile_func(scales: torch.Tensor, distribution: str = "normal"):
    scales_np = scales.flatten()
    scales_np = scales_np[(scales_np > 0) & (scales_np < 2.0)].detach().cpu().numpy()
    qt = QuantileTransformer(output_distribution=distribution)
    qt.fit(scales_np.reshape(-1, 1))

    def _transform(s: torch.Tensor) -> torch.Tensor:
        out = qt.transform(s.detach().cpu().numpy())
        return torch.from_numpy(out.astype(np.float32)).to(s.device)

    return _transform


def _build_model(device: torch.device, ptv3_ckpt: Optional[Path] = None) -> SAMPart3D:
    backbone_cfg = dict(
        type="PTv3-obj",
        in_channels=9,
        order=["z", "z-trans", "hilbert", "hilbert-trans"],
        stride=(),
        enc_depths=(3, 3, 3, 6, 16),
        enc_channels=(32, 64, 128, 256, 384),
        enc_num_head=(2, 4, 8, 16, 24),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.0,
        shuffle_orders=False,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=(device.type == "cuda"),
        upcast_attention=False,
        upcast_softmax=False,
        cls_mode=False,
    )
    model = SAMPart3D(
        backbone=backbone_cfg,
        backbone_dim=384,
        output_dim=384,
        pcd_feat_dim=9,
        freeze_backbone=True,
        max_grouping_scale=2,
        use_hierarchy_losses=True,
    )
    if ptv3_ckpt is not None:
        ckpt = torch.load(str(ptv3_ckpt), map_location="cpu", weights_only=False)
        weight = OrderedDict()
        for k, v in ckpt["state_dict"].items():
            if k.startswith("module."):
                k = k[7:]
            weight["backbone." + k] = v
        missing, unexpected = model.load_state_dict(weight, strict=False)
        backbone_missing = [k for k in missing if k.startswith("backbone.")]
        if backbone_missing:
            raise RuntimeError(f"Missing PTv3 backbone keys: {backbone_missing[:5]}")
    model.to(device)
    model.device = device
    return model


def _build_palette(seed: int = 42) -> List[np.ndarray]:
    hex_colors = list(mcolors.CSS4_COLORS.values())
    rgb = [
        np.array(mcolors.to_rgb(c), dtype=np.float32)
        for c in hex_colors
        if c not in ("#000000", "#FFFFFF")
    ]

    def _lum(c):
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    rgb = [c for c in rgb if 0.4 < _lum(c) < 0.8]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rgb))
    return [rgb[i] for i in idx]


def _default_transforms():
    return [
        dict(type="NormalizeCoord"),
        dict(type="CenterShift", apply_z=True),
        dict(
            type="GridSample",
            grid_size=0.01,
            keys=("coord", "color", "normal", "origin_coord", "face_index"),
            hash_type="fnv",
            mode="train",
            return_grid_coord=True,
            return_inverse=True,
        ),
        dict(type="CenterShift", apply_z=False),
        dict(type="NormalizeColor"),
        dict(type="ToTensor"),
        dict(
            type="Collect",
            keys=("coord", "grid_coord", "inverse", "origin_coord", "face_index"),
            feat_keys=("coord", "normal", "color"),
        ),
    ]


def export_split_parts_glb(
    mesh: trimesh.Trimesh,
    face_labels: np.ndarray,
    out_path: Union[str, Path],
) -> int:
    """
    Export a multi-node .glb where each part ID is its own selectable/movable
    object (`part_00`, `part_01`, ...) preserving the original mesh UVs/textures.
    Returns the number of exported part nodes.
    """
    scene = trimesh.Scene()
    unique_ids, counts = np.unique(face_labels, return_counts=True)
    # Largest parts first for clean outliner ordering
    order = np.argsort(-counts)
    exported = 0
    for idx in order:
        cid = int(unique_ids[idx])
        face_idx = np.nonzero(face_labels == cid)[0]
        if len(face_idx) == 0:
            continue
        sub = mesh.submesh([face_idx], append=True)
        if sub is None or len(sub.faces) == 0:
            continue
        name = f"part_{exported:02d}"
        scene.add_geometry(sub, node_name=name, geom_name=name)
        exported += 1
    scene.export(str(out_path))
    return exported


def _cluster_and_export(
    model: SAMPart3D,
    dataset: SAMPart3DDataset16Views,
    mesh: trimesh.Trimesh,
    scales: Sequence[float],
    results_dir: Path,
    device: torch.device,
    split_parts: bool = True,
) -> Dict[str, dict]:
    results_dir.mkdir(parents=True, exist_ok=True)
    palette = _build_palette(seed=42)
    pcd_inverse = dataset.pcd_inverse
    face_index = dataset.face_index[pcd_inverse]
    input_dict = dataset.val_data()

    model.eval()
    scale_summary: Dict[str, dict] = {}
    for scale in scales:
        t0 = time.perf_counter()
        with torch.no_grad():
            input_dict["scale"] = float(scale)
            instance_feat = model(input_dict).detach().cpu().numpy()

        try:
            clusterer = HDBSCAN(
                cluster_selection_epsilon=0.1,
                min_samples=30,
                min_cluster_size=30,
                allow_single_cluster=False,
                copy=True,
                n_jobs=-1,
            ).fit(instance_feat)
        except TypeError:
            # Known scikit-learn HDBSCAN + NumPy 2.x bug when epsilon_search reaches root
            # (or cuML HDBSCAN which does not accept n_jobs/copy)
            try:
                clusterer = HDBSCAN(
                    cluster_selection_epsilon=0.0,
                    min_samples=30,
                    min_cluster_size=30,
                    allow_single_cluster=True,
                    copy=True,
                    n_jobs=-1,
                ).fit(instance_feat)
            except TypeError:
                clusterer = HDBSCAN(
                    cluster_selection_epsilon=0.1,
                    min_samples=30,
                    min_cluster_size=30,
                    allow_single_cluster=False,
                ).fit(instance_feat)
        labels = clusterer.labels_.copy()

        invalid_mask = labels == -1
        if invalid_mask.sum() > 0:
            if invalid_mask.sum() == len(invalid_mask):
                labels = np.zeros_like(labels)
            else:
                coord = input_dict["obj"]["coord"].to(device).contiguous().float()
                valid_coord = coord[~invalid_mask]
                invalid_coord = coord[invalid_mask]
                indices, _ = knn_query(
                    1,
                    valid_coord,
                    torch.tensor(valid_coord.shape[0], device=device),
                    invalid_coord,
                    torch.tensor(invalid_coord.shape[0], device=device),
                )
                labels[invalid_mask] = labels[~invalid_mask][indices[:, 0].cpu().numpy()]

        pt_labels = labels[pcd_inverse]
        num_faces = len(mesh.faces)
        num_labels = int(pt_labels.max()) + 1
        votes = np.zeros((num_faces, num_labels), dtype=np.int32)
        np.add.at(votes, (face_index, pt_labels), 1)

        max_votes_labels = np.argmax(votes, axis=1)
        max_votes_labels[np.all(votes == 0, axis=1)] = -1

        valid_mask = max_votes_labels != -1
        mesh_group = max_votes_labels.copy()
        if not np.all(valid_mask) and np.any(valid_mask):
            face_centroids = torch.tensor(
                mesh.triangles_center, device=device, dtype=torch.float32
            ).contiguous()
            valid_c = face_centroids[valid_mask]
            invalid_c = face_centroids[~valid_mask]
            indices, _ = knn_query(
                1,
                valid_c,
                torch.tensor(valid_c.shape[0], device=device),
                invalid_c,
                torch.tensor(invalid_c.shape[0], device=device),
            )
            mesh_group[~valid_mask] = mesh_group[valid_mask][indices[:, 0].cpu().numpy()]
        elif not np.any(valid_mask):
            mesh_group[:] = 0

        npy_path = results_dir / f"mesh_{scale}.npy"
        np.save(npy_path, mesh_group.astype(np.int32))

        # Colored mesh export (.glb)
        colored = mesh.copy()
        colors_rgba = np.zeros((num_faces, 4), dtype=np.uint8)
        for cid in range(num_labels):
            c = (palette[cid % len(palette)] * 255.0).astype(np.uint8)
            colors_rgba[mesh_group == cid, :3] = c
            colors_rgba[mesh_group == cid, 3] = 255
        colored.visual = trimesh.visual.ColorVisuals(mesh=colored, face_colors=colors_rgba)
        glb_path = results_dir / f"mesh_{scale}.glb"
        colored.export(str(glb_path))

        parts_glb_path = None
        if split_parts:
            parts_glb_path = results_dir / f"parts_{scale}.glb"
            export_split_parts_glb(mesh, mesh_group, parts_glb_path)

        dt = time.perf_counter() - t0
        n_parts = int(len(np.unique(mesh_group)))
        scale_summary[str(scale)] = {
            "num_parts": n_parts,
            "seconds": round(dt, 2),
            "labels_npy": str(npy_path),
            "colored_glb": str(glb_path),
            "parts_glb": str(parts_glb_path) if parts_glb_path else None,
        }
        print(f"  [scale {scale}] {n_parts} parts ({dt:.1f}s) -> {glb_path.name}")

    return scale_summary


def segment_mesh(
    mesh_path: Union[str, Path],
    out_dir: Union[str, Path],
    weights_dir: Union[str, Path] = _ROOT / "ckpts",
    scales: Sequence[float] = (0.0, 0.5, 1.0, 1.5),
    iters: int = 500,
    sample_num: int = 15000,
    pixels_per_image: int = 256,
    batch_size: int = 90,
    sam_model: str = DEFAULT_SAM_MODEL,
    sam_points_per_side: int = 32,
    device: Optional[str] = None,
    renders_dir: Optional[Union[str, Path]] = None,
    use_mlx: bool = True,
) -> dict:
    """
    End-to-end SAMPart3D segmentation on a single mesh (.glb / .obj / .ply).
    """
    t_total = time.perf_counter()
    dev = get_device(device)
    os.environ["SAMPART3D_DEVICE"] = str(dev)
    os.environ["SAMPART3D_SAM_MODEL"] = sam_model
    os.environ["SAMPART3D_SAM_POINTS_PER_SIDE"] = str(int(sam_points_per_side))

    mesh_path = Path(mesh_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    oid = mesh_path.stem

    # Ensure .glb input for SAMPart3DDataset16Views (convert .obj/.ply if needed)
    mesh_root = out_dir / "_mesh"
    mesh_root.mkdir(parents=True, exist_ok=True)
    glb_input = mesh_root / f"{oid}.glb"
    if mesh_path.suffix.lower() == ".glb":
        if not glb_input.exists():
            os.symlink(mesh_path, glb_input)
    else:
        m = trimesh.load(str(mesh_path), force="mesh")
        m.export(str(glb_input))

    ptv3_ckpt = download_weights(weights_dir, sam_model=sam_model, include_sam=False)

    # 1. Render 16 views (RGB + linear float32 Z-depth)
    t0 = time.perf_counter()
    data_root = out_dir / "_renders"
    view_dir = data_root / oid
    if renders_dir is not None:
        view_dir = Path(renders_dir).resolve()
        data_root = view_dir.parent
        oid = view_dir.name
    elif not (view_dir / "meta.json").is_file():
        print(f"[1/4] Rendering 16 views via ModernGL -> {view_dir}")
        render_16views(str(glb_input), str(view_dir), resolution=512)
    t_render = time.perf_counter() - t0
    print(f"  16-view render: {t_render:.2f}s")

    # 2. Load mesh + extract SAM 2D masks & 3D pixel-to-point mapping
    t0 = time.perf_counter()
    print(f"[2/4] Extracting SAM 2D masks ({sam_model}) on {dev}...")
    dataset = SAMPart3DDataset16Views(
        split="train",
        data_root=str(data_root),
        mesh_root=str(mesh_root),
        oid=oid,
        sample_num=sample_num,
        pixels_per_image=pixels_per_image,
        batch_size=batch_size,
        transform=_default_transforms(),
        extent_scale=10.0,
    )
    t_sam = time.perf_counter() - t0
    print(f"  SAM + 3D mapping: {t_sam:.1f}s")

    # 3. Build model + run PTv3 once + train per-object MLP
    t0 = time.perf_counter()
    mlp_backend = "mlx" if (use_mlx and dev.type == "mps" and MLX_AVAILABLE) else str(dev)
    print(f"[3/4] Running PTv3-object ({dev}) + training MLP ({iters} iters, backend={mlp_backend})...")
    model = _build_model(dev, ptv3_ckpt=ptv3_ckpt)
    model.scale_statistics = nn.Parameter(
        dataset.scale_3d_statistics.to(dev), requires_grad=False
    )
    model.quantile_transformer = _make_quantile_func(dataset.scale_3d_statistics)

    t_ptv3 = 0.0
    if mlp_backend == "mlx":
        # Run PTv3-object once on MPS, then free MPS cache and run compiled MLX MLP
        t_p = time.perf_counter()
        data_dict = {
            k: (v.float().to(dev) if (isinstance(v, torch.Tensor) and v.dtype == torch.float64) else (v.to(dev) if isinstance(v, torch.Tensor) else v))
            for k, v in dataset.object.items()
        }
        data_dict["grid_size"] = 0.01
        with torch.no_grad():
            model.backbone.eval()
            model.init_feat = model.backbone(data_dict).feat.detach()
            del model.backbone
        if dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        t_ptv3 = time.perf_counter() - t_p
        print(f"  PTv3-object forward: {t_ptv3:.2f}s")
        train_mlp_mlx(
            model,
            dataset,
            iters=iters,
            lr=1e-4,
            weight_decay=1e-8,
            max_grouping_scale=2.0,
            use_hierarchy_losses=True,
        )
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=1e-8)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=1e-4,
            total_steps=iters,
            pct_start=0.1,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=10.0,
        )

        for step in range(iters):
            model.train()
            t_step = time.perf_counter()
            loss_dict = model(dataset.get_data(0))
            if step == 0:
                t_ptv3 = time.perf_counter() - t_step
                print(f"  PTv3-object forward + iter 0: {t_ptv3:.2f}s")
            loss = loss_dict["instance_loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            if step % 50 == 0 or step == iters - 1:
                print(
                    f"  iter {step:4d}/{iters} | loss={loss.item():.4f} "
                    f"(pos={loss_dict['instance_loss_1'].item():.3f}, "
                    f"hier={loss_dict['instance_loss_2'].item():.3f}, "
                    f"neg={loss_dict['instance_loss_3'].item():.3f})"
                )

    t_mlp = time.perf_counter() - t0
    print(f"  PTv3 + MLP ({iters} iters, {mlp_backend}): {t_mlp:.1f}s")

    # Save MLP checkpoint + init_feat so re-clustering new scales takes seconds
    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    mlp_ckpt_path = model_dir / "mlp.pth"
    torch.save(
        {
            "iters": iters,
            "state_dict": model.state_dict(),
            "init_feat": model.init_feat.detach().cpu(),
        },
        str(mlp_ckpt_path),
    )

    # 4. Cluster at requested scales & export .npy + colored .glb
    t0 = time.perf_counter()
    print(f"[4/4] Clustering scales {list(scales)} with HDBSCAN...")
    mesh = trimesh.load(str(glb_input))
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    results_dir = out_dir / "results"
    scale_summary = _cluster_and_export(model, dataset, mesh, scales, results_dir, dev)
    t_cluster = time.perf_counter() - t0
    t_all = time.perf_counter() - t_total

    timing = {
        "device": str(dev),
        "mlp_backend": mlp_backend,
        "mesh": str(mesh_path),
        "num_faces": int(len(mesh.faces)),
        "sam_model": sam_model,
        "sam_points_per_side": int(sam_points_per_side),
        "iters": iters,
        "render_16views_s": round(t_render, 2),
        "sam_and_mapping_s": round(t_sam, 2),
        "ptv3_first_step_s": round(t_ptv3, 2),
        "mlp_train_s": round(t_mlp, 2),
        "clustering_s": round(t_cluster, 2),
        "total_s": round(t_all, 2),
        "scales": scale_summary,
        "mlp_checkpoint": str(mlp_ckpt_path),
    }
    (out_dir / "timing.json").write_text(json.dumps(timing, indent=2))
    print(f"\nDone in {t_all:.1f}s! Outputs -> {results_dir}")
    return timing


def recluster_scales(
    out_dir: Union[str, Path],
    scales: Sequence[float],
    device: Optional[str] = None,
) -> Dict[str, dict]:
    """
    Re-cluster an already-segmented run at new scales in seconds without rerunning
    SAM, PTv3, or MLP training. Reads `<out_dir>/model/mlp.pth` and `_mesh/*.glb`.
    """
    dev = get_device(device)
    out_dir = Path(out_dir).resolve()
    ckpt_path = out_dir / "model" / "mlp.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"MLP checkpoint not found: {ckpt_path}")

    mesh_files = list((out_dir / "_mesh").glob("*.glb"))
    if not mesh_files:
        raise FileNotFoundError(f"Cached input mesh not found under {out_dir / '_mesh'}")
    glb_input = mesh_files[0]
    oid = glb_input.stem

    data_root = out_dir / "_renders"
    dataset = SAMPart3DDataset16Views(
        split="val",
        data_root=str(data_root),
        mesh_root=str(out_dir / "_mesh"),
        oid=oid,
        sample_num=15000,
        transform=_default_transforms(),
        extent_scale=10.0,
    )

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model = _build_model(dev, ptv3_ckpt=None)
    model.scale_statistics = nn.Parameter(
        ckpt["state_dict"]["scale_statistics"].to(dev), requires_grad=False
    )
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.init_feat = ckpt["init_feat"].to(dev)
    model.quantile_transformer = _make_quantile_func(model.scale_statistics)

    mesh = trimesh.load(str(glb_input))
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    return _cluster_and_export(model, dataset, mesh, scales, out_dir / "results", dev)


def main():
    parser = argparse.ArgumentParser(
        description="Run SAMPart3D 3D part segmentation on Apple Silicon MPS / CUDA / CPU"
    )
    parser.add_argument("mesh", nargs="?", help="Path to input .glb, .obj, or .ply mesh")
    parser.add_argument("--out", "-o", required=True, help="Output directory")
    parser.add_argument(
        "--weights-dir",
        default=str(_ROOT / "ckpts"),
        help="Directory for ptv3-object.pth cache",
    )
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[0.0, 0.5, 1.0, 1.5],
        help="Grouping scales to cluster (smaller = more fine-grained parts)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=500,
        help="Per-object MLP training iterations (500 matches 1200 quality ~2x faster)",
    )
    parser.add_argument(
        "--sam-model",
        default=DEFAULT_SAM_MODEL,
        help="Hugging Face SAM model ID (default: facebook/sam-vit-huge)",
    )
    parser.add_argument(
        "--sam-points",
        type=int,
        default=32,
        help="SAM grid points_per_side (32=default quality, 24=~44%% fewer decoder passes)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast preset: sets --sam-points 24 (keeps sam-vit-huge quality with ~40%% faster SAM)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override device (mps / cuda / cpu; default: auto)",
    )
    parser.add_argument(
        "--no-mlx",
        action="store_true",
        help="Disable Apple MLX MLP acceleration and use PyTorch MPS/CPU instead",
    )
    parser.add_argument(
        "--recluster",
        action="store_true",
        help="Skip rendering/SAM/training and re-cluster --out at --scales using saved model/mlp.pth",
    )
    args = parser.parse_args()
    if args.recluster:
        recluster_scales(out_dir=args.out, scales=args.scales, device=args.device)
    else:
        if not args.mesh:
            parser.error("mesh is required unless --recluster is passed")
        sam_pts = 24 if args.fast and args.sam_points == 32 else args.sam_points
        segment_mesh(
            mesh_path=args.mesh,
            out_dir=args.out,
            weights_dir=args.weights_dir,
            scales=args.scales,
            iters=args.iters,
            sam_model=args.sam_model,
            sam_points_per_side=sam_pts,
            device=args.device,
            use_mlx=(not args.no_mlx),
        )


if __name__ == "__main__":
    main()
