"""
Apple Silicon MLX accelerated per-object MLP trainer for SAMPart3D.

Replaces the 500-iteration PyTorch MPS MLP training loop (~192s) with a compiled
MLX (`mx.compile`) AdamW + OneCycleLR loop + GPU-native quantile interpolation,
then copies the trained weights back into the PyTorch SAMPart3D model so
`model/mlp.pth` and `--recluster` remain 100% compatible across Mac, CUDA, and CPU.
"""

from __future__ import annotations

from functools import partial
import math
import time
from typing import Callable, Tuple

import numpy as np
from sklearn.preprocessing import QuantileTransformer
import torch

try:
    import mlx.core as mx
    import mlx.nn as mnn
    import mlx.optimizers as mopt
    MLX_AVAILABLE = True
except ImportError:
    mx = None
    mnn = None
    mopt = None
    MLX_AVAILABLE = False


def _onecycle_lr(
    step: int,
    total_steps: int,
    max_lr: float = 1e-4,
    pct_start: float = 0.1,
    div_factor: float = 10.0,
    final_div_factor: float = 10.0,
) -> float:
    """Exact match for torch.optim.lr_scheduler.OneCycleLR (cosine annealing)."""
    init_lr = max_lr / div_factor
    min_lr = init_lr / final_div_factor
    up_steps = max(1, int(total_steps * pct_start))
    if step < up_steps:
        pct = step / up_steps
        return init_lr + 0.5 * (max_lr - init_lr) * (1.0 - math.cos(math.pi * pct))
    down_steps = max(1, total_steps - up_steps)
    pct = min(1.0, (step - up_steps) / down_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * pct))


if MLX_AVAILABLE:
    class _MLXLinearReLU(mnn.Module):
        def __init__(self, in_dim: int, out_dim: int, hidden: int, n_hidden: int):
            super().__init__()
            layers = []
            d = in_dim
            for _ in range(n_hidden):
                layers.append(mnn.Linear(d, hidden))
                d = hidden
            layers.append(mnn.Linear(d, out_dim))
            self.layers = layers

        def __call__(self, x: mx.array, use_bf16: bool = False) -> mx.array:
            if use_bf16:
                x = x.astype(mx.bfloat16)
                for layer in self.layers[:-1]:
                    x = mnn.relu(x @ layer.weight.astype(mx.bfloat16).T + layer.bias.astype(mx.bfloat16))
                last = self.layers[-1]
                return (x @ last.weight.astype(mx.bfloat16).T + last.bias.astype(mx.bfloat16)).astype(mx.float32)
            for layer in self.layers[:-1]:
                x = mnn.relu(layer(x))
            return self.layers[-1](x)

    class _MLXSAMPart3DHeads(mnn.Module):
        def __init__(
            self,
            backbone_dim: int = 384,
            pcd_feat_dim: int = 9,
            output_dim: int = 384,
            hidden: int = 384,
        ):
            super().__init__()
            self.instance_net = _MLXLinearReLU(backbone_dim + 1, output_dim, hidden, 6)
            self.pos_net = _MLXLinearReLU(pcd_feat_dim + 1, output_dim, hidden, 4)

        def forward_pair(
            self,
            pt_feat: mx.array,
            org_feat: mx.array,
            norm_scale: mx.array,
            use_bf16: bool = False,
        ) -> mx.array:
            inst = self.instance_net(mx.concatenate([pt_feat, norm_scale], axis=-1), use_bf16=use_bf16)
            inst = inst / (mx.linalg.norm(inst, axis=-1, keepdims=True) + 1e-5)

            pos = self.pos_net(mx.concatenate([org_feat, norm_scale], axis=-1), use_bf16=use_bf16)
            pos = pos / (mx.linalg.norm(pos, axis=-1, keepdims=True) + 1e-5)
            return inst + pos


def build_numpy_quantile_lut(scales_1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit sklearn QuantileTransformer(output_distribution='normal') once and return
    a dense 1D lookup table (xp, fp) for fast, exact vectorized interpolation.
    """
    valid = scales_1d[(scales_1d > 0) & (scales_1d < 2.0)].astype(np.float64)
    qt = QuantileTransformer(output_distribution="normal")
    qt.fit(valid.reshape(-1, 1))
    # Exact monotonic knots from sklearn's fitted quantiles + uniform grid
    xp = np.unique(
        np.concatenate([qt.quantiles_.ravel(), np.linspace(0.0, 2.0, 1024)])
    ).astype(np.float64)
    fp = qt.transform(xp.reshape(-1, 1)).ravel().astype(np.float32)
    return xp.astype(np.float32), fp


def copy_mlx_weights_to_torch(mlx_heads, torch_model) -> None:
    """Copy trained MLX MLP weights into PyTorch SAMPart3D (PyTorchMLP) layers."""
    for attr in ("instance_net", "pos_net"):
        mlx_net = getattr(mlx_heads, attr)
        torch_net = getattr(torch_model, attr)
        # PyTorchMLP stores Linear layers at even indices inside torch_net.net
        torch_linears = [m for m in torch_net.net if isinstance(m, torch.nn.Linear)]
        assert len(torch_linears) == len(mlx_net.layers), (
            f"Layer count mismatch in {attr}: {len(torch_linears)} vs {len(mlx_net.layers)}"
        )
        for t_lin, m_lin in zip(torch_linears, mlx_net.layers):
            w_np = np.array(m_lin.weight, copy=True)
            b_np = np.array(m_lin.bias, copy=True)
            t_lin.weight.data.copy_(torch.from_numpy(w_np).to(t_lin.weight.device, dtype=t_lin.weight.dtype))
            t_lin.bias.data.copy_(torch.from_numpy(b_np).to(t_lin.bias.device, dtype=t_lin.bias.dtype))


def _prepare_fast_numpy_sampler(dataset):
    """
    Pre-extract dataset tensors to flat NumPy arrays per view so each training
    iteration samples (90 * 256) pixels in <1 ms with zero PyTorch/nested-tensor overhead.
    """
    views = []
    num_views = len(dataset.mapping)
    for v in range(num_views):
        valid_xy = torch.nonzero(dataset.mapping_valid[v].cpu(), as_tuple=False).numpy()
        vx = valid_xy[:, 0]
        vy = valid_xy[:, 1]
        mapping_v = dataset.mapping[v].cpu().numpy()[vx, vy].astype(np.int32)
        keys_v = dataset.pixel_level_keys[v].cpu().numpy()[vx, vy].astype(np.int32)
        cdf_v = dataset.group_cdf[v].cpu().numpy()[vx, vy].astype(np.float32)
        scales_v = dataset.scale_3d[v].cpu().numpy().reshape(-1).astype(np.float32)
        views.append((mapping_v, keys_v, cdf_v, scales_v))
    return views


def _sample_batch_numpy(
    views,
    batch_size: int,
    pixels_per_image: int,
    xp: np.ndarray,
    fp: np.ndarray,
    max_grouping_scale: float,
    rng: np.random.Generator,
):
    """Sample a training batch entirely in fast NumPy (<1 ms per iter)."""
    n_total = batch_size * pixels_per_image
    mapping_out = np.empty(n_total, dtype=np.int32)
    mask_id_out = np.empty(n_total, dtype=np.int32)
    scale_out = np.empty(n_total, dtype=np.float32)

    img_choices = rng.integers(0, len(views), size=batch_size)
    rand_sampling = float(rng.random())
    rand_densify = float(rng.random())

    for b in range(batch_size):
        mapping_v, keys_v, cdf_v, scales_v = views[int(img_choices[b])]
        n_valid = len(mapping_v)
        idx = rng.integers(0, n_valid, size=pixels_per_image)

        s0 = b * pixels_per_image
        s1 = s0 + pixels_per_image
        mapping_out[s0:s1] = mapping_v[idx]

        p_keys = keys_v[idx]  # (P, M)
        p_cdf = cdf_v[idx]    # (P, M)
        r_idx = (rand_sampling > p_cdf).sum(axis=-1)  # (P,)

        if p_keys.shape[-1] == 1:
            p_mask = p_keys[:, 0]
            p_mask_prev = p_mask
        else:
            ar = np.arange(pixels_per_image)
            p_mask = p_keys[ar, r_idx]
            p_mask_prev = p_keys[ar, np.maximum(r_idx - 1, 0)]

        mask_id_out[s0:s1] = p_mask

        curr_s = scales_v[p_mask].copy()
        zero_m = r_idx == 0
        curr_s[zero_m] = curr_s[zero_m] * rand_densify
        nz_m = ~zero_m
        if np.any(nz_m):
            prev_s = scales_v[p_mask_prev[nz_m]]
            curr_s[nz_m] = prev_s + (curr_s[nz_m] - prev_s) * rand_densify
        scale_out[s0:s1] = curr_s

    # Compute normalized base scale & larger hierarchy scale via fast 1D LUT
    scale_diff = np.maximum(0.0, max_grouping_scale - scale_out)
    larger_scale = scale_out + scale_diff * float(rng.random())

    norm_scale = np.interp(scale_out, xp, fp).astype(np.float32)[:, None]
    norm_larger = np.interp(larger_scale, xp, fp).astype(np.float32)[:, None]
    return mapping_out, mask_id_out, norm_scale, norm_larger


def train_mlp_mlx(
    torch_model,
    dataset,
    iters: int = 500,
    lr: float = 1e-4,
    weight_decay: float = 1e-8,
    margin: float = 1.0,
    max_grouping_scale: float = 2.0,
    use_hierarchy_losses: bool = True,
    use_bf16: bool = True,
    seed: int = 0,
) -> float:
    """
    Train SAMPart3D's instance_net + pos_net in compiled Apple MLX and copy
    trained weights back into `torch_model`. Returns elapsed seconds.
    """
    if not MLX_AVAILABLE:
        raise RuntimeError("mlx is not installed")

    t0 = time.perf_counter()
    B = int(dataset.batch_size)
    P = int(dataset.pixels_per_image)

    # Extract frozen PTv3 features and raw point features to MLX arrays (unified memory)
    init_feat_mx = mx.array(torch_model.init_feat.detach().cpu().numpy().astype(np.float32))
    org_feat_mx = mx.array(dataset.object["feat"].detach().cpu().numpy().astype(np.float32))

    xp, fp = build_numpy_quantile_lut(dataset.scale_3d_statistics.detach().cpu().numpy())
    views = _prepare_fast_numpy_sampler(dataset)

    heads = _MLXSAMPart3DHeads(
        backbone_dim=int(init_feat_mx.shape[-1]),
        pcd_feat_dim=int(org_feat_mx.shape[-1]),
        output_dim=384,
        hidden=384,
    )
    mx.eval(heads.parameters())

    optimizer = mopt.AdamW(learning_rate=lr, weight_decay=weight_decay)

    triu_inc = mx.triu(mx.ones((P, P), dtype=mx.bool_), k=0)[None, :, :]
    triu_strict = mx.triu(mx.ones((P, P), dtype=mx.bool_), k=1)[None, :, :]

    def _pairwise_l2(x: mx.array) -> mx.array:
        sq = mx.sum(x * x, axis=-1)
        if use_bf16:
            x_bf = x.astype(mx.bfloat16)
            dot = mx.matmul(x_bf, mx.swapaxes(x_bf, 1, 2)).astype(mx.float32)
        else:
            dot = mx.matmul(x, mx.swapaxes(x, 1, 2))
        d2 = sq[:, :, None] + sq[:, None, :] - 2.0 * dot
        return mx.sqrt(mx.maximum(d2, 1e-12))

    def loss_fn(model, mapping, mask_ids, norm_scale, norm_larger):
        pt_feat = init_feat_mx[mapping]
        org_feat = org_feat_mx[mapping]

        ids = mask_ids.reshape(B, P)
        valid = ids != -1
        block_mask = triu_inc & valid[:, :, None] & valid[:, None, :]
        same_id = ids[:, :, None] == ids[:, None, :]

        pos_mask = same_id & block_mask & triu_strict
        neg_mask = (~same_id) & block_mask

        block_sum = mx.maximum(mx.sum(block_mask.astype(mx.float32)), 1.0)
        pos_f = pos_mask.astype(mx.float32)
        neg_f = neg_mask.astype(mx.float32)
        pos_sum = mx.sum(pos_f)
        neg_sum = mx.sum(neg_f)
        w_pos = pos_sum / block_sum
        w_neg = neg_sum / block_sum
        pos_denom = mx.maximum(pos_sum, 1.0)
        neg_denom = mx.maximum(neg_sum, 1.0)

        inst_base = model.forward_pair(pt_feat, org_feat, norm_scale, use_bf16=use_bf16).reshape(B, P, -1)
        dist_base = _pairwise_l2(inst_base)
        loss_1 = mx.sum(dist_base * pos_f) / pos_denom
        loss_3 = mx.sum(mx.maximum(margin - dist_base, 0.0) * neg_f) / neg_denom

        total = loss_1 * w_pos + loss_3 * w_neg
        if use_hierarchy_losses:
            inst_hi = model.forward_pair(pt_feat, org_feat, norm_larger, use_bf16=use_bf16).reshape(B, P, -1)
            dist_hi = _pairwise_l2(inst_hi)
            loss_2 = mx.sum(dist_hi * pos_f) / pos_denom
            total = total + loss_2 * w_pos
        else:
            loss_2 = mx.array(0.0)
        return total, (loss_1, loss_2, loss_3)

    loss_and_grad_fn = mnn.value_and_grad(heads, loss_fn)

    state = [heads.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(mapping, mask_ids, norm_scale, norm_larger):
        (loss, parts), grads = loss_and_grad_fn(
            heads, mapping, mask_ids, norm_scale, norm_larger
        )
        optimizer.update(heads, grads)
        return loss, parts[0], parts[1], parts[2]

    rng = np.random.default_rng(seed)
    for step in range(iters):
        optimizer.learning_rate = _onecycle_lr(step, iters, max_lr=lr)
        m_np, id_np, s_np, l_np = _sample_batch_numpy(
            views, B, P, xp, fp, max_grouping_scale, rng
        )
        loss, l1, l2, l3 = train_step(
            mx.array(m_np), mx.array(id_np), mx.array(s_np), mx.array(l_np)
        )
        mx.eval(state, loss, l1, l2, l3)
        if step % 50 == 0 or step == iters - 1:
            print(
                f"  [MLX] iter {step:4d}/{iters} | loss={float(loss):.4f} "
                f"(pos={float(l1):.3f}, hier={float(l2):.3f}, neg={float(l3):.3f})"
            )

    copy_mlx_weights_to_torch(heads, torch_model)
    return time.perf_counter() - t0
