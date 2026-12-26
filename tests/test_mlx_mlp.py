"""Unit tests verifying MLX MLP trainer parity with PyTorch SAMPart3D."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SAMPart3D"))

import numpy as np
import torch
from sklearn.preprocessing import QuantileTransformer

import mlx.core as mx
from mlx_mlp import (
    MLX_AVAILABLE,
    _MLXSAMPart3DHeads,
    build_numpy_quantile_lut,
    copy_mlx_weights_to_torch,
)
from pointcept.models.utils.mps_compat import PyTorchMLP


def test_quantile_lut_matches_sklearn():
    rng = np.random.default_rng(42)
    scales = rng.uniform(0.05, 1.8, size=400).astype(np.float32)
    xp, fp = build_numpy_quantile_lut(scales)

    qt = QuantileTransformer(output_distribution="normal").fit(scales.reshape(-1, 1))
    probe = np.linspace(0.0, 2.0, 200, dtype=np.float32)
    ref = qt.transform(probe.reshape(-1, 1)).ravel()
    got = np.interp(probe, xp, fp)
    max_err = float(np.max(np.abs(ref - got)))
    assert max_err < 1e-2, f"Quantile LUT mismatch: max_err={max_err}"


def test_mlx_to_torch_weight_parity():
    assert MLX_AVAILABLE
    heads = _MLXSAMPart3DHeads(backbone_dim=32, pcd_feat_dim=9, output_dim=16, hidden=64)
    mx.eval(heads.parameters())

    class _DummyTorch:
        def __init__(self):
            self.instance_net = PyTorchMLP(33, 16, n_neurons=64, n_hidden_layers=6)
            self.pos_net = PyTorchMLP(10, 16, n_neurons=64, n_hidden_layers=4)

    t_model = _DummyTorch()
    copy_mlx_weights_to_torch(heads, t_model)

    rng = np.random.default_rng(1)
    pt = rng.standard_normal((128, 32)).astype(np.float32)
    org = rng.standard_normal((128, 9)).astype(np.float32)
    sc = rng.standard_normal((128, 1)).astype(np.float32)

    mlx_out = np.array(heads.forward_pair(mx.array(pt), mx.array(org), mx.array(sc)))

    with torch.no_grad():
        t_inst = t_model.instance_net(torch.from_numpy(np.concatenate([pt, sc], axis=-1)))
        t_inst = t_inst / (t_inst.norm(dim=-1, keepdim=True) + 1e-5)
        t_pos = t_model.pos_net(torch.from_numpy(np.concatenate([org, sc], axis=-1)))
        t_pos = t_pos / (t_pos.norm(dim=-1, keepdim=True) + 1e-5)
        torch_out = (t_inst + t_pos).numpy()

    max_err = float(np.max(np.abs(mlx_out - torch_out)))
    assert max_err < 1e-3, f"MLX->Torch weight parity failed: max_err={max_err}"


if __name__ == "__main__":
    test_quantile_lut_matches_sklearn()
    test_mlx_to_torch_weight_parity()
    print("ALL MLX UNIT TESTS PASSED!")
