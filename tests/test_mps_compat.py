"""Unit tests verifying pure-PyTorch / MPS drop-ins match upstream semantics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "SAMPart3D"))

import numpy as np
import torch
import torch.nn.functional as F

from pointcept.models.utils.mps_compat import (
    PyTorchMLP,
    SparseConvTensor,
    SubMConv3d,
    knn_query,
    segment_csr,
)


def test_submconv3d_matches_dense_conv3d():
    torch.manual_seed(0)
    B, D, H, W = 1, 9, 9, 9
    C_in, C_out = 5, 7

    for k in (3, 5):
        # Random active voxel coordinates inside [0, 8]^3
        coords = torch.unique(torch.randint(0, 9, (40, 3)), dim=0)
        N = coords.shape[0]
        batch_col = torch.zeros((N, 1), dtype=torch.int32)
        indices = torch.cat([batch_col, coords.int()], dim=1)
        feats = torch.randn(N, C_in)

        subm = SubMConv3d(C_in, C_out, kernel_size=k, bias=True, indice_key=f"k{k}")
        sp_in = SparseConvTensor(feats, indices, [D, H, W], batch_size=B)
        sp_out = subm(sp_in)

        # Build equivalent dense 3D tensor & PyTorch conv3d
        dense = torch.zeros(B, C_in, D, H, W)
        for i in range(N):
            x, y, z = coords[i].tolist()
            dense[0, :, x, y, z] = feats[i]

        # spconv weight is (out_c, k0, k1, k2, in_c) -> PyTorch conv3d is (out_c, in_c, k0, k1, k2)
        w_dense = subm.weight.permute(0, 4, 1, 2, 3).contiguous()
        dense_out = F.conv3d(dense, w_dense, bias=subm.bias, padding=k // 2)

        ref = torch.stack([dense_out[0, :, x, y, z] for x, y, z in coords.tolist()], dim=0)
        max_err = (sp_out.features - ref).abs().max().item()
        assert max_err < 1e-5, f"SubMConv3d k={k} mismatch: max_err={max_err}"


def test_segment_csr_reductions():
    src = torch.tensor([[1.0, 4.0], [3.0, 2.0], [5.0, 0.0], [2.0, 6.0]])
    indptr = torch.tensor([0, 2, 4])
    assert torch.allclose(segment_csr(src, indptr, "sum"), torch.tensor([[4.0, 6.0], [7.0, 6.0]]))
    assert torch.allclose(segment_csr(src, indptr, "mean"), torch.tensor([[2.0, 3.0], [3.5, 3.0]]))
    assert torch.allclose(segment_csr(src, indptr, "min"), torch.tensor([[1.0, 2.0], [2.0, 0.0]]))
    assert torch.allclose(segment_csr(src, indptr, "max"), torch.tensor([[3.0, 4.0], [5.0, 6.0]]))


def test_knn_query_exact():
    ref = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    qry = torch.tensor([[0.9, 0.1, 0.0], [0.0, 1.8, 0.0]])
    idx, dist = knn_query(1, ref, torch.tensor([3]), qry, torch.tensor([2]))
    assert idx.squeeze(-1).tolist() == [1, 2]
    assert np.allclose(dist.squeeze(-1).numpy(), [np.hypot(0.1, 0.1), 0.2], atol=1e-5)


def test_pytorch_mlp_forward_backward():
    mlp = PyTorchMLP(10, 16, n_neurons=32, n_hidden_layers=3)
    x = torch.randn(20, 10)
    y = mlp(x)
    assert y.shape == (20, 16)
    y.sum().backward()


if __name__ == "__main__":
    test_submconv3d_matches_dense_conv3d()
    test_segment_csr_reductions()
    test_knn_query_exact()
    test_pytorch_mlp_forward_backward()
    print("ALL UNIT TESTS PASSED!")
