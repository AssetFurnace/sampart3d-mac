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


def test_batched_contrastive_loss_matches_kron():
    torch.manual_seed(7)
    B, P, D = 6, 16, 12
    mask_id = torch.randint(-1, 4, (B * P,))
    inst = torch.randn(B * P, D)
    margin = 1.0

    # Reference upstream kron formulation
    l1 = mask_id.unsqueeze(1).expand(-1, B * P)
    l2 = mask_id.unsqueeze(0).expand(B * P, -1)
    pos_full = l1 == l2
    neg_full = ~pos_full
    bmask = torch.kron(torch.eye(B, dtype=torch.bool), torch.ones((P, P), dtype=torch.bool))
    bmask = torch.triu(bmask, diagonal=0) * (l1 != -1) * (l2 != -1)
    dmask = torch.eye(B * P, dtype=torch.bool)
    pm = torch.where(pos_full * bmask * (~dmask))
    nm = torch.where(neg_full * bmask)
    ref_pos = torch.norm(inst[pm[0]] - inst[pm[1]], p=2, dim=-1).nan_to_num(0).mean()
    ref_wpos = (pos_full * bmask * (~dmask)).sum() / bmask.sum()
    ref_neg = F.relu(margin - torch.norm(inst[nm[0]] - inst[nm[1]], p=2, dim=-1)).nan_to_num(0).mean()
    ref_wneg = (neg_full * bmask).sum() / bmask.sum()

    # Batched (B, P, P) bmm formulation
    ids = mask_id.view(B, P)
    valid = ids != -1
    triu_inc = torch.triu(torch.ones((P, P), dtype=torch.bool), diagonal=0)
    triu_strict = torch.triu(torch.ones((P, P), dtype=torch.bool), diagonal=1)
    bm = triu_inc.unsqueeze(0) & valid.unsqueeze(2) & valid.unsqueeze(1)
    same = ids.unsqueeze(2) == ids.unsqueeze(1)
    pos_m = same & bm & triu_strict.unsqueeze(0)
    neg_m = (~same) & bm
    ib = inst.view(B, P, D)
    sq = (ib * ib).sum(dim=-1)
    dist = torch.sqrt((sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * torch.bmm(ib, ib.transpose(1, 2))).clamp_min(1e-12))
    pos_f = pos_m.to(ib.dtype)
    neg_f = neg_m.to(ib.dtype)
    new_pos = (dist * pos_f).sum() / pos_f.sum().clamp_min(1.0)
    new_wpos = pos_m.sum() / bm.sum()
    new_neg = (F.relu(margin - dist) * neg_f).sum() / neg_f.sum().clamp_min(1.0)
    new_wneg = neg_m.sum() / bm.sum()

    assert torch.allclose(ref_pos, new_pos, atol=1e-5)
    assert torch.allclose(ref_wpos, new_wpos, atol=1e-6)
    assert torch.allclose(ref_neg, new_neg, atol=1e-5)
    assert torch.allclose(ref_wneg, new_wneg, atol=1e-6)


if __name__ == "__main__":
    test_submconv3d_matches_dense_conv3d()
    test_segment_csr_reductions()
    test_knn_query_exact()
    test_pytorch_mlp_forward_backward()
    test_batched_contrastive_loss_matches_kron()
    print("ALL UNIT TESTS PASSED!")
