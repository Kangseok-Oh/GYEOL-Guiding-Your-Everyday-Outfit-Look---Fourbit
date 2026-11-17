"""Two-Tower v2 torch model: export, numpy parity, sampled loss, gradients (no faiss)."""

import numpy as np
import pytest
import torch

from src.common.seed import set_seed
from src.recommendation.candidate.model_v2 import TwoTowerV2, sampled_softmax_loss
from src.recommendation.candidate.tower_np import WEIGHT_NAMES, TowerWeights

ITEM_SIZES = (4, 3, 6, 5, 4)
PROFILE_SIZES = (4, 3)


def _model(seed: int = 42) -> TwoTowerV2:
    set_seed(seed)
    model = TwoTowerV2(ITEM_SIZES, PROFILE_SIZES, 8)
    with torch.no_grad():  # non-zero price terms so parity covers them
        model.item_price_w.normal_()
        model.item_price_b.normal_()
        model.hist_price_w.normal_()
    return model


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hist = torch.tensor(
        [
            [[1, 1, 2, 3, 1], [2, 2, 5, 4, 3], [0, 0, 0, 0, 0]],
            [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        ]
    )
    z = torch.tensor([[0.5, -1.0, 0.0], [0.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    profile = torch.tensor([[1, 2], [0, 0]])
    return hist, z, mask, profile


def test_export_names_and_numpy_parity() -> None:
    model = _model()
    weights = model.export()
    assert set(weights) == set(WEIGHT_NAMES)
    tower = TowerWeights(weights)
    hist, z, mask, profile = _batch()
    with torch.no_grad():
        u_t = model.user_vectors(hist, z, mask, profile).numpy()
        fields = torch.tensor([[1, 1, 2, 3, 1], [3, 2, 1, 4, 2], [0, 0, 0, 0, 0]])
        zi = torch.tensor([0.3, -0.7, 0.0])
        v_t, b_t = model.item_vectors(fields, zi)
    u0 = tower.user_vector(hist[0, :2].numpy(), z[0, :2].numpy(), (1, 2))
    u1 = tower.user_vector(hist[1, :0].numpy(), z[1, :0].numpy(), (0, 0))  # empty history
    np.testing.assert_allclose(u0, u_t[0], atol=1e-5)
    np.testing.assert_allclose(u1, u_t[1], atol=1e-5)
    v_np, b_np = tower.item_vectors(fields.numpy(), zi.numpy())
    np.testing.assert_allclose(v_np, v_t.numpy(), atol=1e-6)
    np.testing.assert_allclose(b_np, b_t.numpy(), atol=1e-6)
    q = tower.faiss_query(hist[0, :2].numpy(), z[0, :2].numpy(), (1, 2))
    rows = tower.faiss_vectors(fields.numpy(), zi.numpy())
    np.testing.assert_allclose(rows @ q[0], (v_np @ u0) + b_np, rtol=1e-5, atol=1e-5)


def test_sampled_softmax_matches_manual_cross_entropy() -> None:
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, 5.0], [0.5, 0.2, -0.3, 0.1, 0.0]])
    valid = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])
    manual = []
    for row, keep in zip(logits, valid, strict=True):
        manual.append(-torch.log_softmax(row[keep], 0)[0])
    assert torch.allclose(sampled_softmax_loss(logits, valid), torch.stack(manual).mean())
    with pytest.raises(ValueError):
        sampled_softmax_loss(logits, valid.logical_not())


def test_gradients_finite_and_unknown_rows_frozen() -> None:
    model = _model()
    hist, z, mask, profile = _batch()
    user = model.user_vectors(hist, z, mask, profile)
    vec, bias = model.item_vectors(
        torch.tensor([[[1, 1, 2, 3, 1], [2, 2, 1, 1, 2]]] * 2), torch.zeros(2, 2)
    )
    logits = (user.unsqueeze(1) * vec).sum(-1) + bias
    loss = sampled_softmax_loss(logits, torch.ones(2, 2, dtype=torch.bool))
    loss.backward()  # type: ignore[no-untyped-call]
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for table in [*model.item_emb, *model.hist_emb, model.age_emb, model.gender_emb]:
        assert torch.count_nonzero(table.weight.grad[0]) == 0  # UNKNOWN row


def test_deterministic_initialization() -> None:
    a, b = _model(), _model()
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert ka == kb and torch.equal(va, vb)


def test_exact_objective_masks_by_cutoff_and_chunking_is_exact() -> None:
    from types import SimpleNamespace

    from src.recommendation.candidate.train_v2 import exact_nll_sum

    model = _model()
    hist, z, mask, profile = _batch()
    fields = torch.tensor([[1, 1, 2, 3, 1], [3, 2, 1, 4, 2], [2, 1, 3, 2, 3], [1, 2, 4, 1, 2]])
    cat = SimpleNamespace(
        fields=fields,
        z=torch.tensor([0.3, -0.7, 0.1, 0.0]),
        registered=torch.tensor([10, 20, 30, 40]),
    )
    data = SimpleNamespace(
        hist=hist,
        hist_z=z,
        mask=mask,
        profile=profile,
        elig_ns=torch.tensor([25, 40]),
        cand=torch.tensor([[0, -1], [3, -1]]),
    )
    idx = torch.arange(2)
    loss = exact_nll_sum(model, data, cat, idx)  # type: ignore[arg-type]
    with torch.no_grad():
        user = model.user_vectors(hist, z, mask, profile)
        vec, bias = model.item_vectors(fields, cat.z)
        logits = user @ vec.T + bias
    manual = -torch.log_softmax(logits[0, :2], 0)[0] - torch.log_softmax(logits[1], 0)[3]
    assert torch.allclose(loss, manual)  # example 0 sees only items registered <= 25
    full = _model()
    (exact_nll_sum(full, data, cat, idx) / 2).backward()  # type: ignore[arg-type,no-untyped-call]
    chunked = _model()
    for i in range(2):
        (exact_nll_sum(chunked, data, cat, idx[i : i + 1]) / 2).backward()  # type: ignore[arg-type,no-untyped-call]
    for (name, a), (_, b) in zip(full.named_parameters(), chunked.named_parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-6), name
