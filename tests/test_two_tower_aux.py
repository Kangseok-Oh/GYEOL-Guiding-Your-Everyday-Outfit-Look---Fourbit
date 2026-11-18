"""Auxiliary cell-prediction loss for Two-Tower v2 (torch only, no faiss).

The term is ADDITIONAL to the 1:4 sampled softmax, uses the Item Tower's own cell
embedding/bias (no new parameters) and is configured by two_tower.train.aux_cell_weight.
"""

import copy
from types import SimpleNamespace

import pytest
import torch

from src.common.config import get_config
from src.common.seed import set_seed
from src.recommendation.candidate.features_v2 import ITEM_FIELDS
from src.recommendation.candidate.model_v2 import (
    CELL_FIELD,
    TwoTowerV2,
    aux_cell_loss,
    sampled_softmax_loss,
)
from src.recommendation.candidate.settings import TrainSettings
from src.recommendation.candidate.tower_np import WEIGHT_NAMES
from src.recommendation.candidate.train_v2 import aux_term
from src.recommendation.candidate.train_v2_holdout import resolve_settings

ITEM_SIZES = (4, 3, 6, 5, 4)  # cell vocabulary: 5 known cells + UNKNOWN
PROFILE_SIZES = (4, 3)


def _model() -> TwoTowerV2:
    set_seed(42)
    return TwoTowerV2(ITEM_SIZES, PROFILE_SIZES, 8)


def _user(model: TwoTowerV2) -> torch.Tensor:
    hist = torch.tensor([[[1, 1, 2, 3, 1], [2, 2, 5, 4, 3]], [[3, 2, 4, 1, 2], [0, 0, 0, 0, 0]]])
    z = torch.tensor([[0.5, -1.0], [0.2, 0.0]])
    mask = torch.tensor([[True, True], [True, False]])
    return model.user_vectors(hist, z, mask, torch.tensor([[1, 2], [2, 1]]))


def test_cell_field_index() -> None:
    assert ITEM_FIELDS[CELL_FIELD] == "cell"


def test_config_keeps_1to4_protocol() -> None:
    # Values like embedding_dim / aux_cell_weight are a shared-config decision; only the
    # mandatory protocol is asserted here.
    s = TrainSettings.from_config(get_config())
    assert s.aux_cell_weight >= 0
    assert s.objective == "sampled_softmax" and s.negative_sampling == "resample"
    assert s.negative_ratio == 4  # 명세 8장 1:4 preserved


def test_holdout_trainer_overrides_reproduce_v4_settings() -> None:
    s = resolve_settings(get_config(), dim=32, aux_weight=1.0)
    assert (s.embedding_dim, s.aux_cell_weight, s.negative_ratio) == (32, 1.0, 4)
    base = TrainSettings.from_config(get_config())
    assert resolve_settings(get_config(), None, None) == base


@pytest.mark.parametrize(("dim", "aux"), [(0, None), (None, -1.0), (None, float("nan"))])
def test_holdout_trainer_rejects_bad_overrides(dim: int | None, aux: float | None) -> None:
    with pytest.raises(ValueError):
        resolve_settings(get_config(), dim, aux)


def test_holdout_trainer_requires_1to4_protocol() -> None:
    config = copy.deepcopy(get_config())
    config["two_tower"]["train"]["negative_sampling"] = "fixed"
    with pytest.raises(ValueError, match="1:4"):
        resolve_settings(config, None, None)


@pytest.mark.parametrize(
    ("update", "expected"),
    [
        ({"aux_cell_weight": None}, 0.0),
        ({"aux_cell_weight": 0.0}, 0.0),
        ({"aux_cell_weight": 0.5}, 0.5),
    ],
)
def test_aux_weight_parsing(update: dict[str, float | None], expected: float) -> None:
    config = copy.deepcopy(get_config())
    train = config["two_tower"]["train"]
    if update["aux_cell_weight"] is None:
        train.pop("aux_cell_weight", None)  # older configs: disabled = pre-aux behaviour
    else:
        train["aux_cell_weight"] = update["aux_cell_weight"]
    assert TrainSettings.from_config(config).aux_cell_weight == expected


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_aux_weight_rejects_negative_and_nan(bad: float) -> None:
    config = copy.deepcopy(get_config())
    config["two_tower"]["train"]["aux_cell_weight"] = bad
    with pytest.raises(ValueError, match="aux_cell_weight"):
        TrainSettings.from_config(config)


def test_aux_weight_requires_sampled_objective() -> None:
    config = copy.deepcopy(get_config())
    config["two_tower"]["train"].update({"aux_cell_weight": 1.0, "objective": "exact_softmax"})
    with pytest.raises(ValueError, match="sampled_softmax"):
        TrainSettings.from_config(config)


def test_cell_logits_use_item_tower_cell_tables_without_new_parameters() -> None:
    model = _model()
    names_before = {n for n, _ in model.named_parameters()}
    user = _user(model)
    logits = model.cell_logits(user)
    assert logits.shape == (2, ITEM_SIZES[CELL_FIELD] - 1)  # UNKNOWN row excluded
    manual = (
        user @ model.item_emb[CELL_FIELD].weight[1:].T + model.item_bias[CELL_FIELD].weight[1:, 0]
    )
    torch.testing.assert_close(logits, manual)
    assert {n for n, _ in model.named_parameters()} == names_before
    assert set(model.export()) == set(WEIGHT_NAMES)  # artifact format unchanged


def test_aux_loss_is_cross_entropy_over_cells_and_rejects_unknown() -> None:
    model = _model()
    user = _user(model)
    fields = torch.tensor([[1, 1, 3, 2, 1], [2, 2, 5, 1, 2]])  # cells 3 and 5 -> targets 2, 4
    expected = torch.nn.functional.cross_entropy(model.cell_logits(user), torch.tensor([2, 4]))
    torch.testing.assert_close(aux_cell_loss(model, user, fields), expected)
    with pytest.raises(ValueError, match="known cell"):
        aux_cell_loss(model, user, torch.tensor([[1, 1, 0, 2, 1], [2, 2, 5, 1, 2]]))


def test_aux_gradients_reach_only_user_tower_and_item_cell_tables() -> None:
    model = _model()
    loss = aux_cell_loss(model, _user(model), torch.tensor([[1, 1, 3, 2, 1], [2, 2, 5, 1, 2]]))
    loss.backward()
    assert model.item_emb[CELL_FIELD].weight.grad is not None
    assert model.item_bias[CELL_FIELD].weight.grad is not None
    assert model.user_proj.weight.grad is not None
    for i in range(len(ITEM_FIELDS)):
        if i != CELL_FIELD:  # other Item Tower fields are untouched by the aux term
            assert model.item_emb[i].weight.grad is None
    assert torch.all(model.item_emb[CELL_FIELD].weight.grad[0] == 0)  # UNKNOWN row frozen


def test_aux_step_raises_target_cell_probability() -> None:
    model = _model()
    fields = torch.tensor([[1, 1, 3, 2, 1], [1, 1, 3, 2, 1]])
    before = torch.softmax(model.cell_logits(_user(model)), 1)[:, 2].detach()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    aux_cell_loss(model, _user(model), fields).backward()
    opt.step()
    after = torch.softmax(model.cell_logits(_user(model)), 1)[:, 2].detach()
    assert bool((after > before).all())


def test_train_v2_aux_term_matches_model_function() -> None:
    model = _model()
    data = SimpleNamespace(
        hist=torch.tensor([[[1, 1, 2, 3, 1], [2, 2, 5, 4, 3]]]),
        hist_z=torch.tensor([[0.5, -1.0]]),
        mask=torch.tensor([[True, True]]),
        profile=torch.tensor([[1, 2]]),
        cand=torch.tensor([[1, 0, 2, 0, 1]]),  # positive = catalog row 1
    )
    cat = SimpleNamespace(fields=torch.tensor([[1, 1, 2, 1, 1], [2, 2, 4, 3, 2], [3, 1, 1, 1, 3]]))
    idx = torch.tensor([0])
    user = model.user_vectors(data.hist, data.hist_z, data.mask, data.profile)
    expected = aux_cell_loss(model, user, cat.fields[torch.tensor([1])])
    torch.testing.assert_close(aux_term(model, data, cat, idx), expected)  # type: ignore[arg-type]


def test_primary_sampled_softmax_unchanged_by_aux() -> None:
    """The 1:4 primary term is computed exactly as before; aux only adds to it."""
    logits = torch.tensor([[2.0, 0.5, -1.0, 0.0, 0.3]])
    valid = torch.ones_like(logits, dtype=torch.bool)
    manual = torch.nn.functional.cross_entropy(logits, torch.tensor([0]))
    torch.testing.assert_close(sampled_softmax_loss(logits, valid), manual)
