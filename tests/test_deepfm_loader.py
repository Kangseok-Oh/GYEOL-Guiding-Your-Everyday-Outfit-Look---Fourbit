"""DeepFM serving loader: RankerLoader contract, save→reload scores, isolation, serving hookup."""

import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from src.common.seed import set_seed
from src.contracts.features import FeatureStore
from src.contracts.model_registry import (
    CURRENT_FILE,
    ModelDeps,
    ModelMeta,
    RankerLoader,
    TrainingData,
)
from src.contracts.recommendation import Ranker, RankingContext, SessionState
from src.contracts.schemas import Persona, Product, User
from src.recommendation.ranking import loader as loader_module
from src.recommendation.ranking.artifacts import save_artifacts
from src.recommendation.ranking.features import MISSING_INDEX, AttributeEncoder
from src.recommendation.ranking.model import DeepFM
from src.recommendation.ranking.ranker import AttributeDeepFMRanker
from src.serving.models import Fallbacks, ModelSet

NOW = datetime(2026, 11, 1, tzinfo=UTC)
TRAIN_END = datetime(2019, 10, 11, tzinfo=UTC)
VALID_END = datetime(2019, 10, 23, tzinfo=UTC)
CONTEXT = RankingContext(request_time=NOW, session=SessionState())
MISSING_ID = "P999"


def product(pid: str, l1: str, l2: str, l3: str, color: str, price: int) -> Product:
    return Product(
        product_id=pid, name_ko="이름", name_en="name", desc_ko="설명",
        category_l1=l1, category_l2=l2, category_l3=l3, color=color, price=price,
        image_path=f"raw/images/{pid}.jpg", registered_at=NOW,
    )  # fmt: skip


def user(uid: str, age: str, gender: str, persona: Persona = Persona.PRAGMATIST) -> User:
    return User(user_id=uid, age_group=age, gender=gender, signup_at=NOW, persona=persona)  # type: ignore[arg-type]


P1 = product("P1", "상의", "티셔츠", "반팔", "검정", 10000)
P2 = product("P2", "하의", "바지", "청바지", "파랑", 40000)
P3 = product("P3", "상의", "셔츠", "긴팔", "흰색", 25000)
P4 = product("P4", "상의", "티셔츠", "반팔", "검정", 10000)  # not in TRAIN, same attributes as P1
P5 = product("P5", "하의", "바지", "청바지", "보라", 30000)  # not in TRAIN, unseen color
CATALOG = [P1, P2, P3, P4, P5]
USERS = [user("U1", "20s", "F", Persona.TRENDSETTER), user("U2", "30s", "M")]
TRAIN = [
    (user("U101", "20s", "F"), P1),
    (user("U102", "30s", "M"), P2),
    (user("U103", "20s", "M"), P3),
]
META = ModelMeta(
    model="deepfm", version=1, created_at=NOW,
    data=TrainingData(train_end=TRAIN_END, valid_end=VALID_END, n_events=100),
    metrics={}, params={},
)  # fmt: skip


class _ForbiddenStore:
    def __getattribute__(self, name: str) -> Any:
        raise AssertionError(f"feature_store.{name} must not be used by the DeepFM MVP")


class _PersonaTrap:
    def __init__(self, base: User) -> None:
        self.user_id, self.age_group, self.gender = base.user_id, base.age_group, base.gender

    @property
    def persona(self) -> Persona:
        raise AssertionError("persona must never be read")


def deps(users: list[User] | None = None, products: list[Product] | None = None) -> ModelDeps:
    return ModelDeps(
        config={},
        products=CATALOG if products is None else products,
        users=USERS if users is None else users,
        feature_store=cast(FeatureStore, _ForbiddenStore()),
    )


def fitted() -> tuple[AttributeEncoder, DeepFM]:
    encoder = AttributeEncoder.fit(TRAIN)
    set_seed(42)
    model = DeepFM(encoder.field_sizes, embedding_dim=4, hidden_layers=(8,))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.3)
        for table in [*model.linear_tables, *model.vector_tables]:
            cast(torch.nn.Embedding, table).weight[MISSING_INDEX].zero_()
    model.eval()
    return encoder, model


@pytest.fixture
def saved(tmp_path: Path) -> tuple[Path, AttributeDeepFMRanker]:
    encoder, model = fitted()
    path = tmp_path / "models" / "deepfm" / "v1"
    save_artifacts(path, encoder, model, META)
    return path, AttributeDeepFMRanker(encoder, model, CATALOG, USERS)


def _digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_load_matches_ranker_loader_contract() -> None:
    contract: RankerLoader = loader_module.load  # mypy checks the Protocol shape
    assert callable(contract)


def test_reloaded_scores_are_identical_and_ordered(
    saved: tuple[Path, AttributeDeepFMRanker],
) -> None:
    path, original = saved
    ranker: Ranker = loader_module.load(path, META, deps())
    ids = ["P3", "P1", "P5", "P2", "P4", MISSING_ID]
    scores = ranker.score("U1", ids, CONTEXT)
    assert scores == original.score("U1", ids, CONTEXT)
    assert len(set(scores[:4])) == 4 and scores[1] == scores[4]  # P4 shares P1's attributes
    assert ranker.score("U1", ids[::-1], CONTEXT) == scores[::-1]
    assert ranker.score("U1", [], CONTEXT) == []


def test_320_ids_unknown_user_and_unseen_products(
    saved: tuple[Path, AttributeDeepFMRanker],
) -> None:
    path, original = saved
    ranker = loader_module.load(path, META, deps())
    pool = ["P1", "P2", "P3", "P4", "P5", MISSING_ID]
    ids = [pool[(i * 5) % len(pool)] for i in range(320)]
    for uid in ("U1", "U2", "U77777"):  # U77777 is not in deps.users
        scores = ranker.score(uid, ids, CONTEXT)
        assert scores == original.score(uid, ids, CONTEXT)
        assert len(scores) == 320 and all(0.0 <= s <= 1.0 for s in scores)
    p5, missing = ranker.score("U77777", ["P5", MISSING_ID], CONTEXT)
    assert p5 != missing  # unseen-in-TRAIN catalog product is scored from its attributes
    assert ranker.score("U1", ids, CONTEXT) == ranker.score("U1", ids, CONTEXT)


def test_loader_never_writes_or_activates(saved: tuple[Path, AttributeDeepFMRanker]) -> None:
    path, _ = saved
    root = path.parents[1]
    before = _digest(root)
    loader_module.load(path, META, deps())
    assert _digest(root) == before
    assert not (path.parent / CURRENT_FILE).exists()


def test_loader_reads_no_persona_or_feature_store(
    saved: tuple[Path, AttributeDeepFMRanker],
) -> None:
    path, original = saved
    trapped = cast(list[User], [_PersonaTrap(u) for u in USERS])
    ranker = loader_module.load(path, META, deps(users=trapped))
    assert ranker.score("U1", ["P1", "P2"], CONTEXT) == original.score("U1", ["P1", "P2"], CONTEXT)


def test_invalid_versions_and_dependencies_raise_value_error(
    saved: tuple[Path, AttributeDeepFMRanker],
) -> None:
    path, _ = saved
    with pytest.raises(ValueError, match="does not match supplied ModelMeta"):
        loader_module.load(
            path, META.model_copy(update={"version": 1, "metrics": {"auc": 1.0}}), deps()
        )
    with pytest.raises(ValueError, match="Invalid DeepFM dependencies"):
        loader_module.load(path, META, deps(products=[P1, P1]))
    (path / "tensors.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        loader_module.load(path, META, deps())


class _Unused:
    def __getattr__(self, name: str) -> Any:
        raise AssertionError("fallback must not be used when a DeepFM version is live")


def test_serving_model_set_consumes_the_real_loader(tmp_path: Path) -> None:
    """End-to-end with D's ModelSet on a temporary models dir (synthetic weights only)."""
    encoder, model = fitted()
    models_dir = tmp_path / "models"
    save_artifacts(models_dir / "deepfm" / "v1", encoder, model, META, activate=True)
    fallbacks = Fallbacks(
        session_encoder=cast(Any, _Unused()),
        generator=cast(Any, _Unused()),
        ranker=cast(Any, _Unused()),
    )
    models = ModelSet(models_dir, deps(), fallbacks)
    assert models.versions()["deepfm"] == 1
    expected = AttributeDeepFMRanker(encoder, model, CATALOG, USERS).score(
        "U2", ["P2", "P5"], CONTEXT
    )
    assert models.ranker.score("U2", ["P2", "P5"], CONTEXT) == expected
    with pytest.raises(ValueError, match="leakage"):
        ModelSet(models_dir, deps(), fallbacks, as_of=VALID_END - timedelta(seconds=1))
