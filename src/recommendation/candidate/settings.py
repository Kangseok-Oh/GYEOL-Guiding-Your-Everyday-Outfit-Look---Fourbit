"""Two-Tower settings read from configs/config.yaml (AGENTS.md 5장, 명세 7장 설정 분리).

Configuration (here): hyperparameters, thread count, FAISS parameters, candidate count.
NOT configuration (stored in model artifacts instead): fitted vocabularies, price edges,
price normalization statistics and learned weights. The seed always comes from
src.common.seed.get_seed(); the negative ratio from data.negative_sampling (명세 1:4).
"""

from dataclasses import dataclass
from typing import Any, Literal

from src.common.seed import get_seed

IndexType = Literal["hnsw", "flat"]
NegativeSampling = Literal["fixed", "resample"]
Objective = Literal["sampled_softmax", "exact_softmax"]


@dataclass(frozen=True)
class TrainSettings:
    seed: int
    embedding_dim: int
    price_buckets: int
    history_limit: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    threads: int
    negative_ratio: int
    negative_sampling: NegativeSampling = "fixed"
    objective: Objective = "sampled_softmax"
    # Additional training term (TWO_TOWER_V2.md "Auxiliary cell-prediction loss"):
    # aux_cell_weight * CE over (l1, l3) cells via the Item Tower's own cell embedding/bias.
    # 0.0 = disabled (pre-aux behaviour). The primary 1:4 sampled softmax is never replaced.
    aux_cell_weight: float = 0.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TrainSettings":
        tower = config["two_tower"]
        train = tower["train"]
        settings = cls(
            seed=get_seed(),
            embedding_dim=int(tower["embedding_dim"]),
            price_buckets=int(tower["price_buckets"]),
            history_limit=int(tower["history_limit"]),
            learning_rate=float(train["learning_rate"]),
            weight_decay=float(train["weight_decay"]),
            batch_size=int(train["batch_size"]),
            max_epochs=int(train["max_epochs"]),
            patience=int(train["patience"]),
            threads=int(train["threads"]),
            negative_ratio=int(config["data"]["negative_sampling"]["two_tower_ratio"]),
            negative_sampling=_negative_sampling(train),
            objective=_objective(train),
            aux_cell_weight=float(train.get("aux_cell_weight", 0.0)),
        )
        if not settings.aux_cell_weight >= 0:  # also rejects NaN
            raise ValueError("two_tower.train.aux_cell_weight must be >= 0.")
        if settings.aux_cell_weight > 0 and settings.objective != "sampled_softmax":
            raise ValueError(
                "aux_cell_weight is an additional term for the sampled_softmax objective."
            )
        positive = (
            settings.embedding_dim, settings.price_buckets, settings.history_limit,
            settings.batch_size, settings.max_epochs, settings.patience, settings.threads,
            settings.negative_ratio,
        )  # fmt: skip
        if min(positive) < 1 or settings.learning_rate <= 0 or settings.weight_decay < 0:
            raise ValueError("two_tower settings must be positive (weight_decay >= 0).")
        return settings


def _negative_sampling(train: dict[str, Any]) -> NegativeSampling:
    """fixed = Part A's sampled file; resample = fresh uniform 1:4 negatives every epoch."""
    mode = str(train.get("negative_sampling", "fixed"))
    if mode not in ("fixed", "resample"):
        raise ValueError(f"two_tower.train.negative_sampling must be fixed or resample: {mode}")
    return "resample" if mode == "resample" else "fixed"


def _objective(train: dict[str, Any]) -> Objective:
    """sampled_softmax = 1 positive + negative_ratio negatives (명세 8장 protocol);
    exact_softmax = every product eligible at the example cutoff (experimental)."""
    mode = str(train.get("objective", "sampled_softmax"))
    if mode not in ("sampled_softmax", "exact_softmax"):
        raise ValueError(
            f"two_tower.train.objective must be sampled_softmax or exact_softmax: {mode}"
        )
    return "exact_softmax" if mode == "exact_softmax" else "sampled_softmax"


@dataclass(frozen=True)
class FaissSettings:
    index_type: IndexType
    hnsw_m: int
    hnsw_ef_construction: int
    hnsw_ef_search: int
    search_k: int
    candidate_n: int

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FaissSettings":
        faiss_cfg = config["two_tower"]["faiss"]
        index_type = str(faiss_cfg["index_type"])
        if index_type not in ("hnsw", "flat"):
            raise ValueError(f"two_tower.faiss.index_type must be hnsw or flat: {index_type}")
        settings = cls(
            index_type="hnsw" if index_type == "hnsw" else "flat",
            hnsw_m=int(faiss_cfg["hnsw_m"]),
            hnsw_ef_construction=int(faiss_cfg["hnsw_ef_construction"]),
            hnsw_ef_search=int(faiss_cfg["hnsw_ef_search"]),
            search_k=int(faiss_cfg["search_k"]),
            candidate_n=int(config["recommendation"]["candidate_n"]),
        )
        if settings.search_k < settings.candidate_n:
            raise ValueError("two_tower.faiss.search_k must be >= recommendation.candidate_n.")
        if min(settings.hnsw_m, settings.hnsw_ef_construction, settings.hnsw_ef_search) < 1:
            raise ValueError("HNSW parameters must be positive.")
        return settings
