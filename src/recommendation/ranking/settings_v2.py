"""DeepFM v2 settings from configs/config.yaml `deepfm` (AGENTS.md 5장 설정 분리).

The `deepfm` section is a shared-config proposal (see RANKING_V2.md); hyperparameter
experiments override fields with dataclasses.replace and record them in meta.params.
Fitted vocabularies / statistics / weights live in the artifact, not here. The seed
always comes from src.common.seed.get_seed().
"""

from dataclasses import asdict, dataclass
from typing import Any

from src.common.seed import get_seed


@dataclass(frozen=True)
class RankingSettings:
    seed: int
    embedding_dim: int
    hidden_layers: tuple[int, ...]
    dropout: float
    price_buckets: int
    id_min_count: int
    id_embeddings: bool  # False: no user_id/product_id vocabularies (attributes + history only)
    history_limit: int
    new_item_days: float
    max_position: int  # 0 disables the training-only position bias
    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    threads: int
    holdout_fraction: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RankingSettings":
        section = config["deepfm"]
        train = section["train"]
        settings = cls(
            seed=get_seed(),
            embedding_dim=int(section["embedding_dim"]),
            hidden_layers=tuple(int(h) for h in section["hidden_layers"]),
            dropout=float(section["dropout"]),
            price_buckets=int(section["price_buckets"]),
            id_min_count=int(section["id_min_count"]),
            id_embeddings=bool(section["id_embeddings"]),
            history_limit=int(config["features"]["recent_views_limit"]),
            new_item_days=float(config["recommendation"]["reranking"]["new_item_days"]),
            max_position=int(section["max_position"]),
            learning_rate=float(train["learning_rate"]),
            weight_decay=float(train["weight_decay"]),
            batch_size=int(train["batch_size"]),
            max_epochs=int(train["max_epochs"]),
            patience=int(train["patience"]),
            threads=int(train["threads"]),
            holdout_fraction=float(train["holdout_fraction"]),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.embedding_dim < 1 or not self.hidden_layers or min(self.hidden_layers) < 1:
            raise ValueError("embedding_dim and hidden_layers must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.price_buckets < 1 or self.id_min_count < 1 or self.history_limit < 1:
            raise ValueError("price_buckets, id_min_count and history_limit must be >= 1.")
        if self.max_position < 0 or self.new_item_days < 0:
            raise ValueError("max_position and new_item_days must be >= 0.")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be > 0 and weight_decay >= 0.")
        if self.batch_size < 1 or self.max_epochs < 1 or self.patience < 1 or self.threads < 1:
            raise ValueError("batch_size, max_epochs, patience and threads must be >= 1.")
        if not 0.0 < self.holdout_fraction < 1.0:
            raise ValueError("holdout_fraction must be in (0, 1).")

    def as_params(self) -> dict[str, object]:
        params: dict[str, object] = asdict(self)
        params["hidden_layers"] = list(self.hidden_layers)
        return params
