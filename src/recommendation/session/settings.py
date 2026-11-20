"""Session GRU settings from configs/config.yaml `session_gru` (shared-config proposal).

Seed from src.common.seed.get_seed(); fitted vocabularies and weights live in the artifact.
"""

from dataclasses import asdict, dataclass
from typing import Any

from src.common.seed import get_seed


@dataclass(frozen=True)
class SessionSettings:
    seed: int
    embedding_dim: int
    hidden_dim: int
    dropout: float
    max_len: int
    price_buckets: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    threads: int
    holdout_fraction: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SessionSettings":
        section = config["session_gru"]
        train = section["train"]
        settings = cls(
            seed=get_seed(),
            embedding_dim=int(section["embedding_dim"]),
            hidden_dim=int(section["hidden_dim"]),
            dropout=float(section["dropout"]),
            max_len=int(section["max_len"]),
            price_buckets=int(section["price_buckets"]),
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
        positive = (self.embedding_dim, self.hidden_dim, self.max_len, self.price_buckets,
                    self.batch_size, self.max_epochs, self.patience, self.threads)  # fmt: skip
        if min(positive) < 1:
            raise ValueError("Dimensions, max_len, buckets, batch, epochs, patience must be >= 1.")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 < self.holdout_fraction < 1.0:
            raise ValueError("dropout must be in [0, 1) and holdout_fraction in (0, 1).")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be > 0 and weight_decay >= 0.")

    def as_params(self) -> dict[str, object]:
        return dict(asdict(self))
