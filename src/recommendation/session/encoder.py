"""GRUSessionEncoder: SessionEncoder contract implementation (Part C).

clicks = SessionState.recent_clicks (FeatureStore session_clicks: VIEW product IDs of the
current session, oldest -> newest). Unknown product IDs are dropped; only the last
max_len known clicks are used.

- encode(clicks) -> float32 [hidden_dim]: final GRU state; zeros for an empty session.
- interest(clicks) -> "category_l1 / category_l3" of the most likely NEXT view cell, or
  None for an empty session. It is a short-term interest estimate for the API's
  session_interest; it is not used for ranking (long/short-term combination is an
  open decision, docs/decisions.md).
CPU inference under torch.inference_mode(); deterministic for a fixed artifact.
"""

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from src.contracts.schemas import Product
from src.recommendation.session.features import ClickEncoder, SessionVocab
from src.recommendation.session.model import GRUOutput, SessionGRU


class GRUSessionEncoder:
    def __init__(
        self, vocab: SessionVocab, model: SessionGRU, products: Sequence[Product], max_len: int
    ) -> None:
        if model.table_sizes != vocab.table_sizes or model.n_targets != vocab.n_targets:
            raise ValueError("Session GRU shape does not match the vocabulary.")
        if max_len < 1:
            raise ValueError("max_len must be >= 1.")
        self._vocab = vocab
        self._model = model.eval()
        self._clicks = ClickEncoder(vocab, products)
        self._max_len = max_len

    def _run(self, clicks: Sequence[str]) -> GRUOutput | None:
        rows = self._clicks.encode(clicks, self._max_len)
        if len(rows) == 0:
            return None
        with torch.inference_mode():
            out: GRUOutput = self._model(
                torch.from_numpy(rows).unsqueeze(0), torch.tensor([len(rows)], dtype=torch.long)
            )
        return out

    def encode(self, clicks: Sequence[str]) -> NDArray[np.float32]:
        out = self._run(clicks)
        if out is None:
            return np.zeros(self._model.hidden_dim, dtype=np.float32)
        return out.hidden[0].numpy().astype(np.float32, copy=True)

    def next_cell_probabilities(self, clicks: Sequence[str]) -> NDArray[np.float64] | None:
        """Softmax over target cells (vocab.state.targets order); None for empty sessions."""
        out = self._run(clicks)
        if out is None:
            return None
        return torch.softmax(out.logits[0].double(), dim=-1).numpy()

    def interest(self, clicks: Sequence[str]) -> str | None:
        out = self._run(clicks)
        if out is None:
            return None
        return self._vocab.target_label(int(out.logits[0].argmax()))
