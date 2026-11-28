"""GRUSessionEncoder: SessionEncoder contract implementation (Part C).

clicks = SessionState.recent_clicks (FeatureStore session_clicks: VIEW product IDs of the
current session, oldest -> newest). Unknown product IDs are dropped; only the last
max_len known clicks are used.

- encode(clicks) -> float32 [hidden_dim]: final GRU state; zeros for an empty session.
- interest(clicks) -> "category_l1 / category_l3" of the most likely NEXT view cell, or
  None for an empty session (the API's session_interest).
- next_cell_probabilities(clicks) / next_cell_log_probabilities(clicks) -> softmax /
  log-softmax over the target cells; the Two-Tower session fusion
  (candidate/session_fusion.py) uses the log form as the short-term interest.
CPU inference under torch.inference_mode(); deterministic for a fixed artifact.

One request calls the GRU through both the fusion and the API (interest) with the same
session. A small LRU cache makes that one forward pass per session state. The key is the
encoded model input itself (attribute rows of the last max_len known clicks), and the
model is a pure function of it (eval mode, no user/session input), so an entry can never
answer for a different input. The cache belongs to this instance: loading another GRU
version builds a new encoder (and ModelSet reloads two_tower with it), so no prediction
survives a model change.
"""

import threading
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from src.contracts.schemas import Product
from src.recommendation.session.features import ClickEncoder, SessionVocab
from src.recommendation.session.model import GRUOutput, SessionGRU

CACHE_SIZE = 256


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
        self._cache: OrderedDict[bytes, GRUOutput] = OrderedDict()
        self._lock = threading.Lock()
        self.forward_calls = 0  # GRU forward passes actually run (cache misses)

    @property
    def vocab(self) -> SessionVocab:
        return self._vocab

    def _run(self, clicks: Sequence[str]) -> GRUOutput | None:
        rows = self._clicks.encode(clicks, self._max_len)
        if len(rows) == 0:
            return None
        key = rows.tobytes()
        with self._lock:
            if (hit := self._cache.get(key)) is not None:
                self._cache.move_to_end(key)
                return hit
        with torch.inference_mode():
            out: GRUOutput = self._model(
                torch.from_numpy(rows).unsqueeze(0), torch.tensor([len(rows)], dtype=torch.long)
            )
        with self._lock:
            self.forward_calls += 1
            self._cache[key] = out
            if len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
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

    def next_cell_log_probabilities(self, clicks: Sequence[str]) -> NDArray[np.float64] | None:
        """log-softmax over target cells (exact, no underflow); None for empty sessions."""
        out = self._run(clicks)
        if out is None:
            return None
        return torch.log_softmax(out.logits[0].double(), dim=-1).numpy()

    def interest(self, clicks: Sequence[str]) -> str | None:
        out = self._run(clicks)
        if out is None:
            return None
        return self._vocab.target_label(int(out.logits[0].argmax()))
