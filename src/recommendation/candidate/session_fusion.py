"""Long-term (User Tower) x short-term (session GRU) fusion for Stage 1 (Part C).

The CandidateGenerator contract places the long/short-term combination in generate().
This wrapper sits around the Two-Tower v2 FaissCandidateGenerator and uses the trained
session GRU's next-view cell distribution. No model is retrained, and Stage 2 (DeepFM
click probabilities) and the API are unchanged.

Method (all terms are natural-log probabilities, so they share one scale):

  The Two-Tower score s(u, i) = u . v_i is a softmax logit, P_long(i | u) ∝ exp s(u, i).
  Split it into a cell part and a within-cell part (cell c = (category_l1, category_l3),
  the GRU target and the Two-Tower auxiliary-loss cell):

      log P_long(i | u) = log P_long(c_i | u) + log P_long(i | u, c_i)
      log P_long(c | u) = logsumexp_{j in c} s(u, j) - logsumexp_{all cells} (...)

  The session only changes which cell the user wants next. Its cell distribution is
  P_short(c | session) = GRU softmax. The fused cell distribution is the weighted
  geometric mean (log-linear pooling) of the two:

      log P(c | u, S) = (1 - w) log P_long(c | u) + w log P_short(c | S) + const

  Keeping the within-cell part from the Two-Tower gives, per item:

      fused(i) = s(u, i) + w * [ log P_short(c_i | S) - log P_long(c_i | u) ]

  w = two_tower.session_fusion.weight in [0, 1]: 0 = long-term only (exactly the base
  generator), 1 = the session alone picks the cell while the User Tower still orders
  the items inside each cell. Both distributions are renormalised over the cells that
  exist in both the GRU vocabulary and the indexed catalog. An item whose cell the GRU
  does not know keeps its score unchanged (no evidence either way).

Pool: the base FAISS pool (same rows and exact float64 scores as the base generator)
plus the per_cell best long-term items of the GRU's top_cells cells, so a cell the
session points to can enter even if FAISS ranked it low. Output: top n by fused score,
ties by product_id. Candidate.score is the fused log score (same units as before).

Fallbacks (exactly the base generator's output): weight 0, an empty session, a session
with no catalog-known clicks, a GRU that cannot provide probabilities (stub), or no
shared cells. One GRU forward pass per request: GRUSessionEncoder caches by session
input, so the API's interest() reuses the result.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from src.contracts.model_registry import ModelDeps
from src.contracts.recommendation import Candidate, CandidateGenerator, SessionState
from src.contracts.schemas import Product
from src.recommendation.candidate.retrieval_v2 import FaissCandidateGenerator
from src.recommendation.session.features import SessionVocab

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionFusionSettings:
    weight: float = 0.0  # w; 0 disables fusion
    top_cells: int = 3  # GRU cells whose best items are added to the FAISS pool
    per_cell: int = 100  # items added per such cell

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("session_fusion.weight must be in [0, 1].")
        if self.top_cells < 0 or self.per_cell < 0:
            raise ValueError("session_fusion.top_cells and per_cell must be >= 0.")

    @property
    def enabled(self) -> bool:
        return self.weight > 0.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SessionFusionSettings":
        """two_tower.session_fusion; a config without the section means disabled."""
        section = config.get("two_tower", {}).get("session_fusion")
        if section is None:
            return cls()
        return cls(
            weight=float(section["weight"]),
            top_cells=int(section["top_cells"]),
            per_cell=int(section["per_cell"]),
        )


@runtime_checkable
class CellProbabilityEncoder(Protocol):
    """What the fusion needs from the session encoder (GRUSessionEncoder provides it)."""

    @property
    def vocab(self) -> SessionVocab: ...

    def next_cell_probabilities(self, clicks: Sequence[str]) -> NDArray[np.float64] | None: ...


@dataclass(frozen=True)
class FusionTerms:
    """Per-request diagnostics (cell labels and probabilities), for demos and tests."""

    short: dict[str, float]  # top cells of P_short(c | S)
    long: dict[str, float]  # top cells of P_long(c | u)


def _logsumexp(x: NDArray[np.float64]) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


class SessionFusedGenerator:
    def __init__(
        self,
        base: FaissCandidateGenerator,
        encoder: CellProbabilityEncoder,
        products: Sequence[Product],
        settings: SessionFusionSettings,
    ) -> None:
        self.base = base
        self.encoder = encoder
        self.settings = settings
        by_id = {p.product_id: p for p in products}
        vocab = encoder.vocab
        cell = np.full(len(base.table), -1, dtype=np.int64)
        for row, pid in enumerate(base.table.ids):
            product = by_id.get(pid)
            index = vocab.target_index(product) if product is not None else None
            if index is not None:
                cell[row] = index
        self._cell = cell
        known = np.flatnonzero(cell >= 0)
        # rows grouped by cell (cell, then row = product_id order) for per-cell reductions
        self._order = known[np.lexsort((known, cell[known]))]
        cells_sorted = cell[self._order]
        self._present, starts = np.unique(cells_sorted, return_index=True)
        self._starts = starts.astype(np.int64)
        self._ends = np.append(self._starts[1:], len(self._order)).astype(np.int64)
        self._slot = {int(c): k for k, c in enumerate(self._present)}  # GRU index -> slot
        self._labels = [vocab.target_label(int(c)) for c in self._present]
        logger.info("Session fusion on (w=%.2f, top_cells=%d, per_cell=%d): %d/%d items "
                    "in %d shared cells", settings.weight, settings.top_cells, settings.per_cell,
                    len(known), len(cell), len(self._present))  # fmt: skip

    def __getattr__(self, name: str) -> Any:
        # exact_fallbacks, data_cutoff, query(), ... stay available as on the base generator
        return getattr(self.base, name)

    def _terms(
        self, query: NDArray[np.float32], probs: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None:
        """(delta per shared cell slot, log P_short, log P_long), or None when unusable."""
        if len(self._present) == 0:
            return None
        s_all = (self.base.item_vectors @ query[0]).astype(np.float64)
        grouped = s_all[self._order]
        peak = np.maximum.reduceat(grouped, self._starts)
        mass = np.add.reduceat(np.exp(grouped - np.repeat(peak, self._ends - self._starts)),
                               self._starts)  # fmt: skip
        lse = peak + np.log(mass)
        log_long = lse - _logsumexp(lse)
        short = probs[self._present]
        total = float(short.sum())
        if not total > 0.0:
            return None
        log_short = np.log(np.maximum(short / total, np.finfo(np.float64).tiny))
        delta = self.settings.weight * (log_short - log_long)
        return delta, log_short, log_long

    def _extra_rows(self, query: NDArray[np.float32], log_short: NDArray[np.float64],
                    taken: set[int]) -> NDArray[np.int64]:  # fmt: skip
        k, per = self.settings.top_cells, self.settings.per_cell
        if k == 0 or per == 0:
            return np.empty(0, dtype=np.int64)
        top = np.lexsort((np.arange(len(log_short)), -log_short))[:k]
        extra: list[int] = []
        q64 = query[0].astype(np.float64)
        for slot in top:
            rows = self._order[self._starts[slot] : self._ends[slot]]
            rows = np.array([r for r in rows if int(r) not in taken], dtype=np.int64)
            if len(rows) == 0:
                continue
            scores = self.base.item_vectors[rows].astype(np.float64) @ q64
            best = np.lexsort((rows, -scores))[:per]
            extra.extend(int(r) for r in rows[best])
        return np.asarray(extra, dtype=np.int64)

    def explain(self, user_id: str, session: SessionState, top: int = 5) -> FusionTerms | None:
        query = self.base.query(user_id)
        probs = self.encoder.next_cell_probabilities(session.recent_clicks)
        if query is None or probs is None:
            return None
        terms = self._terms(query, probs)
        if terms is None:
            return None
        _, log_short, log_long = terms

        def head(values: NDArray[np.float64]) -> dict[str, float]:
            order = np.lexsort((np.arange(len(values)), -values))[:top]
            return {self._labels[int(j)]: float(np.exp(values[j])) for j in order}

        return FusionTerms(short=head(log_short), long=head(log_long))

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        if not self.settings.enabled or not session.recent_clicks or n <= 0:
            return self.base.generate(user_id, n, session)
        probs = self.encoder.next_cell_probabilities(session.recent_clicks)
        query = self.base.query(user_id)
        if probs is None or query is None:
            return self.base.generate(user_id, n, session)
        terms = self._terms(query, probs)
        if terms is None:
            return self.base.generate(user_id, n, session)
        delta, log_short, _ = terms
        rows, scores = self.base.pool(query, n)
        extra = self._extra_rows(query, log_short, {int(r) for r in rows})
        if len(extra):
            q64 = query[0].astype(np.float64)
            rows = np.concatenate([rows, extra])
            scores = np.concatenate(
                [scores, self.base.item_vectors[extra].astype(np.float64) @ q64]
            )
        slots = np.array([self._slot.get(int(c), -1) for c in self._cell[rows]], dtype=np.int64)
        shift = np.where(slots >= 0, delta[np.maximum(slots, 0)], 0.0)
        fused = scores + shift
        order = np.lexsort((rows, -fused))[:n]
        ids = self.base.table.ids
        return [Candidate(product_id=ids[int(rows[j])], score=float(fused[j])) for j in order]


def with_session_fusion(generator: CandidateGenerator, deps: ModelDeps) -> CandidateGenerator:
    """Wrap a Two-Tower v2 generator when two_tower.session_fusion.weight > 0 and the
    loaded session encoder exposes next-cell probabilities; otherwise return it as is."""
    settings = SessionFusionSettings.from_config(deps.config)
    if not settings.enabled:
        return generator
    if not isinstance(generator, FaissCandidateGenerator):
        logger.warning("Session fusion needs the Two-Tower v2 generator; got %s, fusion off",
                       type(generator).__name__)  # fmt: skip
        return generator
    encoder = deps.session_encoder
    if not isinstance(encoder, CellProbabilityEncoder):
        logger.warning("Session fusion is configured but the session encoder (%s) gives no "
                       "cell probabilities; fusion off", type(encoder).__name__)  # fmt: skip
        return generator
    return SessionFusedGenerator(generator, encoder, deps.products, settings)
