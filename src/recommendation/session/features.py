"""Session GRU vocabularies and per-click attribute encoding (Part C).

A click (viewed product) is encoded only from catalog attributes available at inference
time: category_l1, the (category_l1, category_l3) cell, color and a price bucket.
Product IDs, persona, popularity and any simulator value are never used. The cell is
also the prediction target, matching the cells the Two-Tower v4 auxiliary loss uses.

Vocabularies are fitted on fitting-period clicks only, sorted (independent of row order
and PYTHONHASHSEED) and stored in the artifact. Index 0 = padding / unknown in every
input table; the target vocabulary has no unknown class (unknown targets are skipped in
training and count as misses in evaluation).
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator

from src.contracts.schemas import Product

PAD = 0
INPUT_TABLES: tuple[str, ...] = ("l1", "cell", "color", "price_bucket")
CELL_SEPARATOR = " / "


def _clean(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def cell_key(product: Product) -> str | None:
    """'l1 / l3' (human readable, also the interest() string); None if either is missing."""
    l1, l3 = _clean(product.category_l1), _clean(product.category_l3)
    return None if l1 is None or l3 is None else f"{l1}{CELL_SEPARATOR}{l3}"


class _VocabState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    format_version: Literal[1]
    l1: list[str]
    cell: list[str]  # input cells; entry i has index i + 1
    color: list[str]
    price_edges: list[float]  # ascending interior edges on log1p(price)
    targets: list[str]  # output classes (cells), index i = class i

    @model_validator(mode="after")
    def _check(self) -> Self:
        for name in ("l1", "cell", "color", "targets"):
            values = getattr(self, name)
            if values != sorted(set(values)):
                raise ValueError(f"{name} vocabulary must be sorted and unique.")
        if self.price_edges != sorted(self.price_edges) or not all(
            math.isfinite(e) for e in self.price_edges
        ):
            raise ValueError("price_edges must be finite and ascending.")
        if not self.targets:
            raise ValueError("At least one target class is required.")
        return self


class SessionVocab:
    """Fitted, immutable vocabularies + per-product attribute rows."""

    def __init__(self, state: _VocabState) -> None:
        self.state = state
        self._l1 = {v: i + 1 for i, v in enumerate(state.l1)}
        self._cell = {v: i + 1 for i, v in enumerate(state.cell)}
        self._color = {v: i + 1 for i, v in enumerate(state.color)}
        self._target = {v: i for i, v in enumerate(state.targets)}
        self._edges = np.asarray(state.price_edges, dtype=np.float64)

    @classmethod
    def fit(cls, clicked: Iterable[Product], price_buckets: int) -> "SessionVocab":
        """Fit on the products of fitting-period clicks (duplicates allowed)."""
        if price_buckets < 1:
            raise ValueError("price_buckets must be >= 1.")
        l1, cells, colors, prices = set(), set(), set(), []
        for p in clicked:
            if (v := _clean(p.category_l1)) is not None:
                l1.add(v)
            if (c := cell_key(p)) is not None:
                cells.add(c)
            if (v := _clean(p.color)) is not None:
                colors.add(v)
            prices.append(math.log1p(p.price))
        if not prices:
            raise ValueError("Cannot fit the session vocabulary on zero clicks.")
        quantiles = np.quantile(np.asarray(prices), np.linspace(0, 1, price_buckets + 1)[1:-1])
        state = _VocabState(
            format_version=1,
            l1=sorted(l1),
            cell=sorted(cells),
            color=sorted(colors),
            price_edges=sorted({float(q) for q in quantiles}),
            targets=sorted(cells),
        )
        return cls(state)

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "SessionVocab":
        return cls(_VocabState.model_validate(dict(state)))

    def to_state(self) -> dict[str, Any]:
        return self.state.model_dump(mode="json")

    @property
    def table_sizes(self) -> dict[str, int]:
        """Rows per input table including PAD."""
        return {
            "l1": len(self.state.l1) + 1,
            "cell": len(self.state.cell) + 1,
            "color": len(self.state.color) + 1,
            "price_bucket": len(self.state.price_edges) + 2,
        }

    @property
    def n_targets(self) -> int:
        return len(self.state.targets)

    def target_index(self, product: Product) -> int | None:
        key = cell_key(product)
        return None if key is None else self._target.get(key)

    def target_label(self, index: int) -> str:
        return self.state.targets[index]

    def attributes(self, product: Product) -> tuple[int, int, int, int]:
        """(l1, cell, color, price_bucket) indices; unknown values -> PAD."""
        l1 = self._l1.get(_clean(product.category_l1) or "", PAD)
        cell = self._cell.get(cell_key(product) or "", PAD)
        color = self._color.get(_clean(product.color) or "", PAD)
        bucket = int(np.searchsorted(self._edges, math.log1p(product.price), side="right")) + 1
        return (l1, cell, color, bucket)


class ClickEncoder:
    """Catalog lookup: product_id -> attribute row; unknown IDs are dropped."""

    def __init__(self, vocab: SessionVocab, products: Sequence[Product]) -> None:
        self.vocab = vocab
        self._rows: dict[str, tuple[int, int, int, int]] = {
            p.product_id: vocab.attributes(p) for p in products
        }

    def encode(self, clicks: Sequence[str], max_len: int) -> NDArray[np.int64]:
        """Last max_len known clicks (oldest -> newest) as int64 [t, 4]; t may be 0."""
        rows = [self._rows[c] for c in clicks if c in self._rows][-max_len:]
        return np.asarray(rows, dtype=np.int64).reshape(-1, len(INPUT_TABLES))
