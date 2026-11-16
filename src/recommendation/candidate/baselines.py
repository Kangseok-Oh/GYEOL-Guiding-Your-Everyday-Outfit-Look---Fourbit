"""Baseline candidate generators for controlled comparison (Part C, Step 2).

All use category.CatalogIndex, so catalog eligibility, Top-K, deterministic ties and the
repeat-purchase rule are identical to the category retrievers (see category.py).

random             every eligible item scores 0; order = per-user pseudo-random tie key
global_popularity  item score = TRAIN purchase count of the item (0 if never bought)
id_two_tower       existing ID-only experimental model: dot product for TRAIN-mapped items
                   that are eligible; unmapped items are not rankable; unknown users -> []
with_fallback      evaluation composite: primary, or fallback when primary returns [] (it
                   mirrors the pipeline's cold-start path; not a contract change)
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.contracts.recommendation import Candidate, CandidateGenerator, SessionState
from src.recommendation.candidate.category import CatalogIndex, FloatArray, check_before
from src.recommendation.candidate.evaluate import data_cutoff
from src.recommendation.candidate.model import TwoTowerModel
from src.recommendation.candidate.pilot_checkpoint import restore_experiment


class RandomGenerator:
    def __init__(self, catalog: CatalogIndex) -> None:
        self.catalog = catalog
        self.data_cutoff: datetime = catalog.cutoff

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return self.catalog.top_k(np.zeros(len(self.catalog)), user_id, n)


class GlobalPopularityGenerator:
    def __init__(self, catalog: CatalogIndex, train_events: pd.DataFrame) -> None:
        check_before(train_events, catalog.cutoff, "train_events")
        self.catalog = catalog
        self.data_cutoff: datetime = catalog.cutoff
        bought = train_events.loc[train_events["event_type"] == "purchase", "product_id"]
        scores = np.zeros(len(catalog), dtype=np.float64)
        for pid, count in bought.value_counts().items():
            index = catalog.position.get(str(pid))
            if index is not None:
                scores[index] = float(count)
        self.scores: FloatArray = scores

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return self.catalog.top_k(self.scores, user_id, n)


class IdTwoTowerAdapter:
    """Ranks the experimental ID-only model under the shared Top-K rules."""

    def __init__(
        self,
        catalog: CatalogIndex,
        model: TwoTowerModel,
        user_mapping: dict[str, int],
        item_mapping: dict[str, int],
        data_cutoff: datetime,
    ) -> None:
        if data_cutoff > catalog.cutoff:
            raise ValueError("Model data_cutoff must not be after the catalog cutoff.")
        self.catalog = catalog
        self.data_cutoff: datetime = catalog.cutoff
        self.users = model.user_embedding.weight.detach().cpu().double()
        self.user_mapping = dict(user_mapping)
        rows = [(catalog.position[p], i) for p, i in item_mapping.items() if p in catalog.position]
        self.item_positions = np.array([r[0] for r in rows], dtype=np.int64)
        items = model.item_embedding.weight.detach().cpu().double()
        self.item_vectors = items[torch.tensor([r[1] for r in rows], dtype=torch.long)]

    @classmethod
    def from_pilot(
        cls, catalog: CatalogIndex, directory: Path, data_cutoff: datetime
    ) -> "IdTwoTowerAdapter":
        model, info = restore_experiment(directory)
        return cls(catalog, model, info.user_mapping, info.item_mapping, data_cutoff)

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        index = self.user_mapping.get(user_id)
        if index is None:
            return []
        scores = np.full(len(self.catalog), -np.inf)
        with torch.no_grad():
            dots = (self.item_vectors @ self.users[index]).numpy()
        scores[self.item_positions] = dots
        return self.catalog.top_k(scores, user_id, n)


class FallbackGenerator:
    def __init__(self, primary: CandidateGenerator, fallback: CandidateGenerator) -> None:
        self.primary, self.fallback = primary, fallback
        self.data_cutoff: datetime = max(data_cutoff(primary), data_cutoff(fallback))

    def generate(self, user_id: str, n: int, session: SessionState) -> list[Candidate]:
        return self.primary.generate(user_id, n, session) or self.fallback.generate(
            user_id, n, session
        )
