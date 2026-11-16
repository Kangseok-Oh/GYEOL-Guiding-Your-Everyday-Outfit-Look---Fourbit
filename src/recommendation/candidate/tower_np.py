"""numpy inference for the Two-Tower v2 (no torch: serving runs beside FAISS).

Same math as model_v2.TwoTowerV2 (parity-tested):
  item  v = sum_f E_item_f[x_f] + z * w_item          b = sum_f B_item_f[x_f] + z * c_item
  user  h = masked mean_t (sum_f E_hist_f[x_tf] + z_t * w_hist)
        u = W [h ; E_age[a] ; E_gender[g]] + w0
FAISS stores [v ; b] and is queried with [u ; 1], so inner product == model score.
"""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from src.recommendation.candidate.features_v2 import ITEM_FIELDS

F32 = NDArray[np.float32]
WEIGHT_NAMES = (
    *[f"item_emb_{i}" for i in range(len(ITEM_FIELDS))],
    *[f"item_bias_{i}" for i in range(len(ITEM_FIELDS))],
    "item_price_w", "item_price_b",
    *[f"hist_emb_{i}" for i in range(len(ITEM_FIELDS))],
    "hist_price_w", "age_emb", "gender_emb", "user_proj_w", "user_proj_b",
)  # fmt: skip


class TowerWeights:
    def __init__(self, arrays: Mapping[str, NDArray[np.floating]]) -> None:
        missing = set(WEIGHT_NAMES) - set(arrays)
        extra = set(arrays) - set(WEIGHT_NAMES)
        if missing or extra:
            raise ValueError(
                f"Tower weights mismatch: missing {sorted(missing)} extra {sorted(extra)}"
            )
        self.w: dict[str, F32] = {
            k: np.ascontiguousarray(arrays[k], dtype=np.float32) for k in WEIGHT_NAMES
        }
        if not all(np.isfinite(v).all() for v in self.w.values()):
            raise ValueError("Tower weights must be finite.")
        self.dim = int(self.w["item_price_w"].shape[0])
        if self.w["user_proj_w"].shape != (self.dim, 3 * self.dim):
            raise ValueError("user_proj_w must be [dim, 3*dim].")

    def item_vectors(self, fields: NDArray[np.int64], z: F32) -> tuple[F32, F32]:
        """[N, 5] + [N] -> (vectors [N, dim], biases [N])."""
        vec = self.w["item_emb_0"][fields[:, 0]]
        bias = self.w["item_bias_0"][fields[:, 0], 0]
        for i in range(1, len(ITEM_FIELDS)):
            vec = vec + self.w[f"item_emb_{i}"][fields[:, i]]
            bias = bias + self.w[f"item_bias_{i}"][fields[:, i], 0]
        vec = vec + z[:, None] * self.w["item_price_w"][None, :]
        bias = bias + z * self.w["item_price_b"][0]
        return vec.astype(np.float32), bias.astype(np.float32)

    def faiss_vectors(self, fields: NDArray[np.int64], z: F32) -> F32:
        """[N, dim + 1] rows [v ; b] in the given order (C-contiguous float32)."""
        vec, bias = self.item_vectors(fields, z)
        return np.ascontiguousarray(np.concatenate([vec, bias[:, None]], axis=1), dtype=np.float32)

    def user_vector(self, fields: NDArray[np.int64], z: F32, profile: tuple[int, int]) -> F32:
        """History [L, 5] + [L] (L may be 0) and (age, gender) -> [dim]."""
        if len(fields):
            per_view = self.w["hist_emb_0"][fields[:, 0]]
            for i in range(1, len(ITEM_FIELDS)):
                per_view = per_view + self.w[f"hist_emb_{i}"][fields[:, i]]
            per_view = per_view + z[:, None] * self.w["hist_price_w"][None, :]
            pooled = per_view.sum(axis=0) / np.float32(len(fields))
        else:
            pooled = np.zeros(self.dim, dtype=np.float32)
        joined = np.concatenate(
            [pooled, self.w["age_emb"][profile[0]], self.w["gender_emb"][profile[1]]]
        ).astype(np.float32)
        user: F32 = (self.w["user_proj_w"] @ joined + self.w["user_proj_b"]).astype(np.float32)
        return user

    def faiss_query(self, fields: NDArray[np.int64], z: F32, profile: tuple[int, int]) -> F32:
        """[1, dim + 1] query [u ; 1]."""
        user = self.user_vector(fields, z, profile)
        return np.ascontiguousarray(np.append(user, np.float32(1.0))[None, :], dtype=np.float32)
