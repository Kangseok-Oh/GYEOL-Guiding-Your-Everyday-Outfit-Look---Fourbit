"""Two-Tower v2 training with TRAIN-only epoch selection (Part C, torch only, no faiss).

This is the trainer that produced ``models/two_tower/v4`` (frozen run ``auxD_full_e17``;
ported from the experiment script ``tt_train.py``, sha256 ``2fdb29be...``, logic unchanged).
It reuses train_v2's Encoded / Catalog / sampled_loss / aux_term / evaluate and model_v2 /
features_v2 as they are: sampled softmax over 1 positive + 4 uniform random negatives
redrawn every epoch (명세 8장), plus ``aux_cell_weight`` x cell-prediction CE when > 0
(an additional term, never a replacement). Seed get_seed().

Difference from train_v2 (selection only): VALID is never read.

    inner: vocabulary/catalog at t_inner (TRAIN timestamp 8/9 quantile); trains on Part A
           TRAIN 1:4 positives before t_inner with TRAIN events before t_inner; evaluates
           every epoch on TRAIN groups whose session starts in [t_inner, train_end) and keeps
           the epoch with the lowest holdout full-catalog NLL (patience from config).
    full:  vocabulary/catalog at train_end; trains on all TRAIN groups for exactly
           ``--epochs`` epochs (the inner-selected count). No evaluation data at all.

Epoch 0 is the untrained model (evaluated, not updated), so ``--epochs 17`` = 17 updates
passes. ``--dim`` / ``--aux-weight`` override two_tower.embedding_dim /
two_tower.train.aux_cell_weight for this run only and are recorded in report.json.

    uv run python -m src.recommendation.candidate.train_v2_holdout full <archive.zip> <new dir> \
        --epochs 17 --dim 32 --aux-weight 1.0      # reproduces v4 (see RUNBOOK.md)
"""

import argparse
import hashlib
import io
import json
import logging
import math
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.common.config import get_config
from src.common.seed import derive_seed, set_seed
from src.contracts.schemas import Product, SplitMeta, User
from src.recommendation.candidate.features_v2 import (
    ItemTable,
    UniformNegativeSampler,
    VocabV2,
    build_sampled_examples,
)
from src.recommendation.candidate.model_v2 import TwoTowerV2
from src.recommendation.candidate.settings import TrainSettings
from src.recommendation.candidate.train_v2 import (
    Catalog,
    Encoded,
    aux_term,
    evaluate,
    sampled_loss,
)

logger = logging.getLogger(__name__)
INNER_QUANTILE = 8 / 9  # t_inner: same holdout boundary as the frozen v4 selection


def _read(zipped: ZipFile, name: str) -> pd.DataFrame:
    if "test" in name or "valid" in name:
        raise ValueError("train_v2_holdout never reads VALID or TEST members.")
    return pq.read_table(io.BytesIO(zipped.read(f"Twotower/{name}"))).to_pandas()


def _git_commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def resolve_settings(
    config: dict[str, Any], dim: int | None, aux_weight: float | None
) -> TrainSettings:
    """Config settings with the run's explicit overrides; the 1:4 protocol is mandatory."""
    s = TrainSettings.from_config(config)
    if dim is not None:
        if dim <= 0:
            raise ValueError("--dim must be positive.")
        s = replace(s, embedding_dim=dim)
    if aux_weight is not None:
        if not aux_weight >= 0:  # also rejects NaN
            raise ValueError("--aux-weight must be >= 0.")
        s = replace(s, aux_cell_weight=aux_weight)
    if not (
        s.objective == "sampled_softmax"
        and s.negative_sampling == "resample"
        and s.negative_ratio == 4
    ):
        raise ValueError("train_v2_holdout requires the 1:4 resampled sampled-softmax protocol.")
    return s


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("inner", "full"))
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=None, help="full mode: fixed epoch count")
    p.add_argument("--dim", type=int, default=None, help="override two_tower.embedding_dim")
    p.add_argument(
        "--aux-weight", type=float, default=None, help="override two_tower.train.aux_cell_weight"
    )
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a fresh directory (no overwrite)")
    if a.mode == "full" and not a.epochs:
        p.error("--epochs required for full")
    logging.basicConfig(level="INFO", stream=sys.stdout, format="%(asctime)s %(message)s")
    s = resolve_settings(get_config(), a.dim, a.aux_weight)
    set_seed(s.seed, deterministic_torch=True)
    torch.set_num_threads(s.threads)
    t0 = time.perf_counter()
    sha = hashlib.sha256(a.archive.read_bytes()).hexdigest()
    with ZipFile(a.archive) as z:
        meta = SplitMeta.model_validate_json(z.read("Twotower/meta.json"))
        train = _read(z, "train.parquet")
        tt = _read(z, "two_tower_train.parquet")
        products = [
            Product.model_validate(r) for r in _read(z, "products.parquet").to_dict("records")
        ]
        users = [User.model_validate(r) for r in _read(z, "users.parquet").to_dict("records")]
    if train["timestamp"].max() >= meta.train_end or tt["timestamp"].max() >= meta.train_end:
        raise ValueError("TRAIN rows at/after train_end (leakage).")
    by_id = {u.user_id: u for u in users}
    t_inner = pd.Timestamp(train["timestamp"].quantile(INNER_QUANTILE)).to_pydatetime()
    if a.mode == "inner":
        cutoff = t_inner
        ev_train, tt_train = train.loc[train.timestamp < cutoff], tt.loc[tt.timestamp < cutoff]
    else:
        cutoff = meta.train_end
        ev_train, tt_train = train, tt
    vocab = VocabV2.build(products, users, cutoff, s.price_buckets)
    table = ItemTable(vocab, products)
    tr_ex, tr_stats = build_sampled_examples(
        ev_train, tt_train, table, by_id, history_limit=s.history_limit
    )
    logger.info("train examples %s", tr_stats)
    ho: Encoded | None = None
    ho_stats: dict[str, int] = {}
    if a.mode == "inner":
        ho_samples = tt.loc[(tt.timestamp >= t_inner) & (tt.timestamp < meta.train_end)]
        ho_ex, ho_stats = build_sampled_examples(
            train,
            ho_samples,
            table,
            by_id,
            history_limit=s.history_limit,
            window=(t_inner, meta.train_end),
        )
        logger.info("holdout examples %s", ho_stats)
        ho = Encoded(ho_ex, table, s)
    tr, cat = Encoded(tr_ex, table, s), Catalog(table)
    sampler = UniformNegativeSampler(table, tr_ex, ev_train.loc[ev_train.event_type == "purchase"])
    model = TwoTowerV2(vocab.item_sizes, vocab.profile_sizes, s.embedding_dim)
    opt = torch.optim.Adam(model.parameters(), lr=s.learning_rate, weight_decay=s.weight_decay)
    shuffle = torch.Generator().manual_seed(derive_seed("two_tower_v2_shuffle", s.seed))
    history: list[dict[str, Any]] = []
    best, best_epoch, stale = math.inf, 0, 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    last = s.max_epochs if a.mode == "inner" else int(a.epochs)
    stop = f"max_epochs {last} reached"
    for epoch in range(last + 1):
        tick = time.perf_counter()
        if epoch:
            model.train()
            neg = sampler.sample(
                derive_seed(f"two_tower_v2_negatives:{epoch}", s.seed), s.negative_ratio
            )
            cand = torch.cat([tr.cand[:, :1], torch.from_numpy(neg)], dim=1)
            order = torch.randperm(len(tr), generator=shuffle)
            for start in range(0, len(order), s.batch_size):
                part = order[start : start + s.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = sampled_loss(model, tr, cat, part, cand)  # primary 1:4, unchanged
                if s.aux_cell_weight > 0:  # additional term, never a replacement
                    loss = loss + s.aux_cell_weight * aux_term(model, tr, cat, part)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss.")
                loss.backward()  # type: ignore[no-untyped-call]
                opt.step()
        rec: dict[str, Any] = {
            "epoch": epoch,
            "train": evaluate(model, tr, cat, s.batch_size),
            "seconds": round(time.perf_counter() - tick, 2),
        }
        if ho is not None:
            rec["holdout"] = evaluate(model, ho, cat, s.batch_size)
            v = rec["holdout"]["full_catalog_nll"]
            logger.info(
                "epoch %d train sampled %.4f | holdout sampled %.4f full %.4f",
                epoch,
                rec["train"]["sampled_loss"],
                rec["holdout"]["sampled_loss"],
                v,
            )
            if v < best:
                best, best_epoch, stale = v, epoch, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                stale += 1
                if stale >= s.patience:
                    stop = f"patience {s.patience}: no holdout improvement after epoch {best_epoch}"
                    history.append(rec)
                    break
        else:
            logger.info(
                "epoch %d train sampled %.4f full %.4f",
                epoch,
                rec["train"]["sampled_loss"],
                rec["train"]["full_catalog_nll"],
            )
            best_epoch = epoch
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        history.append(rec)
    model.load_state_dict(best_state)
    model.eval()
    a.out.mkdir(parents=True)
    torch.save(best_state, a.out / "checkpoint.pt")
    np.savez(a.out / "weights.npz", allow_pickle=False, **model.export())
    (a.out / "vocab.json").write_text(
        json.dumps(vocab.to_json(), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    aux = s.aux_cell_weight > 0
    report = {
        "architecture": "Two-Tower v2 (features_v2/model_v2)",
        "trainer": "train_v2_holdout",
        "objective": "sampled softmax, 1 positive + 4 uniform random negatives redrawn every epoch",
        "mode": a.mode,
        "variant": "aux" if aux else "v2",
        "aux_weight": s.aux_cell_weight,
        "additional_training_term": (
            "aux_weight * CE over cells (Item Tower cell table)" if aux else None
        ),
        "overrides": {"embedding_dim": a.dim, "aux_cell_weight": a.aux_weight},
        "git_commit": _git_commit(),
        "archive_sha256": sha,
        "cutoff": cutoff.isoformat(),
        "t_inner": t_inner.isoformat(),
        "settings": asdict(s),
        "parameters": sum(x.numel() for x in model.parameters()),
        "examples": {"train": tr_stats, "holdout": ho_stats},
        "selection": (
            "min TRAIN-holdout full_catalog_nll with patience"
            if a.mode == "inner"
            else f"fixed {a.epochs} epochs (inner-selected); no evaluation data"
        ),
        "best_epoch": best_epoch,
        "best_holdout_full_nll": best if a.mode == "inner" else None,
        "stop_reason": stop,
        "history": history,
        "VALID_read": False,
        "TEST_read": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (a.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    logger.info(
        "saved %s best_epoch %d (%s) %.1fs", a.out, best_epoch, stop, report["elapsed_seconds"]
    )


if __name__ == "__main__":
    main()
