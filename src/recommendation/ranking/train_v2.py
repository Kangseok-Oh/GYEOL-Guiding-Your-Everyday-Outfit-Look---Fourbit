"""Train / evaluate DeepFM v2 on Part A RankingSample data (CTR target = clicked).

    # 1) selection: fit on the first (1 - holdout_fraction) of TRAIN by time, pick the
    #    epoch (and compare variants) on the chronological TRAIN holdout. VALID untouched.
    uv run python -m src.recommendation.ranking.train_v2 holdout --data-dir D --out RUN
    # 2) final: refit on all TRAIN for the frozen epoch count, evaluate VALID once,
    #    optionally write models/deepfm/v<N> (never activates CURRENT).
    uv run python -m src.recommendation.ranking.train_v2 final --data-dir D --out RUN \
        --epochs E [--version N --models-dir models]

D holds Part A's split files: meta.json (SplitMeta), ranking_train.parquet,
ranking_valid.parquet, train.parquet, valid.parquet, products.parquet, users.parquet.
test.parquet / events.parquet are never opened. Hyperparameters come from
configs/config.yaml `deepfm` (--set key=value overrides are recorded in the output).
All AUCs use src/evaluation/metrics.py auc. "bce" is the training objective
(torch binary cross-entropy = log loss) evaluated on the same rows; metrics.py has no
log-loss function.
"""

import argparse
import json
import logging
import subprocess
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from src.common.config import get_config
from src.common.seed import set_seed
from src.contracts.model_registry import ModelMeta, TrainingData
from src.contracts.schemas import SplitMeta
from src.evaluation.metrics import auc as metrics_auc
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.ranking.artifacts_v2 import save_artifacts_v2
from src.recommendation.ranking.dataset_v2 import (
    RankingFrame,
    build_frame,
    load_products,
    load_users,
    read_events,
    read_samples,
)
from src.recommendation.ranking.features_v2 import DENSE_FIELDS, RankingEncoder
from src.recommendation.ranking.model_v2 import DeepFMV2
from src.recommendation.ranking.settings_v2 import RankingSettings

logger = logging.getLogger(__name__)

EVAL_BATCH = 16384


@dataclass
class Tensors:
    single: torch.Tensor
    history: torch.Tensor
    request: torch.Tensor
    dense: torch.Tensor
    position: torch.Tensor
    label: torch.Tensor

    @classmethod
    def of(cls, frame: RankingFrame, encoder: RankingEncoder) -> "Tensors":
        return cls(
            single=torch.from_numpy(frame.single),
            history=torch.from_numpy(frame.history),
            request=torch.from_numpy(frame.request),
            dense=torch.from_numpy(encoder.scale_dense(frame.dense_raw)),
            position=torch.from_numpy(frame.position),
            label=torch.from_numpy(frame.label).float(),
        )

    def batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (
            self.single[idx],
            self.history[self.request[idx]],
            self.dense[idx],
            self.position[idx],
            self.label[idx],
        )


def auc_of(labels: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    """src/evaluation/metrics.py auc on numpy arrays (the only AUC implementation)."""
    return metrics_auc(labels.astype(int).tolist(), scores.astype(float).tolist())


def predict(model: DeepFMV2, data: Tensors, *, with_position: bool = False) -> NDArray[np.float64]:
    """Logits in row order. Default is position-free, exactly like Ranker.score."""
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(data.label), EVAL_BATCH):
            idx = torch.arange(start, min(start + EVAL_BATCH, len(data.label)))
            single, history, dense, position, _ = data.batch(idx)
            out.append(model(single, history, dense, position if with_position else None))
    return torch.cat(out).double().numpy()


def bce(logits: NDArray[np.float64], labels: NDArray[np.int64]) -> float:
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(labels).double()
    )
    return float(loss)


def group_auc(
    scores: NDArray[np.float64], labels: NDArray[np.int64], groups: NDArray[np.int64]
) -> float:
    """Mean per-request AUC (requests with both labels), via metrics.auc."""
    frame = pd.DataFrame({"g": groups, "s": scores, "y": labels})
    values = [
        auc_of(g["y"].to_numpy(), g["s"].to_numpy())
        for _, g in frame.groupby("g", sort=False)
        if 0 < g["y"].sum() < len(g)
    ]
    return float(np.mean(values)) if values else float("nan")


def train(
    settings: RankingSettings,
    encoder: RankingEncoder,
    fit: Tensors,
    evaluate: Tensors | None,
    epochs: int,
    log: list[dict[str, Any]],
) -> tuple[DeepFMV2, int]:
    """Adam + BCE. With evaluate: early stop on its (position-free) AUC, return best."""
    set_seed(settings.seed)
    torch.manual_seed(settings.seed)
    torch.set_num_threads(settings.threads)
    model = DeepFMV2(
        encoder.table_sizes,
        settings.embedding_dim,
        settings.hidden_layers,
        dropout=settings.dropout,
        max_position=settings.max_position,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    generator = torch.Generator().manual_seed(settings.seed)
    use_position = settings.max_position > 0
    n = len(fit.label)
    best_auc, best_epoch, best_state, stale = -1.0, 0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        order = torch.randperm(n, generator=generator)
        total = 0.0
        for start in range(0, n, settings.batch_size):
            idx = order[start : start + settings.batch_size]
            single, history, dense, position, label = fit.batch(idx)
            logits = model(single, history, dense, position if use_position else None)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, label)
            optimizer.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            total += float(loss) * len(idx)
        entry: dict[str, Any] = {
            "epoch": epoch,
            "train_bce": total / n,
            "seconds": round(time.perf_counter() - started, 1),
        }
        if evaluate is not None:
            logits_eval = predict(model, evaluate)
            labels = evaluate.label.long().numpy()
            entry["eval_auc"] = auc_of(labels, logits_eval)
            entry["eval_bce"] = bce(logits_eval, labels)
            if entry["eval_auc"] > best_auc:
                best_auc, best_epoch, stale = entry["eval_auc"], epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        log.append(entry)
        logger.info("epoch %s", json.dumps(entry))
        if evaluate is not None and stale >= settings.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        return model.eval(), best_epoch
    return model.eval(), epochs


# ---- non-neural baselines on exactly the same rows ----------------------------------


def baseline_scores(
    fit_frame: RankingFrame, fit_samples: pd.DataFrame, eval_frame: RankingFrame,
    eval_samples: pd.DataFrame,
) -> dict[str, NDArray[np.float64]]:  # fmt: skip
    """history-match heuristic, smoothed item CTR (fit rows only), dense-feature LR."""
    col = {name: i for i, name in enumerate(DENSE_FIELDS)}
    raw = eval_frame.dense_raw
    heuristic = (
        raw[:, col["hist_same_l3"]]
        + raw[:, col["hist_same_color"]]
        + raw[:, col["hist_same_price_bucket"]]
    )
    prior = float(fit_frame.label.mean())
    stats = fit_samples.groupby("product_id")["clicked"].agg(["sum", "count"])
    smoothed = (stats["sum"] + prior * 10.0) / (stats["count"] + 10.0)
    item_ctr = eval_samples["product_id"].map(smoothed).fillna(prior).to_numpy(dtype=np.float64)

    mean, std = fit_frame.dense_raw.mean(0), fit_frame.dense_raw.std(0) + 1e-6
    x = torch.from_numpy((fit_frame.dense_raw - mean) / std).double()
    y = torch.from_numpy(fit_frame.label).double()
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    lbfgs = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        lbfgs.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
        loss = loss + 1e-4 * (w @ w)
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    lbfgs.step(closure)  # type: ignore[no-untyped-call]
    xe = torch.from_numpy((eval_frame.dense_raw - mean) / std).double()
    lr = (xe @ w + b).detach().numpy()
    return {"history_match_heuristic": heuristic, "item_ctr_smoothed": item_ctr, "dense_lr": lr}


# ---- CLI -----------------------------------------------------------------------------


def _ordered(samples: pd.DataFrame) -> pd.DataFrame:
    """Sample rows in RankingFrame order (request first-seen order, then position)."""
    keys = ["user_id", "session_id", "timestamp"]
    requests = samples[keys].drop_duplicates().reset_index(drop=True).reset_index(names="request")
    keyed = samples.merge(requests, on=keys, how="left")
    return keyed.sort_values(["request", "position"], kind="stable").reset_index(drop=True)


def _apply_overrides(settings: RankingSettings, items: list[str]) -> RankingSettings:
    changes: dict[str, Any] = {}
    for item in items:
        key, _, value = item.partition("=")
        current = getattr(settings, key)
        if isinstance(current, bool):
            changes[key] = value.lower() in ("1", "true", "yes")
        elif isinstance(current, tuple):
            changes[key] = tuple(int(v) for v in value.split(",") if v)
        else:
            changes[key] = type(current)(value)
    updated = replace(settings, **changes)
    updated.validate()
    return updated


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _fit_encoder(
    settings: RankingSettings, samples: pd.DataFrame, products: list[Any], users: list[Any]
) -> RankingEncoder:
    rows = list(zip(samples["user_id"].astype(str), samples["product_id"].astype(str), strict=True))
    return RankingEncoder.fit(
        rows, products, users,
        price_buckets=settings.price_buckets, id_min_count=settings.id_min_count,
        history_limit=settings.history_limit, new_item_days=settings.new_item_days,
        id_embeddings=settings.id_embeddings,
    )  # fmt: skip


def evaluate_all(
    name: str,
    model: DeepFMV2,
    data: Tensors,
    frame: RankingFrame,
    known_user: NDArray[np.bool_],
) -> dict[str, Any]:
    logits = predict(model, data)
    labels = frame.label
    out: dict[str, Any] = {
        "rows": int(len(labels)),
        "positive_rate": float(labels.mean()),
        "auc": auc_of(labels, logits),
        "bce": bce(logits, labels),
        "group_auc": group_auc(logits, labels, frame.request),
        "auc_known_users": (
            auc_of(labels[known_user], logits[known_user]) if known_user.any() else None
        ),
        "auc_unknown_users": (
            auc_of(labels[~known_user], logits[~known_user]) if (~known_user).any() else None
        ),
        "known_user_share": float(known_user.mean()),
    }
    if model.max_position > 0:
        with_pos = predict(model, data, with_position=True)
        out["diagnostic_auc_with_logged_position"] = auc_of(labels, with_pos)
    logger.info("%s %s", name, json.dumps(out))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["holdout", "final"])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--epochs", type=int, help="final: frozen epoch count from holdout")
    parser.add_argument("--version", type=int, help="final: write models/deepfm/v<N>")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = get_config()
    settings = _apply_overrides(RankingSettings.from_config(config), args.overrides)
    args.out.mkdir(parents=True, exist_ok=False)
    data = args.data_dir
    split = SplitMeta.model_validate_json((data / "meta.json").read_text(encoding="utf-8"))
    products = load_products(data / "products.parquet")
    users = load_users(data / "users.parquet")
    updater = HistoryFeatureUpdater(settings.history_limit)
    train_samples = read_samples(data / "ranking_train.parquet")
    if (train_samples["timestamp"] >= pd.Timestamp(split.train_end)).any():
        raise ValueError("ranking_train has rows at or after train_end.")
    report: dict[str, Any] = {"mode": args.mode, "settings": settings.as_params(),
                              "overrides": args.overrides, "data_dir": str(data)}  # fmt: skip
    log: list[dict[str, Any]] = []

    if args.mode == "holdout":
        cut = train_samples["timestamp"].quantile(1.0 - settings.holdout_fraction)
        inner = train_samples[train_samples["timestamp"] < cut]
        hold = train_samples[train_samples["timestamp"] >= cut]
        events = read_events([data / "train.parquet"])  # TRAIN only; states use < t
        encoder = _fit_encoder(settings, inner, products, users)
        inner_frame = build_frame(inner, events, encoder, products, users, updater)
        encoder = encoder.with_dense_stats(inner_frame.dense_raw)
        hold_frame = build_frame(hold, events, encoder, products, users, updater)
        model, best = train(
            settings, encoder, Tensors.of(inner_frame, encoder), Tensors.of(hold_frame, encoder),
            settings.max_epochs, log,
        )  # fmt: skip
        known = hold_frame.single[:, 0] != 0
        report["holdout_cut"] = str(cut)
        report["best_epoch"] = best
        report["holdout"] = evaluate_all("holdout", model, Tensors.of(hold_frame, encoder),
                                         hold_frame, known)  # fmt: skip
        hold_ordered = _ordered(hold)
        inner_ordered = _ordered(inner)
        report["baselines_holdout"] = {
            k: auc_of(hold_frame.label, v)
            for k, v in baseline_scores(
                inner_frame, inner_ordered, hold_frame, hold_ordered
            ).items()
        }
    else:
        if args.epochs is None:
            raise SystemExit("final mode needs --epochs (frozen from the holdout run).")
        valid_samples = read_samples(data / "ranking_valid.parquet")
        if (valid_samples["timestamp"] >= pd.Timestamp(split.valid_end)).any():
            raise ValueError("ranking_valid has rows at or after valid_end.")
        events = read_events([data / "train.parquet", data / "valid.parquet"])
        encoder = _fit_encoder(settings, train_samples, products, users)
        train_frame = build_frame(train_samples, events, encoder, products, users, updater)
        encoder = encoder.with_dense_stats(train_frame.dense_raw)
        valid_frame = build_frame(valid_samples, events, encoder, products, users, updater)
        fit_data = Tensors.of(train_frame, encoder)
        model, _ = train(settings, encoder, fit_data, None, args.epochs, log)
        report["epochs"] = args.epochs
        report["train"] = evaluate_all("train", model, Tensors.of(train_frame, encoder),
                                       train_frame, train_frame.single[:, 0] != 0)  # fmt: skip
        report["valid"] = evaluate_all("valid", model, Tensors.of(valid_frame, encoder),
                                       valid_frame, valid_frame.single[:, 0] != 0)  # fmt: skip
        report["baselines_valid"] = {
            k: auc_of(valid_frame.label, v)
            for k, v in baseline_scores(
                train_frame, _ordered(train_samples), valid_frame, _ordered(valid_samples)
            ).items()
        }
        if args.version is not None:
            meta = ModelMeta(
                model="deepfm",
                version=args.version,
                created_at=datetime.now().astimezone(),
                data=TrainingData(
                    train_end=split.train_end,
                    valid_end=split.valid_end,
                    n_events=int(len(train_samples)),
                ),  # fmt: skip
                metrics={
                    "auc": float(report["valid"]["auc"]),
                    "bce": float(report["valid"]["bce"]),
                },  # fmt: skip
                params={**settings.as_params(), "epochs": args.epochs, "format_version": 2},
                git_commit=_git_commit(),
            )
            target = args.models_dir / "deepfm" / f"v{args.version}"
            save_artifacts_v2(target, encoder, model, meta, activate=False)
            report["artifact"] = str(target)
    report["log"] = log
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str), "utf-8")
    logger.info("report written to %s", args.out / "report.json")


if __name__ == "__main__":
    main()
