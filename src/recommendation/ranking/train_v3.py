"""Train / evaluate DeepFM v2 + causal item statistics (artifact format 3).

    # 1) selection on the chronological TRAIN holdout (VALID untouched). Item statistics for
    #    fitting rows are as of each request; holdout rows read a snapshot frozen at the cut.
    uv run python -m src.recommendation.ranking.train_v3 holdout --data-dir D --out RUN \
        [--item-features none|ctr|all]
    # 2) final: all TRAIN for the frozen epoch count, snapshot at train_end, VALID once,
    #    optionally write models/deepfm/v<N> (format 3; never activates CURRENT).
    uv run python -m src.recommendation.ranking.train_v3 final --data-dir D --out RUN \
        --epochs E [--version N --models-dir models]

Same data files, encoder, labels, seed, optimizer, batch order, dropout, training-only
position bias and early stopping as train_v2; ``--item-features none`` reproduces train_v2
exactly. Item statistics (item_stats.py) come from TRAIN impression/view events only.
Settings: configs/config.yaml ``deepfm`` and ``deepfm.item_stats``. All AUCs use
src/evaluation/metrics.py; "bce" is the torch log loss on the same rows.
"""

import argparse
import json
import logging
import time
from dataclasses import replace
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
from src.contracts.recommendation import RankingContext, SessionState
from src.contracts.schemas import SplitMeta
from src.feature_store.memory import InMemoryFeatureStore
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.ranking.artifacts_v3 import save_artifacts_v3
from src.recommendation.ranking.dataset_v2 import (
    RankingFrame,
    build_frame,
    load_products,
    load_users,
    read_events,
    read_samples,
)
from src.recommendation.ranking.features_v2 import RankingEncoder
from src.recommendation.ranking.item_stats import (
    ItemEventIndex,
    ItemFeatureEncoder,
    ItemStatsSettings,
    click_known_times,
    time_us,
    to_us,
)
from src.recommendation.ranking.model_item import DeepFMItemStats
from src.recommendation.ranking.ranker_v2 import HistoryDeepFMRanker
from src.recommendation.ranking.ranker_v3 import ItemStatsDeepFMRanker
from src.recommendation.ranking.settings_v2 import RankingSettings
from src.recommendation.ranking.train_v2 import (
    EVAL_BATCH,
    Tensors,
    _apply_overrides,
    _fit_encoder,
    _git_commit,
    _ordered,
    auc_of,
    baseline_scores,
    bce,
    group_auc,
)

logger = logging.getLogger(__name__)
LATENCY_CANDIDATES = 300


def predict(model: DeepFMItemStats, data: Tensors, item: torch.Tensor) -> NDArray[np.float64]:
    """Position-free logits in row order, exactly like Ranker.score."""
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(data.label), EVAL_BATCH):
            idx = torch.arange(start, min(start + EVAL_BATCH, len(data.label)))
            single, history, dense, _, _ = data.batch(idx)
            out.append(model(single, history, dense, item[idx]))
    return torch.cat(out).double().numpy()


def train(
    settings: RankingSettings,
    encoder: RankingEncoder,
    n_item: int,
    fit: Tensors,
    fit_item: torch.Tensor,
    evaluate: tuple[Tensors, torch.Tensor] | None,
    epochs: int,
    log: list[dict[str, Any]],
) -> tuple[DeepFMItemStats, int]:
    """train_v2.train with item fields: same seeding, RNG order and early stopping."""
    set_seed(settings.seed)
    torch.manual_seed(settings.seed)
    torch.set_num_threads(settings.threads)
    model = DeepFMItemStats(
        encoder.table_sizes,
        settings.embedding_dim,
        settings.hidden_layers,
        n_item,
        dropout=settings.dropout,
        max_position=settings.max_position,
        seed=settings.seed,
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
            logits = model(
                single, history, dense, fit_item[idx], position if use_position else None
            )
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
            logits_eval = predict(model, evaluate[0], evaluate[1])
            labels = evaluate[0].label.long().numpy()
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


def _item_matrix(
    index: ItemEventIndex, items: ItemFeatureEncoder | None, ordered: pd.DataFrame, k_us: int | None
) -> tuple[torch.Tensor, dict[str, NDArray[np.float64]]]:
    raw = index.raw(ordered["product_id"].astype(str).tolist(), to_us(ordered["timestamp"]), k_us)
    if items is None:
        return torch.zeros((len(ordered), 0), dtype=torch.float32), raw
    return torch.from_numpy(items.scale(raw)), raw


def serving_parity(
    items: ItemFeatureEncoder, ordered: pd.DataFrame, event_raw: dict[str, NDArray[np.float64]]
) -> dict[str, Any]:
    """Snapshot-only serving path vs the event path on every request of the evaluation rows."""
    max_rel, counts_exact = 0.0, True
    for _, group in ordered.groupby("request", sort=False):
        rows = group.index.to_numpy()
        served = items.snapshot.raw(
            group["product_id"].astype(str).tolist(),
            time_us(group["timestamp"].iat[0].to_pydatetime()),
        )
        for key in ("n_imp", "n_click"):
            counts_exact &= bool(np.array_equal(served[key], event_raw[key][rows]))
        for key in ("d_imp", "d_click"):
            ref = event_raw[key][rows]
            rel = np.abs(served[key] - ref) / np.maximum(np.abs(ref), 1e-300)
            max_rel = max(max_rel, float(rel.max()))
    ok = counts_exact and max_rel < 1e-9
    if not ok:
        raise ValueError(f"Serving parity failed: counts_exact={counts_exact}, max_rel={max_rel}")
    return {
        "requests": int(ordered["request"].nunique()),
        "counts_exact": counts_exact,
        "decayed_max_rel_err": max_rel,
    }


def _latency(
    ranker: Any, store_users: list[str], eligible: list[str], when: datetime, seed: int
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    cands = {
        u: [str(p) for p in rng.choice(eligible, LATENCY_CANDIDATES, replace=False)]
        for u in store_users
    }
    context = RankingContext(request_time=when, session=SessionState())
    for user in store_users[:10]:
        ranker.score(user, cands[user], context)
    times = []
    for user in (store_users[10:] * 2)[:100]:
        started = time.perf_counter()
        ranker.score(user, cands[user], context)
        times.append((time.perf_counter() - started) * 1e3)
    first = store_users[10]
    same = ranker.score(first, cands[first], context) == ranker.score(first, cands[first], context)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "candidates": LATENCY_CANDIDATES,
        "deterministic": bool(same),
    }


def evaluate_rows(
    name: str, model: DeepFMItemStats, data: Tensors, item: torch.Tensor, frame: RankingFrame
) -> tuple[dict[str, Any], NDArray[np.float64]]:
    logits = predict(model, data, item)
    labels = frame.label
    out = {
        "rows": int(len(labels)),
        "positive_rate": float(labels.mean()),
        "auc": auc_of(labels, logits),
        "bce": bce(logits, labels),
        "group_auc": group_auc(logits, labels, frame.request),
    }
    logger.info("%s %s", name, json.dumps(out))
    return out, logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["holdout", "final"])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--item-features", choices=["none", "ctr", "all"], default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--epochs", type=int, help="final: frozen epoch count from holdout")
    parser.add_argument("--version", type=int, help="final: write models/deepfm/v<N> (format 3)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = get_config()
    settings = _apply_overrides(RankingSettings.from_config(config), args.overrides)
    item_settings = ItemStatsSettings.from_config(config)
    if args.item_features is not None:
        item_settings = replace(item_settings, feature_set=args.item_features)
        item_settings.validate()
    args.out.mkdir(parents=True, exist_ok=False)
    data = args.data_dir
    split = SplitMeta.model_validate_json((data / "meta.json").read_text(encoding="utf-8"))
    products = load_products(data / "products.parquet")
    users = load_users(data / "users.parquet")
    product_ids = [p.product_id for p in products]
    updater = HistoryFeatureUpdater(settings.history_limit)
    train_samples = read_samples(data / "ranking_train.parquet")
    train_events = read_events([data / "train.parquet"])  # TRAIN only for item statistics
    train_end = pd.Timestamp(split.train_end)
    if (train_samples["timestamp"] >= train_end).any() or (
        train_events["timestamp"] >= train_end
    ).any():
        raise ValueError("TRAIN rows at or after train_end.")
    impressions = click_known_times(train_events)
    index = ItemEventIndex(impressions, product_ids, item_settings.half_life_days)
    n_item = len(item_settings.features)
    report: dict[str, Any] = {
        "mode": args.mode,
        "settings": settings.as_params(),
        "item_stats": item_settings.as_params(),
        "overrides": args.overrides,
        "data_dir": str(data),
        "git_commit": _git_commit(),
    }
    keys = ["user_id", "session_id", "product_id", "position", "timestamp"]
    rebuilt = train_samples.merge(
        impressions[keys + ["clicked"]].rename(columns={"clicked": "rb"}),
        on=keys,
        how="left",
        validate="1:1",
    )
    report["labels_rebuilt_equal"] = bool(
        rebuilt["rb"].notna().all() and (rebuilt["rb"] == rebuilt["clicked"]).all()
    )
    if not report["labels_rebuilt_equal"]:
        raise ValueError("Click-known reconstruction does not reproduce ranking_train labels.")
    log: list[dict[str, Any]] = []

    if args.mode == "holdout":
        cut = train_samples["timestamp"].quantile(1.0 - settings.holdout_fraction)
        inner = train_samples[train_samples["timestamp"] < cut]
        hold = train_samples[train_samples["timestamp"] >= cut]
        encoder = _fit_encoder(settings, inner, products, users)
        inner_frame = build_frame(inner, train_events, encoder, products, users, updater)
        encoder = encoder.with_dense_stats(inner_frame.dense_raw)
        hold_frame = build_frame(hold, train_events, encoder, products, users, updater)
        inner_o, hold_o = _ordered(inner), _ordered(hold)
        cut_us = time_us(cut.to_pydatetime())
        snapshot = index.snapshot(cut_us)
        items = None
        if n_item:
            fit_raw = index.raw(
                inner_o["product_id"].astype(str).tolist(), to_us(inner_o["timestamp"]), None
            )
            items = ItemFeatureEncoder.fit(fit_raw, snapshot, item_settings)
        x_in, _ = _item_matrix(index, items, inner_o, None)
        x_ho, raw_ho = _item_matrix(index, items, hold_o, cut_us)
        if items is not None:
            report["serving_parity_holdout"] = serving_parity(items, hold_o, raw_ho)
            report["item_feature_state"] = items.state.model_dump(mode="json")
        model, best = train(
            settings,
            encoder,
            n_item,
            Tensors.of(inner_frame, encoder),
            x_in,
            (Tensors.of(hold_frame, encoder), x_ho),
            settings.max_epochs,
            log,
        )
        report["holdout_cut"] = str(cut)
        report["best_epoch"] = best
        report["holdout"], logits = evaluate_rows(
            "holdout", model, Tensors.of(hold_frame, encoder), x_ho, hold_frame
        )
        report["holdout_item_coverage"] = {
            "rows_item_unseen_at_cut": float((raw_ho["n_imp"] == 0).mean()),
            "rows_item_ge10_imps_at_cut": float((raw_ho["n_imp"] >= 10).mean()),
        }
        np.savez_compressed(
            args.out / "holdout_scores.npz",
            logits=logits,
            label=hold_frame.label,
            request=hold_frame.request,
            user=hold_o["user_id"].to_numpy().astype(str),
        )
        store = InMemoryFeatureStore(HistoryFeatureUpdater(settings.history_limit))
        from src.recommendation.candidate.evaluate import frame_to_events

        store.ingest(frame_to_events(train_events.loc[train_events["timestamp"] < cut]))
        eligible = [p.product_id for p in products if pd.Timestamp(p.registered_at) <= cut]
        ranker: Any = (
            ItemStatsDeepFMRanker(encoder, items, model, products, users, store)
            if items is not None
            else HistoryDeepFMRanker(encoder, model.base, products, users, store)
        )
        when = (cut + pd.Timedelta(days=3)).to_pydatetime()
        report["latency_score"] = _latency(
            ranker,
            list(hold_o["user_id"].drop_duplicates().iloc[:110]),
            eligible,
            when,
            settings.seed,
        )
    else:
        if args.epochs is None:
            raise SystemExit("final mode needs --epochs (frozen from the holdout run).")
        valid_samples = read_samples(data / "ranking_valid.parquet")
        if (valid_samples["timestamp"] >= pd.Timestamp(split.valid_end)).any():
            raise ValueError("ranking_valid has rows at or after valid_end.")
        events = read_events([data / "train.parquet", data / "valid.parquet"])  # user states only
        encoder = _fit_encoder(settings, train_samples, products, users)
        train_frame = build_frame(train_samples, events, encoder, products, users, updater)
        encoder = encoder.with_dense_stats(train_frame.dense_raw)
        valid_frame = build_frame(valid_samples, events, encoder, products, users, updater)
        train_o, valid_o = _ordered(train_samples), _ordered(valid_samples)
        k_us = time_us(split.train_end)
        snapshot = index.snapshot(k_us)
        items = None
        if n_item:
            fit_raw = index.raw(
                train_o["product_id"].astype(str).tolist(), to_us(train_o["timestamp"]), None
            )
            items = ItemFeatureEncoder.fit(fit_raw, snapshot, item_settings)
        x_tr, _ = _item_matrix(index, items, train_o, None)
        x_va, raw_va = _item_matrix(index, items, valid_o, k_us)
        if items is not None:
            report["serving_parity_valid"] = serving_parity(items, valid_o, raw_va)
            report["item_feature_state"] = items.state.model_dump(mode="json")
        model, _ = train(
            settings,
            encoder,
            n_item,
            Tensors.of(train_frame, encoder),
            x_tr,
            None,
            args.epochs,
            log,
        )
        report["epochs"] = args.epochs
        report["train"], _ = evaluate_rows(
            "train", model, Tensors.of(train_frame, encoder), x_tr, train_frame
        )
        report["valid"], logits = evaluate_rows(
            "valid", model, Tensors.of(valid_frame, encoder), x_va, valid_frame
        )
        report["valid_item_coverage"] = {
            "rows_item_unseen_at_train_end": float((raw_va["n_imp"] == 0).mean()),
            "rows_item_ge10_imps_at_train_end": float((raw_va["n_imp"] >= 10).mean()),
        }
        report["baselines_valid"] = {
            k: auc_of(valid_frame.label, v)
            for k, v in baseline_scores(train_frame, train_o, valid_frame, valid_o).items()
        }
        np.savez_compressed(
            args.out / "valid_scores.npz",
            logits=logits,
            label=valid_frame.label,
            request=valid_frame.request,
            user=valid_o["user_id"].to_numpy().astype(str),
        )
        if args.version is not None:
            if items is None:
                raise SystemExit("--version needs item features (use train_v2 for format 2).")
            meta = ModelMeta(
                model="deepfm",
                version=args.version,
                created_at=datetime.now().astimezone(),
                data=TrainingData(
                    train_end=split.train_end,
                    valid_end=split.valid_end,
                    n_events=int(len(train_samples)),
                ),
                metrics={
                    "auc": float(report["valid"]["auc"]),
                    "bce": float(report["valid"]["bce"]),
                },
                params={
                    **settings.as_params(),
                    "epochs": args.epochs,
                    "format_version": 3,
                    "item_stats": item_settings.as_params(),
                },
                git_commit=_git_commit(),
            )
            target = args.models_dir / "deepfm" / f"v{args.version}"
            save_artifacts_v3(target, encoder, items, model, meta, activate=False)
            report["artifact"] = str(target)
    report["log"] = log
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str), "utf-8")
    logger.info("report written to %s", args.out / "report.json")


if __name__ == "__main__":
    main()
