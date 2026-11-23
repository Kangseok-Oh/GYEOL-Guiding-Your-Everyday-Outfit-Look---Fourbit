"""Train / evaluate the session GRU: next-view (l1, l3) cell from the session prefix.

    # selection: fit on TRAIN cases before the time cut, choose the epoch on the last
    # holdout_fraction of TRAIN cases (by target time). VALID untouched.
    uv run python -m src.recommendation.session.train holdout --data-dir D --out RUN
    # final: fit on all TRAIN cases for the frozen epoch count, evaluate VALID once,
    # optionally write models/session_gru/v<N> (CURRENT is never written here).
    uv run python -m src.recommendation.session.train final --data-dir D --out RUN \
        --epochs E [--version N --models-dir models]

D holds Part A split files: meta.json, train.parquet, valid.parquet, products.parquet
(test files are never opened). Metrics: src/evaluation/metrics.py hit_rate_at_k, mrr,
ndcg_at_k with one relevant cell per case. Baselines on the same cases: last click,
session majority, first-order Markov (TRAIN transitions), global popularity.
"""

import argparse
import json
import logging
import subprocess
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.common.config import get_config
from src.common.seed import set_seed
from src.contracts.model_registry import ModelMeta, TrainingData
from src.contracts.schemas import Product, SplitMeta
from src.evaluation.metrics import hit_rate_at_k, mrr, ndcg_at_k
from src.features.updater import HistoryFeatureUpdater
from src.recommendation.session.artifacts import save_artifacts
from src.recommendation.session.dataset import (
    SessionCase,
    build_cases,
    cases_between,
    pad_batch,
    product_index,
    read_events,
)
from src.recommendation.session.features import ClickEncoder, SessionVocab, cell_key
from src.recommendation.session.model import SessionGRU
from src.recommendation.session.settings import SessionSettings

logger = logging.getLogger(__name__)
TOP_K = 10
EVAL_BATCH = 4096
Ranker = Callable[[Sequence[SessionCase]], list[list[str]]]


def _cell(products: dict[str, Product], pid: str) -> str | None:
    p = products.get(pid)
    return None if p is None else cell_key(p)


def score_lists(ranked: list[list[str]], cases: Sequence[SessionCase],
                products: dict[str, Product]) -> dict[str, float]:  # fmt: skip
    relevant = [{c} if (c := _cell(products, case.target)) else set() for case in cases]
    # cases whose target has no cell are excluded by metrics.py (empty relevant set)
    return {
        "hit_rate_at_1": hit_rate_at_k(ranked, relevant, 1),
        "hit_rate_at_5": hit_rate_at_k(ranked, relevant, 5),
        "mrr_at_10": mrr(ranked, relevant, TOP_K),
        "ndcg_at_10": ndcg_at_k(ranked, relevant, TOP_K),
        "cases": float(len(cases)),
    }


class GRUTrainer:
    def __init__(self, settings: SessionSettings, vocab: SessionVocab,
                 products: Sequence[Product]) -> None:  # fmt: skip
        self.s = settings
        self.vocab = vocab
        self.clicks = ClickEncoder(vocab, products)
        self.products = product_index(products)
        set_seed(settings.seed)
        torch.manual_seed(settings.seed)
        torch.set_num_threads(settings.threads)
        self.model = SessionGRU(vocab.table_sizes, vocab.n_targets, settings.embedding_dim,
                                settings.hidden_dim, settings.dropout)  # fmt: skip

    def _encode(self, cases: Sequence[SessionCase]) -> list[np.ndarray]:
        return [self.clicks.encode(c.prefix, self.s.max_len) for c in cases]

    def fit(self, cases: Sequence[SessionCase], epochs: int,
            evaluate: Sequence[SessionCase] | None, log: list[dict[str, Any]]) -> int:  # fmt: skip
        targets = [self.vocab.target_index(self.products[c.target]) if c.target in self.products
                   else None for c in cases]  # fmt: skip
        keep = [i for i, t in enumerate(targets) if t is not None]
        rows = self._encode([cases[i] for i in keep])
        y = torch.tensor([targets[i] for i in keep], dtype=torch.long)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.s.learning_rate,
                               weight_decay=self.s.weight_decay)  # fmt: skip
        gen = torch.Generator().manual_seed(self.s.seed)
        best, best_epoch, best_state, stale = -1.0, epochs, None, 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            started, total = time.perf_counter(), 0.0
            order = torch.randperm(len(rows), generator=gen).tolist()
            for start in range(0, len(order), self.s.batch_size):
                idx = order[start : start + self.s.batch_size]
                x, lengths = pad_batch([rows[i] for i in idx])
                out = self.model(torch.from_numpy(x), torch.from_numpy(lengths))
                loss = torch.nn.functional.cross_entropy(out.logits, y[idx])
                opt.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                opt.step()
                total += float(loss) * len(idx)
            seconds = round(time.perf_counter() - started, 1)
            entry: dict[str, Any] = {
                "epoch": epoch,
                "train_ce": total / len(rows),
                "seconds": seconds,
            }
            if evaluate is not None:
                metrics = score_lists(self.rank(evaluate), evaluate, self.products)
                entry["eval"] = metrics
                if metrics["mrr_at_10"] > best:
                    best, best_epoch, stale = metrics["mrr_at_10"], epoch, 0
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                else:
                    stale += 1
            log.append(entry)
            logger.info("epoch %s", json.dumps(entry))
            if evaluate is not None and stale >= self.s.patience:
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return best_epoch

    def rank(self, cases: Sequence[SessionCase]) -> list[list[str]]:
        self.model.eval()
        rows = self._encode(cases)
        out: list[list[str]] = []
        with torch.inference_mode():
            for start in range(0, len(rows), EVAL_BATCH):
                x, lengths = pad_batch(rows[start : start + EVAL_BATCH])
                logits = self.model(torch.from_numpy(x), torch.from_numpy(lengths)).logits
                top = torch.topk(logits, min(TOP_K, logits.shape[1]), dim=1).indices.tolist()
                out += [[self.vocab.target_label(i) for i in r] for r in top]
        return out


def baselines(fit_cases: Sequence[SessionCase], products: dict[str, Product]) -> dict[str, Ranker]:
    """Non-neural rankers fitted on fit_cases only (TRAIN)."""
    target_cells = (_cell(products, case.target) for case in fit_cases)
    popular = [c for c, _ in Counter(c for c in target_cells if c).most_common()]
    transitions: dict[str, Counter[str]] = defaultdict(Counter)
    for case in fit_cases:
        last, nxt = _cell(products, case.prefix[-1]), _cell(products, case.target)
        if last and nxt:
            transitions[last][nxt] += 1

    def fill(head: list[str]) -> list[str]:
        seen = dict.fromkeys(head)
        return [*seen, *(c for c in popular if c not in seen)][:TOP_K]

    def prefix_cells(case: SessionCase) -> list[str]:
        return [c for pid in case.prefix if (c := _cell(products, pid))]

    def last_click(cases: Sequence[SessionCase]) -> list[list[str]]:
        return [fill(prefix_cells(c)[::-1]) for c in cases]

    def majority(cases: Sequence[SessionCase]) -> list[list[str]]:
        out = []
        for case in cases:
            cells = prefix_cells(case)
            order = {cell: i for i, cell in enumerate(cells)}  # later position wins ties
            counts = Counter(cells)
            out.append(fill(sorted(counts, key=lambda k: (-counts[k], -order[k]))))
        return out

    def markov(cases: Sequence[SessionCase]) -> list[list[str]]:
        out = []
        for case in cases:
            cells = prefix_cells(case)
            row = transitions.get(cells[-1]) if cells else None
            out.append(fill([c for c, _ in row.most_common(TOP_K)] if row else []))
        return out

    def popularity(cases: Sequence[SessionCase]) -> list[list[str]]:
        return [popular[:TOP_K] for _ in cases]

    return {"last_click": last_click, "session_majority": majority,
            "markov_last_cell": markov, "global_popular": popularity}  # fmt: skip


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["holdout", "final"])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--version", type=int)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = get_config()
    settings = SessionSettings.from_config(config)
    args.out.mkdir(parents=True, exist_ok=False)
    d = args.data_dir
    split = SplitMeta.model_validate_json((d / "meta.json").read_text(encoding="utf-8"))
    train_end, valid_end = pd.Timestamp(split.train_end), pd.Timestamp(split.valid_end)
    records = pd.read_parquet(d / "products.parquet").to_dict("records")
    products_list = [Product.model_validate(r) for r in records]
    products = product_index(products_list)
    updater = HistoryFeatureUpdater(int(config["features"]["recent_views_limit"]))
    files = [str(d / "train.parquet")] + (
        [str(d / "valid.parquet")] if args.mode == "final" else []
    )
    all_cases = build_cases(read_events(files), updater)
    train_cases = cases_between(all_cases, None, train_end)
    report: dict[str, Any] = {"mode": args.mode, "settings": settings.as_params(),
                              "data_dir": str(d), "train_cases": len(train_cases)}  # fmt: skip
    log: list[dict[str, Any]] = []

    def fit_vocab(cases: Sequence[SessionCase]) -> SessionVocab:
        clicked = (products[pid] for c in cases for pid in (*c.prefix, c.target) if pid in products)
        return SessionVocab.fit(clicked, settings.price_buckets)

    def evaluate(trainer: GRUTrainer, fit: Sequence[SessionCase],
                 cases: Sequence[SessionCase]) -> dict[str, Any]:  # fmt: skip
        result = {"gru": score_lists(trainer.rank(cases), cases, products)}
        for name, rank in baselines(fit, products).items():
            result[name] = score_lists(rank(cases), cases, products)
        return result

    if args.mode == "holdout":
        times = pd.Series([c.timestamp for c in train_cases])
        cut = times.quantile(1.0 - settings.holdout_fraction)
        inner, hold = cases_between(train_cases, None, cut), cases_between(train_cases, cut, None)
        trainer = GRUTrainer(settings, fit_vocab(inner), products_list)
        best = trainer.fit(inner, settings.max_epochs, hold, log)
        report.update(holdout_cut=str(cut), inner_cases=len(inner), holdout_cases=len(hold),
                      best_epoch=best, holdout=evaluate(trainer, inner, hold))  # fmt: skip
    else:
        if args.epochs is None:
            raise SystemExit("final mode needs --epochs (frozen from the holdout run).")
        valid_cases = cases_between(all_cases, train_end, valid_end)
        vocab = fit_vocab(train_cases)
        trainer = GRUTrainer(settings, vocab, products_list)
        trainer.fit(train_cases, args.epochs, None, log)
        report.update(epochs=args.epochs, valid_cases=len(valid_cases),
                      train=evaluate(trainer, train_cases, train_cases),
                      valid=evaluate(trainer, train_cases, valid_cases))  # fmt: skip
        if args.version is not None:
            meta = ModelMeta(
                model="session_gru", version=args.version,
                created_at=datetime.now().astimezone(),
                data=TrainingData(train_end=split.train_end, valid_end=split.valid_end,
                                  n_events=len(train_cases)),
                metrics={k: float(v) for k, v in report["valid"]["gru"].items() if k != "cases"},
                params={**settings.as_params(), "epochs": args.epochs,
                        "objective": "next_view_cell", "format_version": 1},
                git_commit=_git_commit(),
            )  # fmt: skip
            target = args.models_dir / "session_gru" / f"v{args.version}"
            save_artifacts(target, vocab, trainer.model, settings.max_len, meta, activate=False)
            report["artifact"] = str(target)
    report["log"] = log
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str), "utf-8")
    logger.info("report written to %s", args.out / "report.json")


if __name__ == "__main__":
    main()
