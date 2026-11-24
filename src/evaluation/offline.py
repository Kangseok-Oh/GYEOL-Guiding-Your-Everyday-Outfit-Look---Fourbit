"""오프라인 추천 평가 (A): Stage별 조기 평가, 전체 파이프라인 평가, 베이스라인 비교, 목표 판정.

    uv run python -m src.evaluation.offline                  # valid 구간 (튜닝·중간 점검)
    uv run python -m src.evaluation.offline --split test     # 최종 보고 때 한 번만

C·D의 오프라인 러너(src/recommendation/pipeline.py OfflineRunner)로 API 없이 서빙과 같은 추천을
만들고, 지표는 src/evaluation/metrics.py 함수만 쓴다 (AGENTS.md 8장).

평가 기준 (팀 합의)
  - 추천 시점 as_of: 평가 구간 시작 (valid → SplitMeta.train_end, test → valid_end).
    러너가 as_of 이전 이벤트만으로 피처·인기·트렌딩을 만들고, as_of 이후 데이터로 학습한 모델은
    거부한다.
  - 정답: 평가 구간에 사용자가 실제로 산 상품 (검색 경로 구매 포함).
  - Stage 1 Recall@candidate_n (Two-Tower): warm 사용자만. warm/cold는 서빙과 같은
    판별(FeatureStore n_events_total ≥ recommendation.reranking.cold_start_min_events)이다.
    cold 사용자는 Two-Tower를 거치지 않는다 (인기·트렌딩 폴백).
  - Stage 2 Ranking AUC: 평가 구간 노출(impression)마다 Ranker 점수와 클릭 라벨(같은 세션에서
    노출 이후 같은 상품 view, scripts.build_ranking_samples와 같은 규칙)로 계산한다.
    노출 요청(사용자·세션·시각)마다 그 시각 직전까지의 이벤트를 FeatureStore에 반영하고
    request_time = 노출 시각으로 채점한다. 서빙에서 그 노출을 만들 때 Ranker가 본 상태와 같고,
    C의 VALID AUC(ranking/train_v2, dataset_v2.replay_states)와 같은 기준이다.
  - 최종 @recommend_k 지표 (HitRate·NDCG·Coverage): cold를 포함한 전체 사용자. 각 전략이 실제로
    내놓는 목록(cold 사용자는 폴백)을 그대로 잰다. Coverage 분모는 as_of까지 등록된 상품 수.
  - 베이스라인: popular(인기순), two_tower_only(후보 생성만).
    개선율 = full_pipeline ÷ 베이스라인 − 1.
  - 상한·기준선: scripts.estimate_ceiling 결과(data/processed/ceiling_report_<split>.json)가 같은
    as_of로 있으면 오라클(상한)·로그 기준선을 함께 보여 준다.
  - API p95: src.serving.benchmark 결과 파일(--latency, 기본 docs/latency.json)이 있으면 추천 API
    p95를 예산(latency.budgets_ms.recommend_api)과 비교한다.

모델이 없어 stub으로 도는 전략은 결과가 의미 없으므로 기본으로 멈춘다 (--allow-stub이면 진행하고
보고서에 표시한다). 결과는 paths.reports_dir에 offline_evaluation_<split>.json / .md로 저장한다.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import get_config, get_path
from src.contracts.features import FeatureStore
from src.contracts.model_registry import ModelName
from src.contracts.pipeline import (
    STRATEGY_FULL_PIPELINE,
    STRATEGY_POPULAR,
    STRATEGY_TWO_TOWER_ONLY,
    RecommendationResult,
)
from src.contracts.recommendation import RankingContext
from src.contracts.schemas import SplitMeta
from src.evaluation.metrics import auc, coverage, hit_rate_at_k, ndcg_at_k, recall_at_k

logger = logging.getLogger(__name__)

STRATEGIES = (STRATEGY_POPULAR, STRATEGY_TWO_TOWER_ONLY, STRATEGY_FULL_PIPELINE)
BASELINES = (STRATEGY_POPULAR, STRATEGY_TWO_TOWER_ONLY)
# 없으면 full_pipeline 결과가 stub 결과가 된다
REQUIRED_MODELS: tuple[ModelName, ...] = ("two_tower", "deepfm")


# ------------------------------------------------------------------ 데이터 준비


def load_split_meta(splits_dir: Path) -> SplitMeta:
    path = splits_dir / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. scripts.build_splits를 먼저 실행하세요.")
    return SplitMeta.model_validate_json(path.read_text(encoding="utf-8"))


def as_of_for(split: str, meta: SplitMeta) -> datetime:
    """평가 구간의 시작 시각 (그 이전 이벤트만 알 수 있다)."""
    if split == "valid":
        return meta.train_end
    if split == "test":
        return meta.valid_end
    raise ValueError(f"split은 valid | test 중 하나여야 합니다: {split}")


def relevant_purchases(window: pd.DataFrame) -> dict[str, set[str]]:
    """사용자별 평가 구간 구매 상품."""
    bought = window.loc[window["event_type"].astype(str) == "purchase", ["user_id", "product_id"]]
    return {str(u): {str(p) for p in g["product_id"]} for u, g in bought.groupby("user_id")}


def click_labels(window: pd.DataFrame, label_end: pd.Timestamp) -> pd.DataFrame:
    """평가 구간 노출마다 clicked 라벨 (scripts.build_ranking_samples.attach_label과 같은 규칙).

    같은 세션·상품의 직전 노출 1건에 view를 귀속하고, label_end 이후 view는 세지 않는다.
    """
    types = window["event_type"].astype(str)
    imp = window.loc[types == "impression", ["user_id", "session_id", "product_id", "timestamp"]]
    imp = imp.reset_index(drop=True)
    imp["clicked"] = 0
    views = window.loc[types == "view", ["session_id", "product_id", "timestamp"]]
    if imp.empty or views.empty:
        return imp
    left = views.sort_values("timestamp")
    right = imp[["session_id", "product_id", "timestamp"]].rename_axis("row").reset_index()
    right = right.rename(columns={"timestamp": "impression_ts"}).sort_values("impression_ts")
    matched = pd.merge_asof(
        left,
        right,
        left_on="timestamp",
        right_on="impression_ts",
        by=["session_id", "product_id"],
        direction="backward",
        allow_exact_matches=False,
    ).dropna(subset=["row"])
    matched = matched[matched["timestamp"] < label_end]
    imp.loc[matched["row"].astype("int64").unique(), "clicked"] = 1
    return imp


# ------------------------------------------------------------------ 평가


@dataclass
class StrategyRun:
    name: str
    results: list[RecommendationResult]
    seconds: float
    metrics: dict[str, float] = field(default_factory=dict)


def ranked_ids(results: Sequence[RecommendationResult]) -> list[list[str]]:
    return [[item.product_id for item in r.items] for r in results]


def final_metrics(
    lists: list[list[str]], relevant: list[set[str]], k: int, n_items: int
) -> dict[str, float]:
    return {
        f"hitrate_at_{k}": hit_rate_at_k(lists, relevant, k),
        f"ndcg_at_{k}": ndcg_at_k(lists, relevant, k),
        "coverage": coverage(lists, n_items, k),
        f"recall_at_{k}": recall_at_k(lists, relevant, k),
    }


def stage_recall(
    full: Sequence[RecommendationResult],
    users: Sequence[str],
    warm: set[str],
    truth: dict[str, set[str]],
    k: int,
) -> tuple[float | None, int, int]:
    """warm 사용자 Two-Tower 후보(trace.candidates)의 Recall@k.

    (Recall, warm 사용자 수, 후보 0개 사용자 수)를 돌려준다.
    """
    lists: list[list[str]] = []
    relevant: list[set[str]] = []
    empty = 0
    for user, result in zip(users, full, strict=True):
        if user not in warm:
            continue
        candidates = result.trace.candidates if result.trace is not None else []
        if not candidates:
            empty += 1
        lists.append([c.product_id for c in candidates])
        relevant.append(truth[user])
    if not lists:
        return None, 0, 0
    return recall_at_k(lists, relevant, k), len(lists), empty


def ranking_auc(
    ranker: Any, store: FeatureStore, labeled: pd.DataFrame, window: pd.DataFrame
) -> tuple[float | None, int]:
    """노출별 Ranker 점수로 AUC. 라벨이 한쪽뿐이면 None.

    store는 as_of 시점 상태(러너의 FeatureStore)다. 노출 요청(사용자·세션·시각)을 시각순으로
    돌면서, 그 시각보다 앞선 평가 구간 이벤트(window)를 store에 넣고 채점한다 (같은 시각 이벤트는
    넣지 않는다). store를 바꾸므로 추천 전략 실행이 모두 끝난 뒤에 부른다.
    """
    if labeled.empty or labeled["clicked"].nunique() < 2:
        return None, len(labeled)
    # 러너 모듈은 torch를 불러오므로 여기서 import한다 (main과 같은 이유)
    from src.recommendation.pipeline import events_from_frame

    events = window.sort_values("timestamp", kind="stable").reset_index(drop=True)
    stamps = events["timestamp"]
    cursor = 0
    scores = np.empty(len(labeled), dtype=np.float64)
    requests = labeled.groupby(["timestamp", "user_id", "session_id"], sort=True)
    for (when, user_id, _), group in requests:
        end = int(stamps.searchsorted(when, side="left"))
        if end > cursor:
            store.ingest(events_from_frame(events.iloc[cursor:end]))
            cursor = end
        user = str(user_id)
        context = RankingContext(
            request_time=pd.Timestamp(when).to_pydatetime(),
            session=store.get(user).session_state(),
        )
        pids = [str(p) for p in group["product_id"]]
        scores[group.index.to_numpy()] = ranker.score(user, pids, context)
    labels = labeled["clicked"].astype(int).tolist()
    return auc(labels, scores.tolist()), len(labeled)


def improvement(value: float, base: float) -> float | None:
    """value가 base보다 몇 % 높은지. base가 0이면 None."""
    return None if base == 0 else value / base - 1.0


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def ceiling_values(path: Path, as_of: datetime) -> dict[str, dict[str, float | None]]:
    """estimate_ceiling 보고서에서 지표별 오라클·로그 기준선 (as_of가 같을 때만)."""
    report = read_json(path)
    if report is None:
        return {}
    if pd.Timestamp(str(report.get("as_of"))) != pd.Timestamp(as_of):
        logger.warning(
            "%s의 as_of(%s)가 평가 시점과 달라 상한·기준선을 쓰지 않는다", path, report.get("as_of")
        )
        return {}
    return {
        str(row["metric"]): {"oracle": row.get("oracle"), "history": row.get("history")}
        for row in report.get("rows", [])
    }


def latency_values(path: Path, budget_ms: float) -> list[dict[str, Any]]:
    """src.serving.benchmark 결과에서 추천 API 측정값."""
    report = read_json(path)
    if report is None:
        return []
    out = []
    for row in report.get("results", []):
        if row.get("budget_key") == "recommend_api":
            p95 = float(row["p95_ms"])
            out.append(
                {"name": row["name"], "p95_ms": p95, "budget_ms": budget_ms, "ok": p95 <= budget_ms}
            )
    if out:
        out[0]["measured_at"] = report.get("measured_at")
    return out


# ------------------------------------------------------------------ 보고서


def fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:+.1f}%"


def verdict(value: float | None, target: float | None) -> str:
    if value is None or target is None:
        return "-"
    return "달성" if value >= target else "미달"


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# 오프라인 추천 평가 ({report['split']})",
        "",
        f"- 평가 시점(as_of): {report['as_of']} — 이 시각 이전 데이터만 사용",
        f"- 평가 사용자: 구매가 있는 {report['n_users']:,}명 "
        f"(warm {report['n_warm']:,}명, cold {report['n_users'] - report['n_warm']:,}명)",
        f"- 추천 가능 상품: {report['n_items']:,}개 (as_of까지 등록)",
        f"- 모델 버전: {report['model_versions']}",
    ]
    if report["stub_models"]:
        lines.append(
            f"- **주의: {', '.join(report['stub_models'])} 모델이 없어 stub으로 평가했다. "
            "아래 수치는 실제 모델 성능이 아니다.**"
        )
    lines += [
        "",
        "## 1. 목표 성능",
        "",
        "| 지표 | 대상 | 목표 | 결과 | 판정 | 오라클(상한) | 로그 기준선 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["targets"]:
        lines.append(
            f"| {row['metric']} | {row['population']} | {fmt(row['target'], 2)} | "
            f"{fmt(row['value'])} | {row['verdict']} | {fmt(row.get('oracle'))} | "
            f"{fmt(row.get('history'))} |"
        )
    k = report["recommend_k"]
    lines += [
        "",
        f"## 2. 전략 비교 (@{k}, 전체 사용자)",
        "",
        "| 전략 | HitRate | NDCG | Coverage | Recall | 사용자당 시간(ms) |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in report["strategies"].items():
        lines.append(
            f"| {name} | {fmt(m.get(f'hitrate_at_{k}'))} | {fmt(m.get(f'ndcg_at_{k}'))} | "
            f"{fmt(m.get('coverage'))} | {fmt(m.get(f'recall_at_{k}'))} | "
            f"{fmt(m.get('ms_per_user'), 1)} |"
        )
    lines += [
        "",
        "## 3. 베이스라인 대비 개선율 (full_pipeline)",
        "",
        "| 지표 | " + " | ".join(f"vs {b}" for b in report["improvement"]) + " |",
        "|---|" + "---|" * len(report["improvement"]),
    ]
    metrics: dict[str, Any] = next(iter(report["improvement"].values()), {})
    for metric in metrics:
        cells = " | ".join(pct(report["improvement"][b][metric]) for b in report["improvement"])
        lines.append(f"| {metric} | {cells} |")
    seg = report["segments"]
    lines += [
        "",
        "## 4. warm / cold 나눠 보기 (full_pipeline)",
        "",
        f"| 사용자 | 수 | HitRate@{k} | NDCG@{k} |",
        "|---|---|---|---|",
    ]
    for name in ("warm", "cold"):
        s = seg.get(name) or {}
        lines.append(
            f"| {name} | {s.get('n', 0):,} | {fmt(s.get(f'hitrate_at_{k}'))} | "
            f"{fmt(s.get(f'ndcg_at_{k}'))} |"
        )
    lat = report["latency"]
    lines += ["", "## 5. 추천 API 응답 시간 (p95)", ""]
    if lat:
        lines += ["| 측정 | p95(ms) | 예산(ms) | 판정 |", "|---|---|---|---|"]
        lines += [
            f"| {r['name']} | {r['p95_ms']:.1f} | {r['budget_ms']:.0f} | "
            f"{'달성' if r['ok'] else '미달'} |"
            for r in lat
        ]
        lines.append(f"\n측정 시각: {lat[0].get('measured_at', '-')}")
    else:
        lines.append(
            "아직 측정하지 않았다. API 서버를 띄운 뒤 "
            "`uv run --env-file .env python -m src.serving.benchmark --output docs/latency.json`을 "
            "실행하고 이 평가를 다시 돌리면 채워진다."
        )
    lines += [
        "",
        f"참고: 오프라인 러너 안에서 잰 full_pipeline 추천 시간 p95 "
        f"{fmt(report['offline_latency_p95_ms'], 1)}ms (HTTP·직렬화 제외)",
        "",
    ]
    if report["warnings"]:
        lines += ["## 확인할 점", ""] + [f"- {w}" for w in report["warnings"]] + [""]
    return "\n".join(lines)


# ------------------------------------------------------------------ 실행


def use_safe_console() -> None:
    """Windows cp949 콘솔에서 출력할 수 없는 글자가 있어도 멈추지 않게 한다."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    use_safe_console()
    parser = argparse.ArgumentParser(
        description="오프라인 추천 평가 (Stage별·전체·베이스라인·목표)"
    )
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument(
        "--allow-stub", action="store_true", help="모델이 없어 stub인 전략도 평가한다 (결과에 표시)"
    )
    parser.add_argument(
        "--latency",
        type=Path,
        default=None,
        help="src.serving.benchmark 결과 JSON (기본: <reports_dir>/latency.json)",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="빠른 점검용: 평가 사용자를 앞에서부터 이 수만큼만 쓴다",
    )
    parser.add_argument(
        "--strict", action="store_true", help="목표 미달이 하나라도 있으면 종료 코드 1"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # 오프라인 러너는 torch·faiss를 불러오므로 여기서 import한다 (모듈 import를 가볍게 유지)
    from src.recommendation.pipeline import OfflineRunner

    config = get_config()
    candidate_k = int(config["recommendation"]["candidate_n"])
    recommend_k = int(config["evaluation"]["recommend_k"])
    min_events = int(config["recommendation"]["reranking"]["cold_start_min_events"])
    targets: dict[str, Any] = dict(config["evaluation"]["targets"])
    splits_dir = get_path("splits_dir", config)
    events_path = get_path("events", config)
    reports_dir = get_path("reports_dir", config)

    meta = load_split_meta(splits_dir)
    as_of = as_of_for(args.split, meta)
    events = pd.read_parquet(events_path)
    window = pd.read_parquet(splits_dir / f"{args.split}.parquet")
    label_end = (
        meta.valid_end
        if args.split == "valid"
        else window["timestamp"].max() + pd.Timedelta(seconds=1)
    )

    started = time.perf_counter()
    runner = OfflineRunner.from_events(config, events, as_of)
    services = runner.services
    versions = services.models.versions()
    stub_models = [m for m in REQUIRED_MODELS if versions.get(m) is None]
    if stub_models and not args.allow_stub:
        logger.error(
            "모델 %s이(가) 없어 stub으로 돈다 (models/<모델>/CURRENT 확인). 결과가 의미 없으므로 "
            "멈춘다. 그래도 파이프라인 점검용으로 돌리려면 --allow-stub",
            stub_models,
        )
        return 2

    truth = relevant_purchases(window)
    known = set(pd.read_parquet(get_path("users", config), columns=["user_id"])["user_id"])
    users = sorted(u for u in truth if u in known)
    if args.max_users is not None:
        users = users[: args.max_users]
    if not users:
        raise ValueError(f"{args.split} 구간에 구매한 사용자가 없습니다.")
    relevant = [truth[u] for u in users]
    warm = {u for u in users if services.feature_store.get(u).n_events_total >= min_events}
    available = [p for p in services.catalog.all() if p.registered_at <= as_of]
    n_items = len(available)
    logger.info(
        "%s: as_of %s, 사용자 %d명 (warm %d), 추천 가능 상품 %d개",
        args.split,
        as_of.isoformat(),
        len(users),
        len(warm),
        n_items,
    )

    runs: dict[str, StrategyRun] = {}
    for name in STRATEGIES:
        t0 = time.perf_counter()
        results = runner.run(
            users, n=recommend_k, strategy=name, with_trace=name == STRATEGY_FULL_PIPELINE
        )
        run = StrategyRun(name, results, time.perf_counter() - t0)
        run.metrics = final_metrics(ranked_ids(results), relevant, recommend_k, n_items)
        run.metrics["ms_per_user"] = run.seconds / len(users) * 1000
        runs[name] = run
        logger.info(
            "%s: %s (%.1f초)", name, {k: round(v, 4) for k, v in run.metrics.items()}, run.seconds
        )

    full = runs[STRATEGY_FULL_PIPELINE]
    recall_value, n_recall, n_empty = stage_recall(full.results, users, warm, truth, candidate_k)
    labeled = click_labels(window, pd.Timestamp(label_end))
    # 마지막에 부른다: 평가 구간 이벤트를 러너의 FeatureStore에 넣으며 채점한다
    auc_value, n_auc = ranking_auc(services.models.ranker, services.feature_store, labeled, window)
    logger.info(
        "Stage: Recall@%d %s (warm %d명, 후보 0개 %d명), Ranking AUC %s (노출 %d건)",
        candidate_k,
        fmt(recall_value),
        n_recall,
        n_empty,
        fmt(auc_value),
        n_auc,
    )

    ceiling = ceiling_values(
        get_path("events", config).parent / f"ceiling_report_{args.split}.json", as_of
    )
    latency_path = args.latency or reports_dir / "latency.json"
    latency = latency_values(latency_path, float(config["latency"]["budgets_ms"]["recommend_api"]))
    offline_p95 = float(np.percentile([r.latency.total_ms for r in full.results], 95))

    k = recommend_k
    target_rows = [
        ("recall_at_" + str(candidate_k), f"warm {n_recall:,}명 (Two-Tower 후보)", recall_value),
        ("ranking_auc", f"노출 {n_auc:,}건 (clicked)", auc_value),
        (f"hitrate_at_{k}", f"전체 {len(users):,}명", full.metrics[f"hitrate_at_{k}"]),
        (f"ndcg_at_{k}", f"전체 {len(users):,}명", full.metrics[f"ndcg_at_{k}"]),
        ("coverage", f"전체 {len(users):,}명", full.metrics["coverage"]),
    ]
    rows: list[dict[str, Any]] = []
    for metric, population, value in target_rows:
        target = targets.get(metric)
        rows.append(
            {
                "metric": metric,
                "population": population,
                "value": value,
                "target": target,
                "verdict": verdict(value, target),
                **ceiling.get(metric, {}),
            }
        )

    compare = (f"hitrate_at_{k}", f"ndcg_at_{k}", "coverage", f"recall_at_{k}")
    improvements = {
        base: {m: improvement(full.metrics[m], runs[base].metrics[m]) for m in compare}
        for base in BASELINES
    }
    segments: dict[str, dict[str, Any]] = {}
    for name, members in (("warm", warm), ("cold", set(users) - warm)):
        idx = [i for i, u in enumerate(users) if u in members]
        if idx:
            lists = [ranked_ids(full.results)[i] for i in idx]
            rel = [relevant[i] for i in idx]
            segments[name] = {
                "n": len(idx),
                f"hitrate_at_{k}": hit_rate_at_k(lists, rel, k),
                f"ndcg_at_{k}": ndcg_at_k(lists, rel, k),
            }

    warnings = []
    if stub_models:
        warnings.append(f"{stub_models} 모델이 stub이다. 실제 모델로 다시 평가해야 한다.")
    if n_empty:
        warnings.append(
            f"warm 사용자 {n_empty}명은 Two-Tower 후보가 0개라 폴백을 받았다 "
            "(Recall 계산에는 0으로 들어간다)."
        )
    for row in rows:
        value_, oracle = row["value"], row.get("oracle")
        if value_ is not None and oracle is not None and float(value_) > float(oracle) * 1.1:
            warnings.append(
                f"{row['metric']} {float(value_):.4f}이(가) 오라클 상한 {float(oracle):.4f}보다 "
                "높다. "
                "leakage부터 의심한다 (AGENTS.md 8장)."
            )
    if args.split == "valid":
        warnings.append("valid 결과다. 최종 보고 수치는 --split test로 한 번만 낸다.")

    report: dict[str, Any] = {
        "split": args.split,
        "as_of": as_of.isoformat(),
        "n_users": len(users),
        "n_warm": len(warm),
        "n_items": n_items,
        "candidate_k": candidate_k,
        "recommend_k": recommend_k,
        "model_versions": versions,
        "stub_models": stub_models,
        "targets": rows,
        "strategies": {name: run.metrics for name, run in runs.items()},
        "improvement": improvements,
        "segments": segments,
        "stage": {
            "recall_users": n_recall,
            "empty_candidate_users": n_empty,
            "auc_impressions": n_auc,
        },
        "latency": latency,
        "offline_latency_p95_ms": offline_p95,
        "warnings": warnings,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"offline_evaluation_{args.split}.json"
    md_path = reports_dir / f"offline_evaluation_{args.split}.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    md_path.write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))
    print(f"\n결과 저장: {json_path}, {md_path}")

    failed = [r["metric"] for r in rows if r["verdict"] == "미달"]
    failed += [r["name"] for r in latency if not r["ok"]]
    return 1 if (args.strict and failed) else 0


if __name__ == "__main__":
    sys.exit(main())
