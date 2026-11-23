"""추천 성능의 상한선(오라클)·하한선(인기순)을 계산해, 성능이 낮을 때 원인을 가른다.

    uv run python -m scripts.estimate_ceiling                 # valid 구간 (튜닝은 valid로)
    uv run python -m scripts.estimate_ceiling --split test
    uv run python -m scripts.estimate_ceiling --model recall_at_300=0.12 hitrate_at_50=0.09
    uv run python -m scripts.estimate_ceiling --users warm      # 모델이 추천하는 사용자만

비교 기준 (모두 같은 정답·같은 지표 함수 src/evaluation/metrics.py)
  - 오라클(상한선): 시뮬레이터가 아는 정답 정보로 상품마다 "로그에서 이 사용자가 살 가능성"을
    계산해 높은 순으로 추천한다. 어떤 모델도 이보다 잘 맞히기 어렵다.
      가능성 = 노출될 확률 × 노출됐을 때 구매까지 갈 확률
      - 노출될 확률: 배치의 노출 규칙(like_cat_exposure, random_exposure, 나머지는 선호 소분류
        → 선호 대분류, 검색 세션 비율 search_session_ratio)을 그대로 따른 상품별 기댓값
      - 구매 확률: SyntheticUserSimulator.purchase_probabilities (respond와 같은 식).
        추천은 평균 순위, 검색은 검색 경로 확률
    정답(구매)은 무엇이 노출됐는지에도 좌우되므로 두 확률을 함께 봐야 실제 상한에 가깝다.
  - 인기순(하한선): as_of 이전 로그의 인기 상품(src/recommendation/reranking/popularity.py의
    popular_items, recommendation.popularity 설정)을 모두에게 같은 순서로 추천한다.
    C의 popular 베이스라인과 같은 정의다. 학습한 모델은 이보다 높아야 한다.
  - 로그 기준선: 시뮬레이터 정보 없이, 모델이 볼 수 있는 as_of 이전 로그만 쓰는 단순 규칙.
      점수 = log P(소분류 | 이력) + log P(색상 | 이력) + log P(가격대 | 이력)
             + ceiling.history_popularity_weight · log(1 + 로그 인기)
    가격대는 카탈로그 가격 분위(customer.price_band_count)로 나눈 구간이며, 공개된 상품 가격만으로
    정해진다.
    사용자 이력은 view·cart·purchase를 recommendation.popularity.event_weights로 가중해 센다.
    이력 비율은 ceiling.history_smoothing으로 평활한다 (이력이 없는 사용자는 인기순과 같다).
    신호가 로그에 드러나 있으면 이 규칙도 인기순보다 꽤 높게 나오고, 학습한 모델은 이보다
    높아야 한다.
  - 무작위(참고): 등록된 상품 중 무작위로 K개를 고를 때의 기댓값.

정답·시점
  - 정답: 평가 구간(valid 또는 test)에 사용자가 실제로 산 상품 (검색 경로 구매 포함)
  - 추천 시점 as_of: 구간 시작 (valid → meta.json train_end, test → valid_end).
    as_of까지 등록된 상품만 추천할 수 있다. 그 뒤에 등록된 상품의 구매는 누구도 맞힐 수 없으며
    "도달 불가 구매"로 따로 보여 준다.
  - 평가 사용자 (--users): spec(기본) | all | warm | cold.
    spec은 팀 평가 기준이다. Recall@candidate_n은 Two-Tower 단계 지표라 warm 사용자만,
    @recommend_k 지표(HitRate·NDCG·Coverage)는 최종 추천 결과라 cold를 포함한 전체 사용자로 잰다.
    cold 사용자는 모델 대신 서빙의 cold start 폴백(ColdStartFallback: 인기·트렌딩 교차)을
    받으므로, spec에서는 모든 비교 기준(오라클 포함)이 cold 사용자에게 그 폴백 목록을 쓴다.
    all | warm | cold는 모든 지표를 같은 사용자로, 폴백 없이 잰다 (분석용).
    cold는 as_of 이전 행동 이력이 recommendation.reranking.cold_start_min_events개 미만인
    사용자다. 서빙의 cold start 판별(OnlineUserFeatures.n_events_total)과 같은 정의로,
    impression을 뺀 search·view·cart·purchase를 센다. --history-without-search를 주면 search도
    빼고 센다. cold 사용자는 모델 대신 cold start 폴백이 추천하므로 모델 평가는 warm으로 한다.
  - K: recall은 recommendation.candidate_n, 나머지는 evaluation.recommend_k.
    목표값은 evaluation.targets.

판정
  - 오라클이 목표보다 낮다 → 데이터 한계. 시뮬레이터(A)를 조정해야 한다.
  - 오라클은 목표 이상인데 모델이 목표 미달 → 모델(C) 쪽 개선 여지.
  - 모델이 인기순보다 낮다 → 학습이 거의 안 된 상태. 피처·학습 코드를 점검한다.
  - 모델이 로그 기준선보다 낮다 → 단순 규칙보다도 못하다. 모델·피처 개선이 먼저다.
  - 로그 기준선이 인기순과 비슷하다 → 개인화 신호가 로그에 약하다 (시뮬레이터 확인).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.validate_data import read_json, rebuild_batch_simulator, use_safe_console
from src.common.config import get_config, get_path, get_simulator_config
from src.contracts.popularity import PopularityParams
from src.contracts.schemas import SplitMeta
from src.evaluation.metrics import coverage, hit_rate_at_k, ndcg_at_k, recall_at_k
from src.recommendation.reranking.cold_start import ColdStartFallback
from src.recommendation.reranking.popularity import popular_items
from src.simulator.generator import SyntheticUserSimulator

LOG = logging.getLogger("estimate_ceiling")

STRATEGIES = ("oracle", "history", "popular", "random")
LABELS = {
    "oracle": "오라클(상한)",
    "history": "로그 기준선",
    "popular": "인기순(하한)",
    "random": "무작위(참고)",
}


def pad(text: str, width: int, *, left: bool = False) -> str:
    """한글을 2칸으로 세어 폭을 맞춘다 (콘솔 표 정렬용)."""
    shown = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    fill = " " * max(0, width - shown)
    return text + fill if left else fill + text


def fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def load_split_meta(splits_dir: Path) -> SplitMeta:
    path = splits_dir / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. scripts.build_splits를 먼저 실행하세요.")
    return SplitMeta.model_validate_json(path.read_text(encoding="utf-8"))


def as_of_for(split: str, meta: SplitMeta) -> datetime:
    """평가 구간의 시작 시각 (그 이전 이벤트만 알 수 있다)."""
    return meta.train_end if split == "valid" else meta.valid_end


HISTORY_EVENT_TYPES = (
    "search",
    "view",
    "cart",
    "purchase",
)  # n_events_total과 같음 (impression 제외)


def history_counts(
    events: pd.DataFrame, as_of: datetime, *, include_search: bool = True
) -> dict[str, int]:
    """as_of 이전 사용자별 행동 이력 수 (cold start 판별용)."""
    types = [t for t in HISTORY_EVENT_TYPES if include_search or t != "search"]
    past = events[(events["timestamp"] < as_of) & events["event_type"].astype(str).isin(types)]
    return {str(u): int(n) for u, n in past.groupby("user_id").size().items()}


def select_users(
    users: list[str], counts: dict[str, int], min_events: int, which: str
) -> list[str]:
    """all | warm(이력 min_events개 이상) | cold(미만)."""
    if which == "all":
        return users
    warm = [u for u in users if counts.get(u, 0) >= min_events]
    if which == "warm":
        return warm
    if which == "cold":
        warm_set = set(warm)
        return [u for u in users if u not in warm_set]
    raise ValueError(f"--users는 all | warm | cold 중 하나여야 합니다: {which}")


def relevant_purchases(window: pd.DataFrame) -> dict[str, set[str]]:
    """사용자별 평가 구간 구매 상품."""
    bought = window.loc[window["event_type"] == "purchase", ["user_id", "product_id"]]
    return {str(u): set(map(str, g["product_id"])) for u, g in bought.groupby("user_id")}


def exposure_settings(sim_config: dict[str, Any], config: dict[str, Any]) -> dict[str, float]:
    """배치 노출 규칙의 비율 (scripts.generate_simulator_data_from_respond와 같은 설정)."""
    transitions = sim_config["transitions"]
    calls = sim_config["batch"]["calls_per_session"]
    mean_calls = (float(calls["min"]) + float(calls["max"])) / 2
    search_share = float(transitions["search_session_ratio"]) / mean_calls
    k = int(config["recommendation"]["default_top_n"])
    return {
        "like": float(transitions["like_cat_exposure"]),
        "random": float(transitions["random_exposure"]),
        "search_share": search_share,  # 전체 호출 중 검색 호출 비율 (세션 첫 호출만 검색)
        # 노출 순위는 섞여 있으므로 평균 순위 점수(-eta·mean ln p)에 해당하는 순위를 쓴다
        "mean_position": float(np.exp(np.mean(np.log(np.arange(1, k + 1))))),
    }


def exposure_probabilities(
    masks: dict[str, np.ndarray],
    available: np.ndarray,
    l3_sizes: np.ndarray,
    n_search_names: int,
    settings: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """상품별 노출 기댓값 (추천 슬롯 1개당, 검색 결과 1개당). 비율만 맞으면 된다.

    추천: like_cat 슬롯은 like_cat 상품 중 균등, random 슬롯은 전체 중 균등, 나머지는 선호 소분류
    (없으면 선호 대분류, 그것도 없으면 전체) 중 균등. 풀이 비면 그 몫은 선호 쪽으로 넘어간다.
    검색: 선호 소분류 하나를 균등하게 골라 그 소분류 상품 중 균등.
    l3_sizes: 상품마다 같은 소분류의 추천 가능 상품 수.
    n_search_names: 검색어 후보 수 (추천 가능 상품이 있는 선호 소분류 수).
    """
    n_all = int(available.sum())
    like = masks["like_cat"] & available
    pref_l3 = masks["pref_l3"] & available
    pref_l1 = masks["pref_l1"] & available
    like_share, random_share = settings["like"], settings["random"]
    preferred_share = max(0.0, 1.0 - like_share - random_share)
    if not like.any():
        preferred_share += like_share
        like_share = 0.0

    rec = np.where(available, random_share / n_all, 0.0)
    if like_share:
        rec = rec + like_share * like / like.sum()
    preferred = pref_l3 if pref_l3.any() else pref_l1 if pref_l1.any() else available
    rec = rec + preferred_share * preferred / preferred.sum()

    search = np.zeros(len(available))
    if pref_l3.any() and n_search_names > 0:
        search = np.where(pref_l3, 1.0 / np.maximum(l3_sizes, 1), 0.0) / n_search_names
    return rec, search


def oracle_rankings(
    simulator: SyntheticUserSimulator,
    users: list[str],
    as_of: datetime,
    available: np.ndarray,
    k: int,
    settings: dict[str, float],
) -> list[list[str]]:
    """사용자마다 '노출 확률 × 구매 확률' 상위 k개 (as_of까지 등록된 상품만)."""
    ids = np.array([p.product_id for p in simulator.products])
    l3 = np.array([p.category_l3 for p in simulator.products])
    names, inverse = np.unique(l3, return_inverse=True)
    per_l3 = np.bincount(inverse, weights=available.astype(np.float64), minlength=len(names))
    l3_sizes = per_l3[inverse]
    k = min(k, int(available.sum()))
    search_share = settings["search_share"]
    out: list[list[str]] = []
    started = time.perf_counter()
    for n, user_id in enumerate(users, start=1):
        masks = simulator.preference_masks(user_id)
        # 검색어 후보 = 추천 가능 상품이 있는 선호 소분류 수
        n_names = len(np.unique(inverse[masks["pref_l3"] & available]))
        rec, search = exposure_probabilities(masks, available, l3_sizes, n_names, settings)
        p_rec = simulator.purchase_probabilities(
            user_id, None, as_of, position=settings["mean_position"]
        )
        p_search = simulator.purchase_probabilities(user_id, None, as_of, entry="search")
        score = (1 - search_share) * rec * p_rec + search_share * search * p_search
        score = np.where(available, score, -1.0)
        top = np.argpartition(-score, k - 1)[:k]
        top = top[np.lexsort((ids[top], -score[top]))]  # 내림차순, 같으면 ID 순 (결정적)
        out.append(ids[top].tolist())
        if n % 1000 == 0:
            LOG.info(
                "오라클 %s / %s명 (%.0f초)",
                f"{n:,}",
                f"{len(users):,}",
                time.perf_counter() - started,
            )
    return out


def random_expectation(
    relevant: list[set[str]], reachable: list[int], n_items: int, k: int
) -> dict[str, float]:
    """무작위 K개 추천의 recall·hitrate 기댓값 (도달 가능한 정답만 맞힐 수 있다)."""
    k = min(k, n_items)
    recall = [r / len(rel) * k / n_items for rel, r in zip(relevant, reachable, strict=True)]
    # 정답 r개 중 하나도 안 뽑힐 확률 = C(N-r, k) / C(N, k)
    hit = []
    for r in reachable:
        miss = 1.0
        for j in range(r):
            miss *= max(0.0, (n_items - k - j) / (n_items - j))
        hit.append(1.0 - miss)
    return {"recall": float(np.mean(recall)), "hitrate": float(np.mean(hit))}


def parse_model_metrics(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--model 값은 '지표=값' 형식이어야 합니다: {item}")
        key, value = item.split("=", 1)
        out[key.strip()] = float(value)
    return out


def history_rankings(
    events: pd.DataFrame,
    simulator: SyntheticUserSimulator,
    users: list[str],
    as_of: datetime,
    available: np.ndarray,
    k: int,
    *,
    event_weights: dict[str, float],
    smoothing: float,
    popularity_weight: float,
) -> list[list[str]]:
    """로그 기준선: as_of 이전 로그만 써서 사용자별 상위 k개 (docstring 참고)."""
    products = simulator.products
    ids = np.array([p.product_id for p in products])
    index = {pid: i for i, pid in enumerate(ids)}
    l3_names, item_l3 = np.unique([p.category_l3 for p in products], return_inverse=True)
    color_names, item_color = np.unique([p.color for p in products], return_inverse=True)
    # 가격대: 상품 가격만으로 정해지는 분위 구간 (가격 없는 상품은 마지막 칸)
    raw_band = np.array([simulator._price_band_of(p.price) for p in products], dtype=np.int64)
    n_bands = int(raw_band.max()) + 2
    item_band = np.where(raw_band < 0, n_bands - 1, raw_band)

    past = events[(events["timestamp"] < as_of) & events["product_id"].notna()]
    weight = past["event_type"].astype(str).map(event_weights)
    past = past.assign(_w=weight).dropna(subset=["_w"])
    past = past[past["product_id"].isin(index.keys())]
    item_idx = past["product_id"].map(index).to_numpy(dtype=np.int64)
    past = past.assign(
        _i=item_idx,
        _l3=item_l3[item_idx],
        _color=item_color[item_idx],
        _band=item_band[item_idx],
    )

    # 로그 인기: as_of 이전 전체 가중 합
    pop = np.bincount(past["_i"], weights=past["_w"], minlength=len(products))
    base = popularity_weight * np.log1p(pop)

    by_user = {str(u): g for u, g in past.groupby("user_id")}
    k = min(k, int(available.sum()))
    out: list[list[str]] = []
    for user_id in users:
        history = by_user.get(user_id)
        score = base.copy()
        if history is not None:
            for column, size, item_codes in (
                ("_l3", len(l3_names), item_l3),
                ("_color", len(color_names), item_color),
                ("_band", n_bands, item_band),
            ):
                counts = np.bincount(history[column], weights=history["_w"], minlength=size)
                share = (counts + smoothing) / (counts.sum() + smoothing * size)
                score = score + np.log(share)[item_codes]
        score = np.where(available, score, -np.inf)
        top = np.argpartition(-score, k - 1)[:k]
        top = top[np.lexsort((ids[top], -score[top]))]
        out.append(ids[top].tolist())
    return out


def verdict(
    target: float | None,
    oracle: float,
    popular: float,
    model: float | None,
    history: float | None = None,
) -> str:
    if target is None:
        return "목표값 없음"
    if oracle < target:
        return "데이터 한계: 오라클도 목표 미달 → 시뮬레이터(A) 조정 필요"
    if model is None:
        if history is not None and history >= target:
            return "로그 기준선도 목표 달성 → 학습한 모델이면 충분히 가능"
        low, name = (history, "로그 기준선") if history is not None else (popular, "인기순")
        return (
            f"모델이 {low:.3f}({name}) ~ {oracle:.3f}(오라클) 사이에서 목표 {target} 이상이어야 함"
        )
    if model < popular:
        return "모델이 인기순보다 낮음 → 학습이 거의 안 됨 (피처·학습 코드 점검)"
    if history is not None and model < history:
        return "모델이 로그 기준선(단순 규칙)보다 낮음 → 모델·피처 개선이 먼저"
    if model < target:
        return "데이터로는 도달 가능 → 모델(C) 개선 여지"
    return "목표 달성"


def main() -> int:
    use_safe_console()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument(
        "--model",
        nargs="*",
        metavar="지표=값",
        help="모델 성능 (예: recall_at_300=0.12 hitrate_at_50=0.09). 주면 원인 판정에 쓴다",
    )
    parser.add_argument(
        "--users",
        choices=("spec", "all", "warm", "cold"),
        default="spec",
        help=(
            "평가 사용자: spec(Recall은 warm, @K 지표는 전체+cold 폴백) | all | "
            "warm(이력 cold_start_min_events개 이상) | cold"
        ),
    )
    parser.add_argument(
        "--history-without-search",
        action="store_true",
        help="이력 수에서 search를 뺀다 (view·cart·purchase만 셈)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_metrics = parse_model_metrics(args.model)

    config = get_config()
    sim_config = get_simulator_config()
    candidate_k = int(config["recommendation"]["candidate_n"])
    recommend_k = int(config["evaluation"]["recommend_k"])
    targets: dict[str, Any] = dict(config["evaluation"]["targets"])
    events_path = get_path("events", config)
    splits_dir = get_path("splits_dir", config)

    meta = load_split_meta(splits_dir)
    as_of = as_of_for(args.split, meta)
    window = pd.read_parquet(splits_dir / f"{args.split}.parquet")
    events = pd.read_parquet(events_path)
    users_frame = pd.read_parquet(get_path("users", config), columns=["user_id"])
    gen_meta = read_json(events_path.parent / "generation_meta.json")
    simulator = rebuild_batch_simulator(config, sim_config, gen_meta, len(users_frame))

    # 추천 가능한 상품: as_of까지 등록
    registered = [simulator._registered_at(p) for p in simulator.products]
    available = np.array([r is not None and r <= as_of for r in registered], dtype=bool)
    available_ids = {
        p.product_id for p, ok in zip(simulator.products, available, strict=True) if ok
    }
    n_items = int(available.sum())

    truth = relevant_purchases(window)
    known = {x.user_id for x in simulator.users}
    all_users = sorted(u for u in truth if u in known)
    min_events = int(config["recommendation"]["reranking"]["cold_start_min_events"])
    counts = history_counts(events, as_of, include_search=not args.history_without_search)
    spec = args.users == "spec"
    users = all_users if spec else select_users(all_users, counts, min_events, args.users)
    warm_users = select_users(all_users, counts, min_events, "warm")
    other = history_counts(events, as_of, include_search=args.history_without_search)
    n_warm = len(select_users(all_users, counts, min_events, "warm"))
    n_warm_other = len(select_users(all_users, other, min_events, "warm"))
    LOG.info(
        "구매한 사용자 %s명 중 warm(이력 %d건 이상) %s명, cold %s명 "
        "(이력에 search %s 셈. 반대로 세면 warm %s명)",
        f"{len(all_users):,}",
        min_events,
        f"{n_warm:,}",
        f"{len(all_users) - n_warm:,}",
        "안" if args.history_without_search else "도",
        f"{n_warm_other:,}",
    )
    users_label = {
        "spec": "전체",
        "all": "전체",
        "warm": f"warm(이력 {min_events}건 이상)",
        "cold": f"cold(이력 {min_events}건 미만)",
    }[args.users]
    relevant = [truth[u] for u in users]
    reachable = [len(rel & available_ids) for rel in relevant]
    n_purchases = sum(len(rel) for rel in relevant)
    unreachable_share = 1.0 - sum(reachable) / n_purchases if n_purchases else 0.0
    LOG.info(
        "%s 구간: as_of %s, 구매한 사용자 %s명, 정답(사용자·상품) %s개, 추천 가능 상품 %s개",
        args.split,
        as_of.isoformat(),
        f"{len(users):,}",
        f"{n_purchases:,}",
        f"{n_items:,}",
    )
    if not users:
        raise ValueError(f"{args.split} 구간에 구매한 {users_label} 사용자가 없습니다.")

    max_k = max(candidate_k, recommend_k)
    params = PopularityParams.from_config(config)
    past_events = events[events["timestamp"] < as_of]
    popular_list = [
        s.product_id
        for s in popular_items(past_events, as_of, max_k, params)
        if s.product_id in available_ids
    ]
    ceiling_cfg = sim_config.get("ceiling")
    if not isinstance(ceiling_cfg, dict):
        raise ValueError(
            "configs/simulator.yaml에 ceiling 설정이 필요합니다 "
            "(history_smoothing, history_popularity_weight)."
        )

    # 비교 기준이 직접 추천하는 사용자 (spec: warm만, 나머지 cold는 폴백 목록)
    direct_users = warm_users if spec else users
    recall_users = warm_users if spec else users
    final_users = users
    fallback: list[str] = []
    if spec:
        fallback = [
            item.product_id
            for item in ColdStartFallback.from_events(past_events, as_of, config).items()
            if item.product_id in available_ids
        ][:max_k]
    if not recall_users:
        raise ValueError(f"{args.split} 구간에 구매한 warm 사용자가 없습니다.")

    direct = {
        "oracle": oracle_rankings(
            simulator, direct_users, as_of, available, max_k, exposure_settings(sim_config, config)
        ),
        "history": history_rankings(
            events,
            simulator,
            direct_users,
            as_of,
            available,
            max_k,
            event_weights={str(k): float(v) for k, v in params.event_weights.items()},
            smoothing=float(ceiling_cfg["history_smoothing"]),
            popularity_weight=float(ceiling_cfg["history_popularity_weight"]),
        ),
        "popular": [popular_list] * len(direct_users),
    }

    def lists_for(name: str, targets_users: list[str]) -> list[list[str]]:
        by_user = dict(zip(direct_users, direct[name], strict=True))
        return [by_user.get(u, fallback) for u in targets_users]

    relevant_recall = [truth[u] for u in recall_users]
    relevant_final = [truth[u] for u in final_users]
    reach_recall = [len(rel & available_ids) for rel in relevant_recall]
    reach_final = [len(rel & available_ids) for rel in relevant_final]

    keys = {
        "recall": f"recall_at_{candidate_k}",
        "hitrate": f"hitrate_at_{recommend_k}",
        "ndcg": f"ndcg_at_{recommend_k}",
        "coverage": "coverage",
    }
    results: dict[str, dict[str, float | None]] = {}
    for name in direct:
        recall_lists = lists_for(name, recall_users)
        final_lists = lists_for(name, final_users)
        results[name] = {
            keys["recall"]: recall_at_k(recall_lists, relevant_recall, candidate_k),
            keys["hitrate"]: hit_rate_at_k(final_lists, relevant_final, recommend_k),
            keys["ndcg"]: ndcg_at_k(final_lists, relevant_final, recommend_k),
            keys["coverage"]: coverage(final_lists, n_items, recommend_k),
        }
    # 무작위(참고): 모든 사용자에게 무작위 K개 (폴백 없이)
    rand = random_expectation(relevant_recall, reach_recall, n_items, candidate_k)
    rand_hit = random_expectation(relevant_final, reach_final, n_items, recommend_k)["hitrate"]
    random_coverage = 1.0 - (1.0 - min(recommend_k, n_items) / n_items) ** len(final_users)
    results["random"] = {
        keys["recall"]: rand["recall"],
        keys["hitrate"]: rand_hit,
        keys["ndcg"]: None,
        keys["coverage"]: random_coverage,
    }

    print()
    print(
        f"[{args.split}] as_of {as_of.isoformat()} | 추천 가능 상품 {n_items:,}개 | "
        f"도달 불가 구매 {unreachable_share:.1%}"
    )
    if spec:
        print(
            f"  {keys['recall']}: warm(이력 {min_events}건 이상) {len(recall_users):,}명 | "
            f"@{recommend_k} 지표: 전체 {len(final_users):,}명 "
            f"(cold {len(final_users) - len(recall_users):,}명은 인기·트렌딩 폴백)"
        )
    else:
        print(f"  모든 지표: {users_label} {len(users):,}명 (폴백 없음)")
    header = pad("지표", 18, left=True) + pad("목표", 8)
    header += "".join(pad(LABELS[name], 15) for name in STRATEGIES)
    if model_metrics:
        header += pad("모델", 10)
    print(header)
    rows: list[dict[str, Any]] = []
    for metric in keys.values():
        target = targets.get(metric)
        model_value = model_metrics.get(metric)
        line = pad(metric, 18, left=True) + pad(fmt(target, 2), 8)
        line += "".join(pad(fmt(results[name][metric]), 15) for name in STRATEGIES)
        if model_metrics:
            line += pad(fmt(model_value), 10)
        print(line)
        oracle_value = results["oracle"][metric]
        popular_value = results["popular"][metric]
        assert oracle_value is not None and popular_value is not None
        judged = verdict(
            float(target) if target is not None else None,
            oracle_value,
            popular_value,
            model_value,
            results["history"][metric],
        )
        if metric == "coverage" and target is not None:
            # 인기순은 모두에게 같은 목록이라 coverage가 원래 낮다. 판정은 오라클과 모델만 본다.
            history_value = results["history"][metric]
            note = (
                " (coverage는 다양성 지표라 무작위 추천도 목표를 넘는다. "
                "모델 필요성은 정확도 지표로 판단)"
                if random_coverage >= float(target)
                else ""
            )
            judged = (
                "오라클도 목표 미달 → 개인화 신호가 약함 (시뮬레이터 조정 필요)"
                if oracle_value < float(target)
                else "오라클은 목표 이상"
                + (
                    ""
                    if history_value is None
                    else f", 로그 기준선 {'달성' if history_value >= float(target) else '미달'}"
                )
                + (
                    ""
                    if model_value is None
                    else f", 모델 {'달성' if model_value >= float(target) else '미달'}"
                )
                + note
            )
        print(" " * 18 + f"→ {judged}")
        rows.append(
            {
                "metric": metric,
                "target": target,
                **{s: results[s][metric] for s in STRATEGIES},
                "model": model_value,
                "verdict": judged,
            }
        )

    suffix = "" if args.users == "spec" else f"_{args.users}"
    out_path = events_path.parent / f"ceiling_report_{args.split}{suffix}.json"
    report = {
        "split": args.split,
        "users": args.users,
        "cold_start_min_events": min_events,
        "history_includes_search": not args.history_without_search,
        "as_of": as_of.isoformat(),
        "n_users": len(users),
        "n_recall_users": len(recall_users),
        "n_cold_users": len(final_users) - len(recall_users) if spec else None,
        "n_relevant": n_purchases,
        "n_available_items": n_items,
        "unreachable_purchase_share": unreachable_share,
        "candidate_k": candidate_k,
        "recommend_k": recommend_k,
        "rows": rows,
    }
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"\n결과 저장: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
