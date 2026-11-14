"""A/B 실험 실행 (명령 한 줄): python -m src.abtest.experiment

1. 행동 로그(paths.events)로 오프라인 러너를 만든다 (src/recommendation/pipeline.py, D).
   실험 시작 시각(as_of)은 기본으로 로그의 마지막 시각 바로 뒤다.
2. 사용자(paths.users)를 고정 시드로 뽑고, 사용자마다 rounds번 요청을 만든다
   (interval_minutes 간격).
3. ABRunner로 전략별 추천 → 시뮬레이터 반응 → FeatureStore·MAB 피드백 → 사용자 단위 검정.
4. 결과를 data/eval/abtest_report.json(대시보드 입력)에 저장하고 명세 형식 표를 로그로 남긴다.

설정은 configs/config.yaml의 abtest 블록에서 읽고, 명령줄 인자로 덮어쓸 수 있다.
시뮬레이터는 abtest.simulator로 고른다.
- category_affinity: 임시 시뮬레이터 (src/abtest/simulator.py)
- "모듈:함수": factory(config, events, products, users) -> UserSimulator.
  A의 실제 시뮬레이터가 main에 들어오면 이 형식으로 바꿔 끼운다.
"""

import argparse
import importlib
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from src.abtest.runner import ABReport, ABRequest, ABRunner, format_report
from src.abtest.simulator import AffinitySettings, CategoryAffinitySimulator
from src.common.config import get_config, get_path
from src.common.seed import make_rng
from src.contracts.simulator import UserSimulator

logger = logging.getLogger(__name__)

REPORT_FILE = "abtest_report.json"
BUILTIN_SIMULATOR = "category_affinity"
USER_STEP = timedelta(milliseconds=1)  # 같은 라운드 안 사용자 사이 간격


def make_requests(
    user_ids: Sequence[str],
    start: datetime,
    rounds: int,
    interval: timedelta,
) -> list[ABRequest]:
    """사용자마다 rounds번, interval 간격으로 요청을 만든다.

    같은 라운드 안에서는 사용자 순서대로 1ms씩 띄워 시각이 겹치지 않게 한다. 한 라운드가 짧아야
    오프라인 러너의 인기·트렌딩 재집계(log_refresh_seconds)가 라운드마다 한 번만 일어난다.
    """
    if rounds <= 0:
        raise ValueError("rounds는 1 이상이어야 한다.")
    if start.tzinfo is None:
        raise ValueError(f"start는 timezone-aware여야 한다: {start}")
    if len(user_ids) * USER_STEP >= interval:
        raise ValueError("한 라운드에 걸리는 시간이 라운드 간격보다 길다. interval을 늘린다.")
    return [
        ABRequest(user_id, start + r * interval + i * USER_STEP)
        for r in range(rounds)
        for i, user_id in enumerate(user_ids)
    ]


def sample_users(users: pd.DataFrame, n: int) -> list[str]:
    """고정 시드로 n명을 뽑는다 (n이 전체보다 크면 전체). 결과는 user_id 순으로 정렬한다."""
    ids = sorted(users["user_id"].astype(str))
    if n >= len(ids):
        return ids
    picked = make_rng("abtest-users").choice(len(ids), size=n, replace=False)
    return sorted(ids[int(i)] for i in picked)


def build_simulator(
    name: str,
    config: dict[str, Any],
    events: pd.DataFrame,
    products: pd.DataFrame,
    users: pd.DataFrame,
) -> UserSimulator:
    if name == BUILTIN_SIMULATOR:
        return CategoryAffinitySimulator.from_frames(
            events, products, AffinitySettings.from_config(config)
        )
    if ":" not in name:
        raise ValueError(
            f"abtest.simulator는 '{BUILTIN_SIMULATOR}' 또는 '모듈:함수' 형식이어야 한다: {name}"
        )
    module_name, attr = name.split(":", 1)
    factory = getattr(importlib.import_module(module_name), attr)
    simulator: UserSimulator = factory(config, events, products, users)
    return simulator


def save_report(report: ABReport, path: Path, extra: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = report.to_dict() | extra
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_list(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = get_config()
    cfg = config["abtest"]
    parser = argparse.ArgumentParser(description="추천 전략 A/B 실험 실행")
    parser.add_argument(
        "--strategies",
        type=_parse_list,
        default=None,
        help="예: popular,full_pipeline (첫 번째가 control)",
    )
    parser.add_argument("--users", type=int, default=None, help="실험 사용자 수")
    parser.add_argument("--rounds", type=int, default=None, help="사용자당 요청 횟수")
    parser.add_argument("--simulator", default=None, help=f"'{BUILTIN_SIMULATOR}' 또는 '모듈:함수'")
    parser.add_argument(
        "--as-of", default=None, help="실험 시작 시각 ISO 8601 (기본: 로그 마지막 시각 + 1초)"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help=f"결과 JSON (기본: data/eval/{REPORT_FILE})"
    )
    args = parser.parse_args()

    strategies = args.strategies or list(cfg["strategies"])
    n_users = int(args.users if args.users is not None else cfg["n_users"])
    rounds = int(args.rounds if args.rounds is not None else cfg["rounds"])
    simulator_name = str(args.simulator or cfg["simulator"])
    interval = timedelta(minutes=float(cfg["interval_minutes"]))
    out = args.out or get_path("data_dir", config) / "eval" / REPORT_FILE

    events = pd.read_parquet(get_path("events", config))
    users = pd.read_parquet(get_path("users", config))
    products = pd.read_parquet(get_path("products", config), columns=["product_id", "category_l2"])
    if args.as_of:
        as_of = datetime.fromisoformat(args.as_of)
        if as_of.tzinfo is None:
            raise SystemExit(
                f"--as-of에 시간대를 붙인다 (예: 2019-11-02T00:00:00+09:00): {args.as_of}"
            )
    else:
        as_of = events["timestamp"].max().to_pydatetime() + timedelta(seconds=1)

    from src.recommendation.pipeline import OfflineRunner

    runner = OfflineRunner.from_events(config, events, as_of)
    services = runner.services
    recommenders = {name: services.get_recommender(name) for name in strategies}
    simulator = build_simulator(
        simulator_name, config, events.loc[events["timestamp"] < as_of], products, users
    )
    user_ids = sample_users(users, n_users)
    requests = make_requests(user_ids, as_of, rounds, interval)
    logger.info(
        "A/B 실험 %s: 전략 %s, 사용자 %d명 × %d회, 시뮬레이터 %s",
        cfg["experiment"], strategies, len(user_ids), rounds, simulator_name,
    )  # fmt: skip

    ab = ABRunner(
        recommenders,
        simulator,
        experiment=str(cfg["experiment"]),
        feedback=services.feedback_sink,
        feature_store=services.feature_store,
        advance=runner.advance,
        n_items=int(cfg["n_items"]),
    )
    report = ab.run(requests)
    save_report(
        report,
        out,
        {"simulator": simulator_name, "as_of": as_of.isoformat(), "rounds": rounds},
    )
    logger.info("결과 저장: %s\n%s", out, format_report(report))


if __name__ == "__main__":
    main()
