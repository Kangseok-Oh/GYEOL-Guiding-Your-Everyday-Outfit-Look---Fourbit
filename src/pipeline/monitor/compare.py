"""CT 재학습 버전 비교 평가: 운영 중인 버전(CURRENT)과 재학습 버전을 같은 구간에서 비교한다 (D).

    uv run --env-file .env python -m src.pipeline.monitor.compare \\
        --result models/_retrain/results/<요청>.json    # validated_combination이 도전 버전
    uv run --env-file .env python -m src.pipeline.monitor.compare \\
        --challenger two_tower=7,deepfm=4,session_gru=3 --until 2019-11-02T00:00:00+09:00

재학습 버전은 기존 VALID·TEST 기간까지 학습하므로 그 구간으로는 비교할 수 없다. 그래서

1. 기준 시각(as_of)은 재학습 구간 끝(도전 버전 meta의 params.retrain.cutoff 중 가장 늦은 값)이다.
   두 버전 모두 as_of 이전 데이터로만 학습했으므로 as_of 이후 구간은 둘 다 처음 보는 데이터다.
2. 평가 구간은 as_of 이후 이벤트(배치 + 실시간 로그, 실시간 시뮬레이터가 쌓은 것)다.
3. 두 버전을 각각 오프라인 러너(as_of 이전 로그로 피처·인기 집계)로 돌려 full_pipeline 추천을
   만들고, 평가 구간 구매로 지표를 계산한다. 지표는 src/evaluation/metrics.py, 집계는
   src/evaluation/offline.py의 final_metrics를 그대로 쓴다.
4. 사용자별 차이(도전 − 운영)의 평균과 신뢰구간(abtest.confidence_level)으로 판정한다.
   활성화는 이 결과를 보고 사람이 정한다 (decisions.md "CT 트리거 대기·신규 로그 기준").

CURRENT와 버전 디렉터리는 건드리지 않는다. 버전마다 임시 models 디렉터리에 그 버전을 연결하고
CURRENT를 써서 러너에 넘긴다. 결과는 paths.reports_dir/ct_comparison_<as_of>.json · .md.
"""

import argparse
import copy
import json
import logging
import math
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.common.config import get_config, get_path
from src.contracts.model_registry import CURRENT_FILE, META_FILE, ModelMeta, ModelName, version_dir
from src.contracts.pipeline import STRATEGY_FULL_PIPELINE
from src.evaluation.metrics import hit_rate_at_k, ndcg_at_k
from src.evaluation.offline import final_metrics, ranked_ids, relevant_purchases
from src.feature_store.event_log import read_all_events
from src.pipeline.monitor.registry import read_current
from src.pipeline.monitor.trigger import data_end

logger = logging.getLogger(__name__)

MODELS: tuple[ModelName, ...] = get_args(ModelName)
Verdict = Literal["better", "worse", "no_difference"]


@dataclass(frozen=True)
class PairedDiff:
    """사용자별 차이(도전 − 운영)의 평균과 신뢰구간."""

    mean: float
    low: float
    high: float

    @property
    def verdict(self) -> Verdict:
        if self.low > 0:
            return "better"
        if self.high < 0:
            return "worse"
        return "no_difference"


def paired_diff(challenger: Sequence[float], champion: Sequence[float], level: float) -> PairedDiff:
    """같은 사용자 쌍의 차이로 정규 근사 신뢰구간을 낸다 (사용자 수가 수백 명 이상이라고 본다)."""
    diff = np.asarray(challenger, dtype=float) - np.asarray(champion, dtype=float)
    if diff.size == 0:
        raise ValueError("비교할 사용자가 없다")
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(diff.size)) if diff.size > 1 else 0.0
    z = float(norm.ppf(0.5 + level / 2))
    return PairedDiff(mean, mean - z * se, mean + z * se)


def parse_versions(text: str) -> dict[ModelName, int]:
    """'two_tower=7,deepfm=4' → {'two_tower': 7, 'deepfm': 4}."""
    out: dict[ModelName, int] = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, sep, value = part.partition("=")
        if not sep or name.strip() not in MODELS:
            raise ValueError(
                f"버전은 <모델>=<번호> 형식이어야 한다 ({', '.join(MODELS)}): {part!r}"
            )
        out[name.strip()] = int(value.strip().removeprefix("v"))  # type: ignore[index]
    return out


def versions_from_result(path: Path) -> dict[ModelName, int]:
    """재학습 job 결과 파일의 validated_combination (값이 없는 모델은 CURRENT로 둔다)."""
    result = json.loads(path.read_text(encoding="utf-8"))
    combo = result.get("validated_combination") or {}
    return {m: int(v) for m, v in combo.items() if m in MODELS and v is not None}


def current_versions(models_dir: Path) -> dict[ModelName, int]:
    return {m: c.meta.version for m in MODELS if (c := read_current(models_dir, m)) is not None}


def stage_models(models_dir: Path, versions: Mapping[ModelName, int], target: Path) -> Path:
    """target 아래에 versions의 버전 디렉터리를 연결하고 CURRENT를 쓴 models 디렉터리를 만든다.

    심볼릭 링크를 쓰고, 만들 수 없으면(Windows 권한 등) 복사한다. 원래 디렉터리는 바꾸지 않는다.
    """
    for model, version in versions.items():
        source = version_dir(models_dir, model, version)
        if not source.is_dir():
            raise FileNotFoundError(f"{model} v{version} 디렉터리가 없다: {source}")
        dest = version_dir(target, model, version)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.symlink_to(source, target_is_directory=True)
        except OSError:
            shutil.copytree(source, dest)
        (target / model / CURRENT_FILE).write_text(f"v{version}\n", encoding="utf-8")
    return target


def default_as_of(models_dir: Path, versions: Mapping[ModelName, int]) -> datetime:
    """도전 버전들의 학습 데이터 끝 중 가장 늦은 시각 (재학습 버전이면 params.retrain.cutoff)."""
    ends = []
    for model, version in versions.items():
        meta_path = version_dir(models_dir, model, version) / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"{model} v{version}에 {META_FILE}이 없다: {meta_path}")
        ends.append(data_end(ModelMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))))
    if not ends:
        raise ValueError("도전 버전이 없다")
    return max(ends)


@dataclass
class SideResult:
    name: str
    versions: dict[ModelName, int]
    metrics: dict[str, float]
    hits: list[float]
    ndcgs: list[float]


def evaluate_side(
    config: dict[str, Any],
    name: str,
    versions: Mapping[ModelName, int],
    events: pd.DataFrame,
    as_of: datetime,
    users: Sequence[str],
    truth: Mapping[str, set[str]],
) -> SideResult:
    """versions 조합으로 as_of 기준 full_pipeline 추천을 만들고 지표를 계산한다."""
    from src.recommendation.pipeline import OfflineRunner  # torch·faiss는 필요할 때만

    models_dir = get_path("models_dir", config)
    k = int(config["evaluation"]["recommend_k"])
    with tempfile.TemporaryDirectory(prefix=f"ct-{name}-") as tmp:
        side_config = copy.deepcopy(config)
        side_config["paths"]["models_dir"] = str(stage_models(models_dir, versions, Path(tmp)))
        runner = OfflineRunner.from_events(side_config, events, as_of)
        loaded = runner.services.models.versions()
        missing = [m for m, v in versions.items() if loaded.get(m) != v]
        if missing:
            raise ValueError(
                f"{name}: {missing} 버전을 불러오지 못했다 (불러온 버전 {loaded}). "
                "as_of 이후 데이터로 학습한 버전은 오프라인 러너가 거부한다"
            )
        results = runner.run(users, n=k, strategy=STRATEGY_FULL_PIPELINE)
        n_items = sum(1 for p in runner.services.catalog.all() if p.registered_at <= as_of)
    lists = ranked_ids(results)
    relevant = [truth[u] for u in users]
    return SideResult(
        name=name,
        versions=dict(versions),
        metrics=final_metrics(lists, relevant, k, n_items),
        hits=[hit_rate_at_k([lst], [rel], k) for lst, rel in zip(lists, relevant, strict=True)],
        ndcgs=[ndcg_at_k([lst], [rel], k) for lst, rel in zip(lists, relevant, strict=True)],
    )


def evaluation_users(
    config: dict[str, Any], window: pd.DataFrame
) -> tuple[list[str], dict[str, set[str]]]:
    """평가 구간에 구매한 사용자 (users 파일이 있으면 그 안의 사용자만)와 사용자별 구매 상품."""
    truth = relevant_purchases(window)
    users_path = get_path("users", config)
    if users_path.exists():
        known = set(pd.read_parquet(users_path, columns=["user_id"])["user_id"].astype(str))
        truth = {u: items for u, items in truth.items() if u in known}
    return sorted(truth), truth


def compare(
    config: dict[str, Any],
    challenger: Mapping[ModelName, int],
    as_of: datetime | None = None,
    until: datetime | None = None,
) -> dict[str, Any]:
    """운영(CURRENT) 대 도전(challenger, 빠진 모델은 CURRENT) 비교 결과."""
    models_dir = get_path("models_dir", config)
    champion = current_versions(models_dir)
    if not champion:
        raise ValueError(f"{models_dir}에 CURRENT 버전이 없다")
    unknown = [m for m in challenger if m not in champion]
    if unknown:
        raise ValueError(f"CURRENT가 없는 모델은 비교할 수 없다: {unknown}")
    challenger_full = {**champion, **challenger}
    changed = {m: v for m, v in challenger.items() if v != champion[m]}
    if not changed:
        raise ValueError(f"도전 버전이 운영 버전과 같다: {champion}")
    if as_of is None:
        as_of = default_as_of(models_dir, changed)
    if as_of.tzinfo is None or (until is not None and until.tzinfo is None):
        raise ValueError("as_of·until에는 시간대가 있어야 한다")

    events = read_all_events(config)
    if events is None:
        raise ValueError("이벤트 로그가 없다")
    window = events.loc[events["timestamp"] >= as_of]
    if until is not None:
        window = window.loc[window["timestamp"] < until]
    users, truth = evaluation_users(config, window)
    if not users:
        raise ValueError(f"as_of {as_of.isoformat()} 이후 구매한 사용자가 없다. "
                         "실시간 시뮬레이터로 이벤트를 더 쌓은 뒤 다시 실행한다")  # fmt: skip
    logger.info("[CT 비교] as_of %s, 구간 이벤트 %d건, 구매 사용자 %d명, 운영 %s, 도전 %s",
                as_of.isoformat(), len(window), len(users), champion, challenger_full)  # fmt: skip

    sides = [
        evaluate_side(config, name, versions, events, as_of, users, truth)
        for name, versions in (("champion", champion), ("challenger", challenger_full))
    ]
    level = float(config["abtest"]["confidence_level"])
    k = int(config["evaluation"]["recommend_k"])
    diffs = {
        f"hitrate_at_{k}": paired_diff(sides[1].hits, sides[0].hits, level),
        f"ndcg_at_{k}": paired_diff(sides[1].ndcgs, sides[0].ndcgs, level),
    }
    return {
        "as_of": as_of.isoformat(),
        "until": until.isoformat() if until is not None else None,
        "window_events": len(window),
        "window_last_event": str(window["timestamp"].max()) if len(window) else None,
        "n_users": len(users),
        "confidence_level": level,
        "champion": {"versions": sides[0].versions, "metrics": sides[0].metrics},
        "challenger": {"versions": sides[1].versions, "metrics": sides[1].metrics},
        "paired_diff": {
            name: {"mean": d.mean, "low": d.low, "high": d.high, "verdict": d.verdict}
            for name, d in diffs.items()
        },
    }


def to_markdown(report: Mapping[str, Any]) -> str:
    champion, challenger = report["champion"], report["challenger"]
    lines = [
        "# CT 재학습 버전 비교",
        "",
        f"- 기준 시각(as_of, 재학습 구간 끝): {report['as_of']}",
        f"- 평가 구간: as_of 이후 {report['until'] or '로그 끝'}까지 이벤트 "
        f"{report['window_events']:,}건 (마지막 {report['window_last_event']})",
        f"- 평가 사용자: 구간에 구매한 {report['n_users']:,}명",
        f"- 운영(CURRENT): {champion['versions']}",
        f"- 도전: {challenger['versions']}",
        "",
        "| 지표 | 운영 | 도전 | 차이 (도전 − 운영) | "
        f"{report['confidence_level']:.0%} 신뢰구간 | 판정 |",
        "|---|---|---|---|---|---|",
    ]
    for name, value in champion["metrics"].items():
        diff = report["paired_diff"].get(name)
        interval = f"[{diff['low']:+.4f}, {diff['high']:+.4f}]" if diff else "-"
        verdict = diff["verdict"] if diff else "-"
        other = challenger["metrics"][name]
        cells = [name, f"{value:.4f}", f"{other:.4f}", f"{other - value:+.4f}", interval, verdict]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "- 판정은 사용자별 차이의 신뢰구간이 0보다 위면 better, 아래면 worse, 0을 포함하면 "
        "no_difference다. 활성화는 이 결과를 보고 사람이 정한다.",
        "- 사용자가 적으면 신뢰구간이 넓다. 실시간 시뮬레이터로 이벤트를 더 쌓으면 좁아진다.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CT 재학습 버전을 운영 버전과 as_of 이후 구간에서 비교"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--result", type=Path, help="재학습 job 결과 파일 (validated_combination)")
    source.add_argument("--challenger", help="도전 버전, 예: two_tower=7,deepfm=4,session_gru=3")
    parser.add_argument("--as-of", type=datetime.fromisoformat,
                        help="기준 시각 (생략하면 도전 버전의 재학습 구간 끝)")  # fmt: skip
    parser.add_argument(
        "--until", type=datetime.fromisoformat, help="평가 구간 끝 (생략하면 로그 끝)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    challenger = (
        versions_from_result(args.result) if args.result else parse_versions(args.challenger)
    )
    config = get_config()
    report = compare(config, challenger, as_of=args.as_of, until=args.until)
    reports_dir = get_path("reports_dir", config)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"ct_comparison_{pd.Timestamp(report['as_of']):%Y%m%dT%H%M%S}"
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = to_markdown(report)
    (reports_dir / f"{stem}.md").write_text(markdown, encoding="utf-8")
    logger.info("\n%s", markdown)
    logger.info("결과 저장: %s.json, %s.md", reports_dir / stem, reports_dir / stem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
