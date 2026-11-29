"""오프라인 평가와 온라인(A/B) 결과 비교.

    uv run --env-file .env python -m src.abtest.offline_online

오프라인: A의 오프라인 평가 보고서 (src/evaluation/offline.py, offline_evaluation_<split>.json)
온라인: A/B 실험 보고서 (src/abtest/experiment.py, data/eval/abtest_report.json)

두 보고서에 공통으로 있는 전략마다 오프라인 지표(HitRate·NDCG·Recall@K, Coverage)와 온라인
주 지표(사용자 CVR, 노출 CTR·CVR. src/abtest/stats.py PRIMARY_METRICS)를 나란히 놓고 다음을 본다.
사용자 CTR은 포화되어 동점이 많아 순위 비교가 왜곡되므로 넣지 않는다.

- 방향 일치: control(A/B의 첫 전략) 대비 개선 방향이 오프라인과 온라인에서 같은가
- 순위 일치: 전략이 3개 이상이면 오프라인 지표 순위와 온라인 지표 순위의 Kendall τ

두 평가는 조건이 달라 숫자를 그대로 비교하지 않는다. 다른 점(추천 목록 길이, 기간, 정답의
정의, stub 모델)은 결과의 notes에 함께 남긴다. 결과: data/eval/offline_online.json
"""

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scipy.stats import kendalltau

from src.abtest.stats import PRIMARY_METRICS
from src.common.config import get_config, get_path

logger = logging.getLogger(__name__)

OFFLINE_METRICS = ("hitrate_at_50", "ndcg_at_50", "recall_at_50", "coverage")
ONLINE_METRICS = PRIMARY_METRICS
OFFLINE_FILES = ("offline_evaluation_test.json", "offline_evaluation_valid.json")
REPORT_FILE = "offline_online.json"


def find_offline_report(candidates: Sequence[Path]) -> Path | None:
    """앞에서부터 처음 있는 보고서 (test를 valid보다 먼저)."""
    return next((p for p in candidates if p.is_file()), None)


def _lift(value: float, base: float) -> float | None:
    return None if base == 0 else value / base - 1.0


def _sign(x: float | None) -> int:
    if x is None or x == 0:
        return 0
    return 1 if x > 0 else -1


def compare(offline: Mapping[str, Any], online: Mapping[str, Any]) -> dict[str, Any]:
    """오프라인·온라인 보고서(dict)를 받아 비교 결과를 만든다."""
    off = offline.get("strategies") or {}
    on = {arm["name"]: arm for arm in online.get("arms", [])}
    if not on:
        raise ValueError("A/B 보고서에 arms가 없다.")
    order = [arm["name"] for arm in online["arms"]]
    common = [name for name in order if name in off]
    if len(common) < 2:
        raise ValueError(
            f"두 보고서에 공통 전략이 2개 이상이어야 한다 (오프라인 {sorted(off)}, A/B {order})."
        )
    control = common[0]

    strategies = []
    for name in common:
        row: dict[str, Any] = {"strategy": name, "control": name == control}
        for m in OFFLINE_METRICS:
            if m in off[name]:
                row[f"offline/{m}"] = float(off[name][m])
                row[f"offline_lift/{m}"] = (
                    None if name == control else _lift(off[name][m], off[control][m])
                )
        for m in ONLINE_METRICS:
            if m in on[name]:
                row[f"online/{m}"] = float(on[name][m])
                row[f"online_lift/{m}"] = (
                    None if name == control else _lift(on[name][m], on[control][m])
                )
        strategies.append(row)

    agreement = []
    for om in OFFLINE_METRICS:
        for nm in ONLINE_METRICS:
            if not all(f"offline/{om}" in r and f"online/{nm}" in r for r in strategies):
                continue
            directions = [
                _sign(r[f"offline_lift/{om}"]) == _sign(r[f"online_lift/{nm}"])
                for r in strategies
                if not r["control"]
            ]
            item: dict[str, Any] = {
                "offline": om,
                "online": nm,
                "direction_agree": sum(directions),
                "direction_total": len(directions),
            }
            if len(strategies) >= 3:
                tau = kendalltau(
                    [r[f"offline/{om}"] for r in strategies],
                    [r[f"online/{nm}"] for r in strategies],
                ).statistic
                item["kendall_tau"] = None if tau != tau else float(tau)  # NaN(동점만) → None
            agreement.append(item)

    notes = []
    k_off, k_on = offline.get("recommend_k"), online.get("n_items")
    if k_off is not None and k_on is not None and k_off != k_on:
        notes.append(f"추천 목록 길이가 다르다: 오프라인 @{k_off}, A/B {k_on}개")
    notes.append(
        f"기간이 다르다: 오프라인 {offline.get('split', '?')} 구간 (추천 시점 "
        f"{str(offline.get('as_of', '?'))[:10]}), A/B {str(online.get('started_at', '?'))[:10]}~"
        f"{str(online.get('ended_at', '?'))[:10]}"
    )
    notes.append(
        "정답의 정의가 다르다: 오프라인은 로그에 남은 다음 구매, "
        "A/B는 추천을 보여 준 뒤 시뮬레이터의 반응이다"
    )
    if offline.get("stub_models"):
        notes.append(f"오프라인 평가에 stub 모델이 있다: {', '.join(offline['stub_models'])}")
    if len(common) < 3:
        notes.append("공통 전략이 2개라 순위 상관(Kendall τ)은 계산하지 않고 방향만 비교한다")
    missing = sorted(set(order) - set(common))
    if missing:
        notes.append(f"오프라인 보고서에 없는 A/B 전략은 뺐다: {', '.join(missing)}")

    return {
        "control": control,
        "strategies": strategies,
        "agreement": agreement,
        "significant_online": [
            {k: c[k] for k in ("treatment", "metric", "lift", "p_value", "significant") if k in c}
            for c in online.get("comparisons", [])
            if c.get("metric") in ONLINE_METRICS
        ],
        "notes": notes,
    }


def format_report(result: Mapping[str, Any]) -> str:
    lines = [f"control: {result['control']}"]
    for r in result["strategies"]:
        off = ", ".join(
            f"{m} {r[f'offline/{m}']:.4f}" for m in OFFLINE_METRICS if f"offline/{m}" in r
        )
        on = ", ".join(f"{m} {r[f'online/{m}']:.2%}" for m in ONLINE_METRICS if f"online/{m}" in r)
        lines.append(f"  {r['strategy']:16s} 오프라인 [{off}] | 온라인 [{on}]")
    lines.append("방향 일치 (control 대비 개선 방향이 같은 전략 수):")
    for a in result["agreement"]:
        tau = f", Kendall τ {a['kendall_tau']:+.2f}" if a.get("kendall_tau") is not None else ""
        agree = f"{a['direction_agree']}/{a['direction_total']}"
        lines.append(f"  {a['offline']:14s} ↔ {a['online']:9s} {agree}{tau}")
    lines += [f"참고: {n}" for n in result["notes"]]
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = get_config()
    eval_dir = get_path("data_dir", config) / "eval"
    parser = argparse.ArgumentParser(description="오프라인 평가와 A/B 결과 비교")
    parser.add_argument("--offline", type=Path, default=None, help="오프라인 평가 보고서 JSON")
    parser.add_argument(
        "--online", type=Path, default=eval_dir / "abtest_report.json", help="A/B 보고서 JSON"
    )
    parser.add_argument("--out", type=Path, default=eval_dir / REPORT_FILE)
    args = parser.parse_args()

    offline_path = args.offline or find_offline_report(
        [d / name for name in OFFLINE_FILES for d in (eval_dir, get_path("reports_dir", config))]
    )
    if offline_path is None or not offline_path.is_file():
        raise SystemExit(
            "오프라인 평가 보고서가 없다. "
            "python -m src.evaluation.offline --split test를 먼저 실행한다."
        )
    if not args.online.is_file():
        raise SystemExit(f"A/B 보고서가 없다: {args.online} (python -m src.abtest.experiment)")
    offline = json.loads(offline_path.read_text(encoding="utf-8"))
    online = json.loads(args.online.read_text(encoding="utf-8"))
    result = compare(offline, online) | {
        "offline_report": str(offline_path),
        "online_report": str(args.online),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("결과 저장: %s\n%s", args.out, format_report(result))


if __name__ == "__main__":
    main()
