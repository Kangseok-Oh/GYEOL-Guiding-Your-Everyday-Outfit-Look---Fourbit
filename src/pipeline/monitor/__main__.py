"""CT 모니터 실행.

    uv run --env-file .env python -m src.pipeline.monitor                 # 한 번 확인
    uv run --env-file .env python -m src.pipeline.monitor --every 600     # 600초마다 확인
    uv run --env-file .env python -m src.pipeline.monitor --metric hitrate_at_50=0.18

--metric을 주지 않으면 실시간 로그(paths.live_events)로 HitRate·CTR를 계산한다
(src/pipeline/monitor/online_metrics.py). --metric은 그 값을 덮어쓰는 수동 확인용이다.
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from src.common.config import get_config
from src.common.log import setup_logging
from src.pipeline.monitor.trigger import RetrainTrigger, parse_metrics

logger = logging.getLogger(__name__)

KST = ZoneInfo("Asia/Seoul")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CT 모니터: 성능 저하·신규 로그 확인 후 재학습 요청"
    )
    parser.add_argument("--every", type=float, help="반복 간격(초). 생략하면 한 번만 확인")
    parser.add_argument(
        "--metric", action="append", default=[],
        help="지표 이름=값 (여러 번 가능). 주면 실시간 로그 계산 대신 이 값을 쓴다",
    )  # fmt: skip
    args = parser.parse_args(argv)
    setup_logging()

    trigger = RetrainTrigger.from_config(get_config())
    manual = parse_metrics(args.metric)
    while True:
        if args.every is None:
            metrics = manual or trigger.measure_metrics().metrics
            trigger.check(trigger.log_now(datetime.now(KST)), metrics)  # 로그 시계 (trigger.py)
            return 0
        try:
            metrics = manual or trigger.measure_metrics().metrics
            trigger.check(trigger.log_now(datetime.now(KST)), metrics)
        except Exception:
            # 반복 실행(compose monitor 서비스)은 한 번의 실패로 멈추지 않는다
            logger.exception("[CT Monitor] 확인 실패. %s초 뒤 다시 확인한다", args.every)
        time.sleep(args.every)


if __name__ == "__main__":
    sys.exit(main())
