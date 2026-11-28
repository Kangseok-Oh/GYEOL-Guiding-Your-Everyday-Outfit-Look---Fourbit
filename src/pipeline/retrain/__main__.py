"""CT retrain job entry point (contract: src/contracts/model_registry.py).

    uv run --env-file .env python -m src.pipeline.retrain --request <requests>/<t>.json
    uv run --env-file .env python -m src.pipeline.retrain --pending      # every unhandled request
    # smoke tests only: fewer epochs than the CURRENT recipe (recorded in meta.json)
    uv run python -m src.pipeline.retrain --pending --epochs session_gru=1 --epochs deepfm=1

Exit codes: 0 succeeded / skipped, 1 failed, partial or a changed request file,
3 another job holds the lock.
New versions are published under models/<model>/v<N>; CURRENT is never written.
Results: models/_retrain/results/<request>.json.
"""

import argparse
import logging
import sys
from pathlib import Path

from src.common.config import get_config
from src.common.log import setup_logging
from src.pipeline.retrain.job import (
    JobBusyError,
    JobOptions,
    RequestConflictError,
    RetrainJob,
)

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CT 재학습 job: RetrainRequest → 새 모델 버전")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--request", type=Path, help="RetrainRequest JSON 파일")
    target.add_argument("--pending", action="store_true", help="결과가 없는 요청 모두 처리")
    parser.add_argument("--retry", action="store_true", help="실패한 모델을 다시 학습")
    parser.add_argument(
        "--epochs",
        action="append",
        default=[],
        help="model=N (스모크 테스트 전용, meta.json에 기록)",
    )
    parser.add_argument("--keep-work", action="store_true", help="성공해도 작업 디렉터리 보존")
    parser.add_argument("--timeout", type=float, default=None, help="단계별 제한 시간(초)")
    args = parser.parse_args(argv)
    setup_logging()
    epochs = {k: int(v) for k, _, v in (e.partition("=") for e in args.epochs)}
    options = JobOptions(
        retry=args.retry, epochs=epochs, keep_work=args.keep_work, timeout_seconds=args.timeout
    )
    job = RetrainJob(get_config(), options)
    requests = [args.request] if args.request else job.pending_requests()
    if not requests:
        logger.info("[CT Job] 처리할 재학습 요청이 없다")
        return 0
    code = 0
    for path in requests:
        try:
            result = job.run_request(path)
        except JobBusyError as error:
            logger.error("[CT Job] %s", error)
            return 3
        except RequestConflictError as error:
            logger.error("[CT Job] %s", error)
            code = 1
            continue
        if result.status in ("failed", "partial"):
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
