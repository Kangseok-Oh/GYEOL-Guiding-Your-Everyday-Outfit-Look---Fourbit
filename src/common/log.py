"""로깅 설정. print 대신 logging을 쓴다 (AGENTS.md 5장)."""

import logging
import os

_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def setup_logging(level: str | None = None) -> None:
    """루트 로거를 설정한다. 레벨 우선순위: 인자 > LOG_LEVEL 환경 변수 > INFO."""
    resolved = (level or os.environ.get("LOG_LEVEL") or "INFO").upper()
    logging.basicConfig(level=resolved, format=_FORMAT, force=True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
