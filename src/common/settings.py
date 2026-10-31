"""실행 환경 설정 (호스트, 포트, 로그 레벨). 하이퍼파라미터·경로는 config.yaml, 실행 환경은 여기.

값 우선순위: 환경 변수 > 프로젝트 루트의 .env > 기본값.
Docker에서는 compose가 .env를 환경 변수로 넣어 주고, 로컬에서는 이 클래스가 .env를 직접 읽는다.

PYTHONHASHSEED처럼 프로세스 시작 전에 정해져야 하는 값은 여기서 읽어도 효과가 없다.
로컬에서는 `uv run --env-file .env ...`로 실행한다 (README 참고).
"""

from functools import cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from src.common.config import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    redis_host: str = "localhost"
    redis_port: int = 6379
    # redis: Redis 필수 (연결 안 되면 시작 실패) / memory: 프로세스 메모리 /
    # auto: Redis에 연결되면 redis, 아니면 memory (로컬 개발·Redis 없는 CI용)
    feature_store_backend: Literal["redis", "memory", "auto"] = "auto"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    dashboard_port: int = 8501
    log_level: str = "INFO"


@cache
def get_settings() -> Settings:
    return Settings()
