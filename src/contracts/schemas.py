"""데이터 스키마 계약 (A → 전원).

각 모델은 parquet 파일의 한 행(row)을 나타낸다. 파일 경로는 configs/config.yaml의
paths에서 읽는다. 대량 데이터는 행마다 pydantic 검증을 하지 않고, 샘플 검증과
컬럼 이름·dtype 검사에 이 모델을 쓴다.

시간은 모두 timezone-aware datetime(Asia/Seoul)이다. 시뮬레이션 시계 기준이다.
"""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

ProductId = Annotated[str, Field(pattern=r"^P\d+$", examples=["P0108775015"])]
UserId = Annotated[str, Field(pattern=r"^U\d+$", examples=["U1234"])]
SessionId = Annotated[str, Field(pattern=r"^S\d+$", examples=["S000001"])]
EventId = Annotated[str, Field(pattern=r"^E\d+$", examples=["E0000000001"])]


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Persona(StrEnum):
    TRENDSETTER = "trendsetter"
    PRAGMATIST = "pragmatist"
    VALUE_SEEKER = "value_seeker"
    BRAND_LOYAL = "brand_loyal"
    IMPULSE_BUYER = "impulse_buyer"
    CAREFUL_EXPLORER = "careful_explorer"


class EventType(StrEnum):
    IMPRESSION = "impression"
    SEARCH = "search"
    VIEW = "view"  # 클릭. CTR = view / impression
    CART = "cart"
    PURCHASE = "purchase"


class Product(_Row):
    """paths.products (data/processed/products.parquet)"""

    product_id: ProductId
    name_ko: str
    name_en: str
    desc_ko: str
    category_l1: str  # 대분류
    category_l2: str  # 중분류. 다양성 규칙(동일 카테고리 연속 금지)의 기준
    category_l3: str  # 소분류
    color: str  # 한국어 색상명
    price: Annotated[int, Field(ge=0)]  # 원(KRW)
    image_path: str  # paths.data_dir 기준 상대 경로 (예: "raw/images/010/0108775015.jpg")
    registered_at: AwareDatetime


class User(_Row):
    """paths.users (data/processed/users.parquet)"""

    user_id: UserId
    age_group: Literal["10s", "20s", "30s", "40s", "50s+"]
    gender: Literal["F", "M"]
    signup_at: AwareDatetime
    # 시뮬레이터 내부 정보. 모델 피처로 쓰면 정답 누수 → 학습·서빙 피처에서 제외 (decisions.md 미결)
    persona: Persona


class Event(_Row):
    """paths.events (data/processed/events.parquet). 분할 파일도 같은 컬럼을 쓴다."""

    event_id: EventId  # 시드 고정 재현을 위해 uuid가 아닌 순번
    user_id: UserId
    session_id: SessionId
    event_type: EventType
    product_id: ProductId | None = None  # search면 None, 나머지는 필수
    query: str | None = None  # search만
    position: Annotated[int, Field(ge=1)] | None = None  # impression만. 노출 목록 내 순위(1부터)
    timestamp: AwareDatetime

    @model_validator(mode="after")
    def _check_fields_by_type(self) -> Self:
        is_search = self.event_type is EventType.SEARCH
        if is_search != (self.product_id is None):
            raise ValueError("product_id는 search일 때만 비어 있어야 한다.")
        if is_search != (self.query is not None):
            raise ValueError("query는 search일 때만 있어야 한다.")
        if (self.event_type is EventType.IMPRESSION) != (self.position is not None):
            raise ValueError("position은 impression일 때만 있어야 한다.")
        return self


class SplitMeta(_Row):
    """paths.splits_dir/meta.json. train/valid/test.parquet(Event 컬럼)의 분할 기준."""

    seed: int
    train_end: datetime  # train: timestamp < train_end
    valid_end: datetime  # valid: train_end <= timestamp < valid_end, test: 그 이후
    n_train: int
    n_valid: int
    n_test: int


class TwoTowerSample(_Row):
    """paths.splits_dir/two_tower_{train,valid}.parquet. 양성 1 : 랜덤 음성 4."""

    user_id: UserId
    product_id: ProductId
    label: Literal[0, 1]
    timestamp: AwareDatetime  # 양성 이벤트 시각. 음성은 짝지은 양성의 시각


class RankingSample(_Row):
    """paths.splits_dir/ranking_{train,valid}.parquet. 노출(impression) 1건 = 1행."""

    user_id: UserId
    session_id: SessionId
    product_id: ProductId
    position: Annotated[int, Field(ge=1)]
    timestamp: AwareDatetime
    clicked: Literal[0, 1]  # 같은 세션에서 노출 이후 view 발생 (CTR 타깃)
    purchased: Literal[0, 1]  # 같은 세션에서 노출 이후 purchase 발생 (CVR 타깃)
