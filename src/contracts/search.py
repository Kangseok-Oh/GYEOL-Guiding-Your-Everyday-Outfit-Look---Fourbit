"""검색 모듈 계약 (B → D)."""

from typing import Protocol

from PIL import Image
from pydantic import BaseModel, ConfigDict

from src.contracts.schemas import ProductId


class SearchHit(BaseModel):
    """검색 엔진의 결과 1건. 상품명·가격은 서빙(D)이 카탈로그에서 붙인다."""

    model_config = ConfigDict(frozen=True)

    product_id: ProductId
    score: float  # 클수록 유사. 코사인 유사도 권장


class SearchEngine(Protocol):
    def search(
        self,
        text: str | None,
        image: Image.Image | None,
        k: int,
    ) -> list[SearchHit]:
        """텍스트·이미지·둘 다로 검색해 점수 내림차순 최대 k개를 돌려준다.

        text와 image가 모두 None이면 ValueError를 낸다.
        search_type("text" | "image" | "hybrid")은 입력 조합으로 서빙이 정한다.
        """
        ...
