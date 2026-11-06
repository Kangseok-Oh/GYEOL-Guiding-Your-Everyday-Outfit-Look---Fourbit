"""상품을 검색용 문장으로 바꾸는 규칙. CLIP 텍스트 임베딩과 BM25가 같은 규칙을 쓴다."""

from src.contracts.schemas import Product


def product_title(p: Product) -> str:
    """CLIP 텍스트 인코더용 짧은 문장 (토큰 길이 제한 때문에 상세 설명은 뺀다)."""
    return f"{p.color} {p.name_ko} {p.category_l3} {p.category_l2}"


def product_document(p: Product) -> str:
    """BM25 문서. 상세 설명까지 포함한다."""
    return f"{product_title(p)} {p.category_l1} {p.desc_ko}"
