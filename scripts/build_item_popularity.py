"""상품별 인기도(H&M 실제 거래 수)를 시뮬레이터 전용 파일로 저장한다.

    uv run python -m scripts.build_item_popularity

입력
  - paths.products (configs/config.yaml): 상품 카탈로그
  - paths.raw_dir / popularity.transactions_file (configs/simulator.yaml): H&M 거래 원본 CSV
출력
  - popularity.path (configs/simulator.yaml): product_id, article_id, n_transactions

상품과 H&M article_id는 image_path 파일 이름(예: raw/images/010/0108775015.jpg → 108775015)이나
product_id의 숫자 부분으로 잇는다. 둘 중 거래 파일에 있는 값을 쓴다.
거래가 없는 상품은 n_transactions = 0이다 (시뮬레이터가 popularity.alpha로 바닥값을 준다).

이 값은 시뮬레이터의 반응 확률에만 쓴다. products 스키마에 넣지 않으며 모델 피처가 아니다.
배치 로그를 다시 만들어야 반영된다.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

import pandas as pd

from src.common.config import PROJECT_ROOT, get_config, get_path, get_simulator_config

LOG = logging.getLogger("build_item_popularity")

# 거래 CSV는 3천만 행이 넘어 나눠 읽는다 (메모리 사용량 조절용, 결과와 무관).
CHUNK_ROWS = 5_000_000
DIGITS = re.compile(r"^\d+$")


def article_id_candidates(product_id: str, image_path: object) -> list[int]:
    """상품의 H&M article_id 후보: image_path 파일 이름, product_id 숫자 순."""
    out: list[int] = []
    if isinstance(image_path, str) and image_path:
        # Windows 경로(.\images\010\0108775015.jpg)도 파일 이름만 꺼낸다
        stem = Path(image_path.replace("\\", "/")).stem
        if DIGITS.match(stem):
            out.append(int(stem))
    digits = str(product_id).lstrip("P")
    if DIGITS.match(digits) and int(digits) not in out:
        out.append(int(digits))
    return out


def article_id_of(product_id: str, image_path: object, known: pd.Index | None = None) -> int | None:
    """후보 중 거래 파일에 있는 첫 article_id. 없으면 첫 후보, 후보가 없으면 None."""
    candidates = article_id_candidates(product_id, image_path)
    if known is not None:
        for candidate in candidates:
            if candidate in known:
                return candidate
    return candidates[0] if candidates else None


def count_transactions(path: Path) -> pd.Series:
    """article_id별 거래 행 수."""
    if not path.exists():
        raise FileNotFoundError(
            f"H&M 거래 파일이 없습니다: {path}. configs/config.yaml의 paths.raw_dir와 "
            "configs/simulator.yaml의 popularity.transactions_file을 확인하세요."
        )
    total: pd.Series | None = None
    rows = 0
    for chunk in pd.read_csv(
        path, usecols=["article_id"], dtype={"article_id": "int64"}, chunksize=CHUNK_ROWS
    ):
        counts = chunk["article_id"].value_counts()
        total = counts if total is None else total.add(counts, fill_value=0)
        rows += len(chunk)
        LOG.info("거래 %s행 읽음", f"{rows:,}")
    if total is None:
        raise ValueError(f"{path}에 거래가 없습니다.")
    return total.astype("int64")


def build_popularity(products: pd.DataFrame, counts: pd.Series) -> pd.DataFrame:
    frame = products[["product_id", "image_path"]].drop_duplicates("product_id").copy()
    frame["article_id"] = [
        article_id_of(pid, img, counts.index)
        for pid, img in zip(frame["product_id"], frame["image_path"], strict=True)
    ]
    unmapped = int(frame["article_id"].isna().sum())
    if unmapped == len(frame):
        raise ValueError(
            "상품을 H&M article_id와 하나도 잇지 못했습니다. image_path나 product_id 형식을 "
            "확인하세요."
        )
    if unmapped:
        LOG.warning("article_id를 찾지 못한 상품 %s개는 거래 0건으로 둡니다.", f"{unmapped:,}")
    article = frame["article_id"].astype("Int64")
    frame["n_transactions"] = article.map(counts).fillna(0).astype("int64")
    frame["article_id"] = article
    return frame[["product_id", "article_id", "n_transactions"]].reset_index(drop=True)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--transactions", type=Path, default=None, help="거래 CSV (기본: 설정)")
    args = parser.parse_args()

    config = get_config()
    pop_cfg = get_simulator_config().get("popularity")
    if not isinstance(pop_cfg, dict) or not pop_cfg.get("path"):
        raise ValueError("configs/simulator.yaml에 popularity.path가 필요합니다.")
    output = resolve(pop_cfg["path"])
    transactions = args.transactions or get_path("raw_dir", config) / str(
        pop_cfg["transactions_file"]
    )

    started = time.perf_counter()
    products_path = get_path("products", config)
    products = pd.read_parquet(products_path, columns=["product_id", "image_path"])
    LOG.info("상품 %s개: %s", f"{len(products):,}", products_path)

    counts = count_transactions(transactions)
    popularity = build_popularity(products, counts)

    sold = popularity["n_transactions"] > 0
    LOG.info(
        "거래가 있는 상품 %s / %s개 (%.1f%%), 상품당 거래 수 중앙값 %s, 최대 %s",
        f"{int(sold.sum()):,}",
        f"{len(popularity):,}",
        float(sold.mean()) * 100,
        f"{int(popularity['n_transactions'].median()):,}",
        f"{int(popularity['n_transactions'].max()):,}",
    )
    if not sold.any():
        raise ValueError("거래가 있는 상품이 없습니다. 상품과 거래 파일의 article_id를 확인하세요.")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    popularity.to_parquet(tmp, index=False)
    tmp.replace(output)
    LOG.info("저장 완료: %s (%.1f초)", output, time.perf_counter() - started)
    LOG.info("배치 로그를 다시 만들어야 시뮬레이터에 반영됩니다.")


if __name__ == "__main__":
    main()
