"""B 쿼리 인코딩 연산 정밀도(search.cpu_precision) 테스트. 실제 모델을 불러오지 않는다."""

from typing import Any

import numpy as np
import pytest
import torch

from src.search import embedding as embedding_module
from src.search.embedding import AUTO_MIN_SPEEDUP, ClipEmbedder


def _bare(bf16: bool = False) -> ClipEmbedder:
    """모델 없이 판단 로직만 쓰는 인스턴스."""
    emb = ClipEmbedder.__new__(ClipEmbedder)
    emb._bf16 = bf16
    emb.encode_images = lambda images: np.zeros((len(images), 4), dtype=np.float32)  # type: ignore[method-assign]
    return emb


def test_rejects_unknown_precision() -> None:
    with pytest.raises(ValueError, match="cpu_precision"):
        ClipEmbedder("any-model", 64, 32, cpu_precision="float16")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("fp32_ms", "bf16_ms", "expected"),
    [(200.0, 120.0, True), (200.0, 190.0, False), (100.0, 160.0, False)],
)
def test_auto_uses_bfloat16_only_when_clearly_faster(
    monkeypatch: pytest.MonkeyPatch, fp32_ms: float, bf16_ms: float, expected: bool
) -> None:
    emb = _bare()

    def fake_median(fn: Any, trials: int) -> float:
        return bf16_ms if emb._bf16 else fp32_ms

    monkeypatch.setattr(embedding_module, "_median_ms", fake_median)
    assert emb._bf16_is_faster() is expected
    assert emb._bf16 is False  # 비교가 끝나면 상태를 되돌린다
    assert (fp32_ms >= bf16_ms * AUTO_MIN_SPEEDUP) is expected


def test_autocast_follows_choice() -> None:
    assert _bare(bf16=True)._autocast()._enabled is True  # type: ignore[attr-defined]
    assert _bare(bf16=False)._autocast()._enabled is False  # type: ignore[attr-defined]
    assert isinstance(_bare()._autocast(), torch.autocast)


def test_from_config_override_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_init(
        self: ClipEmbedder,
        model_name: str,
        text_max_length: int,
        batch_size: int,
        cpu_precision: str = "float32",
    ) -> None:
        seen["precision"] = cpu_precision

    monkeypatch.setattr(ClipEmbedder, "__init__", fake_init)
    cfg = {
        "search": {
            "clip_model": "m",
            "text_max_length": 64,
            "image_batch_size": 32,
            "cpu_precision": "auto",
        }
    }
    ClipEmbedder.from_config(cfg)
    assert seen["precision"] == "auto"
    ClipEmbedder.from_config(cfg, cpu_precision="float32")
    assert seen["precision"] == "float32"
    ClipEmbedder.from_config(
        {"search": {k: v for k, v in cfg["search"].items() if k != "cpu_precision"}}
    )
    assert seen["precision"] == "float32"  # 설정이 없으면 float32
