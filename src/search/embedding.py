"""CLIP 계열 임베딩. 텍스트와 이미지를 같은 벡터 공간의 L2 정규화된 float32 벡터로 바꾼다."""

import logging
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, cast

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger(__name__)

CpuPrecision = Literal["float32", "bfloat16", "auto"]
CPU_PRECISIONS: tuple[str, ...] = ("float32", "bfloat16", "auto")
# auto: bfloat16이 이만큼 이상 빨라야 쓴다 (bfloat16 연산을 지원하지 않는 CPU에서는 오히려 느리다)
AUTO_MIN_SPEEDUP = 1.15
AUTO_TRIALS = 3


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """(len(texts), dim) float32, 행마다 L2 정규화."""
        ...

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """(len(images), dim) float32, 행마다 L2 정규화."""
        ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    normalized: np.ndarray = (x / np.maximum(norms, 1e-12)).astype(np.float32)
    return normalized


class ClipEmbedder:
    """Hugging Face CLIP·SigLIP 모델 래퍼. 모델 이름은 config의 search.clip_model에서 읽는다.

    cpu_precision (search.cpu_precision): CPU에서 모델 연산을 bfloat16으로 할지 정한다.
    bfloat16을 지원하는 CPU(AVX512-BF16, AMX)에서는 이미지 인코딩이 약 1.5배 빨라지고, 결과 벡터는
    float32와 코사인 유사도 0.999 이상으로 같다. 지원하지 않는 CPU에서는 느려질 수 있어 auto는
    시작할 때 두 방식을 재서 빠른 쪽을 고른다. GPU에서는 쓰지 않는다 (float32).
    """

    def __init__(
        self,
        model_name: str,
        text_max_length: int,
        batch_size: int,
        cpu_precision: CpuPrecision = "float32",
    ) -> None:
        if cpu_precision not in CPU_PRECISIONS:
            raise ValueError(
                f"search.cpu_precision은 {CPU_PRECISIONS} 중 하나여야 한다: {cpu_precision}"
            )
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._bf16 = False
        self._model = AutoModel.from_pretrained(model_name).eval().to(self._device)
        self._processor = AutoProcessor.from_pretrained(model_name)  # type: ignore[no-untyped-call]
        self._text_kwargs: dict[str, Any] = {"truncation": True, "max_length": text_max_length}
        # SigLIP은 학습 때처럼 max_length 패딩을 해야 텍스트 임베딩이 맞게 나온다
        self._text_kwargs["padding"] = "max_length" if "siglip" in model_name.lower() else True
        self._batch_size = batch_size
        self._dim = int(self.encode_texts(["a"]).shape[1])
        if self._device == "cpu" and cpu_precision != "float32":
            self._bf16 = cpu_precision == "bfloat16" or self._bf16_is_faster()
        logger.info(
            "임베딩 모델 로딩: %s (dim=%d, device=%s, 연산 %s)",
            model_name,
            self._dim,
            self._device,
            "bfloat16" if self._bf16 else "float32",
        )

    @classmethod
    def from_config(
        cls, config: dict[str, Any], cpu_precision: CpuPrecision | None = None
    ) -> "ClipEmbedder":
        """cpu_precision을 주면 config 값 대신 쓴다 (인덱스 빌드는 float32로 고정)."""
        search = config["search"]
        precision = cpu_precision or cast(CpuPrecision, str(search.get("cpu_precision", "float32")))
        return cls(
            model_name=str(search["clip_model"]),
            text_max_length=int(search["text_max_length"]),
            batch_size=int(search["image_batch_size"]),
            cpu_precision=precision,
        )

    @property
    def uses_bfloat16(self) -> bool:
        return self._bf16

    def _bf16_is_faster(self) -> bool:
        """검색 한 건과 같은 크기(이미지 1장)로 float32와 bfloat16을 재서 비교한다."""
        probe = [Image.new("RGB", (256, 256), (128, 128, 128))]

        def median_ms(bf16: bool) -> float:
            self._bf16 = bf16
            self.encode_images(probe)  # warm-up
            return _median_ms(lambda: self.encode_images(probe), AUTO_TRIALS)

        fp32_ms, bf16_ms = median_ms(False), median_ms(True)
        self._bf16 = False
        logger.info("CPU 연산 비교 (이미지 1장): float32 %.0fms, bfloat16 %.0fms", fp32_ms, bf16_ms)
        return fp32_ms >= bf16_ms * AUTO_MIN_SPEEDUP

    @property
    def dim(self) -> int:
        return self._dim

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_batches(list(texts), self._encode_text_batch)

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return self._encode_batches(list(images), self._encode_image_batch)

    def _encode_batches(self, items: list[Any], fn: Any) -> np.ndarray:
        if not items:
            raise ValueError("인코딩할 입력이 비어 있다.")
        parts = [
            fn(items[i : i + self._batch_size]) for i in range(0, len(items), self._batch_size)
        ]
        return l2_normalize(np.concatenate(parts))

    def _autocast(self) -> torch.autocast:
        return torch.autocast("cpu", dtype=torch.bfloat16, enabled=self._bf16)

    @torch.inference_mode()
    def _encode_text_batch(self, texts: list[str]) -> np.ndarray:
        inputs = self._processor(text=texts, return_tensors="pt", **self._text_kwargs)
        with self._autocast():
            out = self._model.get_text_features(**inputs.to(self._device))
        return _pooled(out)

    @torch.inference_mode()
    def _encode_image_batch(self, images: list[Image.Image]) -> np.ndarray:
        rgb = [im.convert("RGB") for im in images]
        inputs = self._processor(images=rgb, return_tensors="pt")
        with self._autocast():
            out = self._model.get_image_features(**inputs.to(self._device))
        return _pooled(out)


def _median_ms(fn: Callable[[], object], trials: int) -> float:
    samples = []
    for _ in range(trials):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _pooled(out: Any) -> np.ndarray:
    # transformers 버전에 따라 텐서 또는 pooler_output을 가진 출력 객체를 돌려준다
    tensor = out.pooler_output if hasattr(out, "pooler_output") else out
    return np.asarray(tensor.float().cpu().numpy(), dtype=np.float32)
