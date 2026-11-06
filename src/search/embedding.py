"""CLIP 계열 임베딩. 텍스트와 이미지를 같은 벡터 공간의 L2 정규화된 float32 벡터로 바꾼다."""

import logging
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger(__name__)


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
    """Hugging Face CLIP·SigLIP 모델 래퍼. 모델 이름은 config의 search.clip_model에서 읽는다."""

    def __init__(self, model_name: str, text_max_length: int, batch_size: int) -> None:
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = AutoModel.from_pretrained(model_name).eval().to(self._device)
        self._processor = AutoProcessor.from_pretrained(model_name)  # type: ignore[no-untyped-call]
        self._text_kwargs: dict[str, Any] = {"truncation": True, "max_length": text_max_length}
        # SigLIP은 학습 때처럼 max_length 패딩을 해야 텍스트 임베딩이 맞게 나온다
        self._text_kwargs["padding"] = "max_length" if "siglip" in model_name.lower() else True
        self._batch_size = batch_size
        self._dim = int(self.encode_texts(["a"]).shape[1])
        logger.info("임베딩 모델 로딩: %s (dim=%d, device=%s)", model_name, self._dim, self._device)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ClipEmbedder":
        search = config["search"]
        return cls(
            model_name=str(search["clip_model"]),
            text_max_length=int(search["text_max_length"]),
            batch_size=int(search["image_batch_size"]),
        )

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

    @torch.inference_mode()
    def _encode_text_batch(self, texts: list[str]) -> np.ndarray:
        inputs = self._processor(text=texts, return_tensors="pt", **self._text_kwargs)
        out = self._model.get_text_features(**inputs.to(self._device))
        return _pooled(out)

    @torch.inference_mode()
    def _encode_image_batch(self, images: list[Image.Image]) -> np.ndarray:
        rgb = [im.convert("RGB") for im in images]
        inputs = self._processor(images=rgb, return_tensors="pt")
        out = self._model.get_image_features(**inputs.to(self._device))
        return _pooled(out)


def _pooled(out: Any) -> np.ndarray:
    # transformers 버전에 따라 텐서 또는 pooler_output을 가진 출력 객체를 돌려준다
    tensor = out.pooler_output if hasattr(out, "pooler_output") else out
    return np.asarray(tensor.float().cpu().numpy(), dtype=np.float32)
