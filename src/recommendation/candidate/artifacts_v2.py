"""Two-Tower artifact format v2: models/two_tower/v<N>/ (no torch, no pickle).

Files (all checksummed in artifact.json; meta.json is written LAST = completion marker):
  vocab.json         fitted vocabularies, price edges, price normalization (not config)
  weights.npz        numpy tower weights (tower_np.WEIGHT_NAMES), allow_pickle=False
  item_vectors.npy   [N, dim+1] float32 FAISS rows [v ; b] in item_ids order
  item_ids.json      product_id per FAISS row (= products registered <= data cutoff)
  index.faiss        FAISS index (hnsw for serving; flat allowed for evaluation)
  artifact.json      format_version 2, dims, history_limit, FAISS settings, sha256 per file
  meta.json          contracts.model_registry.ModelMeta
Loading recomputes the item table and item vectors from deps.products with the stored
vocabulary/weights and requires an exact match, so a catalog or encoder drift fails
loudly instead of serving stale vectors. CURRENT is never written here.
"""

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

from src.contracts.model_registry import META_FILE, ModelDeps, ModelMeta, parse_version
from src.recommendation.candidate import faiss_v2
from src.recommendation.candidate.features_v2 import ItemTable, VocabV2
from src.recommendation.candidate.retrieval_v2 import FaissCandidateGenerator
from src.recommendation.candidate.settings import FaissSettings
from src.recommendation.candidate.tower_np import TowerWeights

FORMAT_VERSION = 2
ARTIFACT_FILE = "artifact.json"
FILES = ("vocab.json", "weights.npz", "item_vectors.npy", "item_ids.json", "index.faiss")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
        name = tmp.name
    os.replace(name, path)


def _check_version_dir(version_dir: Path, meta: ModelMeta) -> None:
    if (
        meta.model != "two_tower"
        or version_dir.parent.name != "two_tower"
        or version_dir.name != f"v{meta.version}"
        or parse_version(version_dir.name) != meta.version
    ):
        raise ValueError("Version directory must be two_tower/v<N> matching ModelMeta.")


def write_v2(
    version_dir: Path,
    meta: ModelMeta,
    vocab: VocabV2,
    weights: Mapping[str, NDArray[np.float32]],
    table: ItemTable,
    item_vectors: NDArray[np.float32],
    index: faiss.Index,
    faiss_settings: FaissSettings,
    history_limit: int,
    provenance: Mapping[str, Any],
) -> None:
    """Write a NEW immutable version; refuses an existing directory."""
    _check_version_dir(version_dir, meta)
    tower = TowerWeights(weights)
    expected = tower.faiss_vectors(table.fields, table.z)
    if not np.array_equal(expected, item_vectors):
        raise ValueError("item_vectors must be the tower's exact vectors for the item table.")
    if index.ntotal != len(table) or index.d != tower.dim + 1:
        raise ValueError("FAISS index does not match the item table.")
    version_dir.mkdir(parents=True, exist_ok=False)
    (version_dir / "vocab.json").write_text(
        json.dumps(vocab.to_json(), ensure_ascii=False), encoding="utf-8"
    )
    np.savez(version_dir / "weights.npz", allow_pickle=False, **dict(weights))
    np.save(version_dir / "item_vectors.npy", item_vectors, allow_pickle=False)
    (version_dir / "item_ids.json").write_text(json.dumps(table.ids), encoding="utf-8")
    faiss_v2.write_index(index, version_dir / "index.faiss")
    artifact = {
        "format_version": FORMAT_VERSION,
        "kind": "two_tower_feature_faiss",
        "dim": tower.dim,
        "n_items": len(table),
        "history_limit": history_limit,
        "index_type": faiss_v2.index_kind(index),
        "faiss": faiss_settings.__dict__,
        "sha256": {name: _sha256(version_dir / name) for name in FILES},
        "provenance": dict(provenance),
    }
    _atomic_text(version_dir / ARTIFACT_FILE, json.dumps(artifact, ensure_ascii=False, indent=2))
    _atomic_text(version_dir / META_FILE, meta.model_dump_json(indent=2))


def artifact_format(version_dir: Path) -> int:
    """format_version from artifact.json (1 = ID-only v1, 2 = this format)."""
    data = json.loads((version_dir / ARTIFACT_FILE).read_text(encoding="utf-8"))
    return int(data["format_version"])


def load_v2(version_dir: Path, meta: ModelMeta, deps: ModelDeps) -> FaissCandidateGenerator:
    """Validate a complete v2 version and build the FAISS generator (no training)."""
    _check_version_dir(version_dir, meta)
    stored = ModelMeta.model_validate_json((version_dir / META_FILE).read_text(encoding="utf-8"))
    if stored != meta:
        raise ValueError("Stored meta.json does not match supplied ModelMeta.")
    artifact = json.loads((version_dir / ARTIFACT_FILE).read_text(encoding="utf-8"))
    if artifact.get("format_version") != FORMAT_VERSION:
        raise ValueError("Not a format_version 2 artifact.")
    for name in FILES:
        if _sha256(version_dir / name) != artifact["sha256"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
    vocab = VocabV2.from_json(json.loads((version_dir / "vocab.json").read_text(encoding="utf-8")))
    with np.load(version_dir / "weights.npz", allow_pickle=False) as arrays:
        tower = TowerWeights({k: arrays[k] for k in arrays.files})
    table = ItemTable(vocab, deps.products)
    if table.ids != json.loads((version_dir / "item_ids.json").read_text(encoding="utf-8")):
        raise ValueError("Catalog drift: eligible item order differs from the artifact.")
    vectors = np.load(version_dir / "item_vectors.npy", allow_pickle=False)
    if not np.array_equal(tower.faiss_vectors(table.fields, table.z), vectors):
        raise ValueError("Encoder/weights drift: recomputed item vectors differ.")
    index = faiss_v2.read_index(version_dir / "index.faiss")
    if faiss_v2.index_kind(index) != artifact["index_type"] or index.ntotal != len(table):
        raise ValueError("FAISS index does not match artifact.json.")
    settings = FaissSettings(**artifact["faiss"])
    faiss_v2.configure(index, settings)
    return FaissCandidateGenerator(
        tower, table, vectors, index, deps.feature_store,
        {u.user_id: u for u in deps.users},
        history_limit=int(artifact["history_limit"]), search_k=settings.search_k,
    )  # fmt: skip
