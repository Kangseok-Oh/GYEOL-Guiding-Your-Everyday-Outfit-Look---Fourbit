# Two-Tower (Stage 1) and popularity baseline: teammate runbook

Copy-paste guide for running Part C's candidate generator from a fresh clone.
TEST data is never needed. `models/two_tower/CURRENT` is **not** created by any step here:
which version is served is a team decision (see "Activation").

## 0. Prerequisites
- uv 0.12 (`uv --version`), the repo cloned, and these merged into your branch:
  the shared-config PR (`two_tower`, `features` sections) and the Part C PR.
- Part A data in the configured paths (`configs/config.yaml` `paths`):
  `data/processed/products.parquet`, `users.parquet`, `events.parquet`.

```bash
uv sync --locked
```

## 1. Get and place a model artifact
Artifacts are NOT in git (`models/` is ignored). Bundles: `two_tower_v1.tar.gz`,
`two_tower_v2.tar.gz`, `two_tower_v3.tar.gz` + `MANIFEST.json` (shared storage: ask the
Part C owner for the location). Check the bundle hash against `MANIFEST.json`, then:

```bash
shasum -a 256 two_tower_v2.tar.gz      # must equal MANIFEST.json versions.v2.bundle_sha256
tar -xzf two_tower_v2.tar.gz -C models/  # -> models/two_tower/v2/
```

| Version | Training objective | 명세 8장 1:4 negatives | Official VALID Recall@300 (HNSW) |
|---|---|---|---:|
| v1 | sampled softmax, Part A fixed negatives | yes | 0.0806 |
| v2 | sampled softmax, uniform 1:4 redrawn each epoch | yes | 0.1007 |
| v3 | exact full-catalog softmax | **no (needs team approval)** | 0.1576 |
| **v4** | **1:4 resampled sampled softmax + aux cell-prediction CE (weight 1), dim 32** | **yes** | **PM-warm 0.3148** (HNSW efS 2048) |

v1-v3: Nov-12/16 data, snapshot at that SplitMeta.train_end, 1,302 VALID purchasers, all
users. Reference V2 count retriever 0.1673. Details: `TWO_TOWER_V2.md`, `EVALUATION.md`.

**v4 (Nov-17 data, archive sha256 `8383ab17...a63b4a`)**: single frozen VALID evaluation,
PM-warm users (>= 5 view/cart/purchase before train_end) 873: **0.3148** [0.290, 0.341] at
HNSW efSearch 2048 (0.3035 at 512, 0.3187 exact); all 1,433 users 0.2026 (0.2333 with
cell-popularity fallback). V2X heuristic (not a Two-Tower) 0.3724 on the same users. The
0.30 target is met by the point estimate on warm users only; the CI overlaps 0.30 and the
all-user acceptance policy is undecided. See `TWO_TOWER_V2.md` "2026-11-17".

### v4 bundle
`two_tower_v4.tar.gz` (shared storage; ask the Part C owner) extracts to
`models/two_tower/v4/`. It requires the **Nov-17** `products.parquet` / `users.parquet` in
`data/processed/` (the loader rejects catalog drift). Check the bundle hash against
`MANIFEST.json` `versions.v4.bundle_sha256` before extracting.

Rebuild v4 from the frozen training run (no training, no metric evaluation, VALID/TEST
never read; CURRENT untouched):
```bash
uv run python -m src.recommendation.candidate.package_v2 --run-dir <auxD_full_e17> \
    --archive Twotower-20261117T094835Z-1-001.zip --version 4 \
    --frozen-sha256 auxD_full_e17_frozen.sha256 --valid-report <valid_result.json> \
    --report <fresh>.json
```

## 2. Verify the artifact end to end (no torch, ~1 min)
```bash
PYTHONHASHSEED=42 uv run python -m src.recommendation.candidate.verify_v2 \
    --version-dir models/two_tower/v2
```
Prints JSON and exits 0 only if: checksums and meta.json match; Part D's `ModelSet` loads
it (temporary copy + temporary CURRENT); history users get >= `candidate_n` (300) FAISS
candidates, all registered by the artifact cutoff, deterministic, p95 < 100 ms; a cold
user gets `[]` from Stage 1; the popularity strategy returns a deterministic list.

## 3. Use the generator in code
```python
from pathlib import Path
from src.contracts.model_registry import ModelDeps, ModelMeta
from src.contracts.recommendation import SessionState
from src.recommendation.candidate.loader import load

vdir = Path("models/two_tower/v2")
meta = ModelMeta.model_validate_json((vdir / "meta.json").read_text())
gen = load(
    vdir,
    meta,
    ModelDeps(config=config, products=products, users=users, feature_store=feature_store),
)
candidates = gen.generate("U123", 300, SessionState())  # [] when the user has no history
```
The loader dispatches on `artifact.json` `format_version`: 1 = old ID-only model,
2 = feature Two-Tower + FAISS HNSW (numpy + faiss only, no torch).

## 4. Cold start: two different mechanisms
- **Stage 1 (Part C):** a user with no usable view history gets `[]` from the Two-Tower
  generator (contract: `CandidateGenerator.generate`).
- **Pipeline (Part D):** users with fewer than `cold_start_min_events` (5) events get
  popular + trending items from Part D's cold-start fallback (`popular_items` /
  `trending_items`).
- **Popularity baseline strategy (Part C, `STRATEGY_POPULAR`):** the same Part D
  `popular_items` ranking for every user; with no event log at all it uses Part D's
  `stub_popular_items` order, as Part D's cold start does.

## 5. Tests (macOS: torch and faiss must run in separate processes)
```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src
PYTHONHASHSEED=42 uv run pytest -q tests/test_features_v2.py tests/test_model_v2.py \
    tests/test_popular_strategy.py tests/test_feature_updater.py \
    tests/test_candidate_evaluate.py tests/test_candidate_category.py
PYTHONHASHSEED=42 uv run pytest -q tests/test_two_tower_aux.py
PYTHONHASHSEED=42 uv run pytest -q tests/test_faiss_v2.py tests/test_package_v2.py
PYTHONHASHSEED=42 uv run pytest -q tests/test_model_loading.py
```
Never set `KMP_DUPLICATE_LIB_OK`. On Linux (CI/Docker) the full `uv run pytest` runs in
one process.

## 6. Activation (team decision only)
Serving reads `models/two_tower/CURRENT`. Only after the team approves a version:
```bash
printf 'v4\n' > models/two_tower/CURRENT   # recommended baseline; v3 needs approval (not 1:4)
```
Part D's `ModelSet` reloads on the next request; reverting CURRENT rolls back.

### Part D integration notes for v4
- Nothing in serving code changes: `loader.load` dispatches `format_version: 2` to
  `artifacts_v2.load_v2`; dim (32) comes from the weights, FAISS settings (efSearch 2048)
  from the artifact's `artifact.json`.
- Stage 1 returns [] for users without usable view history; Part D's cold-start rule
  (`n_events_total < 5`) and empty-candidate fallback serve them unchanged. Note the
  definitions differ slightly: Part D's `n_events_total` counts search too, the PM's warm
  definition (used for the 0.3148 figure) counts view/cart/purchase only (873 vs 874 users).
- Offline runner: `meta.json` `data.valid_end` is VALID's end, so `ModelSet(as_of=...)`
  accepts v4 only for `as_of >= valid_end` (the TEST-start evaluation point). Checked with
  `OfflineRunner` + `StagedRecommender`: warm users' Stage-1 trace equals v4's Top-300.
- Latency: `generate()` p95 ~6 ms (budget 100 ms); full pipeline <= 12 ms in the check.

## 7. Rebuilding (optional, owner only)
`train_v2` (torch) then `build_v2` (faiss) in separate processes, reading
`two_tower.*` from config and the seed from `get_seed()`. See `TWO_TOWER_V2.md`.
