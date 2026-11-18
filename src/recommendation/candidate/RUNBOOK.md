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
| **v4** | **1:4 resampled sampled softmax + aux cell-prediction CE (weight 1), dim 32** | **yes** | **PM-warm 0.3035** (efS 512; previous Two-Tower 0.2486) |

v1-v3: Nov-12/16 data, snapshot at that SplitMeta.train_end, 1,302 VALID purchasers, all
users. Reference V2 count retriever 0.1673. Details: `TWO_TOWER_V2.md`, `EVALUATION.md`.

**v4 (Nov-17 data, archive sha256 `8383ab17f5a7242e9066edb6af6acc324b50e1b3dd0a405320382d47f4a63b4a`)**:
single frozen VALID evaluation, PM-warm users (>= 5 view/cart/purchase before train_end, 873):
**0.3035** [0.279, 0.329] at HNSW efSearch 512 (previous Two-Tower 0.2486 at 512; the v4
artifact and serving use 512), experimental only: 0.3148 at 2048, 0.3187 exact; all 1,433 users 0.1958 (512). **0.30 holds on VALID PM-warm only** (point
estimate; CI lower bound below 0.30); not shown on TEST or all users. V2X heuristic (not a
Two-Tower) 0.3724 on the same users. See `TWO_TOWER_V2.md` "2026-11-17".

### v4 bundle (shared Drive)
Files in the Part C shared Drive folder (ask the Part C owner for the link):
`two_tower_v4_ef512.tar.gz` and `MANIFEST_v4_ef512.json` (entry `versions.v4`). Do not use
the older `two_tower_v4.tar.gz` (efSearch 2048, experimental comparison only). Then:

```bash
sha256sum two_tower_v4_ef512.tar.gz   # macOS: shasum -a 256
# must print d82c9510b5504cdd51899a0a70d3903e8b4cc19735d1b0a48df4c1d7f2edf7cb
tar -xzf two_tower_v4_ef512.tar.gz -C models/   # -> models/two_tower/v4/ (7 files, CURRENT untouched)
(cd models/two_tower/v4 && sha256sum -c -) <<'EOF'
e314f2cd46c2b7d6572d2d112b0bb741e07735cecd71ec41a8520a0db25c5bc9  artifact.json
1822be433024e544332b9d03f26a8247f2dbe8c4723e94fc33e49731eb18310f  index.faiss
ad5582159e74fa85837995f6beabee9beb41e525c4b40212aae92b52dbe75211  item_ids.json
e90aaa625086575f7be913fb9daf2fc5b6a2bb1026594d4279b92281bc8f062c  item_vectors.npy
6b21294593a7827fe9071abb3ef2f6295e32ddbb25e714439a836d54c2995c22  meta.json
d45a752d2ec438ee22df541fe82ee54f0f27b76500b40a9e532cd88dabee504b  vocab.json
2f4c61d5e64b2a8ddd77d909e56180504c5e9520de2ef12e945687617d16929c  weights.npz
EOF
```
Identify it by `meta.json` `version: 4`, `params.run_dir: auxD_full_e17`, `params.epochs: 17`,
`params.train.embedding_dim: 32`, `params.aux_cell_weight: 1.0`, `params.archive_sha256:
8383ab17...`; `artifact.json` `faiss.hnsw_ef_search: 512`. The packaged artifact reproduces
VALID PM-warm Recall@300 0.3035 exactly (`TWO_TOWER_V2.md` 7). v4 needs the **Nov-17**
`products.parquet` / `users.parquet` in `data/processed/` (the loader rejects catalog drift).

### Reproduce v4 from source (owner / reviewer; VALID and TEST never read)
Needs the Part A archive `Twotower-20261117T094835Z-1-001.zip` (sha256 above).
```bash
# 1. train (torch, ~12 min CPU): fixed 17 epochs on full TRAIN, the inner-selected count
uv run python -m src.recommendation.candidate.train_v2_holdout full <archive.zip> runs/v4_repro \
    --epochs 17 --dim 32 --aux-weight 1.0
sha256sum runs/v4_repro/weights.npz   # frozen: 2f4c61d5e64b2a8ddd77d909e56180504c5e9520de2ef12e945687617d16929c
# 2. package (faiss, separate process): writes models/two_tower/v<N>, never overwrites
uv run python -m src.recommendation.candidate.package_v2 --run-dir runs/v4_repro \
    --archive <archive.zip> --version <unused N> --report runs/v4_pkg.json   # config efSearch 512
```
The epoch count 17 comes from `train_v2_holdout inner <archive> <dir> --dim 32 --aux-weight 1.0`
(TRAIN-only holdout, `TWO_TOWER_V2.md` 3). Never package into an existing version directory;
compare the new `index.faiss` / `item_vectors.npy` hashes with the list above instead.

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
printf 'v4\n' > models/two_tower/CURRENT   # example only; v3 needs approval (not 1:4)
```
Part D's `ModelSet` reloads on the next request; reverting CURRENT rolls back.

### Part D integration notes for v4
- Nothing in serving code changes: `loader.load` dispatches `format_version: 2` to
  `artifacts_v2.load_v2`; dim (32) comes from the weights, FAISS settings (efSearch 512)
  from the artifact's `artifact.json`, not from `configs/config.yaml`.
- Stage 1 returns [] for users without usable view history; Part D's cold-start rule
  (`n_events_total < 5`) and empty-candidate fallback serve them unchanged. Note the
  definitions differ slightly: Part D's `n_events_total` counts search too, the PM's warm
  definition (used for the 0.3035 / 0.3148 figures) counts view/cart/purchase only
  (873 vs 874 users).
- Offline runner: `meta.json` `data.valid_end` is VALID's end, so `ModelSet(as_of=...)`
  accepts v4 only for `as_of >= valid_end` (the TEST-start evaluation point). Checked with
  `OfflineRunner` + `StagedRecommender`: warm users' Stage-1 trace equals v4's Top-300.
- Latency: `generate()` p95 ~6 ms (budget 100 ms); full pipeline <= 12 ms in the check.

## 7. Rebuilding (optional, owner only)
v1-v3: `train_v2` (torch) then `build_v2` (faiss) in separate processes, reading
`two_tower.*` from config and the seed from `get_seed()`. v4: `train_v2_holdout` then
`package_v2` (section 1 "Reproduce v4"). See `TWO_TOWER_V2.md`.
