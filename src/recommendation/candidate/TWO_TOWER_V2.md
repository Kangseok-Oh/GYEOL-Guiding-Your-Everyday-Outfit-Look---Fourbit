# Two-Tower v2 (spec-compliant) and official VALID comparison (Part C)

Status (2026-11-16): implemented, trained once, FAISS artifact built, official VALID
Recall@300 measured with Part A's `src/evaluation/metrics.py` (PR #60). **Not activated:
`models/two_tower/CURRENT` does not exist; activation needs explicit team approval.**
TEST was never read.

## 2026-11-17: neural baseline v4 = v2 + auxiliary cell-prediction loss (Nov-17 data)

Status: trained once on full TRAIN, evaluated on VALID exactly once, packaged as
`models/two_tower/v4` (format_version 2, gitignored). **Not activated** (CURRENT untouched).
TEST never read. The sections below this one describe the earlier Nov-12/16 data and runs.

### 1. Why the 1:4 objective alone underperformed (TRAIN-only holdout diagnosis)
Holdout = TRAIN events from the 8/9 time quantile (2019-09-27) to `train_end`.
- The objective was saturated: the positive outscored its 4 uniform random negatives 94% of
  the time (mean margin +5.0), yet its median full-catalog rank was 1,230 (hit@300 26%).
- Uniform negatives share the positive's (l1, l3) cell only 0.8% of the time (a viewed cell
  3.6%), so the loss gave almost no gradient for ranking the user's own cells above
  neighbouring ones.
- Result: only 47% of the Top-300 fell in the user's viewed cells (V2 heuristic 94%;
  71% of actual purchases are in viewed cells), spread over ~20 cells. A 5-item single-cell
  history put only 21% of its Top-300 in that cell (achievable 57%).
- Ruled out: history encoding (masking/pooling correct; history dominates the user vector,
  cosine 0.95), profile domination, training on history-only examples (no gain), and FAISS
  for the old model (larger efSearch did not change its recall).

### 2. The auxiliary cell-prediction loss
`loss = sampled_softmax_1to4 + aux_cell_weight * CE(softmax_c(u . E_cell[c] + b_cell[c]), cell(positive))`
- `u` is the unchanged User Tower output; `E_cell`, `b_cell` are the Item Tower's own (l1, l3)
  cell embedding and bias (`item_emb[2]`, `item_bias[2]`); softmax over all known cells
  (344 on the Nov-17 catalog; UNKNOWN row excluded). Code: `TwoTowerV2.cell_logits`,
  `model_v2.aux_cell_loss`, `train_v2.aux_term`; weight `two_tower.train.aux_cell_weight`.
- It teaches the user vector to point at the purchased cell against every cell, in exactly
  the geometry FAISS retrieves with.

### 3. Changed vs preserved
| Changed (v4 run) | Preserved |
|---|---|
| + additional training term, weight 1.0 | primary loss: sampled softmax, 1 positive + 4 uniform random negatives redrawn each epoch (명세 8장) |
| embedding dim 16 -> 32 (run override `--dim 32`) | all inputs: last 20 views + age, gender; l1, l2, cell, colour, price bucket, z-price |
| epoch selection on a TRAIN-only holdout (`train_v2_holdout.py`), not on VALID | no new parameters; same weight names, artifact format 2, loader, FAISS HNSW, offline item vectors |
| (none: packaged with the config efSearch 512, stored in its `artifact.json`) | seed `get_seed()` = 42, lr, batch, weight decay, history 20; no persona / hidden popularity |

`configs/config.yaml` is **not** changed by this work: the shared defaults stay
`embedding_dim: 16`, `hnsw_ef_search: 512`, no `aux_cell_weight` (= 0, previous behaviour).
The v4 training values are explicit, recorded run overrides (`train_v2_holdout --dim
--aux-weight`). Making them the defaults is a separate shared-config proposal. efSearch is
**512 for the v4 artifact and serving** (= config); 2048 is an experimental comparison only.

Selection (TRAIN holdout only, PM-warm Recall@300, exact search; predeclared grid in
`PROTOCOL_aux.md`): baseline 0.2573; weight 0.25/dim 16 0.3189; 1/16 0.3007; 4/16 0.3109;
**1/32 0.3190 (selected)**; paired gain vs baseline +0.062 [0.037, 0.086]; viewed-cell share
0.45 -> 0.67. efSearch on the holdout: 512 0.292, 1024 0.300, 2048 0.308 (p95 11 ms),
exact 0.319. Then full-TRAIN retrain for 17 epochs (the inner-selected count; "epoch 0" in
the log is the untrained evaluation); hashes frozen before the single VALID run.

### 4-6. Frozen VALID result (single evaluation; experiment evidence, not re-run here)
Snapshot at `train_end` (2019-10-10 23:15:14 KST): history = TRAIN events only, relevant =
VALID purchases up to `valid_end`, 94,701 eligible items (registered by `train_end`), k = 300,
scored only with `src/evaluation/metrics.py` (`recall_at_k`, `coverage`). TEST never read.
Cohorts (event counts strictly before `train_end`):
- **PM-warm** = >= 5 view/cart/purchase events (search and impressions excluded): 873 of
  1,433 VALID purchasers. **PM-cold** = the other 560 (487 of them have no usable view
  history, so Stage 1 returns [] by contract and Part D's cold-start path serves them).
- Part D's routing (`n_events_total >= 5`, counts search too): 874 users, 0.3032 at 512.

**Primary result = HNSW efSearch 512**: the shared config value, the setting of the packaged
v4 artifact and serving, and the setting the previous Two-Tower (v2 retrained on Nov-17
data, `v2_full_e22`) was evaluated with.
`PROTOCOL_aux.md` had declared efSearch 2048 the primary number before VALID; both are
reported from the same single VALID pass, nothing was selected on VALID.

| Recall@300 (VALID) | Two-Tower v4 | previous Two-Tower | V2X heuristic |
|---|---:|---:|---:|
| **PM-warm 873, HNSW efSearch 512 (primary, apples to apples)** | **0.3035** [0.279, 0.329] | **0.2486** [0.226, 0.272] | 0.3724 |
| PM-warm 873, HNSW efSearch 2048 (experimental comparison only) | 0.3148 [0.290, 0.341] | not run | |
| PM-warm 873, exact (FlatIP) | 0.3187 [0.293, 0.345] | 0.2648 [0.241, 0.290] | |
| PM-cold 560, efSearch 512, generator only | 0.0280 | 0.0254 | |
| All 1,433, efSearch 512, generator only | 0.1958 | 0.1614 | 0.2415 |
| All 1,433, efSearch 512, + cell-popularity fallback | 0.2266 | 0.1921 | 0.2723 |
| All 1,433, efSearch 2048 (experimental), generator only | 0.2026 | | |

- Paired vs the previous Two-Tower (same 873 users, exact): +0.054 [0.032, 0.076]
  (`auxD_vs_v2_paired_VALID_exact.json`). A paired delta at efSearch 512 was not saved;
  it is not recomputed here (no second VALID pass).
- vs V2X (view-history heuristic, not a Two-Tower): -0.069 at 512, -0.058 at 2048.
- **0.30 is reached on VALID PM-warm users only**, by the point estimate; at efSearch 512
  the 95% bootstrap CI lower bound (0.279) is below 0.30 (2048: 0.290). It is **not shown
  on TEST** (never read) and **not on all users** (0.1958 at 512). Which population the
  0.30 target applies to is a team / Part A decision.
- p95 `generate()` 1.4 ms at efSearch 512, 5.8 ms at 2048; HNSW vs exact Top-300 overlap
  0.851 (512) / 0.904 (2048); candidate coverage 0.44.

### 7. Configuration and artifact requirements
- Shared config: unchanged (see 3). Serving does not need it for v4: dim comes from the
  weights and FAISS settings from the artifact's `artifact.json`, so v1-v3 and v4 coexist.
- **v4 artifact and serving use efSearch 512** (`artifact.json`; serving reads it from there).
  Artifact `models/two_tower/v4` (bundle `two_tower_v4_ef512.tar.gz`, RUNBOOK 1): packaged
  by `package_v2` with the config faiss settings from the frozen run `auxD_full_e17`
  (training weights unchanged, no retraining). Its `index.faiss` (sha256 `1822be43...310f`),
  item vectors and item ids are byte-identical to the efSearch-512 index evaluated on VALID.
  Needs the Nov-17 `products.parquet` (the loader rejects catalog drift) and `users.parquet`.
- Verified after packaging: the packaged v4 loaded through `loader.load` reproduces VALID
  PM-warm (873) Recall@300 = 0.3035230635695564, exactly the frozen value (all 1,433 users
  0.1958; 0 exact fallbacks; TEST not read). Experiment record
  `runs/v4_ef512_packaged_VALID_verify.json` (verification only, nothing selected).
- Superseded: an earlier packaging of the same weights at efSearch 2048 (`two_tower_v4.tar.gz`,
  sha256 `a0433762...ec27`, its `meta.json` also recorded `aux_cell_weight: null`). It is
  kept as an experimental comparison only and must not be served.
- `meta.json` `data.valid_end` = VALID end, so Part D's offline runner loads it only with
  `as_of >= valid_end` (decisions.md "오프라인 러너 시점 고정").

### 8. Reproducibility (TRAIN only; no metric computed, VALID/TEST never read)
- `train_v2_holdout full <archive> <dir> --epochs 17 --dim 32 --aux-weight 1.0` (this repo,
  Windows CPU, 737 s) reproduced the frozen run bit for bit: `weights.npz`
  `2f4c61d5e64b2a8ddd77d909e56180504c5e9520de2ef12e945687617d16929c`, `checkpoint.pt`
  `b752fff70eeb7dfc218b0cbe1410b7ad7e273227db2959377713b14afefdc8c7`, `vocab.json`
  `f716023450568c1e6b03175942998bbdac1d1f63fd1a7bcf73eba06b216061c3`, identical per-epoch
  losses. Determinism relies on `set_seed(..., deterministic_torch=True)` and 2 torch threads;
  another CPU/OS may differ in the last bits.
- `package_v2` (config efSearch 512) on the frozen run gives the v4 bundle's `index.faiss`
  = VALID's `index_hnsw_ef512.faiss` byte for byte; HNSW construction is deterministic
  (the experimental `--hnsw-ef-search 2048` packaging of the retrained run likewise matched
  the VALID ef2048 index).

### 9. Integration checks (no metrics; separate from the VALID evidence)
- Unit/integration tests: `tests/test_two_tower_aux.py` (aux term, trainer overrides),
  `tests/test_package_v2.py`, plus the existing Two-Tower, FAISS, loader, ModelSet,
  cold-start and empty-candidate suites.
- `package_v2` round trip on v4 (TRAIN-only FeatureStore): ModelSet loads v4; ModelSet and
  direct Top-300 identical and deterministic; 300 candidates for history users, all
  registered by `train_end`; [] without history; p95 6.3 ms; 0 exact fallbacks.
- Part D pipeline (`OfflineRunner` -> `StagedRecommender`, temporary config/models dir,
  TRAIN events only): warm users' Stage-1 trace = v4 Top-300 exactly, 50 items returned;
  users with 1-4 and 0 events routed to cold start (popular / trending / new_item).

## What the specification asks (명세 4.3 Stage 1, 8장) and what is implemented
| Requirement | Implementation |
|---|---|
| User Tower: recent behaviour sequence + profile | last 20 `recent_views` (HistoryFeatureUpdater) + age_group, gender (`ModelDeps.users`); persona excluded |
| Item Tower: category + attributes + price | category_l1, category_l2, (l1, l3) cell, color, price bucket, standardized log price |
| Item embeddings precomputed offline in FAISS | `[v ; b]` for every product registered <= train_end, `IndexHNSWFlat` (inner product); `IndexFlatIP` as exact oracle |
| >= 300 candidates within 100 ms | FAISS `search_k` 600 >= 300; p95 0.79 ms (HNSW), 0.68 ms (exact) on 100 calls after 10 warm-up |
| Two-Tower negatives: random 1:4 | Part A `two_tower_train` (1 positive : 4 uniform random negatives); loss = sampled softmax over each example's 5 candidates. NOT exact full-catalog softmax |
| Hyperparameters in config, seed 42 | `two_tower.*` (shared-config PR `c/two-tower-config`), seed via `get_seed()` |

Code: `features_v2.py`, `tower_np.py`, `model_v2.py`, `train_v2.py` (torch only),
`faiss_v2.py`, `retrieval_v2.py`, `artifacts_v2.py`, `build_v2.py`, `loader.py`
(faiss/numpy only; never imports torch - avoids the macOS torch/faiss OpenMP conflict).

## Training (TRAIN optimization, VALID selection)
- One cutoff per example = purchase session start: history strictly before it; the
  positive and every negative registered at or before `min(session start, train_end)`.
- TRAIN: 22,204 groups -> 22,203 examples (1 positive not eligible), 88,810 negatives
  kept (2 dropped as not yet registered at the cutoff), 11,187 with empty history.
- VALID: 2,757 groups -> 2,745 examples (1 session began before the window, 11 positives
  outside the frozen catalog), 10,950 negatives kept (30 dropped), 666 empty history.
- Settings: dim 16, Adam lr 0.01, weight decay 1e-5, batch 1,024, max 50 epochs,
  patience 2, 2 threads, seed 42. Best epoch 18 (patience stop). Parameters 14,755.
- VALID full-catalog NLL (exact, diagnostic): **10.4569** (sampled loss 1.0008). Reference
  on the same construction: exact-softmax feature model 9.8886, cell popularity 10.9085.
- numpy (serving) vs torch (training): item vectors identical, user vectors within 2.4e-7.

## FAISS artifact `models/two_tower/v1/` (format_version 2, gitignored)
| File | SHA-256 |
|---|---|
| artifact.json | `098fe26cc0f5f09decf2e1e23070a8bcab586ee9185ed207cae9f53a11b88e41` |
| index.faiss (HNSW M 32, efC 200, efS 512) | `f1e484e890c8f180c74d217dfef4993e66397454f4610aef66c909bdd6bceac9` |
| item_ids.json (94,739 rows) | `5532d305ad61d4d3c113cc84a1e6ae17ff989d1cf3a01c397c5eb5980ccfa6ef` |
| item_vectors.npy | `bd579865073b7942f5dd13c80a6d4880f39537f94f2bc5abb88c8055da029ab5` |
| meta.json | `8d7a53ed3f19c0c6e165df36ce0b35760bd1fa7b640b804e5c3bb479867fdcae` |
| vocab.json | `e55926da0478b1ccf7f285f3c2c0fe69296b60b069bde3a0646a9fcf8b3dfa3f` |
| weights.npz | `208b9d5069adfca1e67bd1ddf5a2abdea7ee3f237b601be6f4cc41c75cf04763` |

Built from training run `models/_pilots/20261116_two_tower_v2/`. `meta.json` records
git commit `a7c9e0e`; the builder ran from that tree plus the then-uncommitted Part C code
later committed unchanged as `3d335dd`..`80fe460`. Reloaded through `loader.load` and Part
D's `ModelSet` (temporary CURRENT in a temp dir): identical Top-300.

HNSW vs exact (ANN agreement, NOT Recall@300; 908 users with history, k=300): mean overlap
**0.825**, minimum 0.23, identical lists 0, exact fallbacks 0. Many items share identical
feature vectors, which hurts HNSW graph search; efSearch was not tuned.

## Official VALID Recall@300 (snapshot; see EVALUATION.md)
as_of = train_end, 1,302 VALID purchasers, relevant = their VALID purchases, eligible =
94,739 products registered <= train_end, k = 300, metrics from `src/evaluation/metrics.py`.
11 purchases (2 users) are of later-registered products and count as misses.

| Method | Recall@300 (all 1,302) | reachable-only | purchase-history 701 | activity-only 209 | cold 392 | empty lists | coverage | tie-salt mean [min, max] | + fallback | fallback share | rolling |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| random | **0.0022** | 0.0022 | 0.0012 | 0.0048 | 0.0026 | 0 | 0.9787 | 0.0032 [0.0013, 0.0052] | n/a | n/a | 0.0026 |
| global_popularity | **0.0504** | 0.0505 | 0.0507 | 0.0630 | 0.0430 | 0 | 0.0047 | 0.0470 [0.0441, 0.0523] | n/a | n/a | 0.0493 |
| cell_popularity | **0.0686** | 0.0687 | 0.0725 | 0.0873 | 0.0517 | 0 | 0.0032 | 0.0686 [0.0671, 0.0696] | n/a | n/a | 0.0673 |
| v1_purchase_history | **0.1067** | 0.1068 | 0.1981 | 0.0000 | 0.0000 | 601 | 0.6568 | 0.1081 [0.1032, 0.1136] | 0.1362 | 0.4616 | 0.1000 |
| v2_view_history | **0.1673** | 0.1675 | 0.2515 | 0.1985 | 0.0000 | 394 | 0.5795 | 0.1663 [0.1618, 0.1689] | 0.1828 | 0.3026 | 0.1867 |
| v3_conversion | **0.0562** | 0.0563 | 0.1043 | 0.0000 | 0.0000 | 416 | 0.6704 | 0.0579 [0.0533, 0.0630] | 0.0717 | 0.3195 | 0.0528 |
| id_two_tower | **0.0027** | 0.0027 | 0.0050 | 0.0000 | 0.0000 | 601 | 0.2966 | n/a (no ties) | 0.0323 | 0.4616 | 0.0024 |
| feature_two_tower_e23 | **0.1623** | 0.1629 | 0.2389 | 0.2099 | 0.0000 | 394 | 0.4050 | 0.1621 [0.1606, 0.1641] | 0.1779 | 0.3026 | 0.1770 |
| two_tower_v2_faiss | **0.0806** | 0.0811 | 0.1209 | 0.0967 | 0.0000 | 394 | 0.2146 | n/a (no ties) | 0.0962 | 0.3026 | 0.0872 |

Paired comparisons (user bootstrap 2,000, seed 42; gate: superior = delta >= +0.02 and CI low > 0; non-inferior = CI low > -0.01):

| A vs B | mean A | mean B | delta | 95% CI | gate |
|---|---:|---:|---:|---|---|
| feature_two_tower_e23_vs_v2_view_history | 0.1623 | 0.1673 | -0.0050 | [-0.0185, +0.0085] | not_non_inferior |
| feature_two_tower_e23_vs_cell_popularity | 0.1623 | 0.0686 | +0.0937 | [+0.0748, +0.1120] | superior |
| feature_two_tower_e23_vs_global_popularity | 0.1623 | 0.0504 | +0.1119 | [+0.0932, +0.1305] | superior |
| feature_two_tower_e23_vs_id_two_tower | 0.1623 | 0.0027 | +0.1596 | [+0.1415, +0.1773] | superior |
| v2_view_history_vs_cell_popularity | 0.1673 | 0.0686 | +0.0987 | [+0.0786, +0.1172] | superior |
| two_tower_v2_vs_v2_view_history | 0.0806 | 0.1673 | -0.0867 | [-0.1015, -0.0711] | not_non_inferior |
| two_tower_v2_vs_cell_popularity | 0.0806 | 0.0686 | +0.0120 | [-0.0020, +0.0266] | non_inferior |

Rolling (secondary): 1450 purchase sessions starting in VALID, history and eligibility at session start; generators keep their train_end catalog (11 relevant purchases registered later). Targets: Recall@300 >= 0.30 (명세) is NOT met by any method.

Reading the results (no tuning was done on these numbers):
- The spec-compliant 1:4 Two-Tower v2 (0.0806) is far below both the exact-softmax feature
  model (0.1623) and the V2 view-history count model (0.1673); against V2 it fails the
  non-inferiority gate (delta -0.087, CI [-0.102, -0.071]). Training on 4 uniform random
  negatives per purchase is the main difference from the exact-softmax ablation.
- The exact-softmax feature Two-Tower is statistically indistinguishable from V2
  (delta -0.005, CI [-0.019, +0.009]) but misses the -1pp non-inferiority margin.
- No method reaches the spec target Recall@300 >= 0.30 on VALID. Cold users (392/1,302)
  score 0 generator-only for every personalized method; Part D's cold-start fallback
  serves them in the pipeline.
- Coverage@300 over 94,739 products: v2 0.2146 (spec >= 0.20 applies to final
  recommendations, not to candidates).
- Which model to serve is a team decision: spec-compliant v2 (protocol) vs the exact
  objective (quality). Both load through the same loader once a FAISS artifact exists.

## Diagnosis of the v2 regression and the resampled-negative run (2026-11-16 15:30)
Measured on the same snapshot (1,302 users, 94,739 items, official metrics):

| Model | HNSW | exact FlatIP | purchase-history | activity-only | coverage | + fallback |
|---|---:|---:|---:|---:|---:|---:|
| v2, Part A's fixed 1:4 negatives (`models/two_tower/v1`) | 0.0806 | 0.0822 | 0.1209 | 0.0967 | 0.2146 | 0.0962 |
| v2, resampled uniform 1:4 per epoch (`models/two_tower/v2`) | **0.1007** | 0.0977 | 0.1485 | 0.1289 | 0.2826 | 0.1162 |
| exact-softmax feature model (e23, smaller features) | - | 0.1623 | 0.2389 | 0.2099 | 0.4050 | 0.1779 |

- **ANN is not the cause** (measured): exact FlatIP vs HNSW differ by <= 0.003 for both
  models. HNSW/exact Top-300 overlap is low (0.83 / 0.76) because 94,739 items have only
  86,409 distinct vectors and many near-tied scores, not because relevant items are lost.
  Raising efSearch to 4096 lifts overlap to 0.91 at p95 10.5 ms with no recall need.
- **Fixed negatives overfit** (measured): with Part A's fixed file the TRAIN-VALID sampled
  loss gap grew from ~0 (epoch 9) to +0.08 (epoch 20) while VALID full NLL stalled; 40% of
  the catalog never appears as a TRAIN negative. Redrawing uniform 1:4 negatives every
  epoch (same ratio, same eligibility; `two_tower.train.negative_sampling: resample`)
  removed the gap, improved VALID full NLL 10.457 -> 10.233 and Recall@300 +0.020.
- **The objective dominates** (measured ladder: fixed 1:4 0.081 -> resampled 1:4 0.101 ->
  exact full-catalog 0.162). Feature effects are NOT isolated: no run combines the v2
  features with the exact objective, so "colour/profile hurt" is unproven.
- Resampled v2 vs V2 count: -0.067 [-0.081, -0.051] (not non-inferior); vs category
  popularity +0.032 [+0.017, +0.048] (superior).

Why 0.30 is hard here (measured): 392/1,302 VALID purchasers (30.1%) have no history, so a
history-based generator scores 0 for them and its ceiling is 0.699; reaching 0.30 overall
needs ~0.43 on warm users (0.41 with the popularity fallback), which equals the earlier
oracle ceiling for knowing each purchase's exact category_l3 (0.43). Best warm-user
recall today is 0.25 (V2, purchase-history cohort).

## Objective isolation: v2 architecture with exact full-catalog softmax (2026-11-16 15:30)
Same v2 architecture, features, preprocessing, examples, cutoffs, seed and settings; only
`two_tower.train.objective: exact_softmax` (each example normalised over every product
registered at its cutoff; 1,024-batches processed in 256-row chunks with gradient
accumulation = the same gradient). Feasible on CPU: ~15 s/epoch, 29 epochs, patience stop.
Best epoch 27: TRAIN full NLL 9.882, VALID full NLL 9.955 (with history 9.638); converged
(VALID moved < 0.02 over epochs 22-28). Artifact `models/two_tower/v3` (v1, v2 unchanged).
**Experimental: departs from the 명세 8장 1:4 protocol; not approved for serving.**

Official VALID Recall@300, same snapshot (1,302 users, 94,739 items):

| Model | Architecture | Objective | HNSW | exact FlatIP | warm users (purch / view-only) | +fallback | coverage (HNSW) |
|---|---|---|---:|---:|---|---:|---:|
| v2 fixed 1:4 (`v1`) | v2 (profile, colour, l2, log price) | sampled, Part A fixed negatives | 0.0806 | 0.0822 | 0.121 / 0.097 | 0.0962 | 0.215 |
| v2 resampled 1:4 (`v2`) | v2 | sampled, fresh uniform 1:4 per epoch | 0.1007 | 0.0977 | 0.149 / 0.129 | 0.1162 | 0.283 |
| **v2 exact (`v3`)** | v2 | **exact full-catalog softmax** | **0.1576** | **0.1602** | 0.230 / 0.210 | **0.1732** | 0.338 |
| old exact feature model (e23) | l1, cell, price bucket; no profile/colour | exact grouped softmax | - | 0.1623 (in-memory) | 0.239 / 0.210 | 0.1779 | 0.405 |
| V2 view-history count | counts, no learning | - | - | 0.1673 | 0.252 / 0.199 | 0.1828 | 0.580 |

- Objective effect (same architecture): 0.0806 -> 0.1007 -> 0.1576 (HNSW).
- Feature effect (same exact objective): v3 0.1602 vs e23 0.1623 (exact search): the added
  profile/colour/l2/log-price features give no measured gain (unpaired; within noise).
- v3 vs V2 count (paired, user bootstrap): -0.0097 [-0.0242, +0.0050] -> not non-inferior
  (lower bound below -0.01). v3 does not beat V2. v3 vs category popularity: +0.089 superior.
- HNSW vs exact for v3: Recall 0.1576 vs 0.1602; Top-300 ID overlap 0.774; HNSW Top-300
  keeps 98.0% of the exact Top-300 score mass (min 80.9%); 77.5% of HNSW items score >=
  the exact 300th score, so ~22% are genuinely lower-scored (real but small ranking loss).
  p50/p95: HNSW 0.77 / 0.83 ms, exact 0.67 / 0.71 ms.
- Recall@300 >= 0.30 is not met by any model.
