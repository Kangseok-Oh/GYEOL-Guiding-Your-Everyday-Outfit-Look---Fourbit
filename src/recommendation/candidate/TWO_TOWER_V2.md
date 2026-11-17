# Two-Tower v2 (spec-compliant) and official VALID comparison (Part C)

Status (2026-11-16): implemented, trained once, FAISS artifact built, official VALID
Recall@300 measured with Part A's `src/evaluation/metrics.py` (PR #60). **Not activated:
`models/two_tower/CURRENT` does not exist; activation needs explicit team approval.**
TEST was never read.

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
