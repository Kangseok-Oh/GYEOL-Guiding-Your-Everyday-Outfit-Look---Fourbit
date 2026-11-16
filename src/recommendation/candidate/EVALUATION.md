# Candidate generation: VALID evaluation plan (Part C)

Status (2026-11-16): **official evaluation run.** Part A's `src/evaluation/metrics.py`
(PR #60) is merged; the harness loads `recall_at_k` and `coverage` from it unchanged
(`evaluate.load_metrics`). Its policy matches this plan: mean over queries, relevant ids
deduplicated, empty-relevant queries excluded, empty ranked list = 0. Part C never
re-implements metrics (AGENTS.md 8장). Results: `TWO_TOWER_V2.md`; runner
`run_comparison.py` (torch process) and `build_v2.py` (FAISS process).

Code: `evaluate.py` (harness), `category.py` (V1-V3, cell popularity, Top-K engine),
`baselines.py` (random, global popularity, ID-only adapter, fallback composite),
`src/features/updater.py` (history replay, StubFeatureUpdater-identical).

## Data and leakage rules
- Sources: Part A final archive (SHA-256 `428294c3...7777`): `train.parquet`,
  `valid.parquet`, `ranking_train.parquet`, `products.parquet`, `meta.json`.
  TEST files are never opened.
- Every generator declares `data_cutoff` = `SplitMeta.train_end`; statistics reject any
  input row at or after it; the harness rejects any query whose cutoff precedes it.
- User history = events before the query cutoff, replayed through
  `HistoryFeatureUpdater` into Part D's `InMemoryFeatureStore` (as serving does).
- V1/V3 per-user statistics are frozen TRAIN snapshots, kept outside
  `OnlineUserFeatures`: **snapshot-only** until a persisted artifact and Part D
  integration exist. In rolling mode they do not absorb in-window behaviour; V2 does.

## Catalog populations (never mixed)
| Use | Population | Size |
|---|---|---|
| Offline snapshot (VALID) | `products.parquet`, `registered_at <= train_end` | 94,739 |
| Offline rolling | same file, `registered_at <= session start` (validation, reachability) | varies |
| Generators (all methods) | frozen at `data_cutoff = train_end` | 94,739 |
| Closed loop (later) | simulator catalog, `registered_at <= sim_date` | 95,964 |

Rolling reports `relevant_after_generator_cutoff`: purchases eligible at session start but
outside every generator's frozen catalog (the current contract has no `now` argument).

## Methods (predeclared in `category.py`; no tuning on VALID)
| Method | Item score | Evidence | No evidence |
|---|---|---|---|
| random | 0 (order = per-user tie key) | none | serves all |
| global_popularity | TRAIN purchase count | none | serves all |
| cell_popularity | g_c / n_c | none | serves all |
| V1 purchase_history | p(c\|u)/n_c, alpha 1, TRAIN purchases | frozen TRAIN | `[]` |
| V2 view_history | p(c\|u)/n_c, alpha 1, `recent_views` (<= 20) | as-of store | `[]` |
| V3 conversion | r_uc, priors 100 / 10 impressions, `ranking_train.purchased` | frozen TRAIN | `[]` |
| id_two_tower | dot product, TRAIN-mapped items | pilot checkpoint | `[]` |
| feature_two_tower | learned group score (`FEATURE_TWO_TOWER.md`), checkpoint `20261116_feature_tt_d16_e50` | as-of store | `[]` |

Shared rules: catalog eligibility, Top-K, ties (per-user SHA-256 key, then product_id),
no exclusion of previously purchased items. The ID-only checkpoint was selected by VALID
BCE, so its VALID result is labelled optimistic.

## Reporting
1. **Primary, generator-only**: empty lists count as misses; cold-user failures stay visible.
2. **Secondary, + common fallback**: `FallbackGenerator(method, cell_popularity)` for every
   method that can return `[]` (V1, V2, V3, id_two_tower). Fallback share = the primary
   report's `empty_candidate_queries / n_queries` (and per cohort in `by_cohort`).
3. Both for **snapshot** (as_of = train_end, end = valid_end) and, separately, **rolling**
   (session start in [train_end, valid_end); history and eligibility frozen at session
   start; sessions begun before the window excluded and counted).
4. Per method: official recall (all queries and reachable-only), coverage over 94,739,
   unique candidates, empty lists, cohort split (purchase_history / activity_only / cold),
   the 11 unreachable purchases listed explicitly.
5. **Expected within-tie recall** (methods with score ties: random, popularity, V1-V3):
   official recall averaged over predeclared tie salts `s0..s19` (`CatalogIndex(tie_salt)`),
   reported next to the realized (unsalted) recall. Not applicable to id_two_tower.
6. Paired comparisons with user-clustered bootstrap (2,000 draws, seed 42); engineering gate
   (not a statistical standard): superior = delta >= +0.02 and CI low > 0; non-inferior =
   CI low > -0.01.

## Real-data smoke (no metric), snapshot, k = 300
All 7 methods: valid, deterministic lists for all 1,302 queries; p95 `generate()` 0.5-6.3 ms.
Non-empty lists: V1 701, V2 908, V3 886, id_two_tower 701, non-personal 1,302.

## Open policy questions (Part A)
`metrics.py` fixes the arithmetic, not the protocol. Still to confirm with Part A:
relevance = purchases only, eligible catalog = registered <= as_of, repeat purchases not
excluded, cold users included in the denominator (all as used here).
