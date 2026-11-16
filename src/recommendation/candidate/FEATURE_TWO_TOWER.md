# Feature-aware Two-Tower (Part C): design, training results, v2 artifact plan

Status (2026-11-16): implemented, unit-tested and trained once on real TRAIN data
(Step 4, two predeclared runs). Selected experimental checkpoint:
`models/_pilots/20261116_feature_tt_d16_e50/` (epoch 23). **No v2 persistence, no CURRENT,
not served. Official Recall@300 NOT measured: blocked on Part A's `metrics.py`.** The
ID-only `TwoTowerModel`, its v1 artifacts and loader are unchanged.

## Code
- `features.py`: `FeatureVocab`, `ItemGroups`, `history_tensor`, `build_examples`
- `feature_model.py`: `FeatureTwoTowerModel`, `grouped_softmax_loss`,
  `FeatureCandidateGenerator`, `parameter_count`
- tests: `tests/test_feature_two_tower.py`

## Features (from simulator inspection, not availability)
| Side | Feature | Encoding |
|---|---|---|
| item | category_l1 | sorted vocab, 0 = UNKNOWN |
| item | (category_l1, category_l3) cell | sorted tuple vocab, never l3 alone |
| item | price | 5 catalog-quantile buckets at the vocab cutoff; edge -> upper bucket |
| user | last <= 20 `recent_views` | same item vocab, separate history tables, masked mean |

Excluded in v1: item IDs, user IDs, persona, color, image, l2, newness (query-time
dependent; would make item vectors non-precomputable). Real catalog at train_end: vocab
sizes (6, 345, 6) incl. UNKNOWN; price edges 11,610 / 16,762 / 24,135 / 36,356 KRW;
94,739 eligible items -> **1,191 groups**. Parameters: 12,053 (dim 16), 24,261 (dim 32).

## Cold start and unknowns
- Empty history (unknown user, no views, or only off-catalog products): generator
  returns `[]`; evaluation's secondary mode applies the common cell-popularity fallback,
  serving's ReRanker applies popular/trending. No contract change.
- Unseen attributes of a catalog product: unknown fields are zero (padding rows, no
  gradient); known fields still score the item.

## v2 artifact requirements (to implement after training/evaluation)
`models/two_tower/v<N>/` with format_version 2, written immutably, `meta.json` last:
1. `vocab.json`: cutoff, l1 list, cell list (pairs), price edges, PRICE_BUCKETS,
   RECENT_VIEWS_LIMIT, encoder version. Loading must reproduce identical indices.
2. `tensors.npz` (no pickle): all embedding/bias tables and `user_proj`, plus
   precomputed group vectors/biases in group order (must equal recomputation).
3. `groups.json`: group triples in index order (item->group is recomputed from
   `deps.products` and the vocab; a mismatch fails loading).
4. SHA-256 per file, model hyperparameters, `ModelMeta` with data.train_end/valid_end.
5. Loader `load(version_dir, meta, deps)` dispatches on format_version: v1 -> existing
   ID-only path unchanged; v2 -> `FeatureCandidateGenerator` with `deps.products`
   (eligibility <= vocab cutoff) and `deps.feature_store` (history). No events read.
6. Never overwrite v1 directories; CURRENT is changed only by an explicit, reviewed step.

## Training (Step 4, done)
Runner: `python -m src.recommendation.candidate.train_feature --archive <zip>
--output-dir models/_pilots/<fresh-run> [--max-epochs N]`.

- One recommendation cutoff per example = session start: history uses events strictly
  before it; target and softmax denominator use products registered at or before
  `eligibility_time = min(session start, train_end)` (`ItemGroups.example_counts`).
- Examples: TRAIN 22,204 purchases -> 22,203 (1 target registered after its session
  start); 11,187 with empty history. VALID 2,757 purchases in window -> 2,745 (1 session
  began before the window, 11 targets outside the model catalog); 666 empty history.
- Fixed settings: dim 16, seed 42, Adam lr 0.01, weight decay 1e-5, batch 1,024, CPU,
  2 threads, patience 2 on VALID exact grouped NLL (epoch 0 included).

| Run | Max epochs | Stop | Best epoch | VALID NLL (2,745) | VALID NLL, history (2,079) |
|---|---:|---|---:|---:|---:|
| `20261116_feature_tt_d16` | 10 | cap | 10 | 10.0620 | 9.7843 |
| `20261116_feature_tt_d16_e50` | 50 | patience | 23 | **9.8886** | **9.5568** |

References on identical examples (exact full-catalog NLL, diagnostic, NOT Recall):
uniform 11.4589 and cell popularity 10.9085 (all 2,745); V2 view history 9.6938 (2,079).
Selected model vs V2: -0.1369 nats. TRAIN-VALID gap 0.011 (no overfitting). Grouped NLL
equals per-item full-catalog softmax within 6.1e-7. Snapshot Top-300 smoke (NOT Recall):
908/1,302 non-empty valid lists, 38,372 unique items, p50 0.91 ms, p95 1.08 ms;
reload gives identical lists and bit-identical scores.

The first run's `report.json` mis-counted VALID `sessions_started_before_window`
(11,537; TRAIN sessions included). Fixed in `build_examples`; the run directory holds
`correction.json` (true value 1; examples unchanged).

## Artifact manifest (gitignored; back up manually)
| Path | File | SHA-256 |
|---|---|---|
| `models/_pilots/20261116_feature_tt_d16_e50/` | checkpoint.pt | `eadad5fea3291611bdeddf45559f6e915fade5584091046ebc9ff717fa3f70dc` |
| | vocab.json | `0e4bfb6e438f7565caead18fc2591b13ea97197f32ce467b394e91c66f231639` |
| | report.json | `e7aa918e46580cee208ec4d6c11d09c0c60f058606d448b53c38a1784f061883` |
| `models/_pilots/20261116_feature_tt_d16/` | checkpoint.pt | `9342873c7860a432639399a084bac7039ad55b9059c75afc2abbbc8f32664a12` |
| | vocab.json | `0e4bfb6e438f7565caead18fc2591b13ea97197f32ce467b394e91c66f231639` |
| | report.json | `c9a0957d95ea32c98f78bbe6bcfa8db2edb6d2862a19f6be6ab96ca9c3af3536` |
| | correction.json | `1df77f4843bd59abcfa27fea5292c58c0e9d48e93e1bf0303967287cbbfbddf6` |
| `models/_pilots/20261116_final_bce/` (ID-only) | checkpoint.pt | `79e46a5aa599eb2a25b90ee09b56e4eb77ef48496deecf8f24cad6f9925a8b5f` |
| | experiment.json | `38f50894b79e04952b76618e6ca4a73e1dbe8c103b6fda8e080aaf6a825f65bd` |
| | report.json | `45be35cad9764ab2ca22ca8e995ebb834b65f79700875f8dbcae0523f74039a2` |

Data: Part A final archive, SHA-256 `428294c3d3fc7428af27c504f5881ca5c635569d58340782d86be43de9547777`.

Backup: copy each complete directory (not single files) to the team's durable storage,
e.g. `rsync -a models/_pilots/20261116_feature_tt_d16_e50/ <backup>/20261116_feature_tt_d16_e50/`,
then verify with `shasum -a 256 <backup>/20261116_feature_tt_d16_e50/*` against this
table. Never commit these files (`git add -f` is not allowed for checkpoints).

## Next: official comparison (blocked on Part A `metrics.py`)
Snapshot and rolling Recall@300 via the Step 1 harness, generator-only and with the
common fallback, against V1-V3 and baselines, with the approved gate (superior: +2pp and
CI low > 0; non-inferior: CI low > -1pp). See `EVALUATION.md`.

## Unresolved decisions
- Resolved: dim 16; VALID examples may use VALID-period history strictly before each
  session start (labels never used as features); no TRAIN+VALID refit yet.
- Final-model refit on TRAIN+VALID for test-period serving (ModelMeta train_end then
  = valid_end); Part D's offline runner accepts it only for as_of >= valid_end.
- Exposure: offline labels reflect the logging policy; closed-loop check still pending.
