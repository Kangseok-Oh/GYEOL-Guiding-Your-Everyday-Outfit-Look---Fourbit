# DeepFM + historical item CTR (artifact format 3)

Part C, 2026-11-26. Code: `item_stats.py`, `model_item.py`, `artifacts_v3.py`, `ranker_v3.py`,
`train_v3.py`; loader dispatch in `loader.py`. Settings: `configs/config.yaml` `deepfm.item_stats`.

## What it adds
DeepFM v2 (RANKING_V2.md) plus item fields computed from observable logs only (TRAIN impression and
view events). The selected configuration (`feature_set: ctr`) adds one field:

    item_ctr_smoothed = (clicks + a·mu) / (impressions + a)

`feature_set: all` also adds log impressions, log clicks and 7-day-half-life decayed impressions /
clicks (implemented, not selected). Each item field is a regular DeepFM field: first-order weight,
FM vector (pairwise interactions with every v2 field) and a block of the DNN's first layer.
With zero item fields the model is DeepFM v2 exactly (`train_v3 --item-features none` reproduces
`train_v2`).

## Causality (no future labels)
- Known events at prediction time t with knowledge cutoff K: timestamp < min(t, K). The request's own
  impressions (same timestamp) never count.
- A click is an impression with RankingSample label 1 (Part A rule: later `view` of the product in the
  same session, attributed to the latest earlier impression). It is known from its first attributed
  view, not from the impression time. The reconstruction reproduces `ranking_train.clicked` exactly
  (checked on every run).
- Training rows: K = +inf (statistics as of each request). Holdout rows: K = holdout cut. Released
  model / VALID / serving: K = SplitMeta.train_end, frozen in the artifact (`item_snapshot.npz`).
- Prior mu, a: method of moments on items with >= 5 known impressions at the fitting cutoff
  (a clipped to [1, 1000]); standardisation from fitting rows. VALID outcomes are never aggregated.

## Serving (no Part D change)
`loader.load` reads `artifact.json` format_version 3 and builds `ItemStatsDeepFMRanker`. The item
snapshot is a version-directory output built from training-period data, which the model_registry
contract allows loaders to read; no event log, Redis or new ModelDeps field is used. Unknown items
and items without impressions get the prior (mu). A request earlier than the snapshot raises
(leakage guard). Statistics are frozen until the next retrain (CT pipeline); no online item
aggregate exists in the current contracts.

## Results on Nov-24 data (appeal σ=1.3; PROTOCOL in GYEOL-PartC-experiments/2026-11-26-nov24-partc)
| | TRAIN holdout AUC | VALID AUC | VALID log loss | VALID per-request AUC |
|---|---|---|---|---|
| DeepFM v2 (baseline, 22 epochs) | 0.6247 | 0.6270 | 0.6105 | 0.6126 |
| + item CTR (`ctr`, 7 epochs, models/deepfm/v3) | 0.7214 | 0.7267 | 0.5587 | 0.7238 |
| + 5 item fields (`all`, holdout only) | 0.7217 | — | — | — |
Holdout gate (ΔAUC ≥ 0.003, user-clustered CI > 0, per-request not worse, p95 ≤ 10 ms) passed by `ctr`
(+0.0967 [+0.0927, +0.1007]); `all` − `ctr` +0.0004 [−0.00004, +0.0007] did not justify 4 extra fields.
On the 11/21 Nov-20 data (no item appeal) the same 5 fields gave only +0.0007 and were not promoted.
