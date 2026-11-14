# Revised Two-Tower experiment (Part C, 2026-11-11)

Exploratory CPU training only. This is **EXPERIMENTAL**, not an approved production
model or leakage-free evaluation. Only Part C pilot code/tests/documentation change.
The official model, retrieval, artifacts, loader, shared contracts, configuration,
dependencies and lockfile are unchanged. No commit or push is performed.

## Source and reproduction

Located the revised archive in Downloads: `Twotower-20261111T141840Z-1-001.zip`.
No old archive is required. Members are under `Twotower/`: products (104,106 unique
IDs), users (10,000), events (1,000,000), TRAIN (172,460 samples), VALID (21,555),
TEST (21,560, count supplied by source metadata; **test member never opened**),
`meta.json` and nested `images.zip` (not opened). Catalog/user/event row counts and
schemas were inspected; only TRAIN contributes embeddings and optimization.

PowerShell from repository root, using the existing environment without sync:

```powershell
$env:PYTHONHASHSEED = '42'
.venv/Scripts/python.exe -m src.recommendation.candidate.pilot `
  --archive C:/Users/user/Downloads/Twotower-20261111T141840Z-1-001.zip `
  --output-dir models/_pilots/2026-11-11-revised-two-tower `
  --train-rows 172460 --valid-rows 21555 --read-batch-size 20000 `
  --embedding-dim 16 --learning-rate 0.01 --batch-size 4096 `
  --epochs 3 --threads 2 --max-steps 129 --seed 42 `
  --weight-decay 0.00001 --embedding-l2 0
```

Choose a fresh output directory for a new intentional run. This command requires
exact full split sizes; row limits cannot silently select a subset. The reader
helper still supports deterministic bounded sampling for isolated tests, but the
training runner rejects any subsampled split. Complete splits retain source row
order. Sorted unique TRAIN strings define 9,002 user and 78,591 item indices,
including items in TRAIN negatives. VALID/TEST labels and catalog/user attributes
never add embedding rows. Shared seed utilities set seed 42 before initialization
and minibatch shuffling. Same-environment CPU reproducibility is supported;
bitwise equivalence across library versions/hardware is not promised.

Archive members are streamed one at a time to temporary seekable scratch files;
source data is never rewritten or repaired. Every sample is checked against the
existing TwoTowerSample contract; invalid input fails rather than being dropped.
The TRAIN maximum timestamp must precede the VALID minimum timestamp. This check
does not remove the known source generation contamination below.

## Objective and checkpoint selection

Existing TwoTowerModel: two ID embedding tables, raw dot-product logits, CPU Adam
and unweighted BCEWithLogitsLoss. `weight_decay` is Adam coupled L2 regularization
on all parameters. Optional `embedding_l2` adds its coefficient times the sum of
mean squared user/item vectors in the current minibatch; repeated IDs retain their
minibatch frequency weighting. Both coefficients must be finite and nonnegative.
Reported BCE excludes regularization terms and is a complete post-epoch average,
not a minibatch training objective. Each epoch uses every TRAIN row exactly once.

A fixed three-epoch budget is used, with 43 steps per epoch (129 total).
Checkpoint selection minimizes scorable VALID BCE, including untrained epoch 0
as a guard against deterioration; earliest epoch wins ties. VALID labels influence
checkpoint selection only, never gradient updates or ID mappings. The selected
state is restored before checkpoint saving and ordering diagnostics.

| Epoch | TRAIN BCE / 172,460 | VALID BCE / 13,580 |
|---|---:|---:|
| 0 (initialization) | 1.739842776 | 1.727430853 |
| 1 | 1.143141356 | 1.292321454 |
| 2 | 0.834148552 | 1.078877198 |
| 3 (best) | 0.644159257 | 0.944271334 |

TRAIN contains 34,492 positives and 137,968 supplied negatives; none are removed.
VALID contains 4,311 positives and 17,244 negatives. Coverage is measured per row:

| VALID coverage | Numerator / denominator | Fraction |
|---|---:|---:|
| Known user | 16,780 / 21,555 | 77.847367% |
| Known item | 17,479 / 21,555 | 81.090234% |
| Both known (BCE denominator) | 13,580 / 21,555 | 63.001624% |

BCE uses only 2,803 positive and 10,777 negative scorable pairs. The other 7,975
VALID rows remain in source data and coverage denominators but cannot be scored
by these embeddings. Of 2,969 unique VALID users, 455 are unseen; of 19,107 unique
VALID items, 3,695 are unseen. Unknown-user and unknown-item exclusions overlap.
This conditional BCE does not describe the entire validation population.

Actual runtime: 6.604 seconds inside the experiment command, including reading,
training, diagnostics, saving, two restores and retrieval verification; interpreter
startup is excluded. Preparation took 4.570 seconds, fit/post-epoch loss computation
0.612 seconds. Python 3.12.13, torch 2.14.1+cpu, numpy 2.5.4, pyarrow 25.0.1.
These are observed versions; no packages were installed or changed.

## Experimental checkpoint and retrieval

Outputs in ignored `models/_pilots/2026-11-11-revised-two-tower/`:

- `checkpoint.pt`: two embedding tensors only, from best VALID epoch 3.
- `experiment.json`: private experimental manifest with sorted mappings, weight
  SHA-256 and provenance. This is intentionally unrelated to ModelMeta.
- `report.json`: settings, source CRC/size/schema/offset digests, raw source
  metadata and SplitMeta validation errors, exact coverage, losses, diagnostics,
  runtime and complete Top-10/Top-300 IDs and scores.

Restoration uses `torch.load(weights_only=True, map_location='cpu')`, checks
checksum, mapping bijections, shapes and finite tensors, and preserves caller RNG.
No optimizer state is stored; this is inference restoration, not training resume.
No official version, ModelMeta, meta.json or CURRENT is generated.

Demo user U6907 is chosen solely by most positive TRAIN rows, then string ID.
All 78,591 TRAIN-known item IDs occur in the revised catalog; missing membership
would fail instead of silently filtering candidates. No catalog attributes or
registration times influence ranking. Raw dot products are sorted descending with
string product ID tie-breaking. This is a read-only ID demonstration, not API
integration or an assessment of valid historical product availability.
Two independent reloads have exactly equal Top-10/300 IDs and scores, also exactly
equal to pre-save retrieval. Top-10 is the prefix of Top-300.

| Rank | Product ID | Dot-product score |
|---|---|---:|
| 1 | P838834002 | 11.222553253 |
| 2 | P375917001 | 11.192838669 |
| 3 | P941976001 | 11.107360840 |
| 4 | P767625001 | 9.949872017 |
| 5 | P655792014 | 9.503955841 |
| 6 | P797077001 | 9.062734604 |
| 7 | P721703001 | 8.943461418 |
| 8 | P580482001 | 8.923192024 |
| 9 | P732708004 | 8.813296318 |
| 10 | P533172001 | 8.812173843 |
| 300 | P754267007 | 6.061387062 |

Read-only replay without retraining:

```powershell
.venv/Scripts/python.exe -m src.recommendation.candidate.pilot_checkpoint `
  --checkpoint-dir models/_pilots/2026-11-11-revised-two-tower `
  --archive C:/Users/user/Downloads/Twotower-20261111T141840Z-1-001.zip `
  --read-batch-size 20000 --threads 2
```

## Sampled-negative ordering diagnostic and limitations

One independently seeded supplied positive/negative comparison per eligible,
scorable VALID user: 1,076 wins, 0 ties, 1,108 losses, denominator 2,184 users/pairs;
strict win fraction 49.267399%. No pair compares the same item. This is a
**sampled-negative ordering diagnostic**, not AUC, Recall@300, or evidence that
any production retrieval goal is met. It is conditioned on known IDs and on users
having both labels. The near-chance result does not show useful ranking quality,
despite decreasing BCE. No additional hyperparameter search was run.

Remaining limitations are explicitly retained:

- Prior audit found 7,699 positive purchases preceding registered_at. This run
  does not re-audit, filter, shift, or repair them; Part A owns corrections.
- Negative sampling excludes all products a user purchases across all splits,
  including future/test purchases. This is source-level temporal contamination.
  Not opening TEST does not make the supplied samples leakage-free.
- Source meta.json is not SplitMeta-compliant: extra fields and counts of purchase
  events rather than the full Event split counts expected by that contract.
  Raw metadata and actual validation errors are preserved. Missing authoritative
  event split metadata is not invented and source counts are not repurposed.
- Full catalog availability at recommendation time is not certified. Ranking is
  across TRAIN-known catalog IDs without historical registration filtering.
- An ID-only model cannot score unseen users/items. No persona features, session
  fusion (still a shared undecided topic), cold-start fallback or serving changes.
- BCE and ordering are conditional on biased supplied negatives. Dot products are
  uncalibrated scores. These results cannot approve model publication or claim
  leakage-free evaluation. Official production integration remains blocked.

## Verification

Focused tests cover revised archive paths, exact full-split enforcement,
deterministic TRAIN-only mappings, unchanged training trajectories under VALID
label changes, exact coverage/BCE denominators, best checkpoint restoration,
checksum/shape failures, and exact Top-10/300 retrieval after independent restores.
Final results with the existing environment:

- Focused pilot/model/retrieval/artifact tests: **91 passed** in 4.53 seconds.
- `ruff check .`: passed. `ruff format --check .`: 104 files already formatted.
- `mypy src`: passed, 68 source files.
- Broader suite excluding the two live Redis test files: **230 passed, 1 failed**
  in 89.25 seconds. Existing `test_model_loading.py::test_missing_loader_module_falls_back_to_stub`
  assumes the candidate loader does not exist; it now exists in the starting
  branch, so its metadata-only fixture fails for missing artifact.json. That
  Part D integration test and the official loader were left unchanged.
- The initial unrestricted suite was interrupted after repeated Redis connection
  retries/skips; live Redis integration is not verified by this task. No test was
  weakened or changed to hide either integration limitation.


## One controlled pairwise comparison (2026-11-12)

Implemented in `pilot_pairwise.py`, dispatched only by `--objective pairwise`.
The original `run_pilot` BCE fit and default mode are unchanged. No baseline
checkpoint/report is overwritten, retrained, or activated. Exactly one real-data
pairwise experiment was executed; tests train tiny synthetic fixtures only.

Before fitting, complete source TRAIN and VALID were checked: respectively
34,492 and 4,311 distinct `(user_id, timestamp)` groups, each exactly one positive
and four negatives. Malformed groups fail rather than being merged, repaired or
dropped. Group order follows first source occurrence. All 172,460 TRAIN rows
contribute to 137,968 positive-negative comparisons per epoch. Each positive is
compared with each of its own four negatives; users and timestamps never cross.
The stable objective is `torch.nn.functional.softplus(negative - positive).mean()`.
Reported losses exclude Adam weight decay.

Reproduction (fresh output directory required):

```powershell
$env:PYTHONHASHSEED = '42'
.venv/Scripts/python.exe -m src.recommendation.candidate.pilot `
  --objective pairwise `
  --baseline-dir models/_pilots/2026-11-11-revised-two-tower `
  --archive C:/Users/user/Downloads/Twotower-20261111T141840Z-1-001.zip `
  --output-dir models/_pilots/2026-11-12-revised-two-tower-pairwise `
  --train-rows 172460 --valid-rows 21555 --read-batch-size 20000 `
  --embedding-dim 16 --learning-rate 0.01 --batch-size 4096 `
  --epochs 3 --threads 2 --max-steps 129 --seed 42 `
  --weight-decay 0.00001 --embedding-l2 0
```

Comparison guards require identical TRAIN-only mappings, source provenance,
VALID row population, and original settings. Seed-42 initial TRAIN and VALID BCE
must match the saved baseline exactly (absolute tolerance 1e-12) before any update.
The actual run matched: 1.7398427756883617 and 1.7274308531905835 respectively.
Model architecture/initialization, dimension 16, Adam LR .01, coupled weight decay
1e-5, three epochs, two CPU threads and seed 42 are held constant.

Fairness: both fits use **43 updates/epoch, 129 total**. BCE shuffled individual
rows in batches of 4,096 (last batch 428). Pairwise shuffles intact groups and
splits them into 43 balanced batches: 802?803 groups, equivalent to 4,010?4,015
unique source rows or 3,208?3,212 comparisons/update. Every group is visited once
per epoch, with all four comparisons in one batch. Different row grouping,
positive reuse, objective gradients/scales and compute prevent this from being
an identical-minibatch comparison. No extra optimizer steps or epochs were used.

Checkpoint selection was declared before the run: minimum VALID pairwise loss,
including initialization, with earliest tie winning. The prior BCE model used
minimum VALID BCE. Both select epoch 3 here, so selected and final-epoch results
coincide. VALID never changes mappings, gradients, batch order, LR or epoch budget.

| Epoch | TRAIN BCE | TRAIN pair loss | TRAIN wins / 137,968 | VALID BCE | VALID pair loss | VALID wins / 8,996 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1.739842776 | 2.366149955 | 68,892 | 1.727430853 | 2.390792691 | 4,452 |
| 1 | 1.181407874 | 1.351882476 | 83,707 | 1.296911522 | 1.754183283 | 4,453 |
| 2 | 0.919480830 | 0.836288850 | 99,689 | 1.126566482 | 1.489425639 | 4,487 |
| 3 (selected/final) | 0.747424342 | 0.517302915 | 112,908 | 1.012176631 | 1.304040613 | 4,521 |

VALID coverage is unchanged: known user 16,780/21,555; known item 17,479/21,555;
both known **13,580/21,555 (63.001624%)**, comprising 2,803 positives and 10,777
negatives. Conditional BCE includes every one of those 13,580 rows.

Ranking uses the **same 8,996 comparisons** as the earlier diagnostic: 2,802
positive groups from 2,184 users, compared with 8,996 known negatives at exactly
the same user/timestamp. Of the 17,244 original VALID comparisons, 8,248 cannot
be scored. One scorable positive has no scorable negative; 1,781 scorable
negatives have no scorable positive in their own group. These 1,782 rows remain
in BCE and coverage; they are explicitly outside the pairwise diagnostic.

| Selected/final checkpoint | Wins | Losses | Ties | Win fraction | VALID pair loss | VALID BCE |
|---|---:|---:|---:|---:|---:|---:|
| Saved pointwise BCE, epoch 3 | 4,445 | 4,551 | 0 | 49.410849% | 1.170728101 | 0.944271334 |
| New pairwise, epoch 3 | 4,521 | 4,475 | 0 | 50.255669% | 1.304040613 | 1.012176631 |

Difference: +76 wins, +0.844820 percentage points. TRAIN reaches **81.836368%**
win fraction while VALID remains near chance. Both conditional BCE and validation
pairwise loss are worse than the saved BCE checkpoint. The constant-prior BCE
baseline remains 0.509283691, better than either trained model. This single seed,
biased-data run does **not** demonstrate meaningful personalized ranking
improvement. Comparisons share users/items; they are not independent evidence
of statistical significance. No AUC, Recall@300 or production quality claim.

Total experiment runtime was **8.306578 seconds**, including source reading,
baseline inference, all epochs/evaluations, diagnostics, save and reload checks,
excluding interpreter startup. Preparation: 5.893871 s; fitting and full epoch
evaluation: 0.952358 s. Per-epoch reporting time was about 0.278?0.310 s.
No second real-data experiment or hyperparameter search was run.

Outputs are isolated under ignored
`models/_pilots/2026-11-12-revised-two-tower-pairwise/`: `checkpoint.pt`,
`experiment.json`, `report.json`. The report includes source/group denominators,
baseline inference results, all epochs, selection/final state hashes, initialization
hash, batch budgets, limitations and full Top-10/300 retrieval IDs/scores.
Two independent CPU restores exactly match the pre-save model's Top-10/300 for
training-known U6907 and all 78,591 training-known catalog items.
No official ModelMeta/version, CURRENT, source metadata repair or TEST access.
All prior temporal and metadata limitations remain; Part A corrections are needed
before any claim of leakage-free evaluation.

Verification after implementation: **104 focused tests passed** (5.52 s), covering
both original BCE and new pairwise modes, grouping failure cases, direction and
stable gradients, exact update-budget coverage, reproducibility, and unchanged
TRAIN trajectories after altering VALID assignments. Ruff lint passed; format
check reported 106 files formatted; `mypy src` passed for 69 source files. No
Part A/D module, shared contract/config, dependency or lockfile changed.


## Corrected November-12 archive: one controlled comparison (2026-11-13 KST)

This section supersedes the earlier archive's findings only for this new run;
all November 11/12 artifacts and documentation above remain preserved. Exactly
one complete BCE fit and one complete pairwise fit were executed. No parameter
search, extra real-data fitting, commit, push, CURRENT change or activation.

Source: `C:/Users/user/Downloads/Twotower-20261112T150158Z-1-001.zip` (1,007,440,418 bytes).
The prior `Twotower-20261111T141840Z-1-001.zip` was not used for either fit.
Archive SHA-256: `a66292c2fb3e9ec9f177fcbacd1fae4f77cb328c50e6194c0c277e242e2ecb42`.

| Decoded source | SHA-256 | Rows / positive / negative | User-time groups |
|---|---|---|---|
| TRAIN | `454fdc3bfc30e908fff68c6c99341ffdc6cece18fbeee3a67d6c9385f5496a85` | 172,490 / 34,498 / 137,992 | 34,498 |
| VALID | `cc07a8ecb5a21753054a6e70c9f3d69cacd4a4ef0c34116c3ff225495ece35d8` | 21,560 / 4,312 / 17,248 | 4,312 |

Before fitting, the runner inspected the actual ZIP inventory, CRC/size, complete
TRAIN/VALID hashes, schemas and every sample against TwoTowerSample; each group
has exactly one positive and four negatives sharing a user and timestamp. Schema:
user_id/product_id large_string, label int8, timestamp[ns, tz=Asia/Seoul].
TRAIN-only sorted mappings contain exactly 9,037 users and 76,297 items.
Both initial states have SHA-256
`95f5e4bd73af81a739b991be284d057b133679dee75d27dad1f4757cf7b7f56f`;
initial TRAIN/VALID BCE also match exactly before pairwise updates.

All times below are source Asia/Seoul simulation time, not archive creation time:
TRAIN spans 2018-09-21 04:13:42 through 2019-10-11 13:17:24; VALID spans
2019-10-11 13:19:02 through 2019-10-23 14:43:47. Metadata boundaries are
2019-10-11 13:19:02 and 2019-10-23 14:44:57. Complete TRAIN/VALID rows respect
these boundaries. TEST (21,565 rows, source metadata only) was never opened,
decoded, used for mappings or evaluated. The opaque ZIP hash and central-directory
listing do not decode TEST. Full events.parquet was also never opened, avoiding
inspection of event records from the TEST period.

Controls: seed 42, unchanged two ID embedding tables/dot product, dim 16,
CPU two threads, Adam LR .01, coupled weight decay 1e-5, embedding_l2 0,
batch size 4,096, three epochs. BCE uses existing unweighted BCEWithLogitsLoss;
pairwise uses existing mean softplus(negative-positive). No math or architecture
changes were made for logging. Both use 43 updates/epoch, 129 total. BCE shuffles
all 172,490 rows once/epoch (42 full batches and final 458 rows). Pairwise shuffles
all 34,498 intact groups once/epoch into 43 balanced batches of 802 or 803 groups:
4,010?4,015 unique source rows and 3,208?3,212 comparisons/update. Every TRAIN
example participates each epoch; positive scores participate in four comparisons.
Equal updates do not imply identical minibatches, gradient scale or compute.

Checkpoint selection rules are unchanged: minimum scorable VALID BCE for BCE,
minimum VALID pair loss for pairwise, including epoch 0 and earliest ties.
Both select epoch 3, so selected and final results coincide. VALID never adds
embedding IDs or affects gradients, shuffling, learning rate or epoch budget.

| Epoch | BCE TRAIN BCE | BCE VALID BCE | BCE VALID wins / 9,220 | Pairwise TRAIN pair loss | Pairwise TRAIN BCE | Pairwise VALID BCE | Pairwise VALID wins / 9,220 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.739849750 | 1.737923901 | 4,646 | 2.354710250 | 1.739849750 | 1.737923901 | 4,646 |
| 1 | 1.145631580 | 1.301518147 | 4,644 | 1.347351386 | 1.184968267 | 1.300409413 | 4,675 |
| 2 | 0.837675565 | 1.086509087 | 4,693 | 0.833375582 | 0.924429276 | 1.129675225 | 4,680 |
| 3 | 0.647820867 | 0.950173131 | 4,691 | 0.517036798 | 0.753398152 | 1.014781670 | 4,714 |

These TRAIN losses are full post-epoch data losses excluding Adam regularization,
not minibatch averages. Ordering is strictly positive above supplied negative at
the same user/time; it is a sampled-negative diagnostic, **not AUC or Recall@300**.

| Selected checkpoint | BCE | Pairwise |
|---|---:|---:|
| Best epoch | 3 | 3 |
| VALID BCE / 13,692 rows | 0.950173131 | 1.014781670 |
| VALID wins / comparisons | 4,691 / 9,220 | 4,714 / 9,220 |
| VALID strict win rate | 50.878525% | 51.127983% |
| VALID ties | 0 | 0 |
| VALID pair loss | 1.139708586 | 1.250730184 |
| TRAIN wins / comparisons | 103,988 / 137,992 | 112,741 / 137,992 |
| TRAIN strict win rate | 75.357992% | 81.701113% |
| Constant TRAIN-prior VALID BCE | 0.513929222 | 0.513929222 |
| Per-mode total runtime (seconds) | 11.079085 | 11.361852 |
| Fit plus epoch evaluation runtime (seconds) | 0.700575 | 0.918657 |

The shared archive preflight took approximately 5.24 seconds; the complete runner
from first startup log through summary took about 27.69 seconds, excluding
interpreter startup and tests. Per-mode totals include loading, fit, selected-score
diagnostics, save and exact reload checks, but exclude shared preflight. Fit timings
include diagnostic work. Runtime is observational, not a controlled performance
benchmark; focused tests briefly overlapped the pairwise process.

VALID coverage is identical for both models:

| Population | Exact count / 21,560 | Coverage |
|---|---:|---:|
| Known user | 16,840 | 78.107607% |
| Known item | 17,540 | 81.354360% |
| Both known / BCE denominator | 13,692 | 63.506494% |

Scorable BCE population: 2,872 positives + 10,820 negatives. Of 4,312 source
positives, **1,440 cold-start positives are excluded**. Overall 7,868 rows are
unscorable; unknown-user/item exclusions overlap. Conditional ranking uses 2,867
positive groups from 2,235 users and their 9,220 known negatives. Five scorable
positives have no known negative, and 1,600 scorable negatives have no known
positive at their own user/time: these remain in BCE but not ordering. Of 17,248
source comparisons, 8,028 are unscorable. All outcomes are conditional on known IDs.

The constant reference uses TRAIN class prior p=34,498/172,490=.2, with no VALID
prior fitting, and computes `-(2872*log(.2)+10820*log(.8))/13692`. This is evaluated
on exactly the same 13,692 rows as each VALID BCE; no cold-start rows are added.

Selected validation raw-logit distributions (uncalibrated dot products):

| Population | BCE mean / population SD | Pairwise mean / population SD | BCE p05 / median / p95 | Pairwise p05 / median / p95 |
|---|---|---|---|---|
| all (13,692) | 0.021153 / 1.667951 | 0.027203 / 1.949582 | -2.734878 / 0.012151 / 2.756004 | -3.175574 / 0.025162 / 3.250290 |
| positive (2,872) | 0.085154 / 1.754092 | 0.137962 / 2.147505 | -2.823422 / 0.075192 / 3.040564 | -3.341303 / 0.123599 / 3.747408 |
| negative (10,820) | 0.004165 / 1.643910 | -0.002196 / 1.892487 | -2.700393 / -0.003603 / 2.680536 | -3.115459 / -0.000696 / 3.069354 |

Pairwise gains only 23 validation wins (+0.249458 percentage points), while its
VALID BCE and pair loss are worse. Both BCEs are substantially worse than the
constant reference; TRAIN ordering greatly exceeds VALID ordering. This single
controlled comparison **does not show meaningful validation improvement** or
establish statistical significance. Comparisons share users/items and are not
independent trials. No additional experiment was run.

Artifacts are in new ignored directories:

- `models/_pilots/2026-11-13-nov12-corrected-bce/`
- `models/_pilots/2026-11-13-nov12-corrected-pairwise/`

Each contains checkpoint.pt, experiment.json and report.json, with complete
coverage, per-epoch diagnostics, score quantiles, prior reference, source audit,
settings, runtime and Top-10/300. Two independent restores exactly match each
other and the pre-save model for both Top-10 and Top-300 IDs and float scores.
Reports received a wording correction after execution: the corrected catalog
actually has timezone-aware timestamps, unlike prior assumptions. No weights,
scores, selection, or fitting changed. Production ModelMeta/CURRENT remain absent.

Live stdout and reproduction (the exact command executed from repository root):

```powershell
$env:PYTHONHASHSEED = '42'
$env:UV_CACHE_DIR = "$PWD/models/_pilots/uv-cache"
uv run --no-sync python -u -m src.recommendation.candidate.pilot_compare `
  --archive C:/Users/user/Downloads/Twotower-20261112T150158Z-1-001.zip `
  --bce-dir models/_pilots/2026-11-13-nov12-corrected-bce `
  --pairwise-dir models/_pilots/2026-11-13-nov12-corrected-pairwise `
  --log-level INFO
```

Both paths now exist, so this command intentionally refuses a duplicate fit.
Use fresh paths only for a separately authorized repetition; no repetition is
needed to demonstrate logs. `--no-sync` preserves the existing environment and
lockfile. Logging uses built-in logging.StreamHandler to stdout, timestamps,
flush per record and `python -u`. `--log-level WARNING` silences INFO progress.
Library entry points do not configure handlers, so tests can stay quiet. The
original single-objective pilot CLI also accepts `--log-level` and logs stdout.
The comparison logs archive validation, loading/mappings, each objective, epoch
0?3 with losses/ordering/coverage/time, selected validation, save, exact reloads
and final side-by-side results. Testing is explicitly a separate stage, not
silently performed by a training command. No raw records or score arrays are logged.

Remaining provenance/integration issues:

- The corrected source declares past-only purchase exclusions and registration
  eligibility. Current TRAIN/VALID catalog checks found **zero positive or negative
  samples before registered_at**, using aware Asia/Seoul times. The old archive's
  7,699 pre-registration positives and future-purchase exclusion claim must not
  be carried forward as findings about this archive.
- Generator source and preference rules are missing: metadata declarations and
  observed samples cannot certify the whole generator as leakage-free. Full
  event history and TEST were deliberately not audited here.
- SplitMeta remains incompatible (six extra fields; n_train/n_valid/n_test are
  purchase-group counts rather than Event split counts). No fields were removed,
  counts repurposed or official metadata invented.
- Historical catalog eligibility for full-catalog retrieval remains uncertified.
  Reload demos rank TRAIN-known catalog IDs with no historical availability filter;
  source sample eligibility does not validate serving-time candidate availability.
- Repeat-purchase policies need agreement: negative sampling excludes previously
  purchased items, while serving/evaluation repeat filtering remains unresolved.
- Impression data/evidence is absent for CTR and nonclick-negative evaluation;
  full event payload was not reopened to recount it. Image coverage remains
  incomplete/unverified for this corrected archive; nested images.zip was not
  opened and the ID-only model uses no images.
- Known-ID-only outcomes do not establish cold-start quality or production
  retrieval quality. No persona/session fusion or Part A/D integration changed.


Verification for this corrected-archive comparison:

- Focused pilot/model/retrieval/artifact pytest: **107 passed** in 5.41 seconds.
  New tests check corrected 34,498-group coverage, timestamped stdout configuration,
  concise logging, diagnostic invariance of BCE trajectories, exact prior population,
  and rejecting the old archive before reading it. Only tiny synthetic fixtures fit
  during tests; no real-data experiment is repeated.
- Ruff lint and format check passed (107 files); `mypy src` passed (70 source files).
- Broader suite excluding the two live Redis files: **238 passed, 1 failed** in
  102.20 seconds. The same preexisting Part D test
  `test_model_loading.py::test_missing_loader_module_falls_back_to_stub` assumes
  the candidate loader is absent, whereas the existing loader requires artifact.json.
  Neither that test nor the production loader was changed. Redis integration was
  not tested. The earlier first focused run emitted a pytest-cache permission
  warning; final runs use `-p no:cacheprovider` and pass without that warning.
- After the report-only timezone wording correction, both checkpoint checksums,
  mapping sizes and exact saved Top-10/300 IDs/scores were rechecked by inference
  only. No refit, test-data access or weights change occurred.
