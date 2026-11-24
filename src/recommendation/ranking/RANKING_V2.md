# DeepFM v2 랭킹 (Stage 2) — 실험 리포트와 런북

작성 C, 2026-11-21. 결정 요약은 `docs/decisions.md` "DeepFM v2 랭킹".

1~9장은 **11/17 데이터**(`models/deepfm/v1`) 기준이다. 11/20 데이터 결과·버전 계획·기각한 v3 실험은 10장에 있다.

## 1. 결과 요약

| 지표 (metrics.py `auc`) | TRAIN | VALID (동결 후 1회) |
|---|---|---|
| DeepFM v2 AUC (position 없음, `Ranker.score`와 같음) | 0.6290 | **0.6184** |
| BCE (학습 목적함수 = log loss) | 0.5780 | 0.5818 |
| 요청 단위 평균 AUC (group AUC) | 0.6054 | 0.5966 |
| 진단: 학습한 position bias를 더한 AUC | 0.6558 | 0.6461 |

- **목표 0.70 미달.** 같은 VALID 행의 비신경망 기준선: dense 피처 LR 0.5793, 이력 일치 휴리스틱 0.5671, 상품 CTR(TRAIN, 평활) 0.5466.
- **상한 (진단 전용):** 시뮬레이터의 실제 view 확률로 매긴 AUC. VALID에서 position 제외 0.7215, position 포함 0.7398. TRAIN holdout에서는 각각 0.7204와 0.7379. 숨은 선호·인기도·persona를 모두 알아도 0.72이므로, 0.70은 상한의 97%다. 이 계산은 `GYEOL-PartC-experiments/2026-11-21-deepfm/scripts/oracle_auc.py`에만 있고, 모델·피처에는 쓰지 않는다.
- leakage 점검: TRAIN과 VALID 차이가 작다(0.629 / 0.618). holdout과 VALID 수치가 비슷하다(0.613 / 0.618). 상한보다 한참 아래다.

## 2. 데이터 출처

- `Downloads/Twotower-20261117T094835Z-1-001.zip` (SHA-256 `8383ab17f5a7242e9066edb6af6acc324b50e1b3dd0a405320382d47f4a63b4a`). 2026-11-21 기준 가장 최근 A 데이터다.
- 읽은 파일: `meta.json`, `ranking_{train,valid}.parquet`, `train.parquet`, `valid.parquet`, `products.parquet`, `users.parquet`.
- **읽지 않은 파일:** `test.parquet`, `two_tower_test.parquet`, `events.parquet`(test 기간 포함), `item_popularity.parquet`(진단 폴더에만 풀었다).
- 분할: train_end 2019-10-10 23:15:14+09:00, valid_end 2019-10-23 09:29:33+09:00.
- ranking_train은 514,220행(요청 51,422개 × 10), ranking_valid는 64,490행. CTR 28.8%, purchase ⊂ click.
- 라벨(A `scripts/build_ranking_samples.py`):
  - `clicked`: 같은 세션에서 노출 이후 같은 상품을 view하면 1이다. 그 view는 직전 노출 1건에 귀속한다.
  - 구간 끝 이후의 반응은 세지 않는다.
  - 비클릭 노출이 negative다(명세 "impression 후 비클릭").

## 3. 모델

`logit = bias + linear + FM + DNN` (+ 학습 때만 position bias)

- **필드 29개**, 필드마다 k=16 벡터를 둔다. FM과 DNN이 같은 벡터를 쓴다.
  - **단일 범주 9개:** user_id, age_group, gender, product_id, 대·중·소분류, 색상, 가격 분위(10).
    - 최종 모델은 ID 임베딩을 끈다. 테이블은 missing 행만 남는다.
  - **다중 범주 4개:** 최근 조회 20개의 대분류·소분류·색상·가격 분위를 masked mean으로 풀링한다.
    - 후보 속성과 같은 테이블을 쓰므로, FM 내적이 "조회한 것"과 "후보"의 유사도가 된다.
  - **수치 16개:** 로그 가격, 최근 조회와의 대·중·소분류·색상·가격 분위 일치 비율, 세션 클릭과의 소분류·색상 일치, 가격 차이, 이전 조회 여부, 이력 유무, log 이벤트 수, log 조회 수, log 세션 클릭 수, 신상품(7일) 여부, log 상품 나이.
    - TRAIN 통계로 표준화하고, 통계는 아티팩트에 저장한다.
- **FM:** `0.5·Σ_k[(Σ_f e_fk)² − Σ_f e_fk²]`.
- **1차:** 필드별 스칼라 가중치(다중 필드는 풀링, 수치는 w·x).
- **DNN:** 464(29×16) → 128 → 64 → 1, ReLU, dropout 0.1.
- **index 0** = missing/unknown. padding 행은 0으로 고정한다(gradient 없음). 카탈로그에 없는 ID는 중립 행으로 처리한다.
- **position:** 순위 1~10마다 bias 스칼라를 둔다. 노출 로그의 순위 편향을 흡수하는 데만 쓴다. 서빙 점수는 position 없이 내므로 같은 사용자 안에서 순위 정보가 섞이지 않는다.
- **학습:** Adam(lr 1e-3, wd 1e-6), batch 2048, BCE, 5 epochs, seed 42(`get_seed`), 스레드 4, CPU.

### 학습·서빙 일치 (leakage 방지)

- 학습 행의 사용자 상태는 `src/features/updater.py`(C FeatureUpdater)로 만든다. 그 사용자의 이벤트 중 **노출 시각보다 앞선 것만** 시간순으로 적용한다.
- D `InMemoryFeatureStore`에 같은 이벤트를 넣은 결과와 같다(테스트 `test_replay_is_strictly_before_request_and_matches_d_feature_store`).
- 노출의 반응(라벨)은 노출 이후이므로 자기 라벨을 보지 않는다.
- 서빙은 `deps.feature_store.get(user_id)`로 같은 상태를 읽는다. 인코딩 함수 `RankingEncoder.encode_request`는 학습과 서빙이 하나를 같이 쓴다.
- vocabulary·가격 분위·표준화는 적합 행에서만 만든다(holdout 선택 때는 TRAIN 앞 80%, 최종은 TRAIN 전체).

## 4. 선택 절차 (VALID 미사용)

TRAIN의 마지막 20%를 시간순 holdout으로 두고, 앞 80%로 학습했다. 1·2라운드 변형은 미리 정해 두고 돌렸다. 각 epoch의 holdout AUC로 early stopping했다.

| 실행 | 바꾼 것 | best epoch | holdout AUC |
|---|---|---|---|
| h1 | 기본(ID 포함) | 1 | 0.6081 |
| h2 | lr 3e-4 | 2 | 0.6031 |
| h3 | wd 1e-5 | 1 | 0.6079 |
| h4 | wd 1e-4 | 2 | 0.6112 |
| h5 | id_min_count 5 | 1 | 0.6086 |
| **h6** | **ID 임베딩 제외** | **5** | **0.6133** |
| h7 | lr 3e-4, wd 1e-5, dropout 0.3 | 2 | 0.6058 |
| h8 | dim 8, wd 1e-5 | 1 | 0.6074 |
| h9 | ID 제외 + wd 1e-4 | 5 | 0.6132 |
| h10 | ID 제외 + dim 32 | 4 | 0.6133 |
| h11 | ID 제외 + position bias 없음 | 4 | 0.6128 |

- holdout 기준선: dense LR 0.5760, 휴리스틱 0.5641, 상품 CTR 0.5419.
- ID 임베딩을 넣으면 1 epoch 뒤 과적합한다. holdout 상품의 노출 수 중앙값이 4라 ID로 배울 것이 적다.
- ID를 뺀 변형은 모두 0.613 근처에서 평탄하다. 그래서 가장 단순한 h6을 동결했다.
- `id_embeddings` 플래그로 바꾼 뒤 기본 설정으로 다시 돌려 0.61326(5 epoch)이 재현되는 것을 확인했다.

## 5. 0.70 미달 진단

- **클래스 불균형:** 양성 28.8%로 심하지 않다. AUC는 비율에 불변이다.
- **leakage:** 위 점검대로 징후가 없다. 수치가 높은 쪽이 아니라 낮은 쪽이다.
- **수렴:** 학습 BCE가 0.590 → 0.570으로 안정적으로 내려가고, holdout AUC도 평탄하게 수렴한다.
- **피처 희소성:** 상품 86k개, 노출 수 중앙값 4. 사용자 단서는 FeatureStore의 최근 조회 20개뿐이다(cart·purchase 이력은 계약상 FeatureStore에 없다).
  - VALID 사용자 중 TRAIN 랭킹 행이 있는 사람은 57%다.
- **분포 차이:** TRAIN과 VALID의 CTR·순위별 CTR이 거의 같다(A ranking_meta).
- **구조적 원인:** 시뮬레이터 view 확률은 base 0.17에 선호 대분류·소분류, 선호 색상, 선호 가격대, 인기도, persona, 순위를 더한 것이다.
  - 이것을 다 알아도 position 제외 AUC가 0.72다.
  - 관측 피처로 숨은 선호를 추정하면 그중 일부만 회복된다.
  - 목표를 맞추려면 (a) 시뮬레이터 반응 강도 조정(A), (b) 목표 해석 변경(position 포함 등), (c) 현재 값과 상한을 함께 보고하는 것 중 팀 결정이 필요하다(decisions.md 미결).
  - 라벨이나 지표를 바꿔 맞추지는 않았다.

## 6. 아티팩트

- `models/deepfm/v1/` (git 제외): `tensors.npz`, `artifact.json`(format_version 2, encoder 상태 포함), `meta.json`.
  - `meta.metrics` = VALID auc·bce, `meta.params` = 설정 전체와 epochs.
- **CURRENT는 쓰지 않았다.**
- 활성화 계획(승인 후): `models/deepfm/CURRENT`에 `v1`을 쓴다(임시 파일 + rename). 서빙 `ModelSet.refresh()`가 다시 로드한다. 롤백은 CURRENT를 지우면 stub으로 돌아간다.
- `meta.data.valid_end = 2019-10-23 09:29:33+09:00`이므로, 오프라인 러너는 `as_of >= valid_end`일 때만 이 버전을 로드한다(D 가드, 테스트로 확인).
- 체크섬은 `artifact.json`의 `tensors_sha256`이다. 로드할 때 검증한다.
  - tensors.npz `4a4743f8b127a79211f770da732b97afecd7598e3c112e2e452936db720ad5e5`
- `meta.git_commit` = `3e50f88`(로컬 커밋, push 전). 이 PR 브랜치에서는 그 커밋을 공용 설정 PR 위로 옮겨 `323fae9`가 됐다.
  - 두 커밋의 차이는 `configs/config.yaml`의 `session_gru` 섹션뿐이고, DeepFM 소스는 같다.
  - 같은 명령으로 다시 학습하면 tensors.npz가 비트 단위로 같다(확인함).

## 7. 런북

```bash
# 데이터: A ZIP에서 test·events·item_popularity를 뺀 파일을 한 폴더(D)에 둔다
# 1) 선택 (TRAIN 내부 holdout, VALID 미사용)
PYTHONHASHSEED=42 uv run python -m src.recommendation.ranking.train_v2 holdout --data-dir D --out runs/h
#    변형은 --set key=value (예: --set weight_decay=0.0001 --set id_embeddings=true)
# 2) 최종 (TRAIN 전체 학습, VALID 1회 평가, 아티팩트 작성, CURRENT 미변경)
PYTHONHASHSEED=42 uv run python -m src.recommendation.ranking.train_v2 final --data-dir D --out runs/f \
    --epochs 5 --version 1 --models-dir models
```

- 실행 시간(CPU 4스레드): holdout 약 1.5분, final 약 2분(피처 재생 약 40초).
- 설정은 `configs/config.yaml`의 `deepfm` 섹션이다. **공용 설정 제안이라 승인이 필요하다.**
- 서빙은 `deps.feature_store`가 필요하다. D 서빙은 이미 `ModelDeps.feature_store`를 넘기므로 D 코드 변경은 없다. 로더가 format v2를 자동으로 고른다.

## 8. Part D 호환 확인

- **실제 로더 체인:**
  1. 프로세스 A: Two-Tower v4 loader로 VALID 사용자 50명의 Top-300 후보를 만들었다(as_of train_end 스토어, FAISS).
  2. 프로세스 B: `ranking.loader.load`로 채점했다(torch).
  - Windows OpenMP 충돌을 피하려고 FAISS와 torch를 다른 프로세스에서 돌렸다.
  - 점수 개수, 역순 입력 일치, 단건 입력 일치(1e-6)를 모두 통과했다.
- **지연:** 후보 320개(300 + 신규 상품 20)를 warm-up 10회 뒤 100회 측정했다. p50 3.0ms, p95 3.3ms, max 3.5ms(torch 4스레드, InMemoryFeatureStore). Redis 조회 1회가 더해진다(D 예산 10ms).
- **테스트:** `tests/test_deepfm_v2.py`가 D `ModelSet`으로 v2를 로드하고, as_of leakage 가드를 확인한다.
- **D(강석님)에게 알릴 점:**
  - DeepFM v2는 `score()`마다 `deps.feature_store.get(user_id)`를 1회 호출한다. 추천 요청 하나에 FeatureStore 조회가 2회가 된다(recommender 1회 + ranker 1회).
  - 1회로 줄이려면 `RankingContext`에 `OnlineUserFeatures`를 싣는 계약 변경이 필요하다. 이번에는 제안하지 않았다.
  - 오프라인 러너의 as_of 스토어가 시점 조회를 지원해야 VALID/TEST 평가에서 미래 이벤트가 섞이지 않는다(recommender.py TODO(D)).

## 9. 한계

- VALID AUC 0.6184로 목표 0.70 미달이다(상한 0.7215).
- log loss는 metrics.py에 없어 학습 목적함수(torch BCE)로 보고했다. 공식 지표로 쓰려면 A가 metrics.py에 추가해야 한다.
- cart·purchase 이력, 장기 선호는 FeatureStore 계약 밖이라 쓰지 않았다.
- `meta.git_commit`의 의미는 6장을 본다.

## 10. 11/20 데이터 결과와 버전 계획

### 11/20 데이터 (A ZIP `Twotower-20261120T172845Z-1-001.zip`)

- ZIP SHA-256: `aaabc2bd05b8993a1bfaf79aa1ba2f2ce64a2ea7c9e45b4043f7b6323e2ba3e9`
- 분할 경계: train_end 2019-10-12 06:59:23+09:00, valid_end 2019-10-23 20:54:09+09:00
- 무결성 확인(test 미사용):
  - A `build_samples`로 랭킹 라벨이 완전히 재현된다.
  - 현재 main 시뮬레이터의 반응 모델이 TRAIN 클릭률과 일치한다.
  - `generation_meta.json`은 11/17 사본이라 갱신이 필요하다(A).
- 설정·코드는 같고, epoch만 새 TRAIN 내부 holdout에서 다시 골랐다(4).

| | TRAIN 내부 holdout | VALID (동결 후 1회) |
|---|---|---|
| AUC | 0.6240 | **0.6192** |
| BCE | 0.5797 | 0.5873 |
| 요청 단위 AUC | 0.6037 | 0.5992 |
| 기준선 dense LR / 이력 휴리스틱 / 상품 CTR | 0.587 / 0.576 / 0.547 | 0.585 / 0.575 / 0.548 |

- 시뮬레이터 진단 상한(엄밀한 상한 아님): VALID position 제외 0.7206, 포함 0.7382.
- 11/17 모델(v1)을 11/20 VALID에 그대로 적용하면 0.6132다(전이 진단, 같은 데이터 비교 아님).
- 서빙 호환:
  - Two-Tower v4 Top-300 후보 50명을 채점했고 순서가 유지됐다.
  - D `ModelSet`이 사본을 로드했다.
  - 서빙·학습 점수 차이는 최대 5.6e-17, 후보 320개 p95 3.55ms.

### 버전 계획

- 11/20 실험 아티팩트는 `models/_experiments/nov20-experiment/deepfm/v1`에 있다(서빙 경로 밖).
  - tensors.npz `b4d5669c44f045cf569ec8e09c1fc9e377c4b745502a9d6161d98acb7d30bd73`
- **11/20을 공식 데이터로 정하면 `models/deepfm/v2`로 만든다.** `v1`(11/17)은 덮어쓰지 않는다.
  - 버전 디렉터리 이름이 meta와 맞아야 해서 실험 폴더를 이름만 바꿀 수는 없다.
  - 방법: 같은 명령을 `final --epochs 4 --version 2`로 실행한다(결정적이라 같은 가중치가 나와야 한다). 이 실행에서도 VALID 평가가 1회 기록된다.
  - 이 작업과 CURRENT 활성화는 팀 승인 후에 한다.

### 기각한 v3 실험 (최근 조회-후보 상호작용 피처 13개)

- 사전 등록한 승격 기준:
  - TRAIN holdout AUC +0.003 이상
  - 요청 단위 부트스트랩 95% CI 하한 > 0
  - 요청 단위 AUC 비감소
- 결과: holdout 0.62299 vs v2 0.62404, 차이 95% CI [−0.0019, −0.0002]로 **실패**했다. VALID는 평가하지 않았다.
- 코드는 이 PR에 넣지 않는다(로컬 `c/deepfm-history-interactions`만).
- TRAIN 기간 장기 프로필(cart·purchase 포함) 피처도 학습·서빙 차이 때문에 holdout에서 오히려 나빠져(LR 0.553 < 0.587) 쓰지 않는다.
