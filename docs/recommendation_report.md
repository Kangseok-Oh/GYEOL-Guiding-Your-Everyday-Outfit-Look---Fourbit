# GYEOL | Part C 추천 모델 개발 및 검증 보고서

정승현 · Fourbit · 산학프로젝트 · 2026.12.03

> 작성 기준: main `03bba14` (2026-12-03). 11/28 최종 VALID 재현 결과에 최종 TEST(#104), A/B(#102·#106), CT 학습 구간 수정(#105)과 D의 CT 시연(#107)을 더했다. VALID 표는 그대로 두고, TEST·A/B·CT 시연은 별도 표로 구분한다. TEST·A/B·지연 시간은 C가 직접 실행한 값이 아니라 저장소에 머지된 각 역할의 리포트를 인용한 것이다.
>
> 2026-12-04 갱신 (main `4e67203`): W9 A↔C 최종 교차 검증의 C 측 결과를 [9장](#9-w9-최종-교차-검증-a--c)에 더하고, A의 데이터·평가 리포트와 NDCG 분석을 맞췄다(3장 이슈 3, 4.2절, 7장). 모델·설정·TEST 데이터는 바꾸지 않았다.

## 1. 프로젝트 개요와 개인 기여

GYEOL(Guiding Your Everyday Outfit Look)은 의류 상품의 멀티모달 검색과 개인화 추천을 결합한 시스템이다. Part C는 대규모 상품 중 추천 후보를 빠르게 찾고, 클릭 가능성을 추정하며, 현재 세션의 관심 변화를 반영하는 추천 모델을 담당했다. 단순 모델 구현에서 끝나지 않고 학습 데이터 처리, 모델 로더, 버전 관리, 운영 재학습 Job과 검증까지 연결했다.

| 담당 산출물 | 구현 내용 |
|---|---|
| Two-Tower v6 | 사용자/상품 임베딩, sampled softmax 및 보조 셀 예측 손실, FAISS HNSW 후보 검색 |
| DeepFM v3 | 선형·FM·DNN 상호작용, 이력 기반 피처, 과거 상품 CTR, 클릭 확률 추정 |
| Session GRU v2 | 최근 조회 순서의 64차원 임베딩, 다음 조회 카테고리 셀 예측 |
| 장·단기 선호 결합 | GRU 확률을 활용한 후보 확장·순위 보정, weight 0.2 제안 및 검증 |
| 학습·서빙 연동 | 시간순 피처 재현, 아티팩트 및 로더, ModelSet 호환, 체크섬 |
| Continuous Training | 트리거 요청 처리, 신규 로그 학습, 검증 및 신규 버전 발행 |

역할 경계: A는 시뮬레이터·데이터·공식 평가, B는 검색·A/B, C는 추천 모델·학습 및 재학습, D는 서빙·Redis·재랭킹·CT 트리거/활성화 담당. 노출 벌점, cold-start 라우팅, 신규 상품 후보 주입, 모니터링 구현을 C 단독 성과로 보고하지 않는다.

## 2. 시스템 구조와 설계 선택

```mermaid
flowchart LR
    H[장기 조회 이력 및 사용자 속성] --> U[User Tower]
    P[상품 속성] --> I[Item Tower]
    I --> F[FAISS HNSW]
    U --> T[Top-300 후보 생성]
    F --> T
    S[현재 세션 순서] --> G[GRU 다음 셀 확률]
    G --> T
    T --> R[DeepFM 클릭 확률 랭킹]
    N[신규 상품 후보 주입 · D] --> R
    R --> D[재랭킹 · D: 다양성·노출 벌점·MAB]
    CS[cold start 인기·트렌딩 폴백 · D] --> D
    D --> O[추천 결과]
    O --> L[행동 로그]
    L --> C[CT 트리거 · D → 재학습 · C]
    C --> V[검증된 신규 버전 발행]
    V --> A[수동 활성화 · D]
```

전체 상품을 정밀 랭킹하면 요청마다 계산해야 할 상품이 너무 많다. Two-Tower의 상품 벡터는 미리 계산해 인덱스에 넣고, 요청 시에는 사용자 벡터와 근접한 후보만 검색한다. DeepFM은 그 후보에 대해 상호작용을 계산한다. 후보 단계는 Recall, 랭킹 단계는 클릭 확률, 재랭킹은 다양성·노출·탐색의 균형이라는 서로 다른 목적을 가진다. GRU는 장기 이력만으로 놓치기 쉬운 현재 세션의 관심을 보완한다. 이력이 `cold_start_min_events` 미만인 사용자는 후보 생성·랭킹을 건너뛰고 D의 폴백 목록이 재랭킹으로 바로 들어간다(decisions.md D "cold start 폴백").

### 2.1 Two-Tower: 후보 검색

- User Tower: 최근 조회 20개, 연령대, 성별. Item Tower: 대·중·소분류(셀), 색상, 가격 분위/로그 가격. 임베딩 32차원. 셀은 대분류와 소분류의 조합이다. 상품 ID만 외우는 방식 대신 상품 속성과 행동 이력을 활용한다.
- 학습은 구매 양성과 균등 랜덤 네거티브 1:4 sampled softmax, 구매 카테고리 셀 예측 CE 보조 손실(가중치 1.0)을 사용한다. 보조 손실은 기존 셀 임베딩·bias를 공유한다.
- FAISS HNSW로 근사 최근접 검색한다(M=32, efSearch=512). 후보 300개 규모를 정밀 랭킹에 전달한다. 정확 검색 대비 일부 Recall 손실을 감수하되 지연을 낮춘다.
- 냉시작은 D의 인기·트렌딩 폴백으로 처리한다. 사용자 이력 없이 신뢰할 만한 개인화 벡터를 만드는 문제를 모델만으로 해결했다고 주장하지 않는다.

임베딩 32차원과 보조 손실 가중치 1.0은 학습 실행 인자로 기록했고 `configs/config.yaml`의 `two_tower.embedding_dim`(16)은 바꾸지 않았다(decisions.md C "Two-Tower 보조 셀 예측 손실 (v4)"). 실제 값은 `models/two_tower/v6/meta.json`의 `params.train`에 있다.

### 2.2 DeepFM: 클릭 가능성 랭킹

DeepFM은 `logit = bias + linear + FM + DNN` 구조다. 1차 효과, 2차 피처 상호작용, 비선형 조합을 함께 학습한다. 예를 들어 사용자의 최근 색상·가격대·카테고리 선호와 후보 상품의 속성 일치 여부를 반영한다. 노출 이후 실제 조회를 양성, 비클릭 노출을 음성으로 사용한다. position은 학습 시 nuisance bias로만 처리하고 서빙 점수에 넣지 않는다. user_id/product_id 직접 임베딩, 숨은 persona·잠재 선호·시뮬레이터 고유 매력도는 모델 입력으로 사용하지 않는다.

최종 v3의 핵심 추가 피처는 상품별 과거 클릭률이다. CTR은 `CTR_i = (click_i + alpha * prior)/(impression_i + alpha)` 형태로 평활화해 노출이 적은 상품의 극단적인 비율을 완화한다. 학습 행은 해당 노출보다 이전에 관측 가능한 클릭만 사용하며, 검증/서빙은 TRAIN 종료 시점의 고정 스냅샷을 사용한다. 미관측 상품은 전역 prior(약 0.324)를 사용한다. 이 피처는 사용자가 실제로 관측할 수 있는 행동 데이터에 기반한다.

### 2.3 GRU: 단기 세션 관심

최근 20회까지의 세션 조회를 순서대로 입력한다. 각 클릭의 대분류·셀·색상·가격 분위 임베딩(각 16차원)을 GRU(hidden 64)에 전달해 다음 조회 셀을 예측한다. 상품 단위 재조회가 매우 희소한 초기 데이터에서 카테고리 단위 예측이 더 적절했다. 빈 세션·미등록 상품·세션 초기화·패딩을 처리하고, `encode()`와 `interest()`를 제공한다.

장기/단기 결합은 Two-Tower 후보 생성 단계에서 수행한다. 기본 점수 s에 `w * (log P_GRU(cell|session) - log P_TT(cell|user))`를 더해 카테고리 분포를 보정한다. GRU 상위 3개 셀에서 각각 최대 100개 후보를 추가하는 방식도 사용한다. 추가 후보를 합친 뒤 결합 점수 상위 n개(300)만 넘기므로 후보 수는 늘지 않는다. 같은 셀 내 Two-Tower 순서는 보존하고, DeepFM 점수와 API 점수의 의미는 그대로 유지한다. w는 확률 혼합비가 아니라 경험적 보정 강도다(샘플링 학습 점수의 calibration 한계). GRU 미로드·빈 세션·w=0은 기존 동작으로 돌아간다. 이 설정은 #89로 main에 활성화되어(`two_tower.session_fusion`: weight 0.2, top_cells 3, per_cell 100) 아래 TEST·A/B의 full_pipeline에 포함되어 있다.

### 2.4 모델 버전과 재학습

모델은 `models/<model>/v<N>/`에 저장하고 가중치, vocabulary, 인덱스, 메타데이터 및 필요한 스냅샷을 함께 제공한다. 로더 계약(`src/contracts/model_registry.py`, 모델별 `load(version_dir, meta, deps)`는 C 구현)과 D의 ModelSet으로 검증하며 CURRENT는 활성 버전을 가리킨다. CT는 기존 학습기를 재사용하며 스테이징, 로더 검증, 신규 버전 발행을 수행한다. 같은 요청의 중복 처리와 동시 실행(잠금 파일)을 막고, 실패한 모델은 발행하지 않으며, 결과에 `validated_combination`을 기록한다. **재시도는 자동이 아니다.** 운영자가 `--retry`로 직접 다시 실행하고, 실패한 모델만 다시 학습하며, 학습 구간 지문이 달라졌으면 거부한다. 학습 시간 제한(기본 없음)과 비정상 종료 뒤 남은 잠금 파일 정리도 수동이다. 자동 품질 개선을 가정하지 않고 D가 비교 평가 뒤 활성화를 결정한다. 발행과 활성화를 분리해 실패한 학습이 운영 모델을 바꾸지 않도록 했다.

## 3. 주요 문제 해결 과정

### 이슈 1. 높은 학습 정확도와 낮은 전체 카탈로그 Recall

초기 Two-Tower는 랜덤 네거티브 4개와의 비교에서는 양성이 약 94% 우세했지만 전체 카탈로그 양성 순위 중앙값은 약 1,230위였다. 쉬운 음성 몇 개를 이기는 목표가 실제 대규모 검색과 일치하지 않았다. 사용자 관심 셀을 명시적으로 학습하는 보조 CE를 추가했다. 셀 임베딩과 bias를 공유하여 별도 모델을 늘리지 않았다.

11/17 동일 데이터 warm 사용자 비교에서 이전 신경망 0.2486 → v4 0.3035(Recall@300). 정확 검색은 0.3187, efSearch 512는 0.3035로 속도/품질 절충을 확인했다. 비교용 휴리스틱 V2X는 0.3724로 더 높았다. 신경망이 항상 더 우수하다는 주장을 하지 않고 명세의 학습 구조, 모델 연동, 일반화 가능성을 고려해 Two-Tower를 유지했다. 11/20 v5는 해당 VALID 0.3304였고, 11/24 v6는 다른 데이터이므로 단순한 버전별 상승/하락으로 비교하지 않는다.

### 이슈 2. DeepFM AUC 0.70 목표가 잘 오르지 않음

11/20 데이터에서 VALID AUC 0.6192였다. 모델이 실제로 학습하는지 LR·이력 휴리스틱·상품 CTR 기준선과 비교했다. 이력 상호작용 피처 13개 추가 실험은 TRAIN holdout 0.62404 → 0.62299로 악화되어 기각했다. 과거 상품 통계 5종을 추가한 초기 실험도 +0.0007 수준으로 사전 개선 기준을 넘지 못했다. 피처 수를 늘리는 것만으로 해결되지 않았다.

시뮬레이터 진단에서 숨은 가격 선호·색상 선호 등을 제공하면 AUC가 증가했지만, 실제 서비스에서는 관측할 수 없으므로 사용하지 않았다. 위치 효과 및 내부 클릭 확률(oracle)도 진단 전용으로 한정했다. 실제 로그(RetailRocket)에서는 상품 단위 클릭 차이가 크다는 점을 근거로 시뮬레이터에 상품 고유 매력도(σ=1.3)를 추가했다(D 제안·작성 #80, `src/simulator/`, decisions.md A "상품 고유 매력도"). 생성 시점의 숨은 값을 모델에 주는 대신 노출·클릭 기록으로 과거 CTR을 추정했다(C의 #77).

11/24 동일 데이터에서 기존 DeepFM 0.6270 → 최종 0.7267(+0.0997, 95% CI [0.0949, 0.1045]). CTR-only 진단 AUC 0.7126. 추가 통계 5종은 CTR 단일 피처 대비 +0.0004여서 채택하지 않았다. 학습/서빙 동일 피처 검증 및 시간순 클릭 집계로 미래 정보 사용을 방지했다. 이 개선은 새 시뮬레이션 조건에서의 비교이며 실제 서비스 AUC를 보장하지 않는다.

### 이슈 3. 추천 NDCG와 Coverage가 낮음

11/26 통합 VALID에서 NDCG@50 0.0428, Coverage 0.0981이었다. 랭킹 AUC가 높아도 구매 상품이 후보에 없거나 상위 50개 밖에 있으면 NDCG가 낮다. 진단에서 구매 상품 약 67%가 raw Two-Tower top-300에 없었고 warm 사용자 약 52%는 구매 상품 후보가 하나도 없었다. 후보 내 구매 상품의 중앙 순위는 약 75위였다. 후보 집합에서 완벽한 순서를 가정한 oracle NDCG 0.297과 실제 0.043 차이는 랭킹에도 개선 여지가 있다는 뜻이다. oracle은 배포 가능한 모델이 아니다.

또한 DeepFM이 높은 과거 CTR 상품에 집중하면서 Coverage가 감소했다. D가 #79 노출 벌점 재랭킹(가중치 1.2, 요청 기반 반감기 10,000)을 구현했다. C는 병목 분석과 실제 아티팩트 통합 검증에 기여했다. 동일 11/24 모델 기준 fusion off의 Coverage는 0.2253, 최종 w=0.2는 0.2298로 목표를 넘었다. NDCG는 VALID 0.0471, 최종 TEST 0.0527로 목표 0.08 미달이다(4.2절).

**A 리포트와 맞춘 해석 (12/04).** A의 데이터·평가 리포트(`docs/data_evaluation_report.md`, A PR 머지 전 브랜치 `a/data-evaluation-report` `f66d506` 기준)는 같은 TEST에서 숨은 취향을 아는 오라클 NDCG@50이 0.113, as_of 이전 로그만 쓰는 규칙 기준선이 0.073이라고 보고한다. 따라서 **NDCG 미달은 데이터가 허락하는 상한 때문이 아니라 모델 쪽 원인이다.** 이 로그 기준선은 Recall@300(0.353 vs 0.346), HitRate@50(0.263 vs 0.241), NDCG@50(0.073 vs 0.053)에서 모두 최종 모델보다 높다. 다만 이 기준선은 시뮬레이터가 취향을 만드는 세 축(소분류·색상·가격대)을 그대로 점수로 쓰고 검색 이벤트도 이력에 넣는 "구조를 아는 기준선"이다(A 리포트 5.1). 이 수치는 A의 `scripts.estimate_ceiling` 결과를 인용한 것이고 C가 재현하지 않았다.

모델 쪽 원인으로 C가 근거를 가진 것은 두 가지다. ① 후보 누락: VALID 진단에서 구매 상품 약 67%가 Two-Tower top-300 밖이었다. ② 후보 내 순위: 후보 안 구매 상품의 중앙 순위가 약 75위였고, 같은 후보에서 순서만 완벽히 맞춘 oracle NDCG(0.297)와 실제(0.043)의 차이가 크다. 랭킹이 클릭(노출 후 조회)을 목표로 학습했고 NDCG 정답은 구매라는 **목표 불일치는 기여했을 수 있는 요인**이지만, 이를 분리한 실험은 하지 않아 주원인으로 단정하지 않는다. 데이터 동결 합의에 따라 추가 목표 맞춤 튜닝은 하지 않았다.

### 이슈 4. GRU 구현 후에도 추천 결과가 바뀌지 않음

초기 GRU 출력은 API session_interest 표시에만 쓰였다. 명세는 장기·단기 관심을 실제 추천에 결합하라고 요구하므로 후보 생성에 확률 보정 및 후보 확장을 연결했다(#86). 처음 w=0.5로 기능을 검증했으나 추천 변화가 과도할 수 있어 TRAIN 200명 통제 실험에서 여러 weight를 비교했다. 이전 보고의 96.6% → 25.8%는 Jaccard였으며, intersection/50 기준 97.1% → 36.5%로 정정했다. DeepFM 피처 상태·MAB 난수·노출 카운터를 통제해 비교했다.

아래 표의 클릭은 평소와 다른 카테고리를 누른 세션이고, 목록 유지는 최종 50개의 w=0 대비 겹침(intersection/50)이다.

| w | 1회 클릭 후 목록 유지 | 3회 클릭 후 목록 유지 | 장기 선호 비율 변화(3회) | 실제 이력에도 클릭 반영 시 세션 셀 비율 |
|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 기준 | 6.0% |
| 0.2 | 87.2% | 84.3% | -0.5%p (CI -1.4~+0.3) | 12.0% |
| 0.3 | 80.7% | 74.9% | -3.1%p (CI -4.7~-1.5) | 16.5% |
| 0.5 | 59.8% | 43.4% | -21.8%p | 26.5% |

D의 공식 VALID에서는 w=0.3의 NDCG 0.0486이 가장 높았으나, 0.2의 0.0471과 차이가 작고 장기 선호 유지에는 0.2가 더 안정적이었다. 두 실험을 함께 근거로 보수적인 초기값 0.2를 선택했다(#89, decisions.md C "세션 결합 활성화 (w=0.2)"). 이는 온라인 최적값의 증명이 아니다. w가 매우 작아도 후보 확장이 활성화되어 0 부근에서 출력 변화가 불연속적이라는 한계와 노출 벌점 자체의 목록 변동을 기록했다. 실험은 TRAIN 기반 구성 세션이며 독립 일반화 평가가 아니다. 이 설정은 VALID 결과를 보고 정했으므로 4.1절 VALID 수치에는 선택 편향이 있다.

### 이슈 5. CT가 실행되어도 신규 로그가 학습되지 않음

첫 CT Job(#87)은 기존 학습기와 A의 전체 8:1:1 분할을 재사용했다. D의 시연에서 새 이벤트가 대부분 valid/test에 들어가 새 모델이 기존과 같은 TRAIN을 학습한다는 문제가 발견됐다. 또한 request cutoff를 신규 로그 계산 기준으로 사용하면 학습되지 않은 이벤트도 다음 카운트에서 사라질 수 있었다. 별도 CT 학습 구간 정책을 구현했고 #105(`268121d`, 11/30)로 main에 머지됐다(decisions.md C "CT 학습 구간"). 기존 평가용 8:1:1은 변경하지 않았다.

CT는 최신 신규 로그 중 최대 트리거 임계값(10,000건)만 8:1:1 경계 규칙으로 나누고, 그 앞의 전체 구간을 학습에 포함한다. 합성 데이터에서 100,000 신규 이벤트 중 0 → 98,000건 학습, 약 2,000건은 검증/테스트 꼬리로 남겨 다음 트리거에서 다시 집계된다. `params.retrain.cutoff`는 실제 train_end로 기록하며 요청 시각·관측 watermark는 별도 필드로 둔다. D는 이 의미 변경을 README와 decisions.md D 행 "CT 트리거 대기·신규 로그 기준"에 반영했다(#107).

| 합성 회귀 실험 (#105) | 수정 전 | 수정 후 |
|---|---:|---:|
| 신규 이벤트 학습 | 0 | 98,000 / 100,000 |
| 신규 구매(Two-Tower) | 0 | 9,807 |
| 신규 노출(DeepFM) | 0 | 58,880 |
| 신규 조회(GRU) | 0 | 29,313 |
| 신규 로그 재집계 | 0 | 약 2,000 |

별도 합성 스모크에서 실제 세 학습기(1 epoch), A의 전처리, ModelSet 검증 및 발행까지 수행했고 12,065건 중 10,059건이 신규 학습에 반영됐다(C 로컬 실행 기록. #105 본문에는 통과 여부만 있고 건수는 없다). CURRENT는 변경하지 않았다. 짧은 valid는 sanity check로만 해석한다.

**D의 CT 시연 결과 (`docs/ct_report.md`, #107).** 11/30 D가 main `73cf55c` + #105 코드로 모니터 → 재학습 요청 → 재학습 → 비교 → 활성화 → 재모니터 전 과정을 오류 없이 실행했다. 신규 로그는 운영 버전 데이터 끝 이후의 배치 로그 마지막 10%(= 최종 TEST 기간)이며, TEST 1회 평가(#104, 11/30 09:41 측정) 뒤에 실행됐다.

| 항목 (D 시연) | 값 |
|---|---|
| 신규 로그 / 학습 반영 | 100,000건 / 97,993건 (미학습 2,007건은 활성화 뒤 다시 집계됨) |
| 발행 버전 | Two-Tower v7, DeepFM v4, 세션 GRU v3 (약 15분, Two-Tower 661초) |
| 운영(v6/v3/v2) vs 재학습(v7/v4/v3) A/B, full_pipeline 1,020명 | 구매 고객 비율 86.47% → 87.25% (+0.78%p, 95% CI −2.15~+3.72, p = 0.60) |
| 실시간 로그 채점 (`compare`) | HitRate@50 0.807 → 0.713. 운영 버전에 유리하게 치우친 방법이라 판단에 쓰지 않음 |

따라서 **신규 로그를 학습하는 것은 확인됐지만, 재학습으로 성능이 좋아졌다는 증거는 없다**(A/B 차이 없음). 시연에서 D가 CURRENT를 v7/v4/v3로 바꾼 것은 시연 환경의 활성화 절차 확인이며, 최종 제출 모델은 아래 TEST·A/B에 쓰인 v6/v3/v2다.

## 4. 시험 및 검증 결과

데이터 분할, 지표 정의와 계산식, 시드·설정값, 측정 환경은 [부록. 평가 프로토콜](#부록-평가-프로토콜)에 있다.

### 4.1 최종 승인 모델 기준 VALID (11/28)

11/24 appeal1.3 데이터, Two-Tower v6 / DeepFM v3 / GRU v2, seed 42, 노출 벌점 및 GRU w=0.2. 1,295명 구매 사용자 기반 통합 평가, Recall은 공식 warm 집단(기존 통합 평가 기준 1,013명). D의 결과와 C의 독립 실행 결과가 소수점 4자리까지 일치했다. TRAIN 이벤트만 평가 시점의 피처 상태 재생에 사용했다. 아래 수치는 TEST 결과가 아니며, w=0.2 선택에 쓰였으므로 선택 편향이 있다.

| 지표 | 목표 | fusion off (D) | 최종 VALID | 판정(점추정) |
|---|---:|---:|---:|---|
| Recall@300 (warm) | ≥0.30 | 0.3055 | 0.3345 | 충족 |
| Ranking AUC | ≥0.70 | 0.7267 | 0.7267 | 충족 |
| HitRate@50 | ≥0.20 | 0.2162 | 0.2193 | 충족 |
| NDCG@50 | ≥0.08 | 0.0458 | 0.0471 | 미달 |
| Coverage@50 | ≥0.20 | 0.2253 | 0.2298 | 충족 |
| 후보 생성 p95 | ≤100ms | — | 5.0ms | 로컬 충족 |
| 추천 API p95 (warm) | ≤200ms | — | 26.0ms | 로컬 충족 |

정량 목표 7개 중 6개가 VALID/로컬 점추정에서 충족했다. API는 실제 HTTP 10회 warm-up + 100회 측정, cold p95 3.7ms. 이 지연은 C 로컬(메모리 FeatureStore, 검색 stub)에서 잰 값이고, Docker·Redis 환경의 공식 측정은 4.4절이다. 검색 인덱스가 없는 로컬 환경의 검색 stub 실패는 추천 지연 결과와 구분한다. 서로 다른 시점의 API 지연을 인과적인 속도 개선으로 주장하지 않는다.

GRU v2 독립 VALID 다음 셀 예측 Hit@1 0.4196, Hit@5 0.7417, MRR@10 0.5535, NDCG@10 0.6148. 동일 비교 Markov MRR@10 0.4886, NDCG@10 0.5376. 추천 NDCG@50과 다른 지표다.

### 4.2 최종 TEST 오프라인 평가 (공식, #104)

출처: `docs/offline_evaluation_test.md` / `.json`. 공식 러너 `src.evaluation.offline --split test`, as_of 2019-10-23T22:14:22+09:00(valid 끝), 모델 Two-Tower v6 / DeepFM v3 / GRU v2, main 설정(세션 결합 w=0.2, #89 포함). TEST는 1회만 사용했고 이 결과를 보고 설정·모델을 바꾸지 않았다.

| 지표 | 대상 | 목표 | TEST | 판정 |
|---|---|---:|---:|---|
| Recall@300 | warm 896명 (Two-Tower 후보) | ≥0.30 | 0.3462 | 달성 |
| Ranking AUC | 노출 60,286건 | ≥0.70 | 0.7285 | 달성 |
| HitRate@50 | 전체 1,139명 | ≥0.20 | 0.2414 | 달성 |
| NDCG@50 | 전체 1,139명 | ≥0.08 | 0.0527 | **미달** |
| Coverage@50 | 전체 1,139명 (추천 가능 상품 95,469개) | ≥0.20 | 0.2106 | 달성 |

| 전략 (TEST, @50) | HitRate | NDCG | Coverage | Recall@50 |
|---|---:|---:|---:|---:|
| popular | 0.0623 | 0.0119 | 0.0005 | 0.0289 |
| two_tower_only | 0.2467 | 0.0590 | 0.1335 | 0.1367 |
| full_pipeline | 0.2414 | 0.0527 | 0.2106 | 0.1120 |

- full_pipeline은 popular 대비 HitRate +287%, NDCG +344%다. two_tower_only 대비로는 HitRate −2.1%, NDCG −10.7%, Recall@50 −18.1%로 **오프라인 정확도는 오히려 조금 낮고**, Coverage는 +57.7%다.
- warm 896명 HitRate 0.2879 / NDCG 0.0630, cold 243명 0.0700 / 0.0145.
- A의 TEST 로그 기준선(as_of 이전 로그의 소분류·색상·가격대 비율 규칙, A 리포트 인용·C 미재현)은 Recall@300 0.353, HitRate@50 0.263, NDCG@50 0.073으로 세 지표 모두 full_pipeline보다 높다. 위 개선율은 popular·two_tower_only 대비이며, 이 더 강한 기준선 대비 우위를 뜻하지 않는다(3장 이슈 3).
- TEST 수치는 VALID와 평가 사용자·기간이 다르므로 VALID 대비 상승/하락으로 해석하지 않는다.

### 4.3 A/B 테스트 (B, #102·#106)

출처: `docs/abtest_report.md`. 최종 데이터(data_v6, σ 1.3)와 최종 모델(v6/v3/v2), 사용자 1,000명 × 3라운드 × 10개 추천, 사용자 반응은 A의 시뮬레이터. main `8565b04`와 `268121d`에서 두 번 실행해 결과가 같았다.

| 지표 | popular | two_tower_only | full_pipeline |
|---|---:|---:|---:|
| CVR(사용자) | 78.6% | 74.8% | 86.9% |
| CTR(노출) | 40.7% | 33.5% | 54.9% |
| CVR(노출) | 6.6% | 6.9% | 11.0% |

| popular 대비 | 지표 | 차이 (95% CI) | p-value |
|---|---|---|---|
| full_pipeline | CVR(사용자) | +8.3%p [+2.5, +14.1] | 0.005 |
| full_pipeline | CTR(노출) | +14.2%p [+11.8, +16.6] | < 0.001 |
| full_pipeline | CVR(노출) | +4.3%p [+3.2, +5.5] | < 0.001 |
| two_tower_only | CTR(노출) | −7.2%p [−9.3, −5.1] | < 0.001 |

- full_pipeline의 세 주 지표 차이는 Bonferroni 보정(α = 0.0083) 후에도 유의하다. two_tower_only는 사용자 CVR·노출 CVR에서 popular와 차이가 없다.
- 오프라인 TEST에서는 two_tower_only가 조금 높았지만 온라인에서는 full_pipeline이 크게 앞선다. B 리포트는 DeepFM이 상품 CTR 피처로 반응할 상품을 앞으로 올리는 효과가 온라인에서 드러난다고 해석한다.
- 이 A/B는 3단계 파이프라인 전체의 비교다. 세션 결합(w)이나 DeepFM 단독의 기여를 분리한 A/B는 하지 않았다.
- 결론은 시뮬레이터 사용자 기준이며 실제 사용자 실험을 대신하지 않는다. 전략당 약 330명이라 사용자 CVR 신뢰구간이 넓다.

### 4.4 응답 시간 (D, Docker·Redis 공식 측정)

출처: `docs/latency.json`, 2026-11-30 09:41 측정, FeatureStore Redis, warm-up 10회 후 100회 p95. 측정 환경은 Ryzen 7 7800X3D 데스크톱(WSL2), API 컨테이너 CPU 물리 4코어 제한, GPU 미사용이다(부록 A.5). 4.1절의 C 로컬 측정과는 환경이 다르다.

| 측정 | p95 | 예산 | 판정 |
|---|---:|---:|---|
| 추천 API (warm) | 8.0ms | 200ms | 달성 |
| 추천 API (cold) | 3.7ms | 200ms | 달성 |
| 후보 생성 | 1.7ms | 100ms | 달성 |
| 피처 조회 | 0.3ms | 10ms | 달성 |

### 4.5 기능 및 회귀 시험

| 시험 항목 | 검증 내용 |
|---|---|
| Two-Tower | 후보 중복 제거, 미등록 사용자 처리, 인덱스·로더 재현 |
| DeepFM | 노출 시점 이전 피처만 사용, 라벨/피처/서빙 스냅샷 일치, 미관측 상품 fallback |
| GRU | 순서 민감성, 패딩 불변, 빈 세션, 세션 초기화, 실제 이벤트에 따른 추천 변화 |
| Fusion | w=0에서 2,400 paired 요청 일치, 빈 세션 9개 weight 동일, 점수 의미 유지 |
| 모델 배포 | 파일 체크섬, ModelSet 로딩, 원본 아티팩트 보존 |
| CT | 신규 로그 포함, 시간 경계, 요청 중복·동시 실행, 실패·재시도, CURRENT 불변, 실제 학습 스모크 |
| 통합 회귀 | ruff/format/mypy 및 pytest: 11/28 config 브랜치 811 passed/9 skipped/0 failed; #105 CT 수정 869 passed/9 skipped (PR 본문 기준) |

macOS에서는 main에도 발생하는 torch/faiss OpenMP 충돌 때문에 11/30 전체 테스트를 임시 환경변수(KMP_DUPLICATE_LIB_OK=TRUE, OMP_NUM_THREADS=1)로 실행했다. 근본 해결이나 운영 설정으로 권장하는 것은 아니다. Redis/Docker는 C 로컬 환경에서 실환경 검증하지 않았고 in-memory 및 mock 결과와 구분한다. Docker·Redis 환경 검증은 D의 측정(4.4절)과 CT 시연(이슈 5)을 인용한다.

## 5. 산출물·성과·차별성

- 상품/사용자 속성을 활용한 후보 검색과 정밀 랭킹의 분리, 실제 행동 기록에서 관측 가능한 피처를 사용하는 모델.
- 현재 세션의 관심을 추천 후보에 반영하되 장기 선호를 잃지 않도록 민감도 실험으로 초기 weight를 결정한 설계.
- 후보 검색, 랭킹, 재랭킹을 단계별로 분석하여 단일 성능 수치에 의존하지 않은 문제 진단.
- 단순 재학습 스크립트가 아니라 신규 버전 생성·로더 검증·수동 활성화·실패 안전성을 갖춘 재학습 흐름.
- 차별성은 새로운 알고리즘 발명이나 상용 서비스 성능 우위가 아니라, 공개된 모델 구조를 실제 시스템 요구사항에 맞춰 연동하고 검증한 엔지니어링에 있다.

## 6. 프로젝트 관리 및 협업

공통 계약, AGENTS.md 및 docs/decisions.md를 기준으로 담당 경계를 관리했다. 모델 로더와 D의 ModelSet 계약, A의 이벤트/평가 계약, B의 추천 전략 인터페이스를 재사용했다. 공유 설정과 계약 변경은 관련 담당자 승인 후 반영하고 기능별 PR로 분리했다. CI·리뷰·main 동기화·squash merge 절차를 사용했으며 decisions.md 충돌로 누락된 결합 기록을 복구했다. 성능 부족과 기각 실험을 숨기지 않고 팀에 공유했다. D의 CT 시연에서 발견된 오류를 C가 재현·수정하고(#105) 메타데이터 의미를 협의했으며, D가 해당 문서를 갱신했다(#107). 모델 아티팩트는 Git과 분리해 체크섬 있는 배포 ZIP(`GYEOL_PartC_Final_Models_20261128.zip`, sha256 `19712ebe…5c90f`)으로 준비했고, 팀 Drive 업로드는 C(정승현)가 확인했다(2026-12-04).

## 7. 미흡 사항과 향후 개선

| 항목 | 현재 한계 / 후속 방향 |
|---|---|
| NDCG@50 | VALID 0.0471, TEST 0.0527 < 0.08. A의 TEST 오라클(0.113)과 로그 기준선(0.073)이 목표·모델보다 높아 데이터 상한이 아니라 모델 쪽 원인이다(A 리포트). 로그 기준선은 Recall@300·HitRate@50에서도 모델보다 조금 높다. 근거가 있는 원인은 후보 누락과 후보 내 구매 순위이고, 클릭/구매 목표 불일치는 기여 가능 요인(분리 검증 없음). 데이터 동결로 추가 개선 보류. 향후 구매 중심 다중 목적 학습·hard negative·후보 확장 검토 |
| 오프라인 정확도 | TEST에서 full_pipeline이 two_tower_only보다 HitRate −2.1%, NDCG −10.7%. Coverage와 온라인 A/B에서는 앞서지만, 랭킹·재랭킹이 오프라인 구매 적중을 올렸다고 주장하지 않는다 |
| 데이터 현실성 | H&M 상품 정보와 실제 행동 자료 참고 및 시뮬레이터 보정은 팀 작업. 합성 데이터 결과는 실제 고객 일반화 증거가 아님. 실제 로그 기반 외부 검증 필요 |
| Fusion | w=0.2는 초기값; 작은 양수에서 후보 확장으로 불연속. fusion on/off를 분리한 A/B는 없음. 온라인 A/B 및 클릭 수별 적응 weight 검토 |
| Cold start | D 폴백 의존. A/B 리허설의 two_tower_only 빈 목록 문제는 D가 같은 폴백을 적용해 해결(#99)했고 최종 A/B는 이 상태로 실행됨. cold 사용자 TEST HitRate@50 0.0700으로 warm(0.2879)보다 크게 낮음 |
| CT | 신규 로그 학습은 D 시연에서 확인(97,993/100,000건). 재학습 버전은 A/B에서 운영 버전과 차이 없음(p = 0.60). 짧은 검증 구간, 늦게 도착한 이벤트와 중복 행 카운트(D 트리거), 재학습·재시도(`--retry`)·비교·활성화는 수동 절차. 자동 재시도, 학습 시간 제한, 남은 잠금 파일 자동 정리는 없음. 시연 버전 v7/v4/v3은 TEST 기간 로그까지 학습했으므로 TEST 평가·제출 모델로 쓰지 않음 |
| 제외 | 별도 코디 조합 추천 및 추가 GRU embedding 기반 DeepFM 재학습은 필수 범위 밖 또는 기존 모델 유지 결정에 따라 미추진 |
| 최종 검증 | TEST·A/B·Docker/Redis 지연은 4.2~4.4절에 반영. W9 A↔C는 C 측 검증 완료, A 독립 검증 대기(9장). B↔D는 `docs/search_report.md` 11장. 배포 ZIP 업로드는 C가 확인 |

## 8. 근거 및 재현 자료

- 과제 명세: 「39_멀티모달 검색 및 Multi-Stage 추천 시스템 구축」, 기능 요구사항 3·4·6·7 및 평가 체크리스트.
- 저장소 [GYEOL](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit), `AGENTS.md`, `docs/decisions.md`, `README.md`.
- 저장소 리포트: `docs/offline_evaluation_test.md`(TEST), `docs/abtest_report.md`(A/B), `docs/latency.json`(응답 시간), `docs/ct_report.md`·`docs/ct/`(CT 시연).
- 주요 PR: [#65 Two-Tower](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/65), [#67 DeepFM v2](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/67), [#68 세션 GRU](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/68), [#77 DeepFM CTR](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/77), [#79 노출 벌점(D)](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/79), [#80 상품 매력도(D)](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/80), [#86 세션 결합](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/86), [#87 CT Job](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/87), [#89 결합 활성화](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/89), [#99 two_tower_only 폴백(D)](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/99), [#104 TEST 평가](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/104), [#105 CT 학습 구간](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/105), [#106 A/B 최종(B)](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/106), [#107 CT 시연(D)](https://github.com/Kangseok-Oh/GYEOL-Guiding-Your-Everyday-Outfit-Look---Fourbit/pull/107).
- 11/21 `PartC_통합보고서_2026-11-21.md` (과거 실험 근거; 현재 상태와 구분).
- 로컬 실험 기록(저장소 밖): `2026-11-26-nov24-partc`, `2026-11-26-final-integration`, `2026-11-28-c-fusion-ct`, `2026-11-28-fusion-sensitivity`, `2026-11-28-final-valid-w02`의 보고서, metrics, logs, scripts, manifest. 11/30 CT 수정 로컬 보고 및 합성 테스트 결과.
- 모델: `two_tower/v6`, `deepfm/v3`, `session_gru/v2`. 최종 ZIP 해시 앞자리 `19712ebe…`(전체 해시는 원본 manifest 참조). `python -m src.evaluation.offline --split valid`로 동일 데이터·모델·config·평가 시점에서 비교, 최종 보고는 `--split test` 1회(#104). CT는 `python -m src.pipeline.retrain --pending` (격리된 TRAIN/합성 시연 또는 공식 TEST 평가 종료 뒤 운영 로그 사용).

작성 시점의 한계: VALID·실험 수치는 C의 개발/실험 기록, TEST·A/B·응답 시간·CT 시연 수치는 main `03bba14`에 머지된 각 역할의 리포트에 근거한다. 이 보고서를 위해 추가 학습·설정 변경은 하지 않았다. 12/04 W9 검증에서 C가 다시 실행한 것은 승인 모델의 VALID 공식 평가 1회와 TRAIN·VALID 데이터 점검뿐이다(9장). TEST는 다시 실행하지 않았다.

## 9. W9 최종 교차 검증 (A ↔ C)

AGENTS.md 9장 "최종 교차 검증 (W9)"의 A ↔ C 항목(데이터 leakage(test 기간 미사용, `as_of`), 분할, 지표 계산이 `metrics.py`만 쓰는지, 리포트 수치 재현)이다. 이 장은 **C가 직접 실행한 검증**이고, A의 독립 검증은 9.8의 확인란으로 남긴다. A 확인 전에는 A 항목을 통과로 표시하지 않는다. A 리포트(`docs/data_evaluation_report.md` 7장)의 같은 표와 항목을 맞췄다.

### 9.1 검증 기준 commit 및 실행 환경

| 항목 | 값 |
|---|---|
| 코드 | main `4e67203` (2026-12-04). 이 장을 더한 브랜치는 문서만 바꾼다 |
| 설정 | main `configs/config.yaml` 그대로 (내용 sha256 `0cbc01a8…d760b`, LF 기준). 격리 작업 공간에서 `paths`만 바꿨다 |
| 실행 환경 | Windows 11, AMD Ryzen 7 5700X (8코어 16스레드), 메모리 32GB, Python 3.12.13, torch 2.14.1+cpu, faiss-cpu 1.15.1, GPU 미사용, `PYTHONHASHSEED=42` |
| 데이터 | A가 배포한 2026-11-24 최종 데이터(상품 매력도 σ 1.3) 중 학습용 묶음: products, users, meta, train, valid, ranking_train/valid, two_tower_train/valid, 각 meta. 13개 파일 sha256이 배포 `SHA256SUMS`와 일치. **TEST 파일(test, two_tower_test)은 C 환경에 없다** |
| 모델 | 승인 배포 ZIP `GYEOL_PartC_Final_Models_20261128.zip` (27,682,526 bytes, sha256 `19712ebe77e1a52a5e924915f34897e88e24a8c9bbd32db2df6b7e3491b5c90f`). 압축을 푼 16개 모델 파일이 ZIP `SHA256SUMS.txt`와 모두 일치. ZIP 안 `CURRENT` = two_tower v6, deepfm v3, session_gru v2 |
| 작업 공간 | 저장소 밖 격리 폴더(C 실험 폴더 `2026-12-04-w9-cross-validation/`). 저장소 `models/`·`data/`·운영 `CURRENT`는 쓰지 않았고, 실시간 로그는 빈 파일 |

실행한 명령 (스크립트·로그는 위 실험 폴더 `scripts/`, `logs/`에 보관):

```bash
python -I scripts/prepare_workspace.py <repo> <w9> <dataset> <model.zip>   # 데이터·모델 해시 확인, 격리 config 생성
python -I scripts/check_leakage.py <repo> <w9> <dataset>                    # 9.2·9.3 (24개 항목)
GYEOL_CONFIG_PATH=<w9>/workspace/config.yaml PYTHONHASHSEED=42 \
  uv run python -m src.evaluation.offline --split valid                     # 9.5 공식 VALID 재현
python -I scripts/check_test_evidence.py <repo> <w9>                        # 9.6 (35개 항목, TEST 재실행 없음)
```

### 9.2 데이터 누수 검증

| 확인 | 방법 | 결과 |
|---|---|---|
| 승인 모델의 학습 데이터 끝 | 세 모델 `meta.json`의 `data.train_end` | 모두 2019-10-12 09:04:26 = 분할 train_end. VALID as_of 이하, TEST as_of(2019-10-23 22:14:22) 미만 |
| 학습 코드 | 세 모델 meta의 `git_commit` | 모두 `2eb980b`, main 이력에 포함 |
| 학습 입력 파일 | 학습기 코드 | Two-Tower `train_v2_holdout`은 이름에 valid·test가 들어간 파일을 읽으면 오류를 낸다(`candidate/train_v2_holdout.py:69-71`). DeepFM `train_v3`는 `ranking_train`과 TRAIN 이벤트로 학습하고 VALID는 평가에만 쓴다(`ranking/train_v3.py:265-266, 366-369`). GRU `final`은 valid를 평가 케이스 생성에만 읽고 학습·어휘는 train_end 이전 케이스만 쓴다(`session/train.py:223-227, 254-257`) |
| 학습 파일의 시각 | 실제 데이터 | two_tower_train 최대 09:00:31, ranking_train 최대 09:03:57 (모두 train_end 전) |
| DeepFM 상품 CTR 스냅숏 | v3 `artifact.json`·`item_snapshot.npz` | `snapshot_time` = train_end. 노출 합계 485,680 = TRAIN 노출 수(VALID 60,380건 미포함), 클릭 합계 157,436 = TRAIN 클릭 라벨 수 |
| 평가 시점(as_of) | 코드 | 오프라인 러너는 `timestamp < as_of` 이벤트만 FeatureStore·인기·트렌딩에 쓴다(`recommendation/pipeline.py:113`). `ModelSet`은 `train_end > as_of`인 버전을 거부한다(`serving/models.py:179`) |
| persona | 코드 검색 | C 모델의 입력에 persona가 없다(`candidate/features_v2.py:14`, `ranking/features_v2.py:6,16`, `ranking/dataset_v2.py:177`, decisions C "세션 GRU 인코더"). A 리포트 1.1과 같은 결론 |

### 9.3 데이터 분할·시간 경계·네거티브 검증

| 확인 | 결과 |
|---|---|
| 시간 기반 8:1:1 | train 800,000 / valid 100,000 / test 100,000(meta 값, 파일 미열람) = 0.8 / 0.1 / 0.1 |
| 경계 | train [2018-09-24 14:23:26, 2019-10-12 09:04:25] < train_end ≤ valid [2019-10-12 09:04:26, 2019-10-23 22:13:24] < valid_end. train·valid의 event_id 겹침 없음 |
| 학습·평가 파일 구간 | two_tower_valid, ranking_valid 모두 [train_end, valid_end) 안 |
| Two-Tower 랜덤 1:4 | two_tower_train 양성 38,928 / 음성 155,712, two_tower_valid 4,996 / 19,984. 모든 (사용자, 시각) 묶음이 정확히 1:4. 음성 상품은 모두 표본 시각 이전 등록. 양성 수 = TRAIN 구매 수. v6 meta `negative_ratio` 4, `negative_sampling` resample(epoch마다 균등 1:4 재추출), 차원 32 |
| 랭킹 네거티브 | ranking_train 485,680행 = TRAIN 노출 수, ranking_valid 60,380행 = VALID 노출 수. 클릭 라벨 비율 0.3242, 비클릭 노출이 음성(`impression_no_click`) |

24개 항목 모두 통과(`logs/check_leakage.json`).

### 9.4 지표 구현 검증

| 위치 | 근거 |
|---|---|
| 공식 러너 | `src/evaluation/offline.py:63`이 `src.evaluation.metrics`의 `auc, coverage, hit_rate_at_k, ndcg_at_k, recall_at_k`만 쓴다 |
| C 학습·선택 | DeepFM `auc_of`는 `metrics.auc`를 감싼 함수다(`ranking/train_v2.py:39, 89-91`, train_v3도 사용). GRU는 `hit_rate_at_k, mrr, ndcg_at_k`(`session/train.py:36`). Two-Tower 평가는 공식 함수를 주입받는다(`candidate/evaluate.py:3, 59`). C 코드에 지표를 따로 구현한 곳은 없다 |
| 리포트 계산식 | 부록 A.3의 NDCG(같은 정답 한 번, IDCG = min(\|R\|, K)), Coverage(분모 = as_of까지 등록 상품), warm 판별(`n_events_total` ≥ 5)이 `metrics.py`·`offline.py:451-453`과 같다 |

### 9.5 VALID 수치 재현 결과

승인 모델 v6/v3/v2와 main 설정(세션 결합 w = 0.2, 노출 벌점 포함)으로 공식 러너를 다시 돌렸다. as_of = train_end, 이벤트는 TRAIN만, 실행 77초.

| 지표 | 4.1절 (11/28) | 재현 (12/04, main `4e67203`) | 차이 |
|---|---:|---:|---:|
| Recall@300 (warm 1,013명) | 0.3345 | 0.3344860137 | 0 |
| Ranking AUC (노출 60,380건) | 0.7267 | 0.7267097937 | 0 |
| HitRate@50 (1,295명) | 0.2193 | 0.2193050193 | 0 |
| NDCG@50 (1,295명) | 0.0471 | 0.0470581080 | 0 |
| Coverage@50 (상품 94,808개) | 0.2298 | 0.2298012826 | 0 |

- 다섯 지표 모두 11/28 실행(코드 `d0276b1` + 같은 설정)과 소수점 10자리까지 같다. stub 모델 없음, 후보 0개 사용자 0명. Ranking AUC는 DeepFM v3 `meta.json`에 기록된 학습기 VALID AUC(0.7267097937)와도 같다.
- 베이스라인 two_tower_only만 11/28과 다르다(HitRate@50 0.2100 → 0.2255). 그 뒤 머지된 #99(D, two_tower_only에 cold start 폴백 추가)의 의도된 변화이고, full_pipeline과 목표 지표에는 영향이 없다.
- 이 VALID 수치는 w = 0.2 선택에 쓰였으므로 선택 편향이 있다(4.1절).

### 9.6 공식 TEST 결과 및 모델 버전 확인

TEST는 다시 실행하지 않았고 TEST 행도 읽지 않았다. 커밋된 `docs/offline_evaluation_test.json`·`docs/latency.json`을 대조했다(35개 항목 모두 통과, `logs/check_test_evidence.json`).

| 확인 | 결과 |
|---|---|
| 평가 조건 | split test, as_of 2019-10-23 22:14:22 = 분할 valid_end, 모델 {two_tower 6, deepfm 3, session_gru 2}, stub 없음, 경고 없음, 후보 300 / 평가 50, 후보 0개 사용자 0명 |
| 지표 | Recall@300 0.346165, AUC 0.728544, HitRate@50 0.241440, NDCG@50 0.052684(미달), Coverage 0.210623. 4.2절 값과 일치 |
| 개선율 | 전략별 원값으로 다시 계산한 8개 개선율이 JSON 값과 일치(예: NDCG vs popular +343.96%) |
| 집단 | warm 896 + cold 243 = 1,139명. warm·cold HitRate 가중 평균이 전체 HitRate와 일치 |
| 응답 시간 | `latency.json` 측정 시각이 TEST JSON의 측정 시각과 같다(같은 실행). Redis, 각 100회: 후보 생성 p95 1.650ms, 추천 warm 8.011ms, cold 3.685ms, 피처 조회 0.266ms, 모두 예산 안 |
| 모델 버전 | TEST 평가 모델은 v6/v3/v2이고 그 학습 데이터 끝은 TEST as_of보다 11일 이르다(9.2). CT 시연 버전 v7/v4/v3은 TEST 기간 로그까지 학습해 `ModelSet`이 TEST as_of에서 거부하며, TEST 결과로 인용하지 않는다 |

### 9.7 발견 사항 및 미해결 항목

| 항목 | 상태 | 담당 |
|---|---|---|
| 누수·분할·네거티브·지표 경로 | C 측 검증에서 문제 없음 | C 완료 |
| VALID 재현 | 완전 일치 | C 완료 |
| TEST 증빙 | 커밋된 JSON 내부 일관성·모델 버전 확인. **TEST 데이터 자체와의 대조는 C가 할 수 없다**(C 환경에 TEST 파일 없음). TEST 데이터 해시와 data_v6 동일성은 A가 확인해야 한다 | A 대기 |
| 데이터 동일성 | C 학습 데이터(2026-11-24 배포)와 A의 data_v6가 같은 데이터인지 C는 해시로 대조할 수 없다. 분할 경계·건수, VALID 구매자 수(1,295 / warm 1,013)는 A 리포트와 같다 | A 확인 요청 |
| 제출 환경 `CURRENT` | D의 CT 시연이 `CURRENT`를 v7/v4/v3로 바꿨다(`docs/ct_report.md` 1장). 최종 통합 환경이 v6/v3/v2로 되돌려졌는지는 이 검증 범위 밖이다. C 저장소 사본에는 `CURRENT`가 없다(운영 값 미변경) | D 확인 필요 |
| persona 미결 사항 | A 미결 "`users.persona`를 모델 피처에서 제외할지 — A, C": 위 9.2대로 C 모델은 persona를 쓰지 않는다. A가 확인하면 A 구역에서 닫는다 | A 확인 요청 |
| 경미한 문서·코드 | 로더 docstring 두 곳이 `valid_end`라고 쓰지만 실제 기준은 `train_end`(`ranking/loader.py:12`, `session/loader.py:7`). `candidate/verify_v2.py:171`의 `print`. 동작에는 영향 없음, 코드 동결 전 수정하지 않음 | C (기록만) |

### 9.8 A 파트 교차 검증 확인란

A(데이터·평가)가 독립적으로 확인한 뒤 표시한다. A 리포트 7장의 표와 같은 항목이다.

| 항목 | A 확인 방법 (제안) | C 측 근거 | A 결과 |
|---|---|---|---|
| test 기간 데이터 미사용 | C 학습 스크립트가 읽는 분할 파일과 학습 구간 끝 확인 | 9.2 | [ ] |
| as_of 준수 | 평가 피처가 as_of 이전 로그만 쓰는지 (`OfflineRunner.from_events`) | 9.2 | [ ] |
| 분할 경계 일치 | 모든 학습 데이터가 같은 `meta.json` 경계를 쓰는지 (`validate_data` 5번 영역) | 9.3 | [ ] |
| 지표 계산 | C 리포트 수치가 `src/evaluation/metrics.py`로만 계산됐는지 | 9.4 | [ ] |
| 리포트 수치 재현 | VALID는 같은 데이터·모델로 다시 계산, TEST는 #104 결과와 data_v6 TEST 분할 대조 | 9.5, 9.6 | [ ] |
| 데이터 동일성 | C가 받은 2026-11-24 배포 파일과 data_v6 해시 비교 | 9.1 | [ ] |
| persona 미결 사항 종료 | C 모델이 persona를 쓰지 않는지 확인 후 A 구역에서 닫기 | 9.2 | [ ] |

## 부록. 평가 프로토콜

> D 보충 (2026-12-03). 과제 명세가 리포트에 요구하는 항목(데이터 분할, 지표 정의·계산식, 재현용 시드·설정값, 응답 시간 실측 환경)을 저장소 코드·설정 기준으로 정리했다. 베이스라인 대비 개선율은 4.2절에 있다. 새로 측정한 값은 없다.

### A.1 데이터

| 항목 | 값 |
|---|---|
| 상품 | 104,106건 (H&M 상품 정보 한국어화). TEST 평가 시점까지 등록된 추천 가능 상품 95,469건 |
| 사용자 | 10,000명 (페르소나 6종) |
| 행동 로그 | 1,000,000건, A의 시뮬레이터 배치 생성 (최종 데이터 data_v6, 상품 매력도 σ 1.3) |
| 이벤트 종류 | impression, search, view, cart, purchase |

### A.2 데이터 분할

전체 이벤트를 시각 순으로 8:1:1로 나눈다 (`scripts/build_splits.py`, `configs/config.yaml`의 `data.split`). 같은 시각의 이벤트는 같은 구간에 들어간다. Two-Tower·랭킹 학습 데이터는 이 경계를 읽기만 한다.

| 구간 | 기간 (KST) | 이벤트 | 쓰임 |
|---|---|---:|---|
| train | ~ 2019-10-12 09:04:26 전 | 800,000 | 학습, 피처·인기 집계 |
| valid | 2019-10-12 09:04:26 ~ 2019-10-23 22:14:22 전 | 100,000 | 튜닝, 중간 평가 |
| test | 2019-10-23 22:14:22 ~ 2019-10-31 23:43:59 | 100,000 | 최종 평가 1회 (#104) |

- 추천 시점(as_of)은 평가 구간의 시작이다 (valid는 train 끝, test는 valid 끝). 오프라인 러너는 as_of 이전 이벤트만으로 사용자 피처·인기·트렌딩을 만들고, as_of 이후 데이터로 학습한 모델은 거부한다 (`src/evaluation/offline.py`).
- 네거티브: Two-Tower는 랜덤 1:4 (`data.negative_sampling.two_tower_ratio`), 랭킹은 노출 후 비클릭 (`impression_no_click`).
- 4.2절의 TEST 결과를 본 뒤 모델·설정을 바꾸지 않았다.

### A.3 지표 정의와 계산식

모든 지표는 `src/evaluation/metrics.py`의 함수로 계산한다. 사용자 u의 정답 R_u는 평가 구간에 u가 실제로 구매한 상품 집합, L_u@K는 u에게 추천한 상위 K개 목록이다. 구매가 없는 사용자는 평가에서 뺀다 (TEST 1,139명).

| 지표 | 계산식 | 대상 |
|---|---|---|
| HitRate@K | mean_u 1[ L_u@K ∩ R_u ≠ ∅ ] | 전체 사용자 (cold 포함, cold는 폴백 목록), K = 50 |
| Recall@K | mean_u \|L_u@K ∩ R_u\| / \|R_u\| | Recall@300은 warm 사용자의 Two-Tower 후보 (랭킹 전) |
| NDCG@K | mean_u DCG_u / IDCG_u, DCG_u = Σ_{i ≤ K, i번째 상품 ∈ R_u} 1 / log2(i + 1), IDCG_u = Σ_{i = 1}^{min(\|R_u\|, K)} 1 / log2(i + 1) | 전체 사용자, K = 50. 정답은 0/1, 같은 정답이 두 번 나오면 한 번만 센다 |
| Coverage@K | \|∪_u L_u@K\| / 추천 가능 상품 수 | 전체 사용자 목록 합집합, 분모는 as_of까지 등록된 상품 |
| Ranking AUC | (Σ 양성 순위 − P(P + 1) / 2) / (P · N), 점수 오름차순 순위, 동점은 평균 순위 (Mann-Whitney U) | 평가 구간 노출마다 Ranker 점수와 클릭 라벨. P·N은 양성·음성 수 |
| 개선율 | full_pipeline ÷ 베이스라인 − 1 | 베이스라인: popular, two_tower_only |

- warm/cold: 사용자 이벤트 수가 `cold_start_min_events`(5) 이상이면 warm이다. 서빙과 같은 기준이다.
- 클릭 라벨: 노출 뒤 같은 세션에서 같은 상품을 view하면 1이다 (`scripts.build_ranking_samples`와 같은 규칙). 노출마다 그 시각 직전까지의 이벤트를 FeatureStore에 반영한 상태로 채점한다.

### A.4 재현용 시드와 설정값

`configs/config.yaml` (main 기준) 값이다. 모델별 학습 하이퍼파라미터는 각 `models/<model>/v<N>/meta.json`의 `params`에 있다.

| 항목 | 값 |
|---|---|
| 시드 | `seed: 42` (시뮬레이터, 분할, 학습 공통, `src/common/seed.py`) |
| 모델 버전 | Two-Tower v6, DeepFM v3, 세션 GRU v2 |
| 후보 수 / 평가 K | `candidate_n` 300 / `recommend_k` 50 |
| Two-Tower | 임베딩 32차원 (실제 v6 학습값, config 기본값 16), FAISS HNSW `hnsw_ef_search` 512, 조회 수 `search_k` 600 |
| 세션 결합 | `session_fusion.weight` 0.2, `top_cells` 3, `per_cell` 100 |
| 재랭킹 | 같은 카테고리 연속 최대 2, MAB epsilon-greedy ε 0.1·탐색 슬롯 1~2개, cold start 기준 이벤트 5개, 신규 상품 7일·후보 20개, 노출 벌점 1.2·반감기 요청 10,000회 |

### A.5 측정 환경

| 측정 | 환경 |
|---|---|
| 최종 TEST 오프라인 평가 (4.2절) | 2026-11-30, D 데스크톱 (AMD Ryzen 7 7800X3D 8코어, WSL2 Ubuntu 24.04, 메모리 15GB, Python 3.12, torch CPU, GPU 미사용), main `73cf55c` |
| 응답 시간 (4.4절) | 같은 데스크톱에서 `docker compose`로 Redis·API·대시보드 실행. API 컨테이너는 CPU 물리 4코어(명세 최소 사양)와 메모리 4GB로 제한, GPU 미사용. `src.serving.benchmark`로 단건 요청 warm-up 10회 뒤 100회의 p95 |
