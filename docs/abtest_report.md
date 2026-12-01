# A/B 테스트 리포트 (B)

> **최종 수치 (2026-11-30).** 최종 데이터(data_v6, 상품 매력도 σ 1.3)와 최종 모델(Two-Tower v6, DeepFM v3, 세션 GRU v2)로 돌렸다. A/B는 main 8565b04와 268121d에서 두 번 돌려 결과가 같았다. 오프라인 쪽은 TEST 평가 1회(`docs/offline_evaluation_test.json`, #104)다.

## 요약

- 추천 전략 3개(인기순 popular, Two-Tower만 two_tower_only, 전체 파이프라인 full_pipeline)를 사용자 1,000명 × 3라운드 × 10개 추천으로 비교했다. 사용자 반응은 A의 행동 시뮬레이터가 만든다.
- **full_pipeline이 주 지표 세 개 모두에서 popular보다 유의하게 높다.** 구매한 사용자 비율(사용자 CVR) 78.6% → 86.9%(+10.6%, p = 0.005), 노출 CTR 40.7% → 54.9%(+34.9%), 노출 CVR 6.6% → 11.0%(+65.4%, 둘 다 p < 0.001). 주 지표 6개 검정에 Bonferroni 보정(α = 0.0083)을 해도 유의하다.
- two_tower_only는 popular와 사용자 CVR·노출 CVR 차이가 없고, 노출 CTR은 오히려 낮다(33.5%, −17.7%).
- 오프라인 평가(TEST, @50)에서는 two_tower_only가 HitRate 0.247로 full_pipeline(0.241)보다 조금 높았지만, 온라인에서는 full_pipeline이 훨씬 좋았다. 오프라인은 "로그에 남은 다음 구매를 맞혔는가", 온라인은 "보여 줬을 때 반응하는가"를 재기 때문이다. 랭킹(DeepFM)과 재랭킹의 효과는 온라인에서 더 크게 드러난다 (5장).

## 1. 실험 설계

| 항목 | 값 |
|---|---|
| 전략 | `popular` (control), `two_tower_only`, `full_pipeline` (`abtest.strategies`, 계약 `src/contracts/pipeline.py` STRATEGY_*) |
| 사용자 배정 | `sha256("strategy_compare:" + user_id)`의 앞 8바이트 mod 3. 같은 사용자는 항상 같은 전략 (`src/abtest/buckets.py`) |
| 표본 | 전체 10,000명 중 고정 시드로 1,000명 (popular 327, two_tower_only 345, full_pipeline 328명) |
| 노출 | 사용자당 3라운드, 라운드 간격 60분(시뮬레이션 시각), 요청당 10개 (`abtest.rounds`, `interval_minutes`, `n_items`). 10개는 시뮬레이터가 학습 데이터를 만들 때의 노출 수와 같다 (decisions.md "A/B 추천 개수") |
| 실험 시점 | 배치 로그의 마지막 이벤트 직후(2019-10-31 23:44)부터. 모델은 TRAIN 구간으로만 학습했고, 피처·인기 집계는 그 시점까지의 로그를 쓴다 |
| 사용자 반응 | A의 `SyntheticUserSimulator` (`src.simulator.factory:build_for_abtest`). 페르소나별 관심과 전이 확률, 상품 고유 매력도(σ 1.3)로 클릭·장바구니·구매를 만든다. 배치 데이터와 σ가 다르면 실험을 시작하지 않는다 (#80) |
| 피드백 | 반응 이벤트를 요청마다 FeatureStore와 MAB(FeedbackSink)에 넣는다. 다음 라운드 추천은 앞 라운드 반응을 본다. 시계는 요청 시각으로 앞으로만 간다 (decisions.md "A/B 시뮬레이션 시계") |
| 실행 | `python -m src.abtest.experiment` → `data/eval/abtest_report.json` |

## 2. 지표와 검정

**표본 단위는 사용자다.** 배정 단위가 사용자이므로 독립인 관측도 사용자다. 한 사용자의 노출 30개를 독립으로 세면 분산이 작게 잡혀 p-value가 실제보다 작아진다 (decisions.md "A/B 검정 단위").

| 지표 | 정의 | 검정 |
|---|---|---|
| **CVR(사용자)** | 한 번이라도 구매한 사용자 / 배정된 사용자 | 2×2 카이제곱 (Yates 보정 없음) |
| **CTR(노출)** | view / impression | 사용자 단위 델타 방법 z 검정 |
| **CVR(노출)** | purchase / impression | 사용자 단위 델타 방법 z 검정 |
| CTR(사용자), 참고 | 한 번이라도 클릭한 사용자 / 배정된 사용자 | 카이제곱. 표시만 한다 |

- 노출 CTR·CVR은 비율 `R = Σxᵢ / Σyᵢ`(xᵢ: 사용자 i의 클릭 또는 구매 수, yᵢ: 노출 수)다. 분산은 사용자를 표본으로 보고 델타 방법으로 구한다 (`src/abtest/significance.py` `compare_ratios`).

```math
\widehat{\mathrm{Var}}(R) = \frac{s_x^2 - 2R\,s_{xy} + R^2 s_y^2}{n\,\bar{y}^2},\qquad
z = \frac{R_t - R_c}{\sqrt{\widehat{\mathrm{Var}}(R_t) + \widehat{\mathrm{Var}}(R_c)}}
```

- 신뢰구간은 차이(treatment − control)의 95% 정규 근사다.
- **사용자 CTR은 주 지표에서 뺐다.** 사용자당 30개를 보여 주면 거의 모든 사용자가 한 번은 클릭해 세 전략 모두 99.7~100%로 포화된다. 차이를 볼 수 없고, 오프라인–온라인 순위 비교에서 동점이 많아 Kendall τ도 왜곡된다 (decisions.md "A/B 주 지표").

## 3. 결과

| 지표 | popular | two_tower_only | full_pipeline |
|---|---|---|---|
| **CVR(사용자)** | 78.6% | 74.8% | **86.9%** |
| **CTR(노출)** | 40.7% | 33.5% | **54.9%** |
| **CVR(노출)** | 6.6% | 6.9% | **11.0%** |
| CTR(사용자), 참고 | 99.7% | 100.0% | 100.0% |
| 노출 / 클릭 / 구매 | 9,810 / 3,991 / 651 | 10,350 / 3,467 / 709 | 9,840 / 5,401 / 1,080 |
| MAB 탐색 비율 | 0% | 0% | 10% |

popular 대비 차이:

| 비교 | 지표 | 차이 (95% CI) | Lift | p-value |
|---|---|---|---|---|
| full_pipeline | CVR(사용자) | +8.3%p [+2.5, +14.1] | +10.6% | 0.005 |
| full_pipeline | CTR(노출) | +14.2%p [+11.8, +16.6] | +34.9% | < 0.001 |
| full_pipeline | CVR(노출) | +4.3%p [+3.2, +5.5] | +65.4% | < 0.001 |
| two_tower_only | CVR(사용자) | −3.8%p [−10.2, +2.6] | −4.8% | 0.243 |
| two_tower_only | CTR(노출) | −7.2%p [−9.3, −5.1] | −17.7% | < 0.001 |
| two_tower_only | CVR(노출) | +0.2%p [−0.7, +1.2] | +3.2% | 0.660 |

- 주 지표 검정은 6개다. Bonferroni 기준 α = 0.05 / 6 = 0.0083에서도 full_pipeline의 세 지표와 two_tower_only의 노출 CTR 감소는 유의하다.
- two_tower_only는 개인화된 후보를 유사도 순서 그대로 보여 준다. popular는 전체 사용자가 가장 많이 반응한 상품, 즉 매력도가 높은 상품을 보여 준다. 그래서 two_tower_only는 클릭(노출 CTR)에서 지고, 구매(CVR)에서는 비슷하다. full_pipeline은 DeepFM이 상품 CTR 피처로 반응할 상품을 앞으로 올려서 두 장점을 모두 얻는다.

## 4. 오프라인–온라인 비교

`python -m src.abtest.offline_online` → `data/eval/offline_online.json`. control(popular) 대비 개선 방향이 같은 전략 수와, 3개 전략 순위의 Kendall τ를 본다.

| 전략 | HitRate@50 | NDCG@50 | Coverage | CVR(사용자) | CTR(노출) | CVR(노출) |
|---|---|---|---|---|---|---|
| popular | 0.062 | 0.012 | 0.0005 | 78.6% | 40.7% | 6.6% |
| two_tower_only | **0.247** | **0.059** | 0.134 | 74.8% | 33.5% | 6.9% |
| full_pipeline | 0.241 | 0.053 | **0.211** | **86.9%** | **54.9%** | **11.0%** |

(오프라인: TEST 1,139명(warm 896 / cold 243), 추천 시점 2019-10-23(valid 끝), @50. valid 1,295명에서도 같은 경향이었다: HitRate 0.060 / 0.226 / 0.219)

| 오프라인 ↔ 온라인 | 방향 일치 | Kendall τ |
|---|---|---|
| HitRate@50 ↔ CVR(노출) | 2/2 | +0.33 |
| Coverage ↔ CVR(노출) | 2/2 | +1.00 |
| HitRate@50 ↔ CVR(사용자), CTR(노출) | 1/2 | −0.33 |

## 5. 해석

- **"popular보다 낫다"는 방향은 오프라인과 온라인에서 full_pipeline에 대해 일치한다.** 엇갈리는 것은 two_tower_only다. 오프라인에서는 popular보다 훨씬 좋은데, 온라인 클릭은 popular보다 낮다.
- 두 평가는 정답이 다르다. 오프라인은 로그에 남은 다음 구매가 추천 50개 안에 있는지를 본다. 관심 카테고리를 잘 맞히는 Two-Tower가 유리하다. 온라인은 10개를 보여 줬을 때 실제로 누르고 사는지를 본다. 같은 카테고리 안에서도 매력도가 높은 상품을 위에 둬야 한다. 이것은 랭킹(DeepFM)이 하는 일이다.
- full_pipeline은 two_tower_only보다 오프라인 HitRate·NDCG를 조금 내주고(TEST −2%, −11%), Coverage를 0.134에서 0.211로 넓히면서(노출 벌점 #79), 온라인 반응을 크게 올렸다. **3단계 파이프라인의 가치는 오프라인 정확도 지표만으로는 보이지 않고 온라인에서 드러난다**는 것이 이 실험의 결론이다.

## 6. 리허설에서 고친 것

| 문제 | 원인 | 조치 |
|---|---|---|
| two_tower_only가 사용자 45%(345명 중 155명)에게 빈 목록 | 이력 없는 사용자는 Two-Tower 후보가 없는데 폴백이 없었다 | two_tower_only에도 cold start 폴백 추가 (D, #99). A/B 대상을 이력 있는 사용자로 줄이지 않은 것은 full_pipeline의 cold start 효과가 빠지고 오프라인 평가와 대상이 달라지기 때문이다 |
| 사용자 CTR 포화 (99.7~100%) | 사용자당 노출 30개 | 주 지표를 사용자 CVR·노출 CTR·노출 CVR로 바꾸고 노출 지표에 사용자 단위 검정을 추가 (#100) |
| 기본 시뮬레이터가 임시 시뮬레이터 | A 시뮬레이터가 들어오기 전 설정 | `abtest.simulator` 기본값을 A 시뮬레이터로 (#100) |

## 7. 재현과 최종 수치

```bash
# 1) 오프라인 평가 (A, 최종은 test 1회)
uv run --env-file .env python -m src.evaluation.offline --split test
# 2) A/B 실험
uv run --env-file .env python -m src.abtest.experiment
# 3) 오프라인-온라인 비교 (offline_evaluation_test.json을 먼저 찾는다)
uv run --env-file .env python -m src.abtest.offline_online
```

- 필요한 것: `data/processed/`에 data_v6, `models/`에 최종 모델 3개(`CURRENT`).
- 같은 데이터·모델·코드면 결과는 같다 (배정·표본·시뮬레이터 모두 고정 시드). A/B는 오프라인 split과 무관하다.
- TEST는 #104에서 1회 사용했고, 이 결과를 보고 설정·모델을 바꾸지 않았다.

## 8. 한계

- 사용자 반응은 시뮬레이터가 만든다. 결론은 "시뮬레이터가 정의한 사용자" 기준이다. 시뮬레이터는 상품 매력도처럼 관측되지 않는 요인을 넣어 현실에 가깝게 만들었지만, 실제 사용자 실험을 대신하지 않는다.
- 3라운드(2시간)의 짧은 실험이다. 신규 상품 노출, MAB 학습처럼 시간이 지나야 효과가 나는 부분은 거의 반영되지 않는다.
- full_pipeline은 노출의 10%를 MAB 탐색에 쓴다. 단기 지표에는 불리한 조건인데도 가장 좋았다.
- 사용자 수가 전략당 약 330명이라 사용자 CVR 차이의 신뢰구간이 넓다 (+2.5~+14.1%p).
- 오프라인은 @50, 온라인은 10개라 목록 길이가 다르다. 두 평가의 숫자는 직접 비교하지 않고 방향과 순위만 비교한다.
