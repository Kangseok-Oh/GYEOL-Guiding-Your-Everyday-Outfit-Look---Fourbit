# 설계 결정 기록

명세가 비어 있거나 모호한 부분에 대한 팀 결정을 기록한다. 새 결정은 표 아래에 추가한다.

| # | 날짜 | 결정 | 이유 | 담당 |
|---|---|---|---|---|
| 1 | 2026-10-03 | 상품 카탈로그는 H&M Personalized Fashion Recommendations에서 5만 건 샘플링 | 실제 상품 이미지·메타 확보 | A |
| 2 | 2026-10-03 | 행동 로그는 시뮬레이터로 생성하고 `impression` 이벤트를 추가 | Ranking 네거티브(노출 후 비클릭)와 CTR 정의에 필요 | A |
| 3 | 2026-10-03 | 범주형 컬럼은 사전 매핑, `prod_name`·`detail_desc`만 1회 번역 후 결과 CSV 사용 | 한국어 쿼리 대응, 런타임 외부 API 호출 없음 | A |
| 4 | 2026-10-03 | 학습·임베딩·인덱스 빌드는 실행 컨테이너 밖 일회성 작업으로 분리, GPU는 override 파일로만 사용 | CPU 최소 사양에서 실행 보장 | D |
| 5 | 2026-10-30 | uv는 0.12로 고정하고 `pyproject.toml`의 `required-version`으로 강제 | 팀원 간 lock 형식·해석 차이 방지 | D |
| 6 | 2026-10-30 | `n_users`·`n_events`는 `configs/simulator.yaml`의 `scale`에만 둔다 | 두 파일에 중복되면 한쪽만 바뀌어 지표 분모 등이 어긋난다 | D (A 공유 필요) |
| 7 | 2026-10-30 | 시드는 `config.yaml`의 `seed`만 사용하고, `PYTHONHASHSEED`는 실행 환경(.env, Dockerfile)에서 지정 | 실행 중 설정은 현재 프로세스의 hash·set 순서에 효과가 없어 재현성이 깨진다 | D |
| 8 | 2026-10-31 | 인터페이스 계약은 D 초안(v0)으로 리뷰 없이 먼저 머지한다. 초안과 다르게 먼저 구현한 코드가 있으면 그 형식을 우선해 계약을 고치고, 그 밖의 변경은 제공·사용 역할이 합의한 PR로 한다 (AGENTS.md 6장) | 계약 확정 지연(10/12 예정)으로 병렬 개발이 막혀 있어, 기준을 먼저 두고 구현하며 조정한다 | D |
| 9 | 2026-10-31 | PR 승인은 경계에 걸린 PR(계약, 공용 파일, 다른 역할 모듈, API 규격)에만 받고, 자기 모듈 PR은 CI 통과 후 바로 머지한다. 교차 검증 짝은 W9 최종 검증에서 결과물을 검증한다. 뼈대 기간 구분은 없앤다 | 명세에 코드 리뷰 요구가 없고, 4인이 모듈을 나눠 소유해 위험은 주로 모듈 경계에서 생긴다. 통합기(11/1~11/22) 리뷰 병목 방지 | D |
| 10 | 2026-10-31 | 팀 결정은 논의 장소와 관계없이 결론을 PR로 저장소에 남긴다 (decisions.md, 계약, AGENTS.md·CODEOWNERS, 미결 사항). 에이전트는 작업 전에 decisions.md를 확인한다 (AGENTS.md 10장) | 팀원별 AI 에이전트가 공통으로 보는 것은 저장소 파일뿐이다 | D |
| 11 | 2026-10-31 | 인기·트렌딩 집계는 D가 `src/recommendation/reranking/popularity.py`에 하나만 구현하고 (계약 `src/contracts/popularity.py`, 파라미터 `recommendation.popularity`), cold start 폴백(D)과 popular 베이스라인(C)이 함께 쓴다 | "인기"의 정의가 두 곳에서 달라지지 않게 한다 | D, C |

## 미결 사항

- [ ] 한국어 CLIP 모델 선정 (`configs/config.yaml` `search.clip_model`) — B
- [ ] 시뮬레이터 페르소나 파라미터·전이 확률 보정값 (`configs/simulator.yaml`) — A
- [ ] 상품 5만 건 샘플링 기준 — A
- [ ] 장기(User Tower)·단기(GRU) 결합 방식 — C
- [ ] `users.persona`를 모델 피처에서 제외할지 (시뮬레이터 정보 누수 방지) — A, C
