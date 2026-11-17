# AGENTS.md

이 저장소에서 작업하는 모든 AI 코딩 에이전트(Claude Code, Codex, Cursor 등)와 팀원이 따르는 공통 규칙이다.
규칙과 실제 코드가 충돌하면 작업을 멈추고 사람에게 확인한다.

## 1. 프로젝트 개요

캡스톤 39번 과제: **멀티모달 검색 및 Multi-Stage 추천 시스템**.

- CLIP 기반 멀티모달 검색 (텍스트 / 이미지 / 하이브리드) + FAISS
- 3-Stage 추천: Two-Tower 후보 생성 → DeepFM 랭킹 → Re-ranking(다양성, MAB, 신규 상품)
- 세션 기반 실시간 추천 (GRU), Redis Feature Store
- 고객 행동 시뮬레이터, A/B 테스트, Streamlit 대시보드, Continuous Training
- 전체 시스템은 `docker-compose up` 한 번으로 로컬에서 실행된다

데이터 결정 사항:

- 상품 카탈로그: H&M Personalized Fashion Recommendations 상품 104,106건 (처음 정한 5만 건은 상품 수가 부족해 늘림, decisions.md "상품 카탈로그 출처")
- 한국어화: 범주형 컬럼은 사전 매핑, `prod_name`·`detail_desc`만 LLM으로 1회 번역 후 결과 CSV 사용
- 행동 로그: 시뮬레이터로 생성 (impression 이벤트 포함)

## 2. 역할과 모듈 소유권

| 역할 | 소유 모듈 |
|---|---|
| A 데이터·평가 | `src/simulator/`, `src/data/`, `src/evaluation/` |
| B 검색·실험 | `src/search/`, `src/abtest/`, `dashboard/` |
| C 추천 모델 | `src/recommendation/candidate/`, `src/recommendation/ranking/`, `src/recommendation/session/`, `src/features/`, `src/pipeline/retrain/` |
| D 서빙·인프라 | `src/recommendation/reranking/`, `src/serving/`, `src/feature_store/`, `src/pipeline/monitor/`, `docker/`, `docker-compose*.yml` |

- 다른 역할의 모듈을 수정해야 하면 **직접 고치지 말고** 변경 내용을 요약해서 사람에게 알린다.
- 공용 파일(`src/contracts/`, `configs/`, `pyproject.toml`)은 4명 합의 후에만 바꾼다.

## 3. 저장소 구조

```
.
├── AGENTS.md / CLAUDE.md
├── pyproject.toml / uv.lock
├── docker-compose.yml          # Redis + API + 대시보드 (+ 시뮬레이터)
├── docker-compose.gpu.yml      # GPU override (선택)
├── configs/
│   ├── config.yaml             # 하이퍼파라미터, 경로, 임계값
│   └── simulator.yaml          # 페르소나 비율, 전이 확률, 규모
├── src/
│   ├── contracts/              # 인터페이스 계약 (pydantic 모델, Protocol)
│   ├── common/                 # config 로더, 시드, 로깅, 지연시간 측정 유틸
│   ├── data/                   # H&M 전처리, 번역 결과 로드, 분할, 네거티브 샘플링
│   ├── simulator/
│   ├── features/               # 오프라인·온라인 공통 피처 정의
│   ├── search/
│   ├── recommendation/
│   │   ├── candidate/          # Two-Tower
│   │   ├── ranking/            # DeepFM
│   │   ├── reranking/          # 다양성, MAB, 신규 상품, cold start
│   │   ├── session/            # GRU 세션 인코더
│   │   └── pipeline.py         # API 없이 실행하는 오프라인 파이프라인 러너
│   ├── feature_store/          # Redis 저장·조회
│   ├── serving/                # FastAPI 앱
│   ├── abtest/
│   ├── evaluation/
│   │   └── metrics.py          # 모든 지표의 유일한 구현 위치 (명세 지정 경로)
│   └── pipeline/
│       ├── monitor/            # CT 모니터링·트리거
│       └── retrain/            # 재학습 job, 모델 버전 관리
├── dashboard/                  # Streamlit 앱
├── scripts/                    # 일회성 실행 스크립트 (데이터 생성, 학습, 인덱스 빌드)
├── tests/
├── docs/                       # 실험 리포트, decisions.md
├── data/                       # git 제외
└── models/                     # git 제외 (버전 디렉터리)
```

## 4. 개발 환경 (버전 고정)

| 영역 | 패키지 | 버전 |
|---|---|---|
| 런타임 | Python | 3.12 |
| 환경 관리 | uv | 0.12 |
| 딥러닝 | torch | 2.14 (CPU 인덱스 기본) |
| CLIP | transformers | 5.18 (한국어 CLIP 호환 문제 시 4.x로 고정) |
| 토크나이저 | sentencepiece | 0.2 (SigLIP 다국어 모델용, decisions.md "한국어 CLIP 모델") |
| 벡터 검색 | faiss-cpu | 1.15 |
| API | fastapi / uvicorn / pydantic / python-multipart | 0.142 / 0.54 / 2.13 / 0.0.32 |
| 대시보드 | streamlit / plotly | 1.65 / 7.1 |
| Feature Store | Redis 서버 / redis-py | `redis:8-alpine` / 8.1 |
| 데이터 | pandas / pyarrow / numpy | 3.0 / 25 / 2.5 |
| 검색 베이스라인 | bm25s / kiwipiepy | 0.3 / 0.24 |
| 통계 | scipy / statsmodels | 1.18 / 0.15 |
| 설정 | pydantic-settings / PyYAML | 2.15 / 6.0 |
| 이미지 | pillow | 12.3 |
| 테스트 | pytest / httpx | 9.1 / 0.28 |
| 코드 품질 | ruff / mypy | 0.16 / 2.4 |

명령어:

```bash
uv sync                      # 환경 구성 (uv.lock 기준)
uv run pytest                # 테스트
uv run ruff check . && uv run ruff format .
uv run mypy src
docker compose up            # 전체 시스템 실행
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up   # GPU 사용 시
```

- **패키지를 임의로 추가하거나 업그레이드하지 않는다.** 필요하면 이유와 함께 사람에게 제안한다.
- `uv.lock`은 반드시 커밋한다.

## 5. 코딩 규칙

- **설정 분리**: 하이퍼파라미터, 파일 경로, 임계값, 모델 이름은 `configs/`에서만 읽는다. 코드에 하드코딩하지 않는다.
- **시드**: `random_seed=42`. 시뮬레이터, 분할, 학습 모두 `src/common/seed.py`의 함수로 고정한다.
- **타입 힌트**: 모든 public 함수에 작성한다. `mypy src`가 통과해야 한다.
- **로깅**: `print` 대신 `logging`을 쓴다.
- **디바이스**: 코드는 CPU에서 반드시 동작해야 한다. GPU는 `torch.cuda.is_available()`로 감지할 때만 쓴다.
- **pandas 3.0**: Copy-on-Write 기본. 체인 할당(`df[a][b] = x`) 금지, `.loc` 사용. 문자열 dtype 변경에 주의한다.
- **외부 클라우드 API 금지**: 런타임 코드에서 OpenAI·Claude·AWS·GCP 등 외부 API를 호출하지 않는다. 모델 가중치는 빌드 시점에 받아 볼륨으로 넣는다.
- **전략 교체 가능 구조**: 추천 전략은 전략 패턴으로 구현하고 config로 전환한다.

## 6. 인터페이스 계약

모든 모듈 간 연결은 `src/contracts/`에 정의된 타입으로만 한다.

현재 계약은 **v0 초안**이다 (D 작성, decisions.md "계약 v0 운영"). 구현하면서 바꿔야 하면 아래 절차로 변경한다.

1. 계약을 바꾸는 PR은 제목에 `!`를 붙인다 (예: `feat(contracts)!: Ranker에 context 인자 추가`).
2. 해당 계약을 **제공하는 역할과 사용하는 역할의 승인**을 받아 머지한다 (아래 표 기준. 4명 전원이 아니어도 된다).
3. 결정과 이유를 `docs/decisions.md`에 기록한다.
4. v0 초안과 다르게 **먼저 구현한 코드가 있으면 그 구현의 형식을 우선**하고, 계약을 그 형식에 맞춰 수정한다.
5. 데이터 스키마(`schemas.py`)는 데이터 생성 후 바꾸면 재생성·재학습이 필요하므로, 변경 전에 A와 영향 범위를 먼저 확인한다.

| 계약 (`src/contracts/` 파일) | 제공 → 사용 |
|---|---|
| `Product`, `User`, `Event` 스키마, 분할·네거티브 샘플 파일 (`schemas.py`) | A → 전원 |
| 지표 함수 시그니처 (`metrics.py`, 구현은 `src/evaluation/metrics.py`) | A → B, C |
| 시뮬레이터 폐루프 `UserSimulator.respond(user_id, recommended_ids, now) -> list[Event]` (`simulator.py`) | A → B, D |
| `SearchEngine.search(text, image, k)` (`search.py`) | B → D |
| `CandidateGenerator.generate(user_id, n, session)` / `Ranker.score(user_id, product_ids, context)` / `SessionEncoder.encode(clicks)` (`recommendation.py`) | C → D |
| 공통 피처 `FeatureUpdater.apply(state, event)` (`features.py`, 구현은 `src/features/`) | C → D |
| `FeatureStore.get(user_id)` / `ingest(events)` (`features.py`) | D → 파이프라인 |
| `ReRanker.rerank(user_id, scored_items, n)` (`recommendation.py`) | D → 파이프라인 |
| 추천 전략·오프라인 러너 `Recommender.recommend(user_id, n, as_of)` (`pipeline.py`) | C·D → A, B |
| MAB 피드백 `FeedbackSink.observe(events)` (`pipeline.py`) | D ← A/B 러너, API |
| API 요청·응답 (`api.py`) | D → 전원 |
| 인기·트렌딩 집계 `popular_items` / `trending_items` (`popularity.py`, 구현은 `src/recommendation/reranking/popularity.py`) | D → C (popular 베이스라인), D (cold start) |
| 모델 버전 `models/<model>/v<N>/` + `meta.json` + `CURRENT`, 로더 `load(version_dir, meta, deps)`, 재학습 요청 (`model_registry.py`) | C ↔ D |

### 데이터 스키마

- **products**: `product_id`(str, `P` + 숫자), `name_ko`, `name_en`, `desc_ko`, `category_l1`, `category_l2`, `category_l3`, `color`, `price`(int), `image_path`, `registered_at`(datetime)
- **users**: `user_id`(str, `U` + 숫자), `age_group`, `gender`, `signup_at`, `persona`
- **events**: `event_id`, `user_id`, `session_id`, `event_type`(`impression` | `search` | `view` | `cart` | `purchase`), `product_id`(search면 null), `query`(search만), `position`(impression만), `timestamp`

## 7. API 필수 응답 규격 (자동 채점 기준, 변경 금지)

- `POST /api/search` → `search_type`("text" | "image" | "hybrid"), `results[]`(product_id, name, score, price), `latency_ms`(float), `total_count`(int)
- `GET /api/recommend?user_id=&top_n=` → `user_id`, `recommendations[]`(product_id, score, reason, is_exploration), `pipeline_latency`(candidate_ms, ranking_ms, reranking_ms, total_ms), `session_context`(recent_clicks, session_interest)

응답은 pydantic 모델로 정의하고 스키마 테스트를 유지한다.

## 8. 평가 규칙

- 지표는 **`src/evaluation/metrics.py`의 함수만** 사용한다. 다른 곳에서 지표를 재구현하지 않는다.
- 데이터 분할은 시간 기반 8:1:1. **test 기간의 데이터를 학습·피처·튜닝에 쓰지 않는다** (leakage 금지). 튜닝은 valid로만 한다.
- 네거티브: Two-Tower는 랜덤 1:4, Ranking은 impression 후 비클릭.
- 응답 시간은 warm-up 10회 후 100회 호출의 p95로 측정한다 (`src/common/latency.py`).
- 지표가 비정상적으로 높으면 leakage부터 의심하고 사람에게 보고한다.

| 목표 | 값 |
|---|---|
| 검색 MRR / NDCG@10 | ≥ 0.55 / ≥ 0.50 |
| Recall@300 (Two-Tower) | ≥ 0.30 |
| Ranking AUC | ≥ 0.70 |
| HitRate@50 / NDCG@50 / Coverage | ≥ 0.20 / ≥ 0.08 / ≥ 0.20 |
| 검색·추천 API p95 | ≤ 200ms |
| 후보 추출 / 피처 조회 | ≤ 100ms / ≤ 10ms |

## 9. Git 규칙

- 브랜치는 `<역할>/<주제>`, 주제는 영어 kebab-case (예: `a/simulator-impression`, `d/recommend-api-stub`).
- PR 전에 `ruff`, `mypy`, `pytest`를 모두 통과시킨다.
- 머지는 squash merge만 쓴다 (저장소 설정으로 강제). `main`에는 PR 제목이 그대로 커밋 메시지로 남는다.
- `data/`, `models/`, H&M 원본 이미지, 대용량 파일은 커밋하지 않는다.

### `main` 보호 규칙

저장소 플랜 제약으로 GitHub 브랜치 보호를 걸 수 없어 **규칙으로 보호한다.** 시스템이 막아 주지 않으므로 모두가 직접 지킨다.

1. `main`에 직접 push하지 않는다. force push와 브랜치 삭제도 금지한다. 모든 변경은 PR로 들어간다.
2. CI의 `check`와 `pr-title`이 모두 통과하기 전에는 머지하지 않는다.
3. **머지 직전 최신화 확인**: PR 브랜치가 최신 `main`을 포함하지 않으면(다른 PR이 그사이 머지됨), PR 브랜치에 `main`을 병합하고 CI가 다시 통과한 뒤 머지한다. 글자 충돌이 없어도 합치면 깨지는 경우(이름 변경, 계약 변경 등)를 막기 위해서다. 브랜치 갱신은 merge로 하고 rebase + force push는 하지 않는다 (1번).
4. 승인은 **경계에 걸린 PR**에만 필요하다 (아래 표). 자기 모듈 안에서만 바뀌는 PR은 CI 통과 후 작성자가 바로 머지한다.
5. AI 에이전트는 사람의 명시적 지시 없이 PR을 머지하거나 `main`에 push하지 않는다.
6. 규칙을 어긴 커밋이 `main`에 들어가면 숨기지 말고 팀에 알린 뒤 revert PR로 되돌린다.

```bash
# 3번 확인: 출력이 "최신"이면 바로 머지, 아니면 갱신 후 CI 재통과를 기다린다
git fetch origin
git merge-base --is-ancestor origin/main origin/<PR 브랜치> && echo 최신 || gh pr update-branch <PR 번호>
gh pr checks <PR 번호> --watch
```

| PR이 바꾸는 것 | 머지 전 승인 |
|---|---|
| 자기 역할의 모듈만 (AGENTS.md 2장) | 불필요 (CI 통과 후 머지) |
| 계약 `src/contracts/` (제목에 `!`) | 해당 계약을 제공·사용하는 역할 (6장 표) |
| 공용 파일 `configs/`, `pyproject.toml`, `uv.lock` | 해당 값을 쓰는 역할. 모르면 전원 |
| 다른 역할의 모듈 | 그 모듈 소유자 |
| API 응답 규격 (7장) | B, D |

- **경계 PR은 작성자가 승인자를 직접 리뷰어로 지정한다** (`gh pr create --reviewer <아이디>` 또는 `gh pr edit <번호> --add-reviewer <아이디>`). 저장소 플랜(비공개 + Free) 제약으로 CODEOWNERS 자동 지정이 동작하지 않는다. 리뷰어를 지정해야 디스코드 알림도 간다.
- 승인자 아이디는 `.github/CODEOWNERS`에서 찾는다. 자기 모듈만 바꾼 PR은 리뷰어를 지정하지 않는다.
- 저장소 관리자도 같은 기준을 따른다.

### 최종 교차 검증 (W9, 12/5 코드 동결 전)

PR 단위 리뷰 대신 마지막에 짝끼리 결과물을 검증한다. 결과는 docs/ 리포트에 기록한다.

| 짝 | 검증 대상 |
|---|---|
| A ↔ C | 데이터 leakage(test 기간 미사용, `as_of`), 분할, 지표 계산이 `metrics.py`만 쓰는지, 리포트 수치 재현 |
| B ↔ D | API 응답 규격(7장), 응답 시간 p95, `docker compose up` 전체 기동, 대시보드 |

### 커밋 메시지 · PR 제목 형식

커밋 메시지와 PR 제목은 같은 형식을 쓴다. PR 제목은 CI(`PR Title` 워크플로의 `pr-title` job)가 검사한다.

```
<type>(<scope>): <요약>

<본문: 무엇을, 왜 (선택)>

Refs: #<이슈/PR 번호> (선택)
```

| 항목 | 규칙 |
|---|---|
| type | `feat` 기능 · `fix` 버그 · `refactor` 동작 변경 없는 구조 개선 · `perf` 성능 · `test` 테스트 · `docs` 문서 · `chore` 설정·의존성 · `ci` CI |
| scope (필수) | A `simulator` `data` `evaluation` · B `search` `abtest` `dashboard` · C `candidate` `ranking` `session` `features` `retrain` · D `reranking` `serving` `feature-store` `monitor` `docker` · 공용 `contracts` `config` `common` `repo` |
| 요약 | 한국어, "~추가", "~수정"처럼 끝낸다. 50자 이내, 마침표 없음 |
| `!` | 다른 사람 코드를 깨는 변경(계약, API 응답 규격 등)은 type(scope) 뒤에 `!`를 붙인다 |

예시:

```
feat(serving): 추천 API 응답 모델과 stub 파이프라인 추가
fix(simulator): 세션 종료 시 cart 이벤트가 누락되는 문제 수정
feat(contracts)!: Event에 position 필드 추가
```

## 10. 에이전트 작업 원칙

1. 작업 전에 해당 모듈의 소유자, 관련 계약(`src/contracts/`), `docs/decisions.md`(미결 사항 포함)를 확인한다. 미결 사항에 걸린 부분은 추측으로 구현하지 말고 담당자에게 확인한다.
2. 명세가 모호하면 추측으로 구현하지 말고 질문한다. 결정한 내용은 아래 "공유 결정 반영 절차"대로 기록한다.
3. 작업을 마치기 전에 `ruff`, `mypy`, `pytest`를 실행하고 결과를 보고한다.
4. 테스트를 통과시키려고 테스트를 약화하거나 지표 계산을 바꾸지 않는다.
5. 변경 범위는 요청받은 작업으로 한정한다. 관련 없는 리팩터링을 하지 않는다.

### 애매한 사항 처리 기준

정해지지 않은 것을 만나면 두 가지를 묻는다. ① 영향이 내 모듈 밖(다른 역할의 코드, 계약, 공용 설정, API 규격)으로 나가는가? ② 내가 구체적인 안을 낼 수 있는가?

| 영향 범위 | 구체안 | 처리 | 예시 |
|---|---|---|---|
| 내 모듈 안 | — | 혼자 결정하고 코드 PR (승인 불필요). 기록 기준에 해당하면 `decisions.md`에 한 줄 | 재랭킹 다양성 기준을 중분류로 함 |
| 내 모듈 밖 | 있음 | **제안 PR**: 관련 역할을 리뷰어로 지정하고, 승인을 합의로 본다. `decisions.md` 기록도 같은 PR에 넣는다 | 인기 상품 집계 함수 |
| 내 모듈 밖 | 없음 (선택지가 갈림, 방향 문제) | `decisions.md` **미결 사항**에 등록하고 대화한다. 결론이 나면 위 두 줄 중 하나로 처리 | 장기·단기 관심 결합 방식 |
| 과제 명세 자체가 모호 | — | 미결 사항에 등록하고 팀에서 해석을 정한다 (필요하면 조교 문의). 정한 해석은 `decisions.md`에 기록 | "이력 5개 미만"에 impression 포함 여부 |

**`decisions.md` 기록 기준**: 나중에 "왜 이렇게 했지?"라는 질문이 나올 만한 것은 기록한다.

- 기록한다: 명세 해석, 수치·임계값 선택, 데이터 처리 방식, 모듈 간 합의, 팀 규칙 변경, 리포트에 설명할 것
- 기록하지 않는다: 이름 짓기, 내부 구현 방식, 리팩터링처럼 내 모듈 안에서 끝나고 되돌리기 쉬운 것

**기한 규칙**: 미결 사항과 제안 PR에는 담당자와 기한을 적는다 (기본 2일). 기한까지 응답이 없으면 **제안자의 안으로 진행**하고, 이견이 생기면 그때 변경한다.

### 공유 결정 반영 절차

팀원 각자의 AI 에이전트가 공통으로 보는 것은 **저장소 파일뿐**이다. 메신저·회의·노션·에이전트 개인 메모리에서 정한 내용은 다른 사람의 에이전트에게 전달되지 않는다. 논의는 어디서 해도 되지만, **결론은 PR로 저장소에 남긴다.**

| 결정의 종류 | 기록 위치 |
|---|---|
| 기록 기준에 해당하는 모든 결정 | `docs/decisions.md` **자기 역할 구역**의 맨 아래에 한 줄 (무엇을, 왜, 담당) |
| 모듈 사이에 함수·데이터를 주고받는 결정 | `src/contracts/`에 타입·시그니처로 (경계 PR, 관련 역할 승인) |
| 담당·소유가 바뀌는 결정 | AGENTS.md 2장 표와 `.github/CODEOWNERS` |
| 아직 결론이 나지 않은 것 | `docs/decisions.md` "미결 사항"의 자기 역할 구역에 담당자와 함께 |

- 팀원은 작업 전에 `git pull`로 최신 결정을 받는다.
- 노션 등에 정리한 내용도 결론은 위 위치에 옮기고, 노션에는 저장소 링크를 남긴다.
