# 결 (GYEOL) — Guiding Your Everyday Outfit Look

> "당신의 취향, 그 결을 따라"

멀티모달 검색 및 Multi-Stage 추천 시스템 (캡스톤디자인 39번 과제, 팀 Fourbit)

## 개요

| 기능 | 엔드포인트 · 실행 |
|---|---|
| 멀티모달 검색 (텍스트 · 이미지 · 하이브리드, 사진 + 바꿀 속성) | `POST /api/search` |
| 개인화 추천 (후보 생성 → 랭킹 → 재랭킹, 세션 단기 관심 결합) | `GET /api/recommend?user_id=&top_n=` |
| 행동 이벤트 수집 (실시간 피처 · MAB 보상) | `POST /api/events` |
| 평가 · A/B 테스트 대시보드 | `http://localhost:8501` |
| 전체 실행 (실시간 시뮬레이터 · CT 모니터 포함) | `docker compose up` |

## 아키텍처

모델·검색 인덱스 파일이 없으면 그 자리는 stub 구현으로 돈다 (`src/serving/stubs.py`, API 시작 로그에 표시).

### 온라인: `docker compose up`

```mermaid
flowchart LR
    SIM["실시간 시뮬레이터<br/>(가상 사용자)"]
    DASH["대시보드 :8501<br/>Streamlit"]
    MON["CT 모니터<br/>10분마다"]

    subgraph API["API 서버 :8000 (FastAPI)"]
        direction TB
        SEARCH["POST /api/search<br/>SigLIP → FAISS HNSW<br/>+ BM25 결합 · 수정형 검색"]
        subgraph REC["GET /api/recommend"]
            direction LR
            S1["Stage 1<br/>Two-Tower<br/>후보 300개"] --> S2["Stage 2<br/>DeepFM<br/>CTR 예측"] --> S3["Stage 3<br/>Re-ranking<br/>노출 벌점 · 다양성<br/>MAB · 신규 상품"]
            GRU["세션 인코더<br/>GRU"] -.->|"단기 관심 결합"| S1
            COLD["cold start<br/>인기 · 트렌딩 · 본 셀 인기"] -.->|"이력 5개 미만"| S3
        end
        EVENTS["POST /api/events"]
    end

    REDIS[("Redis<br/>Feature Store")]
    MODELS[/"models/<br/>CURRENT 버전"/]
    LOGS[("이벤트 로그<br/>배치 + 실시간")]
    REPORTS[/"docs/ · data/eval/<br/>평가 · A/B 결과"/]

    SIM -->|"추천 요청"| REC
    SIM -->|"노출 · 클릭 · 구매"| EVENTS
    EVENTS -->|"실시간 피처"| REDIS
    EVENTS -->|"탐색 보상"| S3
    EVENTS -->|"덧붙이기"| LOGS
    LOGS -.->|"시작 시 피처 적재"| REDIS
    REDIS -->|"최근 조회 · 세션 클릭"| REC
    MODELS -.->|"CURRENT 바뀌면 다시 로딩"| API
    LOGS --> MON
    MON -->|"재학습 요청"| MODELS
    DASH -->|"검색 체험"| SEARCH
    REPORTS --> DASH
```

### 오프라인: 데이터 · 학습 · Continuous Training

```mermaid
flowchart LR
    HM[("H&M 상품<br/>104,106건")] --> PREP["전처리 · 한국어화"] --> PROD[("products")]
    PROD --> SIMB["시뮬레이터 배치 생성<br/>페르소나 · 상품 매력도"] --> EV[("events<br/>100만 건")]
    EV --> SPLIT["시간 기반 분할<br/>train / valid / test = 8:1:1"]
    SPLIT --> TRAIN["학습<br/>Two-Tower · DeepFM · GRU"]
    PROD --> IDX["SigLIP 임베딩<br/>FAISS 인덱스 · BM25"]
    TRAIN --> VER[/"models/모델/vN<br/>meta.json · CURRENT"/]
    IDX --> VER
    SPLIT --> EVAL["오프라인 평가<br/>as_of 고정 러너 · metrics.py"]
    VER --> EVAL
    LIVE[("실시간 로그")] --> MON["CT 모니터<br/>신규 로그 · HitRate · CTR"]
    VER --> MON
    MON -->|"기준 초과"| REQ[/"재학습 요청"/] --> JOB["재학습 job<br/>(호스트)"] --> NEW[/"새 버전 발행"/]
    NEW --> CMP["비교 평가<br/>cutoff 이후 구간"] -->|"사람이 활성화"| VER
```

| 단계 | 담당 | 위치 |
|---|---|---|
| 전처리 · 시뮬레이터 · 분할 · 평가 지표 | A | `src/data/`, `src/simulator/`, `src/evaluation/` |
| 검색 · A/B 테스트 · 대시보드 | B | `src/search/`, `src/abtest/`, `dashboard/` |
| Two-Tower · DeepFM · GRU · 피처 · 재학습 | C | `src/recommendation/{candidate,ranking,session}/`, `src/features/`, `src/pipeline/retrain/` |
| Re-ranking · Feature Store · API · CT 모니터 · Docker | D | `src/recommendation/reranking/`, `src/feature_store/`, `src/serving/`, `src/pipeline/monitor/`, `docker/` |

| 구성 요소 | 기술 |
|---|---|
| 멀티모달 임베딩 | SigLIP 다국어 (`google/siglip-base-patch16-256-multilingual`, transformers) |
| 벡터 검색 | FAISS HNSW + BM25(kiwipiepy 형태소) RRF 결합 |
| 후보 생성 | Two-Tower (FAISS HNSW) + 세션 GRU 단기 관심 결합 |
| 랭킹 | DeepFM (상품 과거 CTR 피처) |
| 세션 인코더 | GRU |
| 재랭킹 | 노출 벌점(Coverage), 다양성 규칙, MAB, 신규 상품 노출, cold start 폴백 |
| Feature Store | Redis |
| API | FastAPI |
| 대시보드 | Streamlit + Plotly |
| 실행 | Docker Compose |

## 실행 방법

uv는 **0.12** 버전이 필요하다 (`pyproject.toml`의 `required-version`으로 강제, 다른 버전이면 오류).
Homebrew 등으로 다른 버전을 설치했다면 지우고 아래로 설치한다. `uv self update`는 쓰지 않는다.

```bash
curl -LsSf https://astral.sh/uv/0.12.24/install.sh | sh   # macOS · Linux
uv --version                 # 0.12.x 확인
```

```bash
uv sync                      # 환경 구성
cp .env.example .env         # 실행 환경 값 (포트, Redis, PYTHONHASHSEED)
uv run pytest                # 테스트
```

### 데이터 · 모델 배치

`data/`와 `models/`는 git에 없으므로 공유받은 파일을 아래 위치에 둔다. 저장소 루트 기준이다.

| 받은 것 | 둘 곳 |
|---|---|
| 데이터 `data_v6/`의 products · users · events · item_popularity · generation_meta.json | `data/processed/` |
| 데이터 `data_v6/`의 train · valid, `ranking_v6/`, `two_tower_data_v6/`의 나머지 파일 전부 | `data/splits/` |
| C 모델 묶음의 `models/<model>/v<N>/` (two_tower · deepfm · session_gru) | `models/<model>/v<N>/` |
| C 모델 묶음의 `models/<model>/CURRENT` | `models/<model>/CURRENT` (**버전 디렉터리를 다 복사한 뒤에**) |
| 검색 인덱스 (`products.faiss`, `product_ids.json`, `vectors.npy`, `bm25/`, `meta.json`) | `models/faiss/` |

- test 분할(`test.parquet`, `two_tower_test.parquet`)은 최종 평가(A) 때만 `data/splits/`에 넣는다. 서빙에는 필요 없다.
- `CURRENT`가 가리키는 버전에 `meta.json`이 없으면 그 모델은 stub으로 돈다. API 시작 로그의 `추천 모델 버전 (None은 stub): {...}`로 확인한다.
- 검색 인덱스는 지금 카탈로그(`data/processed/products.parquet`)로 만든 것이어야 한다. 카탈로그에 없는 상품이 들어 있으면 API가 시작에 실패한다. 다시 만들려면 아래 "검색 인덱스와 CLIP 가중치"를 따른다.
- API는 시작할 때 `data/processed/events.parquet`와 `data/live/events.jsonl`을 재생해 사용자 피처를 FeatureStore(Redis)에 채운다. 이벤트 100만 건이면 약 10초 걸리고, 그동안 `/health`가 응답하지 않는다 (decisions.md "FeatureStore 시작 적재").

### 로컬 실행

`.env`의 값을 프로세스 시작 전에 적용하려면 `--env-file`을 붙인다. `PYTHONHASHSEED`는 이렇게 해야만 효과가 있다.

```bash
uv run --env-file .env uvicorn src.serving.app:app --reload     # API  http://localhost:8000/health
uv run --env-file .env streamlit run dashboard/app.py           # 대시보드 http://localhost:8501
```

### 검색 인덱스와 CLIP 가중치

검색 인덱스(`models/faiss/`)가 있으면 API가 CLIP 검색을 쓰고, 없으면 stub 검색으로 뜬다. 인덱스를 빌드할 때 CLIP 가중치를 Hugging Face에서 받아 `.env`의 `HF_HOME`(`models/hf/`)에 저장한다. 저장소 루트에서 실행한다.

```bash
uv run --env-file .env python -m src.search.build    # 가중치 받기(처음 1회, 약 1.4GB) + 인덱스 빌드
```

- Docker 컨테이너는 `models/hf/`를 읽기 전용으로 쓰고 Hugging Face에 접속하지 않는다 (`HF_HUB_OFFLINE=1`). `--env-file .env` 없이 빌드하면 가중치가 `~/.cache/huggingface`에 저장돼 컨테이너가 찾지 못하고 시작에 실패한다.
- macOS에서는 torch와 faiss의 OpenMP 런타임이 충돌한다. 로컬에서 검색 코드를 실행·테스트할 때 `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1`을 앞에 붙인다 (Linux·Docker는 영향 없음).

### Docker로 전체 실행

```bash
docker compose up --build    # Redis + API(:8000) + 대시보드(:8501) + 실시간 시뮬레이터 + CT 모니터
```

- `data/`, `models/`, `configs/`는 이미지에 넣지 않고 읽기 전용 볼륨으로 마운트한다. CLIP 가중치도 `models/hf/`에서 읽는다 (위 절).
- 예외로 `data/live/`는 쓰기 가능하게 마운트한다. API가 `POST /api/events`로 받은 이벤트를 `data/live/events.jsonl`에 덧붙인다 (아래 절). Linux에서는 처음 한 번 `mkdir -p data/live`로 만들어 두고, 호스트 사용자 uid가 1000이 아니면 `chmod 777 data/live`로 컨테이너 사용자가 쓸 수 있게 한다. 쓸 수 없으면 API가 시작에 실패한다.
- CT 모니터(`monitor` 서비스)는 10분마다 지표·신규 로그를 확인하고 `models/_retrain/requests/`에 재학습 요청을 쓴다. 그래서 이 서비스만 `models/`를 쓰기 가능하게 마운트한다(쓰는 곳은 `_retrain/`뿐). Linux에서 호스트 사용자 uid가 1000이 아니면 `models/`에 컨테이너 사용자가 쓸 수 있게 권한을 준다. 재학습 job은 호스트에서 실행한다 (아래 "CT 모니터").
- `.env`가 없으면 기본값으로 실행된다. compose 안에서 `REDIS_HOST`는 항상 `redis`다.
- 이미지는 `docker/Dockerfile` 하나에서 `api`, `dashboard` target으로 나뉜다.

### 실시간 이벤트 로그

- 배치 로그 `data/processed/events.parquet`(`paths.events`, 시뮬레이터 출력)는 그대로 두고, 서비스 중 받은 이벤트는 `data/live/events.jsonl`(`paths.live_events`)에 한 줄씩 쌓는다.
- 이벤트 로그를 읽는 코드는 둘을 합쳐 읽는 `src.feature_store.event_log.read_all_events(config)`를 쓴다 (CT 모니터, cold start 인기 집계, 재학습 job).
- 시뮬레이터 배치 로그를 다시 만들면 `data/live/`도 지운다. 이전 시뮬레이션의 이벤트가 섞인다.
- 오프라인 평가(`src/recommendation/pipeline.py`)는 이 파일을 읽지 않는다.

### 실시간 시뮬레이터

`docker compose up`의 `simulator` 서비스(`src/serving/sim_driver.py`)가 가상 사용자로 API를 계속 호출한다. 방문마다 가입한 사용자 하나를 골라 `GET /api/recommend`로 추천을 받고, 시뮬레이터 반응(노출·클릭·장바구니·구매)을 `POST /api/events`로 보낸다. 설정은 `configs/simulator.yaml`의 `realtime`이다.

- 시뮬레이션 시계: 배치 데이터 다음 날(`date.sim_date`) 또는 실시간 로그 마지막 이벤트 다음부터 실제 1초에 1분(`time_scale` 60)씩 간다.
- 속도: 초당 추천 `requests_per_second`(2)회. 끄려면 `realtime.enabled: false` 또는 `docker compose stop simulator`.
- 응답 시간을 잴 때는 부하가 섞이지 않게 먼저 `docker compose stop simulator`를 한다.

### 시연 화면 (선택)

`docker compose up`으로 API가 떠 있을 때, 검색·추천·재학습을 한 화면에서 보여 주는 시연용 웹 페이지다 (`scripts/demo_web.py`, 표준 라이브러리 HTTP 서버). 평가 결과는 대시보드(:8501)에서 본다.

```bash
uv run python -m scripts.demo_web --port 8600          # http://localhost:8600
# 다른 PC에서 열 때: --host 0.0.0.0, compose 파일을 더 쓸 때: --compose-file 을 여러 번
```

| 메뉴 | 내용 |
|---|---|
| 1 시스템 | 컨테이너 상태, 운영 모델 버전(`CURRENT`), 배치·실시간 이벤트 수 |
| 2 검색 | 텍스트, 사진, 사진 + 바꿀 속성("회색으로") 예시 카드와 사진 올리기 |
| 3 추천 | 사용자별 추천 10개와 reason·탐색 표시, 상품 조회 이벤트를 보낸 뒤 세션 관심이 바뀐 추천 |
| 4 재학습 | CT 모니터 요청 → 재학습 job 실행·진행 표시 → 운영 교체·되돌리기 |

- 예시 사진은 카탈로그 이미지(`paths.data_dir`)를 쓰므로 `data/images/`가 있어야 보인다.
- 3 추천의 조회 버튼은 실제로 `POST /api/events`를 보내 서버 상태(피처·실시간 로그)를 바꾼다.
- 4 재학습은 호스트에서 `python -m src.pipeline.retrain --pending`(약 15분)과 `src.pipeline.monitor.compare`를 실행하고, 운영 교체·되돌리기는 `models/<model>/CURRENT`를 바꾼다. 시연 환경에서만 쓴다. 재학습 job을 API와 다른 CPU에 묶으려면 `--retrain-cpus 8-15`(taskset 형식)를 준다.

### 응답 시간 측정

서버를 띄운 상태에서 명세 조건(warm-up 10회 후 100회 호출의 p95)으로 검색·추천 API, 후보 추출, 피처 조회를 잰다. 예산은 `configs/config.yaml`의 `latency.budgets_ms`이고, 하나라도 넘으면 종료 코드 1이다.

```bash
uv run --env-file .env python -m src.serving.benchmark --output docs/latency.json
```

- 결과 JSON에 실측 하드웨어 정보(측정한 머신)가 같이 남는다.
- 벤치마크 전용 사용자(`U990001`, `U990002`)에게 이벤트를 넣으므로 서버 상태가 조금 바뀐다. 이벤트 시각은 실제 시각이 아니라 이벤트 로그의 마지막 이벤트 직후(로그 시계)로 넣는다. 저장소의 `data/`를 읽을 수 있는 곳에서 실행한다.

### CT 모니터 (재학습 트리거)

모델마다 `CURRENT` 버전이 학습한 데이터 이후 쌓인 이벤트 수와 모니터 지표를 확인하고, 기준을 넘으면 `models/_retrain/requests/<시각>.json`에 재학습 요청을 쓴다. 기준은 `configs/config.yaml`의 `continuous_training`이다.

```bash
uv run --env-file .env python -m src.pipeline.monitor              # 한 번 확인
uv run --env-file .env python -m src.pipeline.monitor --every 600  # 600초마다 확인 (docker compose의 monitor 서비스와 같음)
uv run --env-file .env python -m src.pipeline.monitor --metric hitrate_at_50=0.18   # 지표 수동 입력
```

- `--metric`을 주지 않으면 실시간 로그(`data/live/events.jsonl`)로 HitRate@50·CTR를 계산한다. 추천이 `monitor_min_requests`(200)건보다 적으면 계산하지 않는다.
- 기준 시각은 이벤트 로그의 마지막 이벤트 직후다 (이벤트가 시뮬레이션 날짜라서).
- 신규 로그는 운영 버전의 재학습 구간 끝(cutoff) 이후 이벤트다. 재학습 job은 신규 로그 중 최근 1만 건(`retrain_new_log_threshold`)을 8:1:1로 나눠 그 train 끝까지 학습하고, 그 시각을 새 버전의 cutoff로 남긴다. 학습하지 못한 마지막 2할(약 2천 건)은 다음 확인에서 다시 신규 로그로 센다. 이 꼬리만으로는 임계값보다 적어 활성화 직후 바로 다시 요청하지 않는다 (재학습 중에 실시간 로그가 임계값만큼 쌓였으면 요청한다).
- 재학습 job이 처리하지 않은 요청이 있거나, 발행된 새 버전이 아직 활성화되지 않은 모델은 다시 요청하지 않는다.

요청이 생기면 호스트에서 재학습 job(C)을 실행한다. 학습이 무거워 서빙과 같은 자원에서 자동으로 돌리지 않고, compose에도 넣지 않았다.

```bash
uv run --env-file .env python -m src.pipeline.retrain --pending    # 결과: models/_retrain/results/<요청>.json
```

job은 새 버전(`models/<model>/v<N>`)만 만들고 `CURRENT`는 바꾸지 않는다. 결과 파일의 `status`·`validated_combination`을 확인한 뒤 그 조합을 한꺼번에 활성화한다. API는 다음 요청에서 바뀐 모델을 다시 로드한다.

```bash
printf 'v7\n' > models/two_tower/CURRENT     # validated_combination의 버전으로 (예: two_tower 7, deepfm 4, session_gru 3)
printf 'v4\n' > models/deepfm/CURRENT
printf 'v3\n' > models/session_gru/CURRENT
```

- 발행은 서빙 검증을 통과했다는 뜻이지 성능이 좋아졌다는 뜻이 아니다. 재학습 버전은 기존 VALID·TEST 기간까지 학습하므로 그 구간으로는 비교할 수 없다. 재학습 구간 끝(cutoff) 이후에 쌓인 이벤트(실시간 시뮬레이터)로 기존 버전과 같이 평가해 비교한다.

```bash
uv run --env-file .env python -m src.pipeline.monitor.compare --result models/_retrain/results/<요청>.json
# → docs/ct_comparison_<cutoff>.json · .md: 운영(CURRENT)·도전 버전의 HitRate·NDCG·Coverage와 사용자별 차이의 신뢰구간
```

- 실시간 시뮬레이터 로그는 운영 버전이 보여 준 추천에 대한 반응이라, 이 로그로 비교하면 운영 버전이 유리하게 나온다. 도전 버전이 학습하지 않은 배치 구간만 보려면 `--until <재학습 요청 시각>`을 준다. 대신 사용자가 적어 신뢰구간이 넓다. 교체 판단은 각 버전이 직접 추천을 보여 주는 A/B 실험으로 한다 (시연 결과 [docs/ct_report.md](docs/ct_report.md)).

- **A의 최종 TEST 평가가 끝나기 전에는 재학습 버전을 활성화하지 않는다.** TEST 기간 이벤트로 학습한 버전이다.
- 쓰지 않기로 한 버전은 `models/<model>/v<N>` 디렉터리를 지우거나 `models/` 밖으로 옮긴다. 그래야 모니터가 활성화 대기를 풀고 다음 확인에서 다시 요청한다.
- 되돌리려면 `CURRENT`를 이전 버전으로 다시 쓴다.

## 저장소 구조

[AGENTS.md](AGENTS.md) 3장 참고.

## 팀 역할

| 이름 | 역할 | 담당 |
|---|---|---|
| 오강석 | 팀장 · PM · GitHub 관리 / D 서빙·통합 | 재랭킹·MAB, Redis, FastAPI, Docker, CT 모니터·트리거 |
| 정승현 | 재무 / C 추천 모델 | Two-Tower, DeepFM, 세션 인코더, 재학습 |
| 남윤서 | 위키 / A 데이터·평가 | 전처리·번역, 시뮬레이터, metrics, 평가 |
| 김소원 | 문서·발표 / B 검색·실험 | CLIP 검색, FAISS, BM25, A/B 테스트, 대시보드 |

## 실험 리포트

- [docs/decisions.md](docs/decisions.md) — 설계 결정 기록
- [docs/search_report.md](docs/search_report.md) — 검색 실험 리포트
- [docs/recommendation_report.md](docs/recommendation_report.md) — 추천 모델 실험 리포트 (평가 프로토콜은 부록)
- [docs/offline_evaluation_test.md](docs/offline_evaluation_test.md) — 최종 TEST 오프라인 추천 평가 (`python -m src.evaluation.offline --split test`, 1회)
- [docs/abtest_report.md](docs/abtest_report.md) — A/B 테스트 리포트
- [docs/latency.json](docs/latency.json) — API 응답 시간 측정 결과 (`src.serving.benchmark`)
- [docs/ct_report.md](docs/ct_report.md) — CT 시연 (재학습 → 비교 → 활성화, 운영·재학습 버전 A/B)
- [docs/data_evaluation_report.md](docs/data_evaluation_report.md) — 데이터·시뮬레이터·평가 실험 (A)
- 최종 리포트 (작성 중)
