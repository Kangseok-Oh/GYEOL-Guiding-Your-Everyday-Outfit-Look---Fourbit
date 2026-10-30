# 결 (GYEOL) — Guiding Your Everyday Outfit Look

> "당신의 취향, 그 결을 따라"

멀티모달 검색 및 Multi-Stage 추천 시스템 (캡스톤디자인 39번 과제, 팀 Fourbit)

## 개요

| 기능 | 엔드포인트 |
|---|---|
| 멀티모달 검색 (텍스트 · 이미지 · 하이브리드) | `POST /api/search` |
| 개인화 추천 (후보 생성 → 랭킹 → 재랭킹 + MAB + 세션) | `GET /api/recommend?user_id=&top_n=` |
| 평가 · A/B 테스트 대시보드 | `http://localhost:8501` |
| 시뮬레이터 + 전체 실행 | `docker compose up` |

## 아키텍처

<!-- TODO: 아키텍처 다이어그램 -->

| 구성 요소 | 기술 |
|---|---|
| 멀티모달 임베딩 | CLIP (transformers) |
| 벡터 검색 | FAISS (IVF+PQ / HNSW) |
| 후보 생성 | Two-Tower |
| 랭킹 | DeepFM |
| 세션 인코더 | GRU |
| 재랭킹 | 다양성 규칙, MAB, 신규 상품 노출 |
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
cp .env.example .env
uv run pytest                # 테스트
docker compose up            # 전체 시스템 실행 (TODO)
```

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

- [docs/](docs/) — 검색 · 추천 · A/B 테스트 리포트 (TODO)
- [docs/decisions.md](docs/decisions.md) — 설계 결정 기록
