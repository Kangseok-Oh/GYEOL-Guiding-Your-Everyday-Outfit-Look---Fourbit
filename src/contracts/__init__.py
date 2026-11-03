"""모듈 간 인터페이스 계약 (AGENTS.md 6장).

v0 초안: D가 작성해 리뷰 없이 먼저 머지했다. 이미 다르게 구현한 코드가 있으면 그 형식을
우선해 계약을 고친다. 그 밖의 변경은 제공·사용 역할이 합의한 PR로 한다 (제목에 `!`,
절차는 AGENTS.md 6장).

- schemas: 데이터 스키마와 파일 행 형식 (A → 전원)
- search: SearchEngine (B → D)
- recommendation: CandidateGenerator, Ranker, SessionEncoder (C → D), ReRanker (D)
- api: API 요청·응답 (D → 전원)
- metrics: 지표 함수 시그니처 (A → B, C)
- pipeline: Recommender(추천 전략·오프라인 러너), FeedbackSink(MAB 보상) (C·D → A, D → B)
- simulator: UserSimulator 폐루프 (A → B, D)
- features: OnlineUserFeatures, FeatureUpdater (C), FeatureStore (D)
- model_registry: 모델 버전 디렉터리·meta.json·재학습 요청 (C ↔ D)
- popularity: 인기·트렌딩 집계 함수 형식 (D → C, D)
"""
