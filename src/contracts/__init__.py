"""모듈 간 인터페이스 계약 (AGENTS.md 6장). 변경은 영향받는 역할 전원의 확인이 필요하다.

- schemas: 데이터 스키마와 파일 행 형식 (A → 전원)
- search: SearchEngine (B → D)
- recommendation: CandidateGenerator, Ranker, SessionEncoder (C → D), ReRanker (D)
- api: API 요청·응답 (D → 전원)
- metrics: 지표 함수 시그니처 (A → B, C)
"""
