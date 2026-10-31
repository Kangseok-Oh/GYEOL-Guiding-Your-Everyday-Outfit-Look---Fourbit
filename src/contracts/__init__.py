"""모듈 간 인터페이스 계약 (AGENTS.md 6장).

v0 초안: D가 작성해 먼저 머지했다. 구현하면서 바꿔야 하면 제공·사용 역할이 합의한 PR로
변경한다 (제목에 `!`, 절차는 AGENTS.md 6장). 데이터 스키마는 A 확인 후 변경한다.

- schemas: 데이터 스키마와 파일 행 형식 (A → 전원)
- search: SearchEngine (B → D)
- recommendation: CandidateGenerator, Ranker, SessionEncoder (C → D), ReRanker (D)
- api: API 요청·응답 (D → 전원)
- metrics: 지표 함수 시그니처 (A → B, C)
"""
