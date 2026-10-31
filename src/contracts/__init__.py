"""모듈 간 인터페이스 계약 (AGENTS.md 6장).

v0 초안: D가 작성해 리뷰 없이 먼저 머지했다. 이미 다르게 구현한 코드가 있으면 그 형식을
우선해 계약을 고친다. 그 밖의 변경은 제공·사용 역할이 합의한 PR로 한다 (제목에 `!`,
절차는 AGENTS.md 6장).

- schemas: 데이터 스키마와 파일 행 형식 (A → 전원)
- search: SearchEngine (B → D)
- recommendation: CandidateGenerator, Ranker, SessionEncoder (C → D), ReRanker (D)
- api: API 요청·응답 (D → 전원)
- metrics: 지표 함수 시그니처 (A → B, C)
"""
