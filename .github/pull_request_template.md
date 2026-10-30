<!-- PR 제목 형식: <type>(<scope>): <요약>  예) feat(serving): 추천 API stub 추가
     squash merge 시 PR 제목이 main 커밋 메시지가 된다. 규칙은 AGENTS.md 9장 -->

## 요약

<!-- 무엇을, 왜 바꿨는지 1~3줄 -->

## 변경 사항

-

## 영향 범위

<!-- 해당하는 항목에 체크하고 내용을 적는다 -->

- [ ] 다른 역할의 모듈을 건드림 → 소유자: <!-- @아이디 -->
- [ ] 공용 파일 변경 (`src/contracts/`, `configs/`, `pyproject.toml`, `uv.lock`) → 4명 합의 필요
- [ ] API 응답 규격(AGENTS.md 7장)에 영향
- [ ] 설계 결정을 `docs/decisions.md`에 기록함

## 검사 (AGENTS.md 9장)

- [ ] `uv run ruff check .` / `uv run ruff format --check .`
- [ ] `uv run mypy src`
- [ ] `uv run pytest`
- [ ] 지표를 계산했다면 `src/evaluation/metrics.py`만 사용했고, test 기간 데이터를 학습·튜닝에 쓰지 않음

## 리뷰어

<!-- 교차 검증 짝: A ↔ C, B ↔ D -->
