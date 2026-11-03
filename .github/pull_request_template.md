<!-- PR 제목 형식: <type>(<scope>): <요약>  예) feat(serving): 추천 API stub 추가
     squash merge 시 PR 제목이 main 커밋 메시지가 된다. 규칙은 AGENTS.md 9장 -->

## 요약

<!-- 무엇을, 왜 바꿨는지 1~3줄 -->

## 변경 사항

-

## 영향 범위 (승인 필요 여부, AGENTS.md 9장)

<!-- 하나라도 체크되면 경계에 걸린 PR → 승인자를 리뷰어로 직접 지정하고(자동 지정 안 됨), 승인 후 머지.
     모두 해당 없으면 CI 통과 후 바로 머지 -->

- [ ] 계약 `src/contracts/` 변경 (제목에 `!`) → 제공·사용 역할 승인
- [ ] 공용 파일 `configs/`, `pyproject.toml`, `uv.lock` 변경 → 해당 값을 쓰는 역할 승인
- [ ] 다른 역할의 모듈 변경 → 소유자 승인: <!-- @아이디 -->
- [ ] API 응답 규격(AGENTS.md 7장)에 영향 → B, D 승인
- [ ] 설계 결정을 `docs/decisions.md`의 자기 역할 구역에 기록함
- [ ] (경계 PR이면) 승인자를 리뷰어로 직접 지정함 (`.github/CODEOWNERS` 참고)

## 검사 (AGENTS.md 9장)

- [ ] `uv run ruff check .` / `uv run ruff format --check .`
- [ ] `uv run mypy src`
- [ ] `uv run pytest`
- [ ] 지표를 계산했다면 `src/evaluation/metrics.py`만 사용했고, test 기간 데이터를 학습·튜닝에 쓰지 않음
