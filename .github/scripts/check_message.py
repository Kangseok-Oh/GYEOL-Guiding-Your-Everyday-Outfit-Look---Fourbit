"""커밋 메시지 · PR 제목 형식 검사 (AGENTS.md 9장).

사용법:
    python .github/scripts/check_message.py "feat(serving): 추천 API stub 추가"
    PR_TITLE="..." python .github/scripts/check_message.py

표준 라이브러리만 사용한다 (CI에서 uv 설치 없이 실행).
"""

import os
import re
import sys

TYPES = ("feat", "fix", "refactor", "perf", "test", "docs", "chore", "ci")
SCOPES = (
    # A 데이터·평가
    "simulator", "data", "evaluation",
    # B 검색·실험
    "search", "abtest", "dashboard",
    # C 추천 모델
    "candidate", "ranking", "session", "features", "retrain",
    # D 서빙·인프라
    "reranking", "serving", "feature-store", "monitor", "docker",
    # 공용
    "contracts", "config", "common", "repo",
)  # fmt: skip
MAX_SUMMARY_LEN = 50

PATTERN = re.compile(
    rf"^(?P<type>{'|'.join(TYPES)})"
    rf"\((?P<scope>[a-z-]+)\)"
    r"(?P<breaking>!)?: (?P<summary>\S.*)$"
)


def check(title: str) -> list[str]:
    """형식 위반 사유 목록을 돌려준다. 빈 목록이면 통과."""
    title = title.strip()
    m = PATTERN.match(title)
    if m is None:
        return [
            "형식은 `<type>(<scope>): <요약>` 이다.",
            f"type: {', '.join(TYPES)}",
        ]

    errors = []
    if m["scope"] not in SCOPES:
        errors.append(f"알 수 없는 scope `{m['scope']}`. 가능한 값: {', '.join(SCOPES)}")
    summary = m["summary"]
    if len(summary) > MAX_SUMMARY_LEN:
        errors.append(f"요약은 {MAX_SUMMARY_LEN}자 이내여야 한다 (현재 {len(summary)}자).")
    if summary.endswith("."):
        errors.append("요약 끝에 마침표를 붙이지 않는다.")
    return errors


def main() -> int:
    title = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PR_TITLE", "")
    errors = check(title)
    if errors:
        print(f"형식 오류: {title!r}")
        for e in errors:
            print(f"  - {e}")
        print("규칙: AGENTS.md 9장 '커밋 메시지 · PR 제목 형식'")
        return 1
    print(f"통과: {title!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
