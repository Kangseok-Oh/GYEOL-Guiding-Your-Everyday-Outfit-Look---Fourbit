"""GitHub PR 이벤트를 디스코드로 알린다 (.github/workflows/discord-notify.yml).

- 리뷰 요청 → 요청받은 사람을 멘션
- 리뷰 제출(승인·수정 요청·댓글), PR 댓글 → PR 작성자를 멘션
- PR 열림, 머지 → 멘션 없이 알림

GitHub 아이디 → 디스코드 ID 매핑은 저장소 변수 DISCORD_USER_IDS (JSON, PR 없이 설정에서 수정).
없으면 .github/discord-users.json을 쓴다.
웹훅 URL은 저장소 Secret DISCORD_PR_BOT (워크플로가 환경 변수 DISCORD_WEBHOOK_URL로 넘김).
없으면 아무것도 보내지 않고 끝낸다.
표준 라이브러리만 사용한다 (CI에서 uv 설치 없이 실행).
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

USERS_FILE = Path(__file__).resolve().parents[1] / "discord-users.json"
DEADLINE_RE = re.compile(r"기한\s*(\d{4}-\d{2}-\d{2})")


def load_users(path: Path = USERS_FILE) -> dict[str, str]:
    """저장소 변수 DISCORD_USER_IDS(JSON)가 있으면 그것을, 없으면 파일을 쓴다."""
    raw = os.environ.get("DISCORD_USER_IDS", "").strip()
    data = json.loads(raw) if raw else json.loads(path.read_text(encoding="utf-8"))
    return {k: str(v) for k, v in data.items() if not k.startswith("_") and v}


def _who(login: str, users: dict[str, str], mentions: list[str]) -> str:
    """디스코드 ID가 있으면 멘션, 없으면 GitHub 아이디를 굵게."""
    discord_id = users.get(login)
    if discord_id:
        mentions.append(discord_id)
        return f"<@{discord_id}>"
    return f"**{login}**"


def build_message(
    event_name: str, event: dict[str, Any], users: dict[str, str]
) -> dict[str, Any] | None:
    """보낼 디스코드 메시지(payload)를 만든다. 알릴 필요가 없으면 None."""
    action = event.get("action")
    pr = event.get("pull_request") or {}
    mentions: list[str] = []

    if event_name == "pull_request":
        title = f"PR #{pr['number']} 「{pr['title']}」"
        author = pr["user"]["login"]
        if action == "review_requested" and "requested_reviewer" in event:
            reviewer = _who(event["requested_reviewer"]["login"], users, mentions)
            deadline = DEADLINE_RE.search(pr.get("body") or "")
            due = f" (기한 {deadline.group(1)})" if deadline else ""
            text = f"🔍 {reviewer} 님, {title} 리뷰 요청이 왔어요{due}. 요청: {author}"
        elif action == "opened" and not pr.get("draft"):
            text = f"🆕 {title} 열림 (작성: {author})"
        elif action == "closed" and pr.get("merged"):
            text = f"🎉 {title} 머지됨"
        else:
            return None
        url = pr["html_url"]

    elif event_name == "pull_request_review" and action == "submitted":
        review = event["review"]
        reviewer = review["user"]["login"]
        author = pr["user"]["login"]
        if reviewer == author:
            return None
        labels = {
            "approved": "✅ 승인했어요",
            "changes_requested": "✏️ 수정을 요청했어요",
            "commented": "💬 리뷰 댓글을 남겼어요",
        }
        label = labels.get(review["state"].lower())
        if label is None:
            return None
        text = f"{_who(author, users, mentions)} 님, {reviewer} 님이 PR #{pr['number']}에 {label}"
        url = review["html_url"]

    elif event_name == "issue_comment" and action == "created":
        issue = event["issue"]
        if "pull_request" not in issue:
            return None
        commenter = event["comment"]["user"]["login"]
        author = issue["user"]["login"]
        if commenter == author:
            return None
        who = _who(author, users, mentions)
        text = f"💬 {who} 님, {commenter} 님이 PR #{issue['number']}에 댓글을 남겼어요"
        url = event["comment"]["html_url"]

    else:
        return None

    return {
        "content": f"{text}\n{url}",
        "allowed_mentions": {"parse": [], "users": mentions},  # 지정한 사람만 멘션
    }


def send(webhook_url: str, payload: dict[str, Any]) -> None:
    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "gyeol-discord-notify"},
    )
    urllib.request.urlopen(req, timeout=10).read()


def main() -> int:
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if not webhook_url:
        print("::notice::DISCORD_WEBHOOK_URL 시크릿이 없어 알림을 건너뛴다.")
        return 0
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    payload = build_message(os.environ["GITHUB_EVENT_NAME"], event, load_users())
    if payload is None:
        print("알릴 이벤트가 아니다.")
        return 0
    try:
        send(webhook_url, payload)
    except urllib.error.URLError as e:
        # 알림 실패로 PR 검사가 빨간색이 되지 않게 경고만 남긴다
        print(f"::warning::디스코드 알림 전송 실패: {e}")
        return 0
    print("전송:", payload["content"].splitlines()[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
