import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "discord_notify.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("discord_notify", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dn = _load()
USERS = {"davychung": "111", "Kangseok-Oh": "222"}


def _pr(**kw: Any) -> dict[str, Any]:
    pr = {
        "number": 11,
        "title": "feat(contracts): 인기·트렌딩 집계 함수 제안",
        "user": {"login": "Kangseok-Oh"},
        "html_url": "https://github.com/x/y/pull/11",
        "body": "> 제안 PR입니다. (기한 2026-11-02, 응답이 없으면 이 안으로 진행)",
        "draft": False,
        "merged": False,
    }
    return pr | kw


def test_review_request_mentions_reviewer_with_deadline() -> None:
    event = {
        "action": "review_requested",
        "pull_request": _pr(),
        "requested_reviewer": {"login": "davychung"},
    }
    msg = dn.build_message("pull_request", event, USERS)
    assert msg["content"].startswith("🔍 <@111> 님, PR #11")
    assert "(기한 2026-11-02)" in msg["content"]
    assert msg["allowed_mentions"] == {"parse": [], "users": ["111"]}


def test_unmapped_user_is_shown_without_mention() -> None:
    event = {
        "action": "review_requested",
        "pull_request": _pr(),
        "requested_reviewer": {"login": "sowon1110"},
    }
    msg = dn.build_message("pull_request", event, USERS)
    assert "**sowon1110**" in msg["content"]
    assert msg["allowed_mentions"]["users"] == []


def test_review_submitted_mentions_author() -> None:
    event = {
        "action": "submitted",
        "pull_request": _pr(),
        "review": {"user": {"login": "davychung"}, "state": "APPROVED", "html_url": "u"},
    }
    msg = dn.build_message("pull_request_review", event, USERS)
    assert msg["content"].startswith("<@222> 님, davychung 님이 PR #11에 ✅ 승인했어요")


def test_own_review_and_own_comment_are_skipped() -> None:
    review = {
        "action": "submitted",
        "pull_request": _pr(),
        "review": {"user": {"login": "Kangseok-Oh"}, "state": "COMMENTED", "html_url": "u"},
    }
    assert dn.build_message("pull_request_review", review, USERS) is None
    comment = {
        "action": "created",
        "issue": {"number": 11, "user": {"login": "Kangseok-Oh"}, "pull_request": {}},
        "comment": {"user": {"login": "Kangseok-Oh"}, "html_url": "u"},
    }
    assert dn.build_message("issue_comment", comment, USERS) is None


def test_plain_issue_comment_is_skipped() -> None:
    event = {
        "action": "created",
        "issue": {"number": 3, "user": {"login": "Kangseok-Oh"}},
        "comment": {"user": {"login": "davychung"}, "html_url": "u"},
    }
    assert dn.build_message("issue_comment", event, USERS) is None


def test_merged_and_draft() -> None:
    merged = dn.build_message(
        "pull_request", {"action": "closed", "pull_request": _pr(merged=True)}, USERS
    )
    assert merged["content"].startswith("🎉 PR #11")
    closed = dn.build_message("pull_request", {"action": "closed", "pull_request": _pr()}, USERS)
    assert closed is None
    draft = dn.build_message(
        "pull_request", {"action": "opened", "pull_request": _pr(draft=True)}, USERS
    )
    assert draft is None


def test_users_file_parses() -> None:
    users = dn.load_users()
    assert all(v.isdigit() for v in users.values())


def test_users_from_repository_variable(monkeypatch: Any) -> None:
    monkeypatch.setenv("DISCORD_USER_IDS", '{"davychung": "111", "sowon1110": ""}')
    assert dn.load_users() == {"davychung": "111"}
