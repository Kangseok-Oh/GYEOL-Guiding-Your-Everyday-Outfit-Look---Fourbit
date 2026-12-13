"""시연 화면(scripts/demo_web.py)의 순수 함수와 페이지 생성."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from scripts.demo_web import Demo, DemoSettings, display_name, parse_epoch


def test_display_name_keeps_normal_korean() -> None:
    assert display_name("슬림 재킷", "Slim jacket") == "슬림 재킷"


@pytest.mark.parametrize(
    "name_ko",
    [
        "가" * 29,  # 너무 긴 번역
        "니트 니트 니트 니트",  # 같은 단어 반복
        "티셔츠ㅋㅋㅋㅋ",  # 같은 글자 4번 이상
    ],
)
def test_display_name_falls_back_to_english_for_broken_translation(name_ko: str) -> None:
    assert display_name(name_ko, "Fallback") == "Fallback"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ('{"epoch": 3, "loss": 0.1}', 3),
        ("INFO train epoch 7 loss 0.2", 7),
        ("INFO 데이터 준비", None),
        ('{"epoch": x}', None),
    ],
)
def test_parse_epoch(line: str, expected: int | None) -> None:
    assert parse_epoch(line) == expected


def _demo(tmp_path: Path, responses: dict[str, dict[str, Any]]) -> Demo:
    demo = Demo.__new__(Demo)
    demo.settings = DemoSettings()
    demo.models_dir = tmp_path / "models"
    demo.image_root = tmp_path
    demo.live_events = tmp_path / "live.jsonl"
    demo.reports_dir = tmp_path / "docs"
    demo.demo_dir = demo.models_dir / "_retrain" / "demo"
    demo.products = pd.DataFrame(
        {
            "product_id": ["P1", "P2"],
            "name_ko": ["청재킷", "<b>원피스</b>"],
            "name_en": ["Denim jacket", "Dress"],
            "category_l1": ["여성", "여성"],
            "category_l3": ["재킷", "원피스"],
            "color": ["파랑", "빨강"],
            "price": [39000, 29000],
            "image_path": ["images/p1.jpg", "images/p2.jpg"],
        }
    ).set_index("product_id")
    demo.batch_end = pd.Timestamp("2019-10-31 23:44:00")
    demo.n_batch = 2
    demo.api = lambda method, path, body=None: responses[path.split("?")[0]]  # type: ignore[method-assign]
    return demo


def test_rec_page_shows_recommendations_and_escapes_text(tmp_path: Path) -> None:
    rec = {
        "user_id": "U1",
        "recommendations": [
            {"product_id": "P1", "score": 0.9, "reason": "personalized", "is_exploration": False},
            {"product_id": "P2", "score": 0.5, "reason": "mab_exploration", "is_exploration": True},
        ],
        "pipeline_latency": {
            "candidate_ms": 1.0,
            "ranking_ms": 2.0,
            "reranking_ms": 0.5,
            "total_ms": 3.5,
        },
        "session_context": {"recent_clicks": ["P1"], "session_interest": "여성/재킷"},
    }
    page = _demo(tmp_path, {"/api/recommend": rec}).rec_page('U1"><script>', [], [])

    assert "청재킷" in page
    assert "탐색(MAB)" in page and "is_exploration" in page
    assert "<script>" not in page  # 사용자 입력과 상품 이름은 HTML로 해석되지 않는다
    assert "&lt;b&gt;원피스&lt;/b&gt;" in page


def test_activate_and_rollback_switch_current(tmp_path: Path) -> None:
    demo = _demo(tmp_path, {"/api/recommend": {}})
    for m, v in [("two_tower", 6), ("deepfm", 3), ("session_gru", 2)]:
        (demo.models_dir / m).mkdir(parents=True)
        (demo.models_dir / m / "CURRENT").write_text(f"v{v}\n")
    results = demo.models_dir / "_retrain" / "results"
    results.mkdir(parents=True)
    (results / "req.json").write_text(
        '{"status": "succeeded", '
        '"validated_combination": {"two_tower": 7, "deepfm": 4, "session_gru": 3}}'
    )

    demo.activate(to_new=True)
    assert demo.current_versions() == {"two_tower": "v7", "deepfm": "v4", "session_gru": "v3"}

    demo.activate(to_new=False)
    assert demo.current_versions() == {"two_tower": "v6", "deepfm": "v3", "session_gru": "v2"}
