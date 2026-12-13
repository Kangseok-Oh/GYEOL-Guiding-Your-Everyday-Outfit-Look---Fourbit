"""GYEOL 시연 화면: 시스템 상태·검색·추천·재학습을 브라우저 한 곳에서 보여 준다.

`docker compose up`으로 API(:8000)가 떠 있는 상태에서 저장소 루트에서 실행한다.

    uv run python -m scripts.demo_web --port 8600

메뉴는 1 시스템 · 2 검색 · 3 추천 · 4 재학습이고, 5 대시보드는 Streamlit 대시보드 링크다.
평가 결과는 대시보드에서 보고, 이 화면은 API를 직접 호출하는 시연용이다.

4 재학습은 호스트에서 재학습 job(`python -m src.pipeline.retrain --pending`)과
운영·재학습 버전 비교(`python -m src.pipeline.monitor.compare`)를 실행하고,
"운영 교체"·"되돌리기" 버튼은 models/<model>/CURRENT를 바꾼다. 시연 환경에서만 쓴다.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import html
import json
import logging
import os
import signal
import subprocess
import sys
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import PROJECT_ROOT, get_config, get_path
from src.contracts.model_registry import RETRAIN_REQUEST_DIR
from src.pipeline.retrain.job import RESULT_DIR, RETRAIN_DIR, WORK_DIR
from src.search.images import product_image_file

logger = logging.getLogger(__name__)

MODELS = ["two_tower", "deepfm", "session_gru"]
MODEL_KO = {"two_tower": "Two-Tower", "deepfm": "DeepFM", "session_gru": "세션 GRU"}

# 시연 시나리오 (데이터의 상품·사용자 ID). 사진은 카탈로그 이미지(paths.data_dir)를 쓴다.
SEARCH_PRESETS = [  # (상품 ID, 이름, 함께 넣는 문구)
    ("P399061012", "청재킷", ""),
    ("P237347037", "파란 후드", "회색으로"),
    ("P632721007", "검정 꽃블라우스(긴팔)", "반팔로"),
    ("P411413023", "빨간 티셔츠", "민소매로"),
    ("P607367011", "빨간 원피스", "치마로"),
    ("P466595025", "버건디 바지", "반바지로"),
]
TEXT_ONLY = "출근할 때 입을 셔츠"
SESSION_PRESET = ["P824493002", "P508942004", "P565275001"]  # 아동복 바지·드레스·재킷
DEMO_USERS = [("U6496", ""), ("U99999", " (신규 사용자)")]
DEFAULT_USER = "U6496"
WARMUP_USER = "U1053"  # 운영 교체 직후 API가 새 버전을 로드하게 보내는 추천 요청

REASON_KO = {
    "personalized": ("개인화", "#2563eb"),
    "session": ("세션", "#7c3aed"),
    "popular": ("인기", "#d97706"),
    "trending": ("트렌딩", "#dc2626"),
    "new_item": ("신규 상품", "#059669"),
    "mab_exploration": ("탐색(MAB)", "#db2777"),
}

# 재학습 job 진행 표시: (work/<요청>/logs/ 안의 로그 파일, 단계 이름, 에폭 수)
RETRAIN_STAGES = [
    ("ranking.log", "데이터 준비 (CT 분할, 학습 샘플 생성)", 0),
    ("train_two_tower.log", "Two-Tower 학습", 22),
    ("package_two_tower.log", "Two-Tower 임베딩·HNSW 인덱스", 0),
    ("train_deepfm.log", "DeepFM 학습", 7),
    ("train_session_gru.log", "세션 GRU 학습", 7),
    ("validate.log", "서빙 검증 (실제 로더로 20명 추천)", 0),
]
JOB_PATTERN = "src[.]pipeline[.](retrain|monitor[.]compare)"

CSS = """
body{font-family:-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;margin:0;
background:#f6f7f9;color:#111}
.nav{display:flex;gap:4px;align-items:center;background:#15213b;padding:10px 20px}
.nav a{color:#c9d3e6;text-decoration:none;padding:8px 16px;border-radius:8px;font-weight:600}
.nav a.on{background:#2d5ba6;color:#fff}.nav .brand{color:#fff;font-weight:800;margin-right:16px}
.nav .right{margin-left:auto}
.wrap{padding:20px}
h1{font-size:22px;margin:0 0 12px} h3{margin:18px 0 8px;font-size:16px}
.top{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.box{background:#fff;border-radius:10px;padding:12px 16px;box-shadow:0 1px 3px #0001}
.grid{display:grid;gap:8px}
.grid.ten{grid-template-columns:repeat(10,minmax(0,1fr))}
.card{background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px #0001}
.card img{width:100%;aspect-ratio:2/3;object-fit:contain;background:#eee;display:block}
.noimg{aspect-ratio:2/3;background:#e5e7eb;display:flex;align-items:center;justify-content:center;
color:#888}
.body{padding:5px}.name{font-weight:600;font-size:12px}.meta{font-size:10px;color:#555;margin-top:2px}
.small .name{font-size:11px}
.badge{color:#fff;border-radius:6px;padding:2px 6px;font-size:11px;margin-right:4px}
.row{margin-top:6px} button{margin-top:6px;font-size:13px;cursor:pointer}
.lat b{font-size:18px}
table{border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;
box-shadow:0 1px 3px #0001}
td,th{padding:8px 14px;border-bottom:1px solid #eee;text-align:left;font-size:14px}
th{background:#eef1f5}
.ok{color:#15803d;font-weight:700}.bad{color:#b91c1c;font-weight:700}.mut{color:#666}
pre{background:#0f172a;color:#e2e8f0;padding:12px;border-radius:8px;font-size:12px;
overflow-x:auto;white-space:pre-wrap}
.step{background:#fff;border-radius:10px;padding:12px;box-shadow:0 1px 3px #0001;
border-top:4px solid #2d5ba6}
.step.wait{border-top-color:#cbd5e1}.step h4{margin:0 0 6px;font-size:14px}
.step p{margin:2px 0;font-size:13px;color:#333}
.chip{display:inline-block;padding:6px 10px;border-radius:16px;background:#e3eaf6;color:#15213b;
text-decoration:none;font-size:13px}
.how{background:#fff7d6;border:1px solid #f0d77a;border-radius:8px;padding:8px 12px;font-size:14px;
margin-bottom:12px}
.scen{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:10px}
.sc{display:block;background:#fff;border-radius:10px;box-shadow:0 1px 3px #0001;
text-decoration:none;color:#111;overflow:hidden;border:3px solid transparent}
.sc:hover{border-color:#93b4e6}.sc.on{border-color:#2d5ba6}
.sc img,.sc .txt{width:100%;height:150px;object-fit:contain;background:#eee;display:flex;
align-items:center;justify-content:center;font-size:15px;font-weight:700;color:#334}
.sc .cap{padding:6px 8px;font-size:13px}.sc .cap b{color:#2d5ba6}
.qbox{display:flex;align-items:center;gap:14px}.qbox img{height:110px;border-radius:8px;
background:#eee}
.qbox .plus{font-size:26px;color:#888}.qbox .q{font-size:20px;font-weight:700}
.ct3{display:grid;grid-template-columns:1fr 1.5fr 1.2fr;gap:12px}
button.big{font-size:16px;font-weight:700;padding:10px 18px;background:#2d5ba6;color:#fff;border:0;
border-radius:8px;cursor:pointer}
button.session{margin:0;padding:8px 14px;font-size:14px;font-weight:700;background:#7c3aed;
color:#fff;border:0;border-radius:8px}
.bar{display:inline-block;width:60%;height:10px;background:#e5e7eb;border-radius:5px;
vertical-align:middle;margin-right:8px;overflow:hidden}
.bar div{height:100%;background:#2d5ba6}.run{color:#2d5ba6;font-weight:700}
.step table{width:100%;table-layout:fixed}
.step td,.step th{padding:5px 6px;font-size:12px;word-break:break-all}
"""


@dataclass
class DemoSettings:
    """명령행 인자로 받는 실행 환경 (설정 파일이 아니라 시연 PC마다 다른 값)."""

    api_url: str = "http://localhost:8000"
    dashboard_url: str = "http://localhost:8501"
    compose_files: list[str] = field(default_factory=lambda: ["docker-compose.yml"])
    python: str = sys.executable
    retrain_cpus: str = ""  # 비우면 CPU를 고정하지 않는다. 예: "8-15" (API와 겹치지 않게)


def display_name(name_ko: str, name_en: str) -> str:
    """번역이 깨진 한국어 이름(너무 길거나 같은 단어·글자 반복)이면 영어 이름을 쓴다."""
    words = name_ko.split()
    repeated_words = len(words) >= 4 and len(set(words)) <= len(words) // 2
    repeated_chars = any(ch * 4 in name_ko for ch in set(name_ko))
    if len(name_ko) > 28 or repeated_words or repeated_chars:
        return name_en
    return name_ko


def parse_epoch(line: str) -> int | None:
    """학습 로그 한 줄에서 에폭 번호를 읽는다 (JSON `"epoch": N` 또는 `epoch N`)."""
    try:
        if '"epoch":' in line:
            return int(line.split('"epoch": ')[1].split(",")[0])
        if " epoch " in line:
            return int(line.split(" epoch ")[1].split()[0])
    except (IndexError, ValueError):
        return None
    return None


class Demo:
    """시연 화면의 데이터와 페이지. 경로는 configs/config.yaml의 paths에서 읽는다."""

    def __init__(self, settings: DemoSettings) -> None:
        self.settings = settings
        config = get_config()
        self.models_dir = get_path("models_dir", config)
        self.image_root = get_path("data_dir", config)
        self.live_events = get_path("live_events", config)
        self.reports_dir = get_path("reports_dir", config)
        self.products = pd.read_parquet(get_path("products", config)).set_index("product_id")
        batch = pd.read_parquet(get_path("events", config), columns=["timestamp"])
        self.batch_end = pd.Timestamp(batch["timestamp"].max())
        self.n_batch = len(batch)
        self.demo_dir = (
            self.models_dir / RETRAIN_DIR / "demo"
        )  # 시연 화면 상태 (models/는 git 제외)

    # ── 공통 ──────────────────────────────────────────────
    def api(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.settings.api_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            result: dict[str, Any] = json.loads(r.read())
        return result

    def compose(self, *args: str) -> str:
        cmd = ["docker", "compose"]
        for f in self.settings.compose_files:
            cmd += ["-f", f]
        return self.shell([*cmd, *args])

    def shell(self, args: list[str]) -> str:
        try:
            done = subprocess.run(
                args, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=20, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return done.stdout

    def image_file(self, pid: str) -> Path | None:
        if pid not in self.products.index:
            return None
        try:
            path = product_image_file(self.image_root, str(self.products.loc[pid, "image_path"]))
        except ValueError:
            return None
        return path if path.is_file() else None

    def page(self, active: str, body: str) -> str:
        tabs = [("system", "1 시스템"), ("search", "2 검색"), ("rec", "3 추천"), ("ct", "4 재학습")]
        nav = "".join(
            f'<a class="{"on" if k == active else ""}" href="/{k}">{t}</a>' for k, t in tabs
        )
        dashboard = html.escape(self.settings.dashboard_url)
        return (
            '<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>GYEOL 시연</title>'
            f'<style>{CSS}</style></head><body><div class="nav"><span class="brand">GYEOL</span>'
            f'{nav}<a class="right" href="{dashboard}" target="_blank">5 대시보드 ↗</a></div>'
            f'<div class="wrap">{body}</div></body></html>'
        )

    def card(self, pid: str, extra: str = "", small: bool = False) -> str:
        if pid in self.products.index:
            x = self.products.loc[pid]
            name = html.escape(display_name(str(x["name_ko"]), str(x["name_en"])))
            meta = html.escape(f"{x['category_l1']} / {x['category_l3']} / {x['color']}")
            price = f"{int(x['price']):,}원"
        else:
            name, meta, price = html.escape(pid), "", ""
        img = (
            f'<img src="/img/{html.escape(pid)}" loading="lazy">'
            if self.image_file(pid)
            else '<div class="noimg">사진 없음</div>'
        )
        cls = "card small" if small else "card"
        return (
            f'<div class="{cls}">{img}<div class="body"><div class="name">{name}</div>'
            f'<div class="meta">{meta}</div><div class="meta">{price} · {html.escape(pid)}</div>'
            f"{extra}</div></div>"
        )

    def cards(self, pids: list[str], small: bool = True) -> str:
        return "".join(self.card(p, small=small) for p in pids if p in self.products.index)

    def current_versions(self) -> dict[str, str]:
        out = {}
        for m in MODELS:
            f = self.models_dir / m / "CURRENT"
            out[m] = f.read_text().strip() if f.is_file() else "-"
        return out

    def model_versions(self, model: str) -> list[str]:
        return sorted(p.name for p in (self.models_dir / model).glob("v*") if p.is_dir())

    def live_count(self) -> int:
        if not self.live_events.is_file():
            return 0
        with self.live_events.open("rb") as f:
            return sum(1 for _ in f)

    # ── 1 시스템 ──────────────────────────────────────────
    def system_page(self) -> str:
        rows = []
        for line in self.compose("ps", "--format", "json").splitlines():
            try:
                c = json.loads(line)
            except ValueError:
                continue
            status = str(c.get("Status", ""))
            ok = "healthy" in status or (c.get("State") == "running" and "unhealthy" not in status)
            port = {"api": ":8000", "dashboard": ":8501", "redis": ":6379"}.get(
                c.get("Service"), ""
            )
            rows.append(
                f"<tr><td>{html.escape(str(c.get('Service', '')))} {port}</td>"
                f'<td class="{"ok" if ok else "bad"}">{html.escape(status)}</td></tr>'
            )
        try:
            health: dict[str, Any] = self.api("GET", "/health")
        except Exception as e:  # noqa: BLE001 - 시연 화면에 오류를 그대로 보여 준다
            health = {"error": repr(e)}
        cur = self.current_versions()
        vers = "".join(
            f"<tr><td>{MODEL_KO[m]}</td><td><b>{cur[m]}</b></td>"
            f"<td class='mut'>{' · '.join(self.model_versions(m))}</td></tr>"
            for m in MODELS
        )
        containers = (
            "".join(rows) or "<tr><td colspan=2 class='mut'>docker compose 정보 없음</td></tr>"
        )
        body = f"""<h1>시스템 상태 (docker compose up 한 번으로 기동)</h1>
<div class="how">새로고침하면 실시간 시뮬레이터가 보낸 이벤트 수가 늘어나는 것을
볼 수 있습니다.</div>
<div class="top" style="align-items:flex-start">
<div><h3>컨테이너</h3><table><tr><th>서비스</th><th>상태</th></tr>{containers}</table></div>
<div><h3>운영 모델 버전 (CURRENT)</h3>
<table><tr><th>모델</th><th>운영</th><th>보유 버전</th></tr>{vers}</table>
<h3>API 상태</h3><div class="box">{html.escape(json.dumps(health, ensure_ascii=False))}</div></div>
<div><h3>데이터</h3><table>
<tr><td>상품</td><td><b>{len(self.products):,}</b>개 (H&amp;M, 한국어화)</td></tr>
<tr><td>배치 이벤트 (시뮬레이터 생성)</td><td><b>{self.n_batch:,}</b>건</td></tr>
<tr><td>실시간 이벤트 (실시간 시뮬레이터 → API)</td><td><b>{self.live_count():,}</b>건
<span class="mut">새로고침하면 증가</span></td></tr></table>
<h3>API 엔드포인트</h3><table>
<tr><td>POST /api/search</td><td>텍스트·사진·사진+문구 검색</td></tr>
<tr><td>GET /api/recommend</td><td>개인화 추천 (3단계 + 재랭킹)</td></tr>
<tr><td>POST /api/events</td><td>노출·클릭·구매 이벤트 수집</td></tr></table></div>
</div>"""
        return self.page("system", body)

    # ── 2 검색 ────────────────────────────────────────────
    def preset_image(self, i: int) -> Path | None:
        return self.image_file(SEARCH_PRESETS[i][0]) if 0 <= i < len(SEARCH_PRESETS) else None

    def search_page(
        self, text: str = "", img: bytes | None = None, img_src: str = "", preset: int = -1
    ) -> str:
        text_on = " on" if preset < 0 and text == TEXT_ONLY and not img else ""
        scen = [
            f'<a class="sc{text_on}" href="/search?s=text"><div class="txt">텍스트만</div>'
            f'<div class="cap">문구 <b>“{TEXT_ONLY}”</b></div></a>'
        ]
        for i, (pid, label, q) in enumerate(SEARCH_PRESETS):
            cap = f"{html.escape(label)} 사진" + (f" + <b>“{html.escape(q)}”</b>" if q else "만")
            on = " on" if i == preset else ""
            scen.append(
                f'<a class="sc{on}" href="/search?s={i}"><img src="/img/{pid}">'
                f'<div class="cap">{cap}</div></a>'
            )
        own = (
            '<form class="box" method="post" action="/search" enctype="multipart/form-data" '
            'style="margin-top:10px"><b>직접 해 보기</b> &nbsp; 사진 '
            '<input type="file" name="file" accept="image/*"> &nbsp; 문구 '
            '<input name="q" size="28" placeholder="예: 회색으로 / 출근할 때 입을 셔츠"> '
            "<button>검색</button></form>"
        )
        result = ""
        if text or img:
            req: dict[str, Any] = {"top_k": 10}
            if text:
                req["query_text"] = text
            if img:
                req["image_base64"] = base64.b64encode(img).decode()
            r = self.api("POST", "/api/search", req)
            found = "".join(
                self.card(it["product_id"], f'<div class="meta">score {it["score"]:.3f}</div>')
                for it in r["results"]
            )
            parts = []
            if img_src:
                parts.append(f'<img src="{img_src}">')
            if img_src and text:
                parts.append('<span class="plus">+</span>')
            if text:
                parts.append(f'<span class="q">“{html.escape(text)}”</span>')
            result = (
                f'<h3>입력</h3><div class="top"><div class="box qbox">{"".join(parts)}</div>'
                f'<div class="box lat">search_type <b>{html.escape(r["search_type"])}</b> · '
                f"latency_ms <b>{r['latency_ms']:.0f}</b> · total_count <b>{r['total_count']}</b>"
                f'</div></div><h3>결과 상위 10개</h3><div class="grid ten">{found}</div>'
            )
        body = (
            "<h1>멀티모달 검색 (텍스트 · 사진 · 사진 + 바꿀 속성)</h1>"
            '<div class="how">사용법: 아래 카드 하나를 누르면 그 사진·문구로 바로 검색합니다. '
            "다른 사진은 “직접 해 보기”로 올립니다.</div>"
            f'<div class="scen">{"".join(scen)}</div>{own}{result}'
        )
        return self.page("search", body)

    # ── 3 추천 ────────────────────────────────────────────
    def last_event_time(self) -> pd.Timestamp:
        last = self.batch_end
        try:
            with self.live_events.open("rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 200_000))
                lines = f.read().decode(errors="ignore").splitlines()[1:]
            ts = [pd.Timestamp(json.loads(x)["timestamp"]) for x in lines if x.strip()]
            if ts:
                last = max(last, max(ts))
        except (OSError, ValueError, KeyError):
            pass
        return last

    def send_views(self, user: str, pids: list[str]) -> None:
        """사용자가 상품들을 차례로 조회한 이벤트를 로그 마지막 시각 뒤로 보낸다."""
        t0 = self.last_event_time().to_pydatetime() + timedelta(seconds=5)
        sid = "S9" + str(uuid.uuid4().int)[:15]
        events = [
            {
                "event_id": "E9" + str(uuid.uuid4().int)[:20],
                "user_id": user,
                "session_id": sid,
                "event_type": "view",
                "product_id": pid,
                "timestamp": (t0 + timedelta(seconds=20 * i)).isoformat(),
            }
            for i, pid in enumerate(pids)
        ]
        self.api("POST", "/api/events", {"events": events})

    def rec_page(self, user: str, prev: list[str], clicked: list[str]) -> str:
        quser = urllib.parse.quote(user)
        rec = self.api("GET", f"/api/recommend?user_id={quser}&top_n=10")
        lat = rec["pipeline_latency"]
        sc = rec["session_context"]
        ids = ",".join(i["product_id"] for i in rec["recommendations"])
        euser = html.escape(user)
        cards = []
        for i, it in enumerate(rec["recommendations"], 1):
            label, color = REASON_KO.get(it["reason"], (it["reason"], "#555"))
            badge = f'<span class="badge" style="background:{color}">{html.escape(label)}</span>'
            if it["is_exploration"]:
                badge += '<span class="badge" style="background:#111">is_exploration</span>'
            extra = (
                f'<div class="row">{badge}</div>'
                f'<div class="meta">#{i} · score {it["score"]:.3f}</div>'
                '<form method="post" action="/click">'
                f'<input type="hidden" name="user" value="{euser}">'
                f'<input type="hidden" name="pids" value="{it["product_id"]}">'
                f'<input type="hidden" name="prev" value="{ids}">'
                "<button>이 상품 조회</button></form>"
            )
            cards.append(self.card(it["product_id"], extra))
        prev_html = (
            f'<h3>이전 추천</h3><div class="grid ten">{self.cards(prev)}</div>' if prev else ""
        )
        clicked_html = (
            f'<h3>방금 조회한 상품</h3><div class="grid ten">{self.cards(clicked)}</div>'
            if clicked
            else ""
        )
        users = " ".join(
            f'<a class="chip" href="/rec?user={u}">{u}{note}</a>' for u, note in DEMO_USERS
        )
        body = f"""<h1>개인화 추천 (후보 생성 → 랭킹 → 재랭킹)</h1>
<div class="how">사용법: 사용자 버튼을 누르면 그 사용자의 추천 10개가 나옵니다.
오른쪽 “아동복 3개 조회하고 다시 추천”을 누르면 조회 이벤트를 보내고,
세션 관심과 추천이 바뀐 결과를 이전 추천과 함께 보여 줍니다.</div>
<div class="top">{users}
<form method="get" action="/rec" style="margin:0">ID <input name="user" value="{euser}" size="7">
<button style="margin:0">추천 받기</button></form>
<form method="post" action="/click" style="margin:0 0 0 auto">
<input type="hidden" name="user" value="{euser}">
<input type="hidden" name="pids" value="{",".join(SESSION_PRESET)}">
<input type="hidden" name="prev" value="{ids}">
<button class="session">아동복 3개 조회하고 다시 추천 →</button></form></div>
<div class="top" style="margin-top:10px">
<div class="box lat">candidate <b>{lat["candidate_ms"]:.1f}</b>
· ranking <b>{lat["ranking_ms"]:.1f}</b> · reranking <b>{lat["reranking_ms"]:.1f}</b>
· total <b>{lat["total_ms"]:.1f}</b> ms</div>
<div class="box">세션 관심: <b>{html.escape(str(sc["session_interest"]))}</b></div></div>
{clicked_html}{prev_html}
<h3>추천 결과 ({html.escape(rec["user_id"])})</h3><div class="grid ten">{"".join(cards)}</div>
<h3>최근 조회 (session_context.recent_clicks)</h3>
<div class="grid ten">{self.cards(sc["recent_clicks"][:5]) or "없음"}</div>
<h3>세션 시나리오에서 조회할 상품 (아동복 바지·드레스·재킷)</h3>
<div class="grid ten">{self.cards(SESSION_PRESET)}</div>"""
        return self.page("rec", body)

    # ── 4 재학습 ──────────────────────────────────────────
    def _files(self, sub: str, pattern: str) -> list[Path]:
        return sorted((self.models_dir / sub).glob(pattern))

    def latest_result(self) -> dict[str, Any] | None:
        results = self._files(RESULT_DIR, "*.json")
        if not results:
            return None
        data: dict[str, Any] = json.loads(results[-1].read_text(encoding="utf-8"))
        return data

    def job_running(self) -> bool:
        return bool(self.shell(["pgrep", "-f", JOB_PATTERN]).strip())

    def start_job(self) -> None:
        """재학습 job → 운영·재학습 버전 비교를 백그라운드로 실행한다."""
        if self.job_running():
            return
        lock = self.models_dir / RETRAIN_DIR / "job.lock"
        if lock.is_file():  # 중단된 job이 남긴 잠금. 실행 중인 job이 없을 때만 지운다
            lock.unlink()
        self.demo_dir.mkdir(parents=True, exist_ok=True)
        (self.demo_dir / "start").write_text(pd.Timestamp.now().isoformat())
        reqs = self._files(RETRAIN_REQUEST_DIR, "*.json")
        until = json.loads(reqs[-1].read_text())["triggered_at"] if reqs else ""
        pin = f"taskset -c {self.settings.retrain_cpus} " if self.settings.retrain_cpus else ""
        py = self.settings.python
        results = self.models_dir / RESULT_DIR
        # 비교는 재학습 버전이 학습하지 않은 배치 구간만 쓴다 (README "--until")
        script = (
            f"{pin}{py} -m src.pipeline.retrain --pending && "
            f'R=$(ls "{results}"/*.json | tail -n 1) && '
            f"{pin}{py} -m src.pipeline.monitor.compare --result \"$R\" --until '{until}'"
        )
        env = dict(os.environ, PYTHONHASHSEED="42")
        with (self.demo_dir / "retrain.log").open("w") as log:
            proc = subprocess.Popen(
                ["bash", "-c", script],
                cwd=PROJECT_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        (self.demo_dir / "pid").write_text(str(proc.pid))

    def stop_job(self) -> None:
        pid_file = self.demo_dir / "pid"
        if not pid_file.is_file():
            return
        with contextlib.suppress(ProcessLookupError, ValueError, PermissionError):
            os.killpg(int(pid_file.read_text().strip()), signal.SIGTERM)
        pid_file.unlink(missing_ok=True)

    def activate(self, to_new: bool) -> None:
        """재학습 버전으로 운영 교체(to_new) 또는 교체 전 버전으로 되돌리기."""
        r = self.latest_result()
        if not r or r.get("status") != "succeeded":
            return
        previous_file = self.demo_dir / "previous_current.json"
        if to_new:
            self.demo_dir.mkdir(parents=True, exist_ok=True)
            previous_file.write_text(json.dumps(self.current_versions()))
            target = {m: f"v{v}" for m, v in (r.get("validated_combination") or {}).items() if v}
        elif previous_file.is_file():
            target = json.loads(previous_file.read_text())
        else:
            return
        for m in MODELS:
            v = target.get(m)
            if v and v != "-":
                (self.models_dir / m / "CURRENT").write_text(f"{v}\n")
        try:  # 다음 요청에서 API가 바뀐 버전을 다시 로드한다
            self.api("GET", f"/api/recommend?user_id={WARMUP_USER}&top_n=10")
        except Exception:  # noqa: BLE001
            logger.warning("교체 후 추천 요청 실패", exc_info=True)

    def progress_html(self, work: Path | None, running: bool, done: bool) -> str:
        start_file = self.demo_dir / "start"
        t0 = pd.Timestamp(start_file.read_text().strip()) if start_file.is_file() else None
        logs = work / "logs" if work else None
        present = [bool(logs and (logs / f).is_file()) for f, _, _ in RETRAIN_STAGES]
        rows = []
        for i, (f, name, epochs) in enumerate(RETRAIN_STAGES):
            started, finished = present[i], done or any(present[i + 1 :])
            if finished:
                mark, cls = "완료", "ok"
            elif started and running:
                mark, cls = "진행 중", "run"
            else:
                mark, cls = "대기", "mut"
            bar = ""
            if epochs and started and logs:
                ep = 0
                with (logs / f).open(encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        ep = parse_epoch(line) or ep
                pct = 100 if finished else min(100, int(100 * ep / epochs))
                bar = (
                    f'<div class="bar"><div style="width:{pct}%"></div></div>'
                    f'<span class="mut">epoch {epochs if finished else ep} / {epochs}</span>'
                )
            rows.append(
                f'<tr><td>{i + 1}</td><td>{name}</td><td class="{cls}">{mark}</td>'
                f"<td>{bar}</td></tr>"
            )
        elapsed = ""
        if t0 is not None and (running or done):
            res = self._files(RESULT_DIR, "*.json")
            end = (
                pd.Timestamp.now()
                if running or not res
                else pd.Timestamp.fromtimestamp(res[-1].stat().st_mtime)
            )
            sec = max(0.0, (end - t0).total_seconds())
            elapsed = f" · 경과 {int(sec // 60)}분 {int(sec % 60):02d}초"
        cols = (
            "<colgroup><col style='width:6%'><col style='width:40%'>"
            "<col style='width:14%'><col style='width:40%'></colgroup>"
        )
        return f"<p><b>재학습 job 진행</b>{elapsed}</p><table>{cols}{''.join(rows)}</table>"

    def comparison_html(self) -> str:
        comp = sorted(self.reports_dir.glob("ct_comparison_*.md"))
        if not comp:
            return ""
        rows = [
            ln.strip("|").split("|")
            for ln in comp[-1].read_text(encoding="utf-8").splitlines()
            if ln.startswith("| ") and ("hitrate" in ln or "ndcg" in ln)
        ]
        names = {"hitrate_at_50": "HitRate@50", "ndcg_at_50": "NDCG@50"}
        body = "".join(
            f"<tr><td>{names.get(c[0].strip(), c[0].strip())}</td><td>{c[1].strip()}</td>"
            f"<td>{c[2].strip()}</td>"
            f"<td>{'차이 없음' if 'no_diff' in c[5] else html.escape(c[5].strip())}</td></tr>"
            for c in rows
            if len(c) > 5
        )
        return (
            "<table><tr><th>지표 (재학습 이후 구간)</th><th>운영</th><th>재학습</th><th>판정</th>"
            f"</tr>{body}</table>"
        )

    def ct_page(self) -> str:
        all_ct = [
            ln[ln.index("[CT ") :].replace("/app/models/_retrain/requests/", "")
            for ln in self.compose("logs", "monitor", "--no-color").splitlines()
            if "[CT " in ln
        ]
        hit = next((i for i, ln in enumerate(all_ct) if "트리거됨" in ln), None)
        mon_logs = all_ct[max(0, hit - 3) : hit + 1] if hit is not None else all_ct[-3:]
        reqs = self._files(RETRAIN_REQUEST_DIR, "*.json")
        req_html = "<p class='mut'>아직 요청 없음 (모니터가 10분마다 확인)</p>"
        if reqs:
            d = json.loads(reqs[-1].read_text())
            targets = ", ".join(MODEL_KO.get(m, m) for m in d.get("models", []))
            req_html = (
                f"<p><b>{html.escape(reqs[-1].name)}</b></p>"
                f"<p>사유: 신규 로그 {d.get('new_log_count', 0):,}건</p><p>대상: {targets}</p>"
            )
        running = self.job_running()
        r = self.latest_result()
        works = self._files(WORK_DIR, "*")
        done = r is not None and not running
        cur = self.current_versions()
        action = ""
        if reqs and not r and not running:
            action = (
                '<form method="post" action="/ct/start"><button class="big">재학습 시작 ▶</button>'
                "</form><p class='mut'>운영 버전과 같은 설정으로 세 모델을 다시 학습합니다. "
                "서빙은 그대로 계속됩니다.</p>"
            )
        res_html = ""
        if r:
            split = r.get("data", {}).get("ct_split", {})
            new = split.get("new_events", {})
            status = str(r.get("status"))
            res_html = (
                f"<p>결과 <b class='{'ok' if status == 'succeeded' else 'bad'}'>"
                f"{html.escape(status)}</b></p><p>학습: 기존 이력 + 신규 {new.get('train', 0):,}건"
                f" / 최근 {split.get('new_events_untrained', 0):,}건은 검증용</p>"
            )
        prog = (
            self.progress_html(works[-1] if works else None, running, done) if running or r else ""
        )
        if running:
            prog += (
                '<form method="post" action="/ct/stop" style="margin-top:8px">'
                "<button>재학습 중단</button></form>"
            )
        vers = "".join(
            f"<tr><td>{MODEL_KO[m]}</td><td>"
            + " · ".join(
                f"<b class='ok'>{v} 운영</b>"
                if v == cur[m]
                else f"{v} <span class='mut'>대기</span>"
                for v in self.model_versions(m)
            )
            + "</td></tr>"
            for m in MODELS
        )
        swap = ""
        if r and r.get("status") == "succeeded" and not running:
            combo = r.get("validated_combination") or {}
            if all(cur.get(m) == f"v{v}" for m, v in combo.items() if v):
                swap = (
                    '<form method="post" action="/ct/rollback">'
                    "<button>이전 버전으로 되돌리기</button></form>"
                )
            else:
                swap = (
                    '<form method="post" action="/ct/activate">'
                    '<button class="big">운영 교체 ▶</button></form><p class="mut">CURRENT 파일만 '
                    "바꿉니다. API는 재시작 없이 다음 요청에서 새 버전을 로드합니다.</p>"
                )
        api_lines = [
            ln.split("|", 1)[-1].strip()[11:]
            for ln in self.compose("logs", "api", "--no-color").splitlines()
            if "로딩 완료" in ln and any(m in ln for m in MODELS)
        ][-3:]
        api_html = (
            "<p style='margin-top:8px'><b>API 로그</b></p><pre>"
            + html.escape("\n".join(api_lines))
            + "</pre>"
            if api_lines
            else ""
        )

        def step(title: str, inner: str, on: bool) -> str:
            return f'<div class="step{"" if on else " wait"}"><h4>{title}</h4>{inner}</div>'

        refresh = '<meta http-equiv="refresh" content="3">' if running else ""
        pre = "<pre>" + html.escape("\n".join(mon_logs) or "로그 없음") + "</pre>"
        model_table = "<table><tr><th>모델</th><th>버전</th></tr>" + vers + "</table>"
        comparison = self.comparison_html() if r else ""
        body = f"""{refresh}<h1>Continuous Training (모니터 → 재학습 → 교체)</h1>
<div class="how">① 모니터가 신규 로그 임계값을 넘으면 요청을 만들고 → ② “재학습 시작”으로 job을
돌리면 진행 상황이 3초마다 갱신되고 → ③ 끝나면 “운영 교체”로 새 버전을 서빙에 반영합니다.</div>
<div class="ct3">
{step("① 모니터 → 재학습 요청", pre + req_html, bool(reqs))}
{step("② 재학습 job", action + prog + res_html, running or bool(r))}
{step("③ 모델 버전 · 운영 교체", model_table + swap + api_html + comparison, bool(r))}
</div>"""
        return self.page("ct", body)


class Handler(BaseHTTPRequestHandler):
    demo: Demo  # main()에서 넣는다

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str) -> None:
        self.send_response(303)
        self.send_header("Location", location)
        self.end_headers()

    def _html(self, fn: Callable[..., str], *args: Any) -> None:
        try:
            body = fn(*args)
        except Exception as e:  # noqa: BLE001 - 시연 화면에 오류를 그대로 보여 준다
            logger.exception("페이지 생성 실패")
            body = self.demo.page("", f"<pre>오류: {html.escape(repr(e))}</pre>")
        self._send(200, body.encode(), "text/html; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        demo = self.demo
        url = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(url.query)
        if url.path.startswith("/img/"):
            f = demo.image_file(url.path[5:])
            if f is None:
                return self._send(404, b"", "text/plain")
            return self._send(200, f.read_bytes(), "image/jpeg")
        if url.path in ("/", "/system"):
            return self._html(demo.system_page)
        if url.path == "/search":
            sid = q.get("s", [""])[0]
            if sid == "text":
                return self._html(demo.search_page, TEXT_ONLY, None, "", -1)
            i = int(sid) if sid.isdigit() else -1
            text = SEARCH_PRESETS[i][2] if 0 <= i < len(SEARCH_PRESETS) else ""
            f = demo.preset_image(i)
            img = f.read_bytes() if f else None
            src = f"/img/{SEARCH_PRESETS[i][0]}" if f else ""
            return self._html(demo.search_page, text, img, src, i)
        if url.path == "/rec":
            user = q.get("user", [DEFAULT_USER])[0].strip() or DEFAULT_USER
            prev = [p for p in q.get("prev", [""])[0].split(",") if p]
            clicked = [p for p in q.get("clicked", [""])[0].split(",") if p]
            return self._html(demo.rec_page, user, prev, clicked)
        if url.path == "/ct":
            return self._html(demo.ct_page)
        self._send(404, b"", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        demo = self.demo
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/search":
            ctype = self.headers.get("Content-Type", "").encode()
            msg = BytesParser(policy=email_policy).parsebytes(
                b"Content-Type: " + ctype + b"\r\n\r\n" + raw
            )
            text, upload = "", None
            for part in msg.iter_parts():
                raw_payload = part.get_payload(decode=True)
                payload = raw_payload if isinstance(raw_payload, bytes) else None
                if part.get_filename():
                    upload = payload or upload
                elif part.get_param("name", header="content-disposition") == "q":
                    text = (payload or b"").decode("utf-8", "replace").strip()
            src = "data:image/jpeg;base64," + base64.b64encode(upload).decode() if upload else ""
            return self._html(demo.search_page, text, upload, src, -1)
        if self.path in ("/ct/start", "/ct/stop", "/ct/activate", "/ct/rollback"):
            try:
                if self.path == "/ct/start":
                    demo.start_job()
                elif self.path == "/ct/stop":
                    demo.stop_job()
                else:
                    demo.activate(self.path == "/ct/activate")
            except Exception as e:  # noqa: BLE001
                logger.exception("재학습 화면 동작 실패")
                err = f"<pre>오류: {html.escape(repr(e))}</pre>"
                return self._html(demo.page, "ct", err)
            return self._redirect("/ct")
        form = urllib.parse.parse_qs(raw.decode())
        user = form.get("user", [""])[0]
        pids = [p for p in form.get("pids", [""])[0].split(",") if p in demo.products.index]
        if user and pids:
            demo.send_views(user, pids)
        params = {"user": user, "prev": form.get("prev", [""])[0], "clicked": ",".join(pids)}
        self._redirect("/rec?" + urllib.parse.urlencode(params))

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.debug(format, *args)


def main() -> None:
    ap = argparse.ArgumentParser(description="GYEOL 시연 화면")
    ap.add_argument("--host", default="127.0.0.1", help="다른 PC에서 열려면 0.0.0.0")
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--api-url", default=DemoSettings.api_url)
    ap.add_argument("--dashboard-url", default=DemoSettings.dashboard_url)
    ap.add_argument(
        "--compose-file",
        action="append",
        dest="compose_files",
        help="docker compose -f 로 넘길 파일 (여러 번 줄 수 있다, 기본 docker-compose.yml)",
    )
    ap.add_argument("--python", default=sys.executable, help="재학습 job을 실행할 파이썬")
    ap.add_argument("--retrain-cpus", default="", help="재학습 job을 묶을 CPU (taskset -c 형식)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = DemoSettings(
        api_url=a.api_url,
        dashboard_url=a.dashboard_url,
        compose_files=a.compose_files or ["docker-compose.yml"],
        python=a.python,
        retrain_cpus=a.retrain_cpus,
    )
    Handler.demo = Demo(settings)
    logger.info("시연 화면: http://%s:%d", a.host, a.port)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
