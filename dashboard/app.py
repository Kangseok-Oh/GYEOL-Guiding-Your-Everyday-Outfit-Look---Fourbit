"""GYEOL 평가 · A/B 테스트 대시보드 (명세: 검색 품질·추천 성능·A/B 결과 시각화).

데이터는 dashboard/data.py가 <data_dir>/eval/ 아래 JSON에서 읽는다.
결과 파일이 없으면 섹션별 안내를 보여 주고, 사이드바의 샘플 미리보기로 화면을 확인할 수 있다.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from data import TARGETS, load_result  # streamlit run: 스크립트 dir이 sys.path에 옴

st.set_page_config(page_title="GYEOL 대시보드", layout="wide")
st.title("GYEOL 평가 · A/B 테스트 대시보드")

use_sample = st.sidebar.checkbox("샘플 데이터로 미리보기", value=False)

search_result, search_path = load_result("search", use_sample)
recommend_result, recommend_path = load_result("recommend", use_sample)
abtest_result, abtest_path = load_result("abtest", use_sample)
offline_online, _ = load_result("offline_online", use_sample)


def _missing(path: Path) -> None:
    st.info(f"결과 파일이 없습니다: `{path}`")


def _target_note(ok: bool) -> str:
    return "목표 달성" if ok else "목표 미달"


# ── 검색 품질 ────────────────────────────────────────────
st.header("검색 품질")
if search_result is None:
    _missing(search_path)
else:
    cols = st.columns(3)
    cols[0].metric(
        "MRR",
        f"{search_result['mrr']:.3f}",
        _target_note(search_result["mrr"] >= TARGETS["mrr"]),
    )
    cols[1].metric(
        "NDCG@10",
        f"{search_result['ndcg_at_10']:.3f}",
        _target_note(search_result["ndcg_at_10"] >= TARGETS["ndcg_at_10"]),
    )
    cols[2].metric(
        "p95 지연",
        f"{search_result['p95_ms']:.0f}ms",
        _target_note(search_result["p95_ms"] <= TARGETS["p95_ms"]),
    )

    per_type = search_result.get("per_query_type")
    if per_type:
        df = pd.DataFrame(per_type).T.reset_index(names="쿼리 종류")
        quality = [c for c in ("mrr", "ndcg_at_10") if c in df]
        long = df.melt(id_vars="쿼리 종류", value_vars=quality, var_name="지표", value_name="값")
        long["지표"] = long["지표"].map({"mrr": "MRR", "ndcg_at_10": "NDCG@10"})
        st.plotly_chart(
            px.bar(long, x="쿼리 종류", y="값", color="지표", barmode="group"),
            use_container_width=True,
        )
        if "p95_ms" in df:  # 응답 시간은 단위가 달라 따로 보여 준다
            st.caption(
                "쿼리 종류별 p95 (검색 엔진 한 건, HTTP 제외): "
                + ", ".join(
                    f"{t} {v:.0f}ms" for t, v in zip(df["쿼리 종류"], df["p95_ms"], strict=True)
                )
            )

# ── 추천 성능 ────────────────────────────────────────────
METRIC_LABELS = {
    "ranking_auc": "Ranking AUC",
    "coverage": "Coverage",
}
STRATEGY_LABELS = {
    "popular": "인기순 (베이스라인)",
    "two_tower_only": "Two-Tower만 (베이스라인)",
    "full_pipeline": "전체 파이프라인",
}


def _metric_label(metric: str) -> str:
    """recall_at_300 → Recall@300, hitrate_at_50 → HitRate@50."""
    if metric in METRIC_LABELS:
        return METRIC_LABELS[metric]
    name, _, k = metric.rpartition("_at_")
    pretty = {"recall": "Recall", "hitrate": "HitRate", "ndcg": "NDCG"}.get(name, name)
    return f"{pretty}@{k}" if k else metric


def _versions(versions: dict[str, int | None]) -> str:
    return ", ".join(f"{m} {'stub' if v is None else f'v{v}'}" for m, v in versions.items())


st.header("추천 성능")
if recommend_result is None:
    st.info(
        "오프라인 평가 보고서가 없습니다. `python -m src.evaluation.offline` "
        f"(최종은 `--split test`)을 실행하세요. 찾는 위치: `{recommend_path}` 등"
    )
else:
    r = recommend_result
    k = r.get("recommend_k", 50)
    st.caption(
        f"{r.get('split', '?')} 구간 · 추천 시점 {str(r.get('as_of', '?'))[:16]} · "
        f"평가 사용자 {r.get('n_users', 0):,}명 (warm {r.get('n_warm', 0):,}명) · "
        f"모델 {_versions(r.get('model_versions', {}))} · `{recommend_path.name}`"
    )
    if r.get("stub_models"):
        st.warning(
            f"{', '.join(r['stub_models'])} 모델이 없어 stub으로 평가한 결과입니다. "
            "실제 모델 성능이 아닙니다."
        )

    targets = r.get("targets", [])
    if targets:
        cols = st.columns(len(targets))
        for col, row in zip(cols, targets, strict=True):
            value = row.get("value")
            note = (
                f"목표 {row['target']} · {row.get('verdict', '-')}" if row.get("target") else None
            )
            col.metric(
                _metric_label(row["metric"]),
                "-" if value is None else f"{value:.3f}",
                note,
                delta_color="normal" if row.get("verdict") == "달성" else "inverse",
                delta_arrow="off",
                help=f"대상: {row.get('population', '-')}"
                + (f" · 오라클 상한 {row['oracle']:.3f}" if row.get("oracle") is not None else ""),
            )

    strategies = r.get("strategies", {})
    if strategies:
        st.subheader(f"전략 비교 (@{k}, 전체 사용자)")
        df = pd.DataFrame(strategies).T.reset_index(names="strategy")
        df.insert(0, "전략", df["strategy"].map(lambda x: STRATEGY_LABELS.get(x, x)))
        value_cols = [c for c in df.columns if c not in ("전략", "strategy", "ms_per_user")]
        show = df[["전략", *value_cols, *(["ms_per_user"] if "ms_per_user" in df else [])]]
        show = show.rename(columns={c: _metric_label(c) for c in value_cols})
        show = show.rename(columns={"ms_per_user": "사용자당 시간(ms)"})
        st.dataframe(
            show.style.format(
                {_metric_label(c): "{:.4f}" for c in value_cols} | {"사용자당 시간(ms)": "{:.1f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        long = df.melt(id_vars="전략", value_vars=value_cols, var_name="지표", value_name="값")
        long["지표"] = long["지표"].map(_metric_label)
        st.plotly_chart(
            px.bar(long, x="지표", y="값", color="전략", barmode="group"),
            use_container_width=True,
        )

    improvement = r.get("improvement", {})
    segments = r.get("segments", {})
    left, right = st.columns(2)
    if improvement:
        imp = pd.DataFrame(improvement).rename(columns=lambda b: f"vs {STRATEGY_LABELS.get(b, b)}")
        imp.index = [_metric_label(m) for m in imp.index]
        left.markdown("**전체 파이프라인의 베이스라인 대비 개선율**")
        left.dataframe(imp.style.format("{:+.1%}", na_rep="-"), use_container_width=True)
    if segments:
        seg = pd.DataFrame(segments).T
        seg.index = [
            {"warm": "warm (이력 있음)", "cold": "cold (이력 적음)"}.get(i, i) for i in seg.index
        ]
        seg = seg.rename(columns={c: _metric_label(c) for c in seg.columns if c != "n"})
        right.markdown("**warm / cold 사용자별 (전체 파이프라인)**")
        right.dataframe(
            seg.style.format({"n": "{:,.0f}"} | {c: "{:.4f}" for c in seg.columns if c != "n"}),
            use_container_width=True,
        )

    latency = r.get("latency", [])
    if latency:
        lat = pd.DataFrame(latency)
        st.markdown("**추천 API 응답 시간 (p95)**")
        st.dataframe(
            lat.rename(
                columns={"name": "항목", "p95_ms": "p95(ms)", "budget_ms": "예산(ms)", "ok": "통과"}
            )[["항목", "p95(ms)", "예산(ms)", "통과"]],
            hide_index=True,
            use_container_width=True,
        )
    elif r.get("offline_latency_p95_ms") is not None:
        st.caption(
            "추천 API p95는 아직 측정 전입니다. 참고: 오프라인 러너 안에서 잰 전체 파이프라인 "
            f"p95 {r['offline_latency_p95_ms']:.0f}ms (HTTP 제외)"
        )
    for w in r.get("warnings", []):
        st.caption(f"⚠️ {w}")

# ── A/B 테스트 ───────────────────────────────────────────
st.header("A/B 테스트 결과")
if abtest_result is None:
    _missing(abtest_path)
else:
    arms = abtest_result["arms"]
    started = (abtest_result.get("started_at") or "?")[:10]
    ended = (abtest_result.get("ended_at") or "?")[:10]
    st.caption(f"실험: {abtest_result['experiment']} | 기간: {started} ~ {ended}")
    columns = {
        "name": "전략",
        "users": "사용자",
        "user_ctr": "CTR(사용자)",
        "user_cvr": "CVR(사용자)",
        "impressions": "노출",
        "views": "클릭",
        "purchases": "구매",
        "ctr": "CTR(노출)",
        "cvr": "CVR(노출)",
        "exploration_rate": "탐색 비율",
    }
    raw = pd.DataFrame(arms)
    df = raw[[c for c in columns if c in raw.columns]].rename(columns=columns)
    rates = [c for c in ("CTR(사용자)", "CVR(사용자)", "CTR(노출)", "CVR(노출)") if c in df]
    st.dataframe(
        df.style.format({**{c: "{:.2%}" for c in rates}, "탐색 비율": "{:.1%}"}),
        hide_index=True,
        use_container_width=True,
    )
    st.plotly_chart(
        px.bar(df, x="전략", y=rates, barmode="group"),
        use_container_width=True,
    )

    st.subheader("통계적 유의성")
    st.caption("검정 단위는 사용자다: 클릭·구매한 사용자 / 배정된 사용자 (노출 단위는 참고용)")
    for c in abtest_result.get("comparisons", []):
        sig = "✅ 유의함" if c["significant"] else "❌ 유의하지 않음"
        who = (
            f"{c['treatment']} vs {arms[0]['name']} · "
            if c.get("treatment") and len(arms) > 2
            else ""
        )
        st.markdown(
            f"- {who}**{c['metric'].upper()}**: p-value `{c['p_value']:.4f}` "
            f"({c['test']}, {sig}), "
            f"CI [{c['ci_low']:+.2%}, {c['ci_high']:+.2%}], Lift {c['lift']:+.1%}"
        )

    if offline_online is not None:
        st.subheader("오프라인 평가와 비교")
        st.caption(
            "같은 전략을 오프라인(로그의 다음 구매)과 온라인(A/B 시뮬레이터 반응)에서 비교합니다. "
            f"control: {offline_online['control']}"
        )
        table = pd.DataFrame(offline_online["strategies"])
        show = {
            "strategy": "전략",
            "offline/hitrate_at_50": "HitRate@50 (오프라인)",
            "offline/ndcg_at_50": "NDCG@50 (오프라인)",
            "online/user_ctr": "CTR(사용자, 온라인)",
            "online/user_cvr": "CVR(사용자, 온라인)",
        }
        table = table[[c for c in show if c in table]].rename(columns=show)
        st.dataframe(
            table.style.format(
                {c: "{:.2%}" if "온라인" in c else "{:.4f}" for c in table.columns if c != "전략"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        for a in offline_online.get("agreement", []):
            if a["offline"] in ("hitrate_at_50", "ndcg_at_50") and a["online"] in (
                "user_ctr",
                "user_cvr",
            ):
                tau = (
                    f", 순위 상관 τ {a['kendall_tau']:+.2f}"
                    if a.get("kendall_tau") is not None
                    else ""
                )
                st.markdown(
                    f"- **{a['offline']} ↔ {a['online']}**: control 대비 개선 방향 일치 "
                    f"{a['direction_agree']}/{a['direction_total']}{tau}"
                )
        for note in offline_online.get("notes", []):
            st.caption(f"참고: {note}")
