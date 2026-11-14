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
        long = df.melt(id_vars="쿼리 종류", var_name="지표", value_name="값")
        st.plotly_chart(
            px.bar(long, x="쿼리 종류", y="값", color="지표", barmode="group"),
            use_container_width=True,
        )

# ── 추천 성능 ────────────────────────────────────────────
st.header("추천 성능")
if recommend_result is None:
    _missing(recommend_path)
else:
    df = pd.DataFrame(recommend_result).T.reset_index(names="전략")
    show = df[["전략", "hitrate_at_50", "ndcg_at_50", "coverage", "p95_ms"]].rename(
        columns={
            "hitrate_at_50": "HitRate@50",
            "ndcg_at_50": "NDCG@50",
            "coverage": "Coverage",
            "p95_ms": "p95(ms)",
        }
    )
    st.dataframe(show, hide_index=True, use_container_width=True)
    long = df.melt(
        id_vars="전략",
        value_vars=["hitrate_at_50", "ndcg_at_50", "coverage"],
        var_name="지표",
        value_name="값",
    )
    st.plotly_chart(
        px.bar(long, x="전략", y="값", color="지표", barmode="group"),
        use_container_width=True,
    )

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
        st.markdown(
            f"- **{c['metric'].upper()}**: p-value `{c['p_value']:.4f}` "
            f"({c['test']}, {sig}), "
            f"CI [{c['ci_low']:+.2%}, {c['ci_high']:+.2%}], Lift {c['lift']:+.1%}"
        )
