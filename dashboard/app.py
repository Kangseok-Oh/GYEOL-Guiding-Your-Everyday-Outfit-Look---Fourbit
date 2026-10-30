# 자리표시 파일 (D가 Docker 골격용으로 생성). dashboard/는 B 소유이므로 B가 이 파일을 대체한다.
import streamlit as st

st.set_page_config(page_title="GYEOL 대시보드", layout="wide")
st.title("GYEOL 평가 · A/B 테스트 대시보드")
st.info("준비 중: 검색 품질, 추천 성능, A/B 테스트 결과가 여기에 표시된다.")
