# app.py
import os, json
import streamlit as st
import pandas as pd
import numpy as np

from src.model import load_future_data, forecast_jonggak_blockC
from src.model import load_data, predict_next, predict_next_all
from src.features import compute_total_score, alert_decision  # 그대로 사용

st.set_page_config(page_title="Subway Air MVP", layout="wide")
st.title("Subway Air Quality — Local MVP")
st.caption("30분 후 PM2.5 & 위험도 예측")

# -------- 전역 설정(모든 세션 공유용) --------
CONFIG_PATH = "config.json"
DEFAULT_CFG = {"pm25_threshold": 45, "s_total_threshold": 0.65, "delta_rise": 8}

@st.cache_data
def load_config():
    if not os.path.exists(CONFIG_PATH):
        return DEFAULT_CFG
    try:
        return json.load(open(CONFIG_PATH, "r", encoding="utf-8"))
    except Exception:
        return DEFAULT_CFG

def save_config(cfg: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    load_config.clear()   # 모든 세션 캐시 무효화
    st.toast("설정 저장됨. 모든 사용자에게 적용됩니다.")
    st.rerun()

# -------- 데이터 전역 캐시 --------
@st.cache_data(ttl=600)
def load_df_cached():
    df = load_data()
    df = compute_total_score(df)  # S_total 계산(프로젝트 정의대로)
    return df

cfg = load_config()
df  = load_df_cached()

tabs = st.tabs(["📊 Dashboard", "💬 Chatbot", "🛠 Admin", "종각 미래예측"])

# ---------------- Dashboard ----------------
with tabs[0]:
    col1, col2 = st.columns([1, 2])

    # -- 좌측: 단일 역 요약/권고 --
    with col1:
        station = st.selectbox("역 선택", sorted(df["station"].unique().tolist()))
        sub = df[df["station"] == station].sort_values("ts")
        latest = sub.iloc[-1]
        st.metric("현재 PM2.5", f"{latest['pm25']:.1f} ㎍/㎥")
        st.metric("현재 S_total", f"{latest['S_total']:.2f}")

        res = predict_next(df, station)
        if res is None:
            st.info("윈도우 길이보다 데이터가 부족합니다.")
        else:
            # Admin 설정 기반 임계값을 alert_decision이 사용하도록 res에 주입(옵션)
            res_for_rule = {
                "pm25": res["pm25_now"],
                "pm25_pred": res["pm25_pred"],
                "delta": res["delta"],
                "S_total": float(latest.get("S_total", np.nan)),
                "threshold_pm25": cfg["pm25_threshold"],
                "threshold_delta": cfg["delta_rise"],
                "threshold_stotal": cfg["s_total_threshold"],
            }
            action, reason = alert_decision(res_for_rule)
            st.subheader(f"권고: **{action}**")
            st.write(reason)
            st.metric("30분 후 PM2.5 예측", f"{res['pm25_pred']:.1f} ㎍/㎥")

    # -- 우측: 시계열 + 전체 역 일괄 예측 테이블 --
    with col2:
        st.subheader(f"최근 시계열 — {station}")
        st.line_chart(sub.set_index("ts")[["pm25", "ext_pm25"]])
        st.area_chart(sub.set_index("ts")[["S_total"]])

        st.divider()
        st.subheader("전체 역 30분 뒤 예측")
        try:
            df_all = predict_next_all(df)
        except Exception as e:
            st.error(f"일괄 예측 에러: {e}")
            df_all = pd.DataFrame(columns=["station", "ts", "pm25_now", "pm25_pred", "delta"])

        if df_all.empty:
            st.info("예측할 역이 없습니다(윈도우 부족).")
        else:
            # 의사결정 컬럼(운영 임계 적용)
            th_pm, th_delta = cfg["pm25_threshold"], cfg["delta_rise"]
            df_all["action"] = np.where(
                (df_all["pm25_pred"] >= th_pm) | (df_all["delta"] >= th_delta),
                "가동 권장", "유지"
            )

            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                q = st.text_input("역 검색", "")
            with c2:
                only_reco = st.checkbox("가동 권장만", value=False)
            with c3:
                sort_key = st.selectbox("정렬", ["pm25_pred", "delta", "station"], index=0)

            view = df_all.copy()
            if q:
                view = view[view["station"].str.contains(q)]
            if only_reco:
                view = view[view["action"] == "가동 권장"]
            view = view.sort_values(sort_key, ascending=(sort_key == "station"))

            st.dataframe(
                view[["station", "ts", "pm25_now", "pm25_pred", "delta", "action"]],
                use_container_width=True
            )

# ---------------- Chatbot ----------------
with tabs[1]:
    st.subheader("자연어 Q&A")
    st.caption("예: '잠실 지금 틀어?', '혜화 30분 후 미세먼지?' 등")
    q = st.text_input("질문을 입력하세요")
    if q:
        stations = sorted(df["station"].unique().tolist())
        target = next((s for s in stations if s in q), stations[0])  # 초간단 역 추출
        res = predict_next(df, target)
        if res is None:
            st.write("데이터가 부족합니다.")
        else:
            res_for_rule = {
                "pm25": res["pm25_now"],
                "pm25_pred": res["pm25_pred"],
                "delta": res["delta"],
                "S_total": float(df[df["station"]==target].sort_values("ts").iloc[-1].get("S_total", np.nan)),
                "threshold_pm25": cfg["pm25_threshold"],
                "threshold_delta": cfg["delta_rise"],
                "threshold_stotal": cfg["s_total_threshold"],
            }
            action, reason = alert_decision(res_for_rule)
            st.write(f"**{target}** → **{action}**")
            st.write(f"근거: {reason}")
            st.write(f"현재 {res['pm25_now']:.1f} → 30분 후 {res['pm25_pred']:.1f} (Δ={res['delta']:.1f}) ㎍/㎥")

# ---------------- Admin ----------------
with tabs[2]:
    st.subheader("임계치 / 룰 설정")
    st.caption("저장 시 모든 사용자/세션에 즉시 반영됩니다.")
    with st.form("cfg_form", clear_on_submit=False):
        pm_th = st.slider("PM2.5 임계치 (㎍/㎥)", 5, 150, cfg["pm25_threshold"], 1)
        s_th  = st.slider("S_total 임계치", 0.0, 1.5, float(cfg["s_total_threshold"]), 0.01)
        d_th  = st.slider("급상승 Δ 임계치 (㎍/㎥)", 0, 60, cfg["delta_rise"], 1)
        submitted = st.form_submit_button("저장")
        if submitted:
            new_cfg = {"pm25_threshold": pm_th, "s_total_threshold": s_th, "delta_rise": d_th}
            save_config(new_cfg)
    st.info("데이터는 10분 캐시(ttl)로 재사용됩니다. 새 데이터를 반영하려면 캐시 만료 또는 앱 리런.")

with tabs[3]:
    st.subheader("종각역 향후 PM2.5 농도 예측")

    df_hist = load_data()          # 기존 함수
    df_future = load_future_data()

    df_pred = forecast_jonggak_blockC(df_hist, df_future)

    st.line_chart(
        df_pred.set_index("ts")["pm25_pred"],
        height=300
    )

    st.write("최근 예측값:")
    st.dataframe(df_pred.tail(10))

