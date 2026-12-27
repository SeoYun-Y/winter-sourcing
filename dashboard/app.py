"""2027 겨울 소싱 대시보드 (Streamlit)

실행: 프로젝트 폴더에서
    streamlit run dashboard/app.py
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

DB = Path(__file__).resolve().parents[1] / "data" / "winter.duckdb"
COLOR = {"A": "#257de0", "B": "#f47230", "기타": "#9c9c9c"}
GROUP_NAME = {"A": "A 추위 반응형", "B": "B 유행 상승형", "기타": "그 외"}
SENS_HIGH, UP, COLD_X = 7.0, 20.0, 3   # 04·05번에서 정한 기준값

st.set_page_config(page_title="2027 겨울 소싱 대시보드", layout="wide")


# ---------------------------------------------------------------- 데이터
def q(sql):
    with duckdb.connect(str(DB), read_only=True) as con:
        return con.sql(sql).df()


def season_label(s):
    return f"{s}/{(s + 1) % 100:02d}"


@st.cache_data
def load():
    items = q("""
        SELECT p.item, p.분류, p.소싱, p.기온민감도_pct, p.패딩대비_2025, p.패딩대비_2026,
               p.시작주, p.한파효과_배, p.젊은층_배, p.비고, c.t
        FROM proposal p JOIN item_class c USING (item)
    """)
    items["g"] = items["분류"].str[0].map({"A": "A", "B": "B"}).fillna("기타")
    items["추세_낮은값"] = items[["패딩대비_2025", "패딩대비_2026"]].min(axis=1)

    # 04번과 같은 방법: 같은 시즌 안에서 평균을 뺀 뒤 기울기 (22개 품목 + 기준 키워드 '패딩')
    sens = q("""
        WITH dm AS (
            SELECT grp,
                   log_change - AVG(log_change) OVER (PARTITION BY grp, season_start) AS y,
                   temp_diff  - AVG(temp_diff)  OVER (PARTITION BY grp, season_start) AS x
            FROM winter_yoy
        )
        SELECT grp, regr_slope(y, x) AS beta FROM dm GROUP BY grp
    """)
    sens["pct"] = (np.exp(-sens["beta"]) - 1) * 100

    # 시즌별 패딩 대비 추세 (04번 셀 3~4와 같은 계산)
    tr = q("""
        SELECT grp, season_start, AVG(log_change) AS avg_y, AVG(temp_diff) AS avg_x
        FROM winter_yoy GROUP BY grp, season_start
    """).merge(sens[["grp", "beta"]], on="grp")
    tr["log_trend"] = tr["avg_y"] - tr["beta"] * tr["avg_x"]
    pad = tr[tr["grp"] == "패딩"].set_index("season_start")["log_trend"]
    tr["rel_pct"] = (np.exp(tr["log_trend"] - tr["season_start"].map(pad)) - 1) * 100

    # 주간 검색 + 평년 대비 기온
    weekly = q("""
        SELECT s.week_start, s.grp, s.ratio, a.anomaly
        FROM search_weekly s LEFT JOIN temp_anom a USING (week_start)
    """)
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    m = weekly["week_start"].dt.month
    weekly["season"] = np.where(m >= 7, weekly["week_start"].dt.year, weekly["week_start"].dt.year - 1)
    weekly = weekly[(m >= 8) | (m <= 2)].copy()
    # 시즌마다 8월 1일부터 몇 번째 주인지 → 모든 시즌을 같은 x로 겹쳐 그림
    season_start_day = pd.to_datetime(weekly["season"].astype(int).astype(str) + "-08-01")
    weekly["idx"] = ((weekly["week_start"] - season_start_day).dt.days // 7).astype(int)
    weekly["x"] = pd.Timestamp("2025-08-01") + pd.to_timedelta(weekly["idx"] * 7, unit="D")

    # 산점도용: 같은 시즌 안에서 평균을 뺀 값
    pts = q("""
        SELECT grp, season_start, week_start,
               -(temp_diff - AVG(temp_diff) OVER (PARTITION BY grp, season_start)) AS colder,
               log_change - AVG(log_change) OVER (PARTITION BY grp, season_start)  AS y
        FROM winter_yoy
    """)

    # 시즌 시작 주 (05번 셀 2와 같은 정의: 그 시즌 7~11월 최고값의 30%)
    start = q("""
        WITH s AS (
            SELECT grp, week_start, ratio,
                   CASE WHEN month(week_start) >= 7 THEN year(week_start) ELSE year(week_start) - 1 END AS season
            FROM search_weekly WHERE month(week_start) BETWEEN 7 AND 11
        ),
        p AS (SELECT grp, season, MAX(ratio) AS peak FROM s GROUP BY grp, season)
        SELECT s.grp, s.season, MIN(s.week_start) AS start_week,
               date_diff('day', make_date(s.season, 7, 1), MIN(s.week_start)) AS days
        FROM s JOIN p USING (grp, season)
        WHERE s.ratio >= 0.3 * p.peak AND p.peak > 0 AND s.season BETWEEN 2016 AND 2026
        GROUP BY s.grp, s.season
    """)

    # 한파 기준 X도별 효과 (05번 셀 7과 같은 계산)
    a_items = items.loc[items["g"] == "A", "item"].tolist()
    lift = q("""
        WITH s AS (
            SELECT grp, week_start, ratio,
                   (ln(NULLIF(LAG(ratio, 2) OVER w, 0)) + ln(NULLIF(LAG(ratio, 1) OVER w, 0)) +
                    ln(NULLIF(LEAD(ratio, 1) OVER w, 0)) + ln(NULLIF(LEAD(ratio, 2) OVER w, 0))) / 4.0 AS ln_nb
            FROM search_weekly WINDOW w AS (PARTITION BY grp ORDER BY week_start)
        )
        SELECT s.grp, s.week_start, a.anomaly,
               CASE WHEN month(s.week_start) >= 7 THEN year(s.week_start) ELSE year(s.week_start) - 1 END AS season,
               ln(s.ratio) - s.ln_nb AS log_lift
        FROM s JOIN temp_anom a USING (week_start)
        WHERE s.ratio > 0 AND s.ln_nb IS NOT NULL
    """)
    lift = lift[lift["grp"].isin(a_items) & lift["season"].between(2016, 2025)]
    base = lift[lift["anomaly"].abs() < 1]["log_lift"].mean()
    n_seasons = lift["season"].nunique()
    xtab = pd.DataFrame([{
        "x": x,
        "ratio": np.exp(lift[lift["anomaly"] <= -x]["log_lift"].mean() - base),
        "times": lift[lift["anomaly"] <= -x]["week_start"].nunique() / n_seasons,
        "weeks": lift[lift["anomaly"] <= -x]["week_start"].nunique(),
    } for x in range(1, 6)])

    return items, sens, tr, weekly, pts, start, xtab


items, sens, tr, weekly, pts, start, xtab = load()
PAD_SENS = float(sens.loc[sens["grp"] == "패딩", "pct"].iloc[0])

# ---------------------------------------------------------------- 필터
# 품목 지도에서 점을 클릭하면, 위젯이 그려지기 전에 선택 품목을 바꿔둔다
sel_event = st.session_state.get("map")
if sel_event and sel_event.get("selection", {}).get("points"):
    clicked = sel_event["selection"]["points"][0].get("customdata", [None])[0]
    if clicked in items["item"].values:
        st.session_state["item"] = clicked

with st.sidebar:
    st.header("필터")
    groups = st.multiselect("분류", ["A", "B", "기타"], default=["A", "B", "기타"],
                            format_func=lambda g: GROUP_NAME[g])
    pool = items[items["g"].isin(groups)].sort_values("item")["item"].tolist() or items["item"].tolist()
    if st.session_state.get("item") not in pool:
        st.session_state["item"] = "롱패딩" if "롱패딩" in pool else pool[0]
    item = st.selectbox("품목", pool, key="item")
    seasons = sorted(int(s) for s in weekly["season"].unique())
    season = st.selectbox("강조할 시즌", seasons[::-1], format_func=season_label)
    st.caption("품목 지도에서 점을 클릭해도 품목이 바뀌어요.")

row = items.set_index("item").loc[item]
g = row["g"]

# ---------------------------------------------------------------- 공통 스타일
SOURCING_COLOR = {"늘림": "#1a9e5a", "유지 + 한파 대응": "#257de0", "유지": "#7a7a7a",
                  "유지 (확대 금지)": "#d99a00", "판단 보류": "#8a63d2", "줄임": "#e5484d"}


def style(fig, h):
    fig.update_layout(height=h, font=dict(size=13), margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)", zerolinecolor="rgba(128,128,128,0.4)")
    return fig


def verdict(r, pad_sens):
    sens, t25, t26 = r["기온민감도_pct"], r["패딩대비_2025"], r["패딩대비_2026"]
    s = r["소싱"]
    if s == "늘림":
        return (f"기온과 거의 상관없이(1도당 {sens:+.1f}%) 2시즌 연속 패딩보다 강하게 올랐어요 "
                f"(25/26 {t25:+.0f}%, 26/27 {t26:+.0f}%). 물량을 늘리고, {r['시작주']} 2주 전부터 노출하세요.")
    if s == "유지 + 한파 대응":
        return (f"추울 때 검색이 크게 올라요(1도당 {sens:+.1f}%, 패딩보다 {sens - pad_sens:+.1f}%p). "
                f"유행 흐름은 패딩과 비슷해요. 물량은 유지하고, 평년보다 3도 추운 주에 집중하세요 "
                f"(그런 주 검색 {r['한파효과_배']:.2f}배).")
    if s == "유지 (확대 금지)":
        return (f"작년엔 떴지만 이번 시즌 꺾이고 있어요(25/26 {t25:+.0f}% → 26/27 {t26:+.0f}%). "
                f"작년 히트 상품이라고 더 늘리지 마세요.")
    if s == "줄임":
        return f"2시즌 연속 패딩보다 약해요(25/26 {t25:+.0f}%, 26/27 {t26:+.0f}%). 물량을 줄이세요."
    if s == "판단 보류":
        return f"해마다 크게 흔들려서(25/26 {t25:+.0f}% → 26/27 {t26:+.0f}%) 근거로 쓰기 어려워요."
    return f"기온 반응(1도당 {sens:+.1f}%)도, 유행 흐름도 패딩과 비슷해요. 평소대로 유지하세요."


LABEL_POS = {"야상": "middle left", "경량패딩": "top right", "기모바지": "bottom center",
             "발열내의": "top right", "니트": "bottom center", "코트": "top right", "후드 경량패딩": "bottom left",
             "패딩슈즈": "middle left", "어그부츠": "bottom center", "퍼 후드집업": "middle right", "롱패딩": "bottom center", "장갑": "top center", "하프코트": "bottom center",
             "목폴라": "bottom center", "하이넥 아우터": "middle right"}
PLOT_CFG = {"displayModeBar": False}

# ---------------------------------------------------------------- 머리
st.title("2027 겨울 소싱 대시보드")
n = items["소싱"].value_counts()
h = st.columns(4)
for col, (label, key) in zip(h, [("늘림", "늘림"), ("유지 + 한파 대응", "유지 + 한파 대응"),
                                 ("유지 / 확대 금지 / 보류", None), ("줄임", "줄임")]):
    cnt = n.get(key, 0) if key else n.get("유지", 0) + n.get("유지 (확대 금지)", 0) + n.get("판단 보류", 0)
    c = SOURCING_COLOR.get(key, "#7a7a7a")
    col.markdown(f"""<div style="border-left:6px solid {c};padding:8px 14px;border-radius:6px;
        background:rgba(128,128,128,0.08)"><div style="font-size:14px;opacity:.75">{label}</div>
        <div style="font-size:34px;font-weight:700;color:{c}">{cnt}개</div></div>""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["① 품목 진단", "② 실행 계획 (한파·캘린더)", "③ 전체 표"])

# ================================================================ ① 품목 진단
with tab1:
    c = SOURCING_COLOR[row["소싱"]]
    note = f'<div style="font-size:13px;opacity:.7;margin-top:6px">비고: {row["비고"]}</div>' if row["비고"] else ""
    card = (f'<div style="border:2px solid {c};border-radius:10px;padding:16px 20px;margin:8px 0 16px">'
            f'<div style="font-size:15px;opacity:.75">{row["분류"]}</div>'
            f'<div style="font-size:30px;font-weight:700">{item} <span style="color:{c}">→ {row["소싱"]}</span></div>'
            f'<div style="font-size:16px;margin-top:6px">{verdict(row, PAD_SENS)}</div>{note}</div>')
    st.markdown(card, unsafe_allow_html=True)

    k = st.columns(5)
    with k[0].container(border=True):
        st.metric("기온 민감도", f"{row['기온민감도_pct']:+.1f}%",
                  f"패딩 {row['기온민감도_pct'] - PAD_SENS:+.1f}%p", delta_color="off", delta_arrow="off",
                  help="작년보다 1도 추울 때 검색 변화")
    with k[1].container(border=True):
        st.metric("추세 25/26", f"{row['패딩대비_2025']:+.0f}%")
    with k[2].container(border=True):
        st.metric("추세 26/27", f"{row['패딩대비_2026'] + 0:+.0f}%",
                  f"{row['패딩대비_2026'] - row['패딩대비_2025']:+.0f}%p (작년 대비)", help="패딩 대비 추세")
    with k[3].container(border=True):
        st.metric("검색 시작 주", row["시작주"], "4시즌 중앙값", delta_color="off", delta_arrow="off")
    young = row["젊은층_배"]
    with k[4].container(border=True):
        st.metric("10~20대 배수", "데이터 부족" if pd.isna(young) else f"{young:.2f}배",
                  None if pd.isna(young) else ("평균보다 젊음" if young > 1 else "평균보다 중장년"),
                  delta_color="off", delta_arrow="off")

    c1, c2 = st.columns([1, 1.2])
    with c1:
        with st.container(border=True):
            st.markdown("#### 품목 지도")
            st.caption("오른쪽 = 추위에 반응 · 위쪽 = 2시즌 연속 패딩보다 강함 · **점을 클릭하면 그 품목으로 바뀌어요**")
            fig = go.Figure()
            for gg in ["A", "B", "기타"]:
                d = items[items["g"] == gg]
                fig.add_trace(go.Scatter(
                    x=d["기온민감도_pct"], y=d["추세_낮은값"], mode="markers+text", name=GROUP_NAME[gg],
                    text=d["item"], textposition=[LABEL_POS.get(i, "top center") for i in d["item"]],
                    textfont=dict(size=[14 if i == item else 11 for i in d["item"]]),
                    customdata=d[["item"]].values,
                    marker=dict(size=[22 if i == item else 12 for i in d["item"]], color=COLOR[gg],
                                opacity=[1 if i == item else 0.75 for i in d["item"]],
                                line=dict(width=[3 if i == item else 0 for i in d["item"]], color="white")),
                    hovertemplate="<b>%{customdata[0]}</b><br>민감도 %{x:+.1f}%<br>패딩 대비(낮은 값) %{y:+.0f}%<extra></extra>",
                ))
            fig.add_vline(x=SENS_HIGH, line_dash="dash", line_color="rgba(128,128,128,0.6)")
            fig.add_hline(y=UP, line_dash="dash", line_color="rgba(128,128,128,0.6)")
            fig.add_annotation(x=1, y=0, xref="paper", yref="paper", text="추위 반응형 →", showarrow=False,
                               font=dict(color=COLOR["A"], size=13), xanchor="right", yanchor="bottom")
            fig.add_annotation(x=0, y=1.02, xref="paper", yref="paper", text="↑ 유행 상승형", showarrow=False,
                               font=dict(color=COLOR["B"], size=13), xanchor="left", yanchor="bottom")
            ylo, yhi = items["추세_낮은값"].min(), items["추세_낮은값"].max()
            fig.update_yaxes(range=[ylo - 15, yhi + 20])
            xlo, xhi = items["기온민감도_pct"].min(), items["기온민감도_pct"].max()
            fig.update_xaxes(range=[xlo - 2, xhi + 1.5])
            style(fig, 500)
            fig.update_layout(legend=dict(orientation="h", y=-0.12), clickmode="event+select",
                              xaxis_title="기온 민감도 (%)", yaxis_title="패딩 대비 추세 (%, 두 시즌 중 낮은 값)")
            st.plotly_chart(fig, width="stretch", key="map", on_select="rerun", selection_mode="points", config=PLOT_CFG)

    with c2:
        with st.container(border=True):
            st.markdown(f"#### {item}: 이번 시즌은 예년과 어떻게 다른가")
            st.caption(f"진한 선 = {season_label(season)} · 중간 선 = {season_label(season - 1)} · "
                       f"회색 띠 = 그 전 5시즌 범위 · 점선 = 5시즌 평균")
            w = weekly[weekly["grp"] == item]
            past = w[w["season"].between(season - 5, season - 1)]
            band = past.groupby("idx").agg(lo=("ratio", "min"), hi=("ratio", "max"), avg=("ratio", "mean"), x=("x", "first"))
            cur = w[w["season"] == season].sort_values("idx")
            prev = w[w["season"] == season - 1].sort_values("idx")
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.08)
            fig.add_trace(go.Scatter(x=band["x"], y=band["hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=band["x"], y=band["lo"], fill="tonexty", fillcolor="rgba(128,128,128,0.18)",
                                     line=dict(width=0), name="이전 5시즌 범위", hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=band["x"], y=band["avg"], line=dict(color="rgba(128,128,128,0.9)", dash="dot", width=2),
                                     name="이전 5시즌 평균", hovertemplate="평균 %{y:.2f}<extra></extra>"), row=1, col=1)
            fig.add_trace(go.Scatter(x=prev["x"], y=prev["ratio"], line=dict(color=COLOR[g], width=2), opacity=0.45,
                                     name=season_label(season - 1),
                                     hovertemplate=f"{season_label(season - 1)} · %{{customdata}}<br>%{{y:.2f}}<extra></extra>",
                                     customdata=prev["week_start"].dt.strftime("%m-%d")), row=1, col=1)
            fig.add_trace(go.Scatter(x=cur["x"], y=cur["ratio"], mode="lines+markers", line=dict(color=COLOR[g], width=4),
                                     marker=dict(size=6), name=season_label(season),
                                     hovertemplate=f"{season_label(season)} · %{{customdata}}<br>%{{y:.2f}}<extra></extra>",
                                     customdata=cur["week_start"].dt.strftime("%m-%d")), row=1, col=1)
            t = cur.dropna(subset=["anomaly"])
            fig.add_trace(go.Bar(
                x=t["x"], y=t["anomaly"], name="평년 대비 기온", showlegend=False,
                marker_color=np.where(t["anomaly"] <= -COLD_X, "#1f5fbf",
                                      np.where(t["anomaly"] < 0, "#7fb0ec", "#f08a5d")).tolist(),
                hovertemplate="%{customdata}<br>평년 대비 %{y:+.1f}도<extra></extra>",
                customdata=t["week_start"].dt.strftime("%m-%d")), row=2, col=1)
            fig.add_hline(y=-COLD_X, line_dash="dot", line_color="#1f5fbf", row=2, col=1)
            fig.add_hline(y=0, line_color="rgba(128,128,128,0.5)", row=2, col=1)
            fig.update_xaxes(tickformat="%m월", dtick="M1")
            fig.update_yaxes(title_text="검색 (패딩 최고=100)", row=1, col=1)
            fig.update_yaxes(title_text="평년 대비(도)", row=2, col=1)
            style(fig, 500)
            fig.update_layout(legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            st.caption("아래 막대: 파랑 = 평년보다 추움 (진한 파랑 = 3도 이상, 한파 기준) · 주황 = 평년보다 따뜻함")

    c3, c4, c5 = st.columns(3)
    with c3:
        with st.container(border=True):
            st.markdown("#### 추울수록 검색이 오르나?")
            p = pts[pts["grp"] == item]
            beta = np.polyfit(p["colder"], p["y"], 1)[0]
            xs = np.linspace(p["colder"].min(), p["colder"].max(), 50)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=p["colder"], y=(np.exp(p["y"]) - 1) * 100, mode="markers",
                                     marker=dict(size=7, color=COLOR[g], opacity=0.55),
                                     hovertemplate="%{customdata}<br>평소보다 %{x:+.1f}도 추움<br>검색 %{y:+.0f}%<extra></extra>",
                                     customdata=pd.to_datetime(p["week_start"]).dt.strftime("%Y-%m-%d")))
            fig.add_trace(go.Scatter(x=xs, y=(np.exp(beta * xs) - 1) * 100, mode="lines",
                                     line=dict(color="#e5484d", width=3)))
            style(fig, 360)
            fig.update_layout(showlegend=False,
                              title=dict(text=f"1도 더 추울 때 <b>{(np.exp(beta) - 1) * 100:+.1f}%</b>", font=dict(size=16)),
                              xaxis_title="평소보다 더 추운 정도 (도)", yaxis_title="평소보다 검색 (%)")
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            st.caption("점 = 겨울 한 주. 같은 시즌 안에서 비교해 그해 전체 흐름은 뺐어요.")

    with c4:
        with st.container(border=True):
            st.markdown("#### 유행이 오르나, 꺾이나?")
            d = tr[(tr["grp"] == item) & (tr["season_start"] >= 2017)].sort_values("season_start")
            fig = go.Figure()
            fig.add_hrect(y0=UP, y1=max(UP + 10, d["rel_pct"].max() + 10), fillcolor=COLOR["B"], opacity=0.08, line_width=0)
            fig.add_hline(y=0, line_color="rgba(128,128,128,0.6)")
            fig.add_hline(y=UP, line_dash="dash", line_color=COLOR["B"])
            fig.add_trace(go.Bar(x=d["season_start"].map(season_label), y=d["rel_pct"],
                                 marker_color=[COLOR["B"] if v >= UP else ("#e5484d" if v <= -15 else "#9c9c9c") for v in d["rel_pct"]],
                                 text=d["rel_pct"].map(lambda v: f"{v:+.0f}"), textposition="outside",
                                 hovertemplate="%{x}<br>패딩 대비 %{y:+.0f}%<extra></extra>"))
            style(fig, 360)
            last = d["rel_pct"].iloc[-1] if len(d) else 0
            fig.update_layout(title=dict(text=f"이번 시즌 패딩 대비 <b>{last:+.0f}%</b>", font=dict(size=16)),
                              yaxis_title="패딩 대비 (%)")
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            st.caption("주황 영역 = 유행 상승 기준(+20%) 이상 · 빨강 = −15% 이하. 2026/27은 10~11월 9주뿐.")

    with c5:
        with st.container(border=True):
            st.markdown("#### 시즌 시작이 당겨졌나?")
            d = start[start["grp"] == item].sort_values("season")
            ref = pd.Timestamp("2026-07-01")
            yv = [ref + pd.Timedelta(days=int(v)) for v in d["days"]]
            slope = np.polyfit(d["season"], d["days"], 1)[0] if len(d) > 2 else 0
            verdict_s = "거의 변화 없음" if abs(slope) < 1.5 else ("당겨지는 중" if slope < 0 else "늦어지는 중")
            fig = go.Figure(go.Scatter(x=d["season"].map(season_label), y=yv, mode="markers+lines",
                                       line=dict(color="rgba(128,128,128,0.5)"), marker=dict(size=11, color=COLOR[g]),
                                       hovertemplate="%{x}<br>시작 주 %{customdata}<extra></extra>",
                                       customdata=pd.to_datetime(d["start_week"]).dt.strftime("%Y-%m-%d")))
            fig.update_yaxes(tickformat="%m/%d", autorange="reversed", title_text="시작 주 (위 = 이른 시작)")
            style(fig, 360)
            fig.update_layout(title=dict(text=f"<b>{verdict_s}</b> (해마다 {slope:+.1f}일)", font=dict(size=16)))
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            st.caption("그 시즌 7~11월 최고값의 30%를 처음 넘은 주")

# ================================================================ ② 실행 계획
with tab2:
    c6, c7 = st.columns([1, 1.3])
    with c6:
        with st.container(border=True):
            st.markdown("#### 한파 규칙 시뮬레이터")
            fc = st.slider("다음 주 예보 평균기온 (평년 대비, 도)", -8.0, 4.0, -3.0, 0.5)
            cold = -fc
            on = cold >= COLD_X
            band = xtab[xtab["x"] <= cold].tail(1)
            if on:
                b = band.iloc[0]
                st.markdown(f"""<div style="background:#257de0;color:white;border-radius:10px;padding:14px 18px;margin:6px 0">
                    <div style="font-size:24px;font-weight:700">🔥 한파 기획전 발동</div>
                    <div style="font-size:15px">과거 평년보다 {int(b.x)}도 이상 추운 주에 추위 반응형 검색은 평년 수준 주의
                    <b>{b.ratio:.2f}배</b> (10시즌 {int(b.weeks)}주{', 표본이 적어 참고만' if b.x >= 5 else ''})</div></div>""",
                            unsafe_allow_html=True)
            else:
                st.markdown("""<div style="background:rgba(128,128,128,0.15);border-radius:10px;padding:14px 18px;margin:6px 0">
                    <div style="font-size:24px;font-weight:700">기획전 없음</div>
                    <div style="font-size:15px">추위 반응형은 평소대로, 유행 상승형 노출은 유지</div></div>""",
                            unsafe_allow_html=True)
            a = items[items["g"] == "A"].sort_values("한파효과_배")
            fig = go.Figure(go.Bar(x=a["한파효과_배"] - 1, base=1, y=a["item"], orientation="h",
                                   marker_color=COLOR["A"] if on else "#9c9c9c",
                                   text=a["한파효과_배"].map(lambda v: f"{v:.2f}배"), textposition="outside"))
            fig.add_vline(x=1, line_dash="dash", line_color="rgba(128,128,128,0.7)")
            style(fig, 320)
            fig.update_layout(title=dict(text="앞세울 품목 (한파 주 검색, 평년 수준 주 대비)", font=dict(size=14)),
                              xaxis_range=[0.95, a["한파효과_배"].max() + 0.3])
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)
            st.caption("기준 3도: 1도 1.26배·6.9번 / 2도 1.37배·4.5번 / **3도 1.44배·2.6번** / 4도 1.46배·1.5번 (시즌당)")

    with c7:
        with st.container(border=True):
            st.markdown("#### 기획전 캘린더")
            st.caption("점 = 검색 시작 주(최근 4시즌 중앙값) · 선 = 준비 기간(2주 전, 가정) · 사이드바에서 고른 품목은 크게 표시")
            cal = items.copy()
            cal["start"] = pd.to_datetime("2027-" + cal["시작주"])
            cal["prep"] = cal["start"] - pd.Timedelta(days=14)
            cal = cal.sort_values(["start", "item"], ascending=[False, False])
            fig = go.Figure()
            for m_, lab in [("2027-09-01", "9월"), ("2027-10-01", "10월"), ("2027-11-01", "11월")]:
                fig.add_vline(x=m_, line_color="rgba(128,128,128,0.25)")
            for _, r in cal.iterrows():
                sc = SOURCING_COLOR[r["소싱"]]
                hi = r["item"] == item
                fig.add_trace(go.Scatter(x=[r["prep"], r["start"]], y=[r["item"]] * 2, mode="lines",
                                         line=dict(color=sc, width=8 if hi else 5), opacity=0.9 if hi else 0.4,
                                         showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=[r["start"]], y=[r["item"]], mode="markers+text",
                                         marker=dict(size=15 if hi else 10, color=sc,
                                                     line=dict(width=3 if hi else 0, color="white")),
                                         text=[f"  {r['소싱']}"], textposition="middle right",
                                         textfont=dict(size=11, color=sc), showlegend=False,
                                         hovertemplate=f"<b>{r['item']}</b><br>준비 {r['prep']:%m-%d} → 시작 {r['start']:%m-%d}"
                                                       f"<br>{r['소싱']}<extra></extra>"))
            fig.update_xaxes(tickformat="%m월", dtick="M1", range=["2027-08-10", "2027-11-30"])
            style(fig, 640)
            fig.update_yaxes(showgrid=False)
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

# ================================================================ ③ 전체 표
with tab3:
    by = st.multiselect("소싱 방향", list(SOURCING_COLOR), default=list(SOURCING_COLOR))
    show = items[items["소싱"].isin(by)][["item", "소싱", "분류", "기온민감도_pct", "패딩대비_2025",
                                          "패딩대비_2026", "시작주", "한파효과_배", "젊은층_배", "비고"]].copy()
    show[["패딩대비_2025", "패딩대비_2026"]] = show[["패딩대비_2025", "패딩대비_2026"]].round(0) + 0
    fmt = {"기온민감도_pct": "{:+.1f}", "패딩대비_2025": "{:+.0f}", "패딩대비_2026": "{:+.0f}",
           "한파효과_배": "{:.2f}", "젊은층_배": "{:.2f}"}
    styled = (show.style
              .apply(lambda col: [f"color:{SOURCING_COLOR.get(v, '')};font-weight:600" for v in col], subset=["소싱"])
              .format(fmt, na_rep="–"))
    st.dataframe(
        styled, hide_index=True, width="stretch",
        row_height=36, height=36 * (len(show) + 1) + 3,
        column_config={
            "item": st.column_config.TextColumn("품목", width="small"),
            "소싱": st.column_config.TextColumn("소싱 방향", width="small"),
            "분류": st.column_config.TextColumn("분류", width="small"),
            "기온민감도_pct": st.column_config.TextColumn("기온 민감도 (%)", width="small"),
            "패딩대비_2025": st.column_config.TextColumn("패딩 대비 25/26 (%)", width="small"),
            "패딩대비_2026": st.column_config.TextColumn("패딩 대비 26/27 (%)", width="small"),
            "시작주": st.column_config.TextColumn("시작 주", width="small"),
            "한파효과_배": st.column_config.TextColumn("한파 효과 (배)", width="small"),
            "젊은층_배": st.column_config.TextColumn("10~20대 배수", width="small"),
            "비고": st.column_config.TextColumn("비고", width="small"),
        })
    st.caption("빈칸(–): 한파 효과는 추위 반응형만 계산, 10~20대 배수는 쇼핑인사이트 연령 데이터가 부족한 품목")

st.caption("자료: 네이버 데이터랩 검색어 트렌드·쇼핑인사이트(여성), 기상청 서울(108) 기온·평년값(1991~2020). "
           "한계: 검색은 판매가 아니고, 네이버 검색자는 실제 구매 고객과 다를 수 있음. 기온은 서울 기준.")
