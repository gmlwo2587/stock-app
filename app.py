import os
import sys
import time
import subprocess
from datetime import datetime, timezone

# PC에서 F5 키를 눌렀을 때 자동으로 웹 브라우저를 띄워주는 설정
try:
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is None:
        cred_dir = os.path.expanduser("~/.streamlit")
        os.makedirs(cred_dir, exist_ok=True)
        cred_file = os.path.join(cred_dir, "credentials.toml")
        if not os.path.exists(cred_file):
            with open(cred_file, "w", encoding="utf-8") as f:
                f.write('[general]\nemail = ""\n')
        subprocess.run([sys.executable, "-m", "streamlit", "run", __file__])
        sys.exit()
except ImportError:
    pass

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt
from PIL import Image
from google import genai
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# 1. 제미나이 API 키 설정
API_KEY = "AQ.Ab8RN6K-H5QtYUZjmhQYMix1By598gclgzdeZVO8-bRQ_vxeug"

st.set_page_config(page_title="AI 단기 스윙 주식 분석기", layout="wide")
st.title("📈 2~3주 단기 스윙 AI 주식 분석기 (ML 승률 + 제미나이 결합)")
st.write("과거 5년 차트 패턴을 머신러닝으로 실시간 학습해 승률을 계산하고, 실적(EPS)·발표일·VIX를 결합해 확정 타점을 제시합니다.")

col_input, col_btn = st.columns([3, 1])
with col_input:
    ticker_input = st.text_input("분석할 미국 주식 티커 입력 (예: MU, NVDA, ASML, AMD)", value="NVDA")
with col_btn:
    st.write("")
    st.write("")
    run_btn = st.button("🚀 AI 스윙 분석 시작", use_container_width=True)


def get_earnings_date_info(stock_obj, info_dict):
    """다음 실적발표 예정일 및 D-Day 계산"""
    now_date = datetime.now().date()
    candidate_dates = []

    try:
        cal = stock_obj.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            raw_dates = cal["Earnings Date"]
            if not isinstance(raw_dates, list):
                raw_dates = [raw_dates]
            for d in raw_dates:
                if hasattr(d, "date"):
                    candidate_dates.append(d.date())
                elif isinstance(d, datetime):
                    candidate_dates.append(d.date())
                else:
                    candidate_dates.append(pd.to_datetime(d).date())
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            for val in cal.loc["Earnings Date"].values:
                if pd.notna(val):
                    candidate_dates.append(pd.to_datetime(val).date())
    except Exception:
        pass

    if not candidate_dates:
        for key in ["earningsTimestamp", "earningsTimestampStart"]:
            ts = info_dict.get(key)
            if ts:
                try:
                    dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).date()
                    candidate_dates.append(dt)
                except Exception:
                    pass

    if not candidate_dates:
        return "일정 미정", "확인 불가"

    future_dates = sorted([d for d in candidate_dates if d >= now_date])
    target_date = future_dates[0] if future_dates else sorted(candidate_dates)[-1]
    diff_days = (target_date - now_date).days

    if diff_days > 0:
        return target_date.strftime("%Y-%m-%d"), f"D-{diff_days}"
    elif diff_days == 0:
        return target_date.strftime("%Y-%m-%d"), "오늘 발표"
    else:
        return target_date.strftime("%Y-%m-%d"), f"{abs(diff_days)}일 전 발표"


def build_eps_chart(stock_obj, info_dict, ticker_symbol):
    """과거 5년 실제 EPS + 향후 예상 EPS 그래프 생성"""
    hist_labels = []
    hist_values = []

    try:
        inc = stock_obj.income_stmt
        if inc is not None and not inc.empty:
            eps_row = None
            for row_name in ["Diluted EPS", "Basic EPS"]:
                if row_name in inc.index:
                    eps_row = inc.loc[row_name].dropna()
                    break
            if eps_row is not None and not eps_row.empty:
                eps_row = eps_row.sort_index().tail(5)
                for dt_idx, val in eps_row.items():
                    yr_str = str(pd.to_datetime(dt_idx).year)
                    hist_labels.append(yr_str)
                    hist_values.append(float(val))
    except Exception:
        pass

    if not hist_values:
        t_eps = info_dict.get("trailingEps")
        if isinstance(t_eps, (int, float)):
            hist_labels.append(f"{datetime.now().year - 1}(TTM)")
            hist_values.append(float(t_eps))

    est_labels = []
    est_values = []
    base_year = int(hist_labels[-1][:4]) if hist_labels and hist_labels[-1][:4].isdigit() else datetime.now().year

    try:
        est_df = stock_obj.earnings_estimate
        if est_df is not None and not est_df.empty:
            if "0y" in est_df.index and "avg" in est_df.columns and pd.notna(est_df.loc["0y", "avg"]):
                est_labels.append(f"{base_year + 1}(Est)")
                est_values.append(float(est_df.loc["0y", "avg"]))
            if "+1y" in est_df.index and "avg" in est_df.columns and pd.notna(est_df.loc["+1y", "avg"]):
                est_labels.append(f"{base_year + 2}(Est)")
                est_values.append(float(est_df.loc["+1y", "avg"]))
    except Exception:
        pass

    if not est_values:
        cur_yr_eps = info_dict.get("epsCurrentYear")
        fwd_eps = info_dict.get("forwardEps") or info_dict.get("epsForward")
        if isinstance(cur_yr_eps, (int, float)):
            est_labels.append(f"{base_year + 1}(Est)")
            est_values.append(float(cur_yr_eps))
        if isinstance(fwd_eps, (int, float)):
            next_lbl = f"{base_year + 2}(Est)" if est_labels else f"{base_year + 1}(Est)"
            est_labels.append(next_lbl)
            est_values.append(float(fwd_eps))

    all_labels = hist_labels + est_labels
    all_values = hist_values + est_values

    if not all_values:
        return None, "EPS 데이터 없음"

    eps_filename = f"{ticker_symbol}_eps_chart.png"
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)

    x_hist = list(range(len(hist_values)))
    x_est = list(range(len(hist_values), len(all_values)))

    if hist_values:
        ax.bar(x_hist, hist_values, width=0.52, color="#2563EB", label="Actual EPS (Past)")
    if est_values:
        ax.bar(x_est, est_values, width=0.52, color="#F59E0B", edgecolor="#B45309",
               hatch="//", label="Expected EPS (Est.)")

    ax.plot(range(len(all_values)), all_values, color="#1E293B", marker="o", linewidth=1.6, markersize=5)

    if min(all_values) < 0:
        ax.axhline(0, color="#DC2626", linestyle="--", linewidth=1)

    y_span = max(all_values) - min(all_values) if max(all_values) != min(all_values) else abs(max(all_values)) or 1.0
    offset = y_span * 0.04
    for idx, val in enumerate(all_values):
        va = "bottom" if val >= 0 else "top"
        y_pos = val + offset if val >= 0 else val - offset
        ax.text(idx, y_pos, f"${val:.2f}", ha="center", va=va, fontsize=9, fontweight="bold", color="#111827")

    ax.set_xticks(range(len(all_labels)))
    ax.set_xticklabels(all_labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("EPS ($)", fontsize=10, fontweight="bold")
    ax.set_title(f"{ticker_symbol} 5-Year Historical & Forward EPS Trend", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.margins(y=0.18)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(eps_filename)
    plt.close(fig)

    summary_parts = [f"{lbl}: ${val:.2f}" for lbl, val in zip(all_labels, all_values)]
    return eps_filename, " -> ".join(summary_parts)


def run_ml_swing_model(df_5y, vix_5y=None):
    """
    과거 5년 차트·지표·VIX 패턴을 실시간 머신러닝(RandomForest)으로 학습해
    향후 15거래일(3주) 스윙 승률(+5% 익절 우선 도달 확률) 및 유사 패턴 10회 성적 계산
    """
    data = df_5y.copy()
    data.index = pd.to_datetime(data.index).tz_localize(None).normalize()

    # 1. 기술적 패턴 피처 생성
    data["MA20"] = data["Close"].rolling(20).mean()
    data["MA60"] = data["Close"].rolling(60).mean()
    data["Std20"] = data["Close"].rolling(20).std()
    data["Upper"] = data["MA20"] + (data["Std20"] * 2)
    data["Lower"] = data["MA20"] - (data["Std20"] * 2)

    band_range = (data["Upper"] - data["Lower"]).replace(0, np.nan)
    data["Band_Pos"] = (data["Close"] - data["Lower"]) / band_range * 100
    data["Band_Width"] = band_range / data["MA20"].replace(0, np.nan) * 100

    delta = data["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    data["MA20_Disp"] = (data["Close"] / data["MA20"] - 1) * 100
    data["MA60_Disp"] = (data["Close"] / data["MA60"] - 1) * 100

    vol_ma20 = data["Volume"].rolling(20).mean().replace(0, np.nan)
    data["Vol_Ratio"] = data["Volume"] / vol_ma20
    data["Ret_5d"] = data["Close"].pct_change(5) * 100
    data["Ret_10d"] = data["Close"].pct_change(10) * 100

    feature_cols = [
        "Band_Pos", "Band_Width", "RSI",
        "MA20_Disp", "MA60_Disp", "Vol_Ratio",
        "Ret_5d", "Ret_10d"
    ]
    feature_kr_map = {
        "Band_Pos": "볼린저밴드 위치(%B)",
        "Band_Width": "변동성(밴드폭)",
        "RSI": "14일 RSI",
        "MA20_Disp": "20일선 이격도",
        "MA60_Disp": "60일선 이격도",
        "Vol_Ratio": "거래량 급증 비율",
        "Ret_5d": "최근 5일 등락률",
        "Ret_10d": "최근 10일 등락률",
        "VIX": "시장 공포지수(VIX)"
    }

    # VIX 과거 5년 데이터 병합
    if vix_5y is not None and not vix_5y.empty:
        vix_series = vix_5y["Close"].copy()
        vix_series.index = pd.to_datetime(vix_series.index).tz_localize(None).normalize()
        vix_series = vix_series[~vix_series.index.duplicated(keep="last")]
        data["VIX"] = vix_series.reindex(data.index).ffill().bfill()
        if data["VIX"].notna().sum() > 100:
            feature_cols.append("VIX")

    # 2. 트리플 배리어 스윙 정답지 생성 (15거래일 내 +5% 익절 우선 vs -5% 손절 우선)
    horizon = 15
    closes = data["Close"].values
    highs = data["High"].values
    lows = data["Low"].values
    n = len(data)

    targets = np.full(n, np.nan)
    future_rets = np.full(n, np.nan)

    for i in range(n - horizon):
        entry = closes[i]
        tp_price = entry * 1.05
        sl_price = entry * 0.95
        win_flag = None

        for j in range(i + 1, i + horizon + 1):
            if lows[j] <= sl_price:
                win_flag = 0
                break
            if highs[j] >= tp_price:
                win_flag = 1
                break

        if win_flag is None:
            win_flag = 1 if closes[i + horizon] > entry else 0

        targets[i] = win_flag
        future_rets[i] = (closes[i + horizon] / entry - 1) * 100

    data["Target"] = targets
    data["Future_Ret15"] = future_rets

    # 오늘(최신) 데이터 추출
    latest_row = data[feature_cols].dropna().tail(1)
    train_df = data.dropna(subset=feature_cols + ["Target"]).copy()

    if latest_row.empty or len(train_df) < 120 or train_df["Target"].nunique() < 2:
        return None

    X_all = train_df[feature_cols].values
    y_all = train_df["Target"].astype(int).values
    X_latest = latest_row.values

    # 3. 시계열 검증 정확도 계산 (앞 80% 학습 -> 최근 20% 검증)
    split_idx = int(len(X_all) * 0.8)
    val_model = RandomForestClassifier(
        n_estimators=150, max_depth=5, min_samples_leaf=10, random_state=42
    )
    val_model.fit(X_all[:split_idx], y_all[:split_idx])
    val_acc = val_model.score(X_all[split_idx:], y_all[split_idx:]) * 100

    # 4. 전체 5년 최신 데이터로 최종 재학습 후 오늘 패턴 승률 예측
    final_model = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=10, random_state=42
    )
    final_model.fit(X_all, y_all)
    win_prob = float(final_model.predict_proba(X_latest)[0][1]) * 100

    # 핵심 영향 지표 Top 3 추출
    importances = final_model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:3]
    top_factors = [
        f"{feature_kr_map.get(feature_cols[idx], feature_cols[idx])}({importances[idx]*100:.0f}%)"
        for idx in top_idx
    ]

    # 5. 과거 가장 유사했던 차트 패턴 10회 매칭 (최소 15거래일 간격 유지)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)
    latest_scaled = scaler.transform(X_latest)
    distances = np.linalg.norm(X_scaled - latest_scaled, axis=1)
    sorted_indices = np.argsort(distances)

    selected_positions = []
    for pos in sorted_indices:
        if all(abs(pos - prev_pos) >= 15 for prev_pos in selected_positions):
            selected_positions.append(pos)
            if len(selected_positions) == 10:
                break

    sim_df = train_df.iloc[selected_positions]
    sim_wins = int(sim_df["Target"].sum())
    sim_total = len(sim_df)
    sim_win_rate = (sim_wins / sim_total) * 100 if sim_total > 0 else 0.0
    sim_avg_ret = float(sim_df["Future_Ret15"].mean()) if sim_total > 0 else 0.0

    # 유사 패턴 상세 표 생성
    sim_records = []
    for dt_idx, row in sim_df.iterrows():
        sim_records.append({
            "과거 날짜": dt_idx.strftime("%Y-%m-%d"),
            "당시 주가": f"${row['Close']:.2f}",
            "밴드(%B)": f"{row['Band_Pos']:.1f}%",
            "RSI": f"{row['RSI']:.1f}",
            "3주 후 수익률": f"{row['Future_Ret15']:+.1f}%",
            "스윙 결과": "✅ 성공(+5% 우선)" if row["Target"] == 1 else "❌ 실패"
        })

    return {
        "win_prob": win_prob,
        "val_acc": val_acc,
        "train_samples": len(train_df),
        "sim_wins": sim_wins,
        "sim_total": sim_total,
        "sim_win_rate": sim_win_rate,
        "sim_avg_ret": sim_avg_ret,
        "top_factors": ", ".join(top_factors),
        "sim_table": pd.DataFrame(sim_records)
    }


if run_btn:
    ticker = ticker_input.strip().upper()
    with st.spinner(f"[{ticker}] 과거 5년 패턴 머신러닝 학습 + EPS·실적발표일·VIX 종합 분석 중..."):
        stock = yf.Ticker(ticker)
        df_5y = stock.history(period="5y")

        if df_5y.empty or len(df_5y) < 30:
            st.error(f"'{ticker}' 데이터를 찾을 수 없거나 상장 기간이 너무 짧습니다. 티커를 확인해 주세요.")
        else:
            # 차트용 최근 6개월(약 126거래일) 데이터 분리
            df = df_5y.tail(126).copy()

            # 볼린저 밴드 및 14일 RSI 계산
            df['MA20'] = df['Close'].rolling(window=20).mean()
            df['Std'] = df['Close'].rolling(window=20).std()
            df['Upper'] = df['MA20'] + (df['Std'] * 2)
            df['Lower'] = df['MA20'] - (df['Std'] * 2)

            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss.replace(0, np.nan)
            df['RSI'] = 100 - (100 / (1 + rs))

            current_price = float(df['Close'].iloc[-1])
            upper_band = float(df['Upper'].iloc[-1])
            ma20_line = float(df['MA20'].iloc[-1])
            lower_band = float(df['Lower'].iloc[-1])
            current_rsi = float(df['RSI'].iloc[-1])
            band_pos = ((current_price - lower_band) / (upper_band - lower_band)) * 100

            recent_closes = [f"${float(p):.2f}" for p in df['Close'].tail(5)]
            recent_trend_str = " -> ".join(recent_closes)

            # 실적(EPS), 목표주가, 실적발표일 수집
            info = stock.info
            trailing_eps = info.get('trailingEps', '정보 없음')
            forward_eps = info.get('forwardEps', '정보 없음')
            target_mean = info.get('targetMeanPrice', '정보 없음')
            earnings_date_str, earnings_dday = get_earnings_date_info(stock, info)

            # 공포지수(VIX) 5년치 수집 (머신러닝 학습 + 현재 심리 표시 동시 활용)
            vix_5y = None
            try:
                vix_5y = yf.Ticker("^VIX").history(period="5y")
                current_vix = float(vix_5y['Close'].iloc[-1])
                if current_vix < 15:
                    market_mood = f"{current_vix:.2f} (낙관/탐욕)"
                elif current_vix < 22:
                    market_mood = f"{current_vix:.2f} (중립/평온)"
                else:
                    market_mood = f"{current_vix:.2f} (공포/주의)"
            except Exception:
                market_mood = "확인 불가"

            # 머신러닝 5년 패턴 실시간 학습 실행
            ml_res = run_ml_swing_model(df_5y, vix_5y)

            # 상단 핵심 지표 요약 카드
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("현재 주가", f"${current_price:.2f}")
            m2.metric("밴드 내 위치(%B)", f"{band_pos:.1f}%")
            m3.metric("14일 RSI", f"{current_rsi:.1f}")
            if ml_res:
                ml_tag = "강력 우위" if ml_res["win_prob"] >= 60 else ("중립 구간" if ml_res["win_prob"] >= 45 else "승률 열위")
                m4.metric("🧠 ML 3주 스윙 승률", f"{ml_res['win_prob']:.1f}%", delta=ml_tag, delta_color="off")
            else:
                m4.metric("🧠 ML 3주 스윙 승률", "데이터 부족")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("예상 EPS (Forward)", f"{forward_eps}")
            m6.metric("시장 공포지수(VIX)", market_mood)
            m7.metric("📅 다음 실적발표일", earnings_date_str, delta=earnings_dday, delta_color="off")
            if ml_res:
                m8.metric(
                    "📊 과거 유사패턴 10회",
                    f"{ml_res['sim_wins']}승 {ml_res['sim_total'] - ml_res['sim_wins']}패 ({ml_res['sim_win_rate']:.0f}%)",
                    delta=f"평균 {ml_res['sim_avg_ret']:+.1f}%",
                    delta_color="off"
                )
            else:
                m8.metric("📊 과거 유사패턴", "계산 불가")

            # 볼린저 밴드 차트 생성
            chart_filename = f"{ticker}_chart.png"
            apds = [
                mpf.make_addplot(df['Upper'], color='red', linestyle='--'),
                mpf.make_addplot(df['MA20'], color='blue'),
                mpf.make_addplot(df['Lower'], color='green', linestyle='--')
            ]
            mpf.plot(df, type='candle', volume=True, style='yahoo',
                     addplot=apds, title=f"{ticker} 6-Month Bollinger Bands",
                     savefig=chart_filename)

            # 5년 EPS 및 향후 예상 EPS 그래프 생성
            eps_chart_filename, eps_trend_summary = build_eps_chart(stock, info, ticker)

            # 2개 차트 배치
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.subheader(f"📊 {ticker} 볼린저 밴드 일봉 차트")
                st.image(chart_filename, use_container_width=True)
                st.caption(f"상단(빨강): ${upper_band:.2f} | 20일 중심선(파랑): ${ma20_line:.2f} | 하단(초록): ${lower_band:.2f}")

            with chart_col2:
                st.subheader(f"📈 {ticker} 5년 EPS 추이 및 예상 EPS")
                if eps_chart_filename:
                    st.image(eps_chart_filename, use_container_width=True)
                    st.caption(f"추이: {eps_trend_summary} | 📅 실적발표 예정일: {earnings_date_str} ({earnings_dday})")
                else:
                    st.info("해당 종목의 과거 5년 EPS 상세 데이터를 불러올 수 없습니다.")

            # 머신러닝 과거 유사 패턴 검증 결과 표시
            if ml_res:
                with st.expander(f"🧠 머신러닝 5년 학습 상세 결과 보기 (학습 표본 {ml_res['train_samples']}일 / 최근 검증 정확도 {ml_res['val_acc']:.1f}%)", expanded=True):
                    st.write(
                        f"**핵심 판단 기준 Top 3:** {ml_res['top_factors']}  |  "
                        f"**ML 예상 스윙 승률:** **{ml_res['win_prob']:.1f}%**  |  "
                        f"**유사 차트 10회 평균 3주 수익률:** **{ml_res['sim_avg_ret']:+.1f}%**"
                    )
                    st.dataframe(ml_res["sim_table"], use_container_width=True, hide_index=True)

                ml_prompt_block = f"""
[4. 머신러닝 5년 차트 패턴 실시간 학습 결과 (가장 중요한 확률 지표)]
- 과거 {ml_res['train_samples']}거래일 패턴 학습 기반 3주 스윙(+5% 익절 vs -5% 손절) 예상 승률: {ml_res['win_prob']:.1f}%
- 최근 장세 백테스트 검증 정확도: {ml_res['val_acc']:.1f}%
- 과거 가장 유사했던 차트 패턴 {ml_res['sim_total']}회 실제 성적: {ml_res['sim_wins']}승 {ml_res['sim_total'] - ml_res['sim_wins']}패 (승률 {ml_res['sim_win_rate']:.1f}%, 3주 평균 수익률 {ml_res['sim_avg_ret']:+.1f}%)
- 이 종목의 승패를 가르는 핵심 변수 Top 3: {ml_res['top_factors']}
"""
            else:
                ml_prompt_block = "\n[4. 머신러닝 학습 결과]\n- 상장 기간 부족으로 머신러닝 패턴 통계 미산출 (기술적 지표 및 실적 중심으로 판단할 것)\n"

            # AI 스윙 분석 요청 (머신러닝 승률 + 제미나이 펀더멘털/이벤트 결합)
            client = genai.Client(api_key=API_KEY)
            chart_image = Image.open(chart_filename)

            prompt = f"""
너는 머신러닝 퀀트 확률 모델과 펀더멘털·시장심리를 결합해 2~3주 단기 스윙을 결정하는 실전 트레이더다.
나와 지인들만 보는 실전 매매 기준표이므로 애매모호한 표현을 완전히 배제하고 확실한 숫자와 단정적인 행동 지침만 제시해라.

[절대 규칙 - 어길 시 실격]
1. "~할 수 있습니다", "~로 보입니다", "상황에 따라 다릅니다", "신중한 접근이 필요합니다", "개인 판단에 맡깁니다" 같은 회피성·추측성 문장을 절대 쓰지 마라. 모든 문장은 "~이다", "~한다", "~에서 매수하고 ~에서 손절한다"로 단정 지어 끝내라.
2. 머신러닝 예상 승률과 과거 유사 패턴 10회 성적을 반드시 최종 결론의 핵심 근거로 반영해라. 승률이 50% 미만이거나 유사 패턴 평균 수익률이 마이너스이면 절대 '즉시 시장가 진입'을 주지 말고 '지정가 눌림목 대기' 또는 '진입 금지(회피)'로 잘라 말해라.
3. 가격을 두루뭉술한 범위로 뭉개지 말고 정확한 단일 달러 가격($000.00)으로 지정해라.
4. 진입가 대비 1차·2차 목표가 수익률(+%)과 손절가 손실률(-%), 손익비(Risk:Reward = 1 : X.X)를 반드시 계산해서 적어라.

[분석 대상 데이터: {ticker}]
[1. 기술적 지표 및 최근 추세]
- 현재 주가: ${current_price:.2f} (최근 5거래일 종가: {recent_trend_str})
- 볼린저 밴드: 상단 ${upper_band:.2f} / 중심선(20일선) ${ma20_line:.2f} / 하단 ${lower_band:.2f}
- 밴드 내 위치(%B): {band_pos:.1f}% / 14일 RSI: {current_rsi:.1f}

[2. 5년 실적(EPS) 추이, 향후 예상치 및 실적발표 일정]
- 연간 EPS 추이(과거 -> 향후 예상): {eps_trend_summary}
- 최근 12개월 EPS: {trailing_eps} / 향후 예상 EPS: {forward_eps} / 월가 평균 목표주가: ${target_mean}
- 다음 실적발표 예정일: {earnings_date_str} ({earnings_dday})

[3. 시장 공포·탐욕 심리]
- 현재 시장 상태(VIX): {market_mood}
{ml_prompt_block}

아래 양식 그대로 군더더기 없이 작성해라:

### 🎯 최종 행동 지침: [즉시 시장가 진입 / 지정가 눌림목 대기 / 진입 금지(회피)] 중 택1
* **머신러닝 확률 + 실적/VIX 종합 판정 (3줄 요약):**
  1. (머신러닝 승률 및 과거 유사 패턴 10회 성적 해석)
  2. (차트 위치, RSI, VIX 결합 해석)
  3. (5년 EPS 추세 및 향후 예상 EPS 방향성 판정)

### 💰 2~3주 스윙 확정 타점표
* **진입가:** $000.00 (현재가 대비 괴리율 0.0%)
* **1차 목표가 (50% 익절):** $000.00 (진입가 대비 +0.0%)
* **2차 목표가 (전량 익절):** $000.00 (진입가 대비 +0.0%)
* **절대 손절가:** $000.00 (진입가 대비 -0.0% / 종가 기준 이탈 시 즉시 손절)
* **손익비:** 1 : 0.0 (2차 목표가 기준)

### ⚠️ 무효화 조건 및 실적발표({earnings_date_str}, {earnings_dday}) 대응
* **전략 폐기 조건:** 진입 전이라도 주가가 $000.00을 먼저 깨거나 돌파하면 이 시나리오는 즉시 폐기한다.
* **실적발표 대응:** ({earnings_dday} 기준 2~3주 보유 기간 내 실적발표 포함 여부를 따져 '발표 전날 전량 청산한다' 또는 '발표일 전까지 스윙 보유한다' 중 하나로 명확히 지시)
"""

            candidate_models = [
                "gemini-4-hydrogen",
                "gemini-4-argon",
                "gemini-4-carbon",
                "gemini-3.1-flash-lite",
                "gemini-omni-flash-preview",
                "gemini-3.8-flash",
                "gemini-2.5-flash"
            ]

            report_text = None
            last_error = ""

            for round_num in range(2):
                for model_name in candidate_models:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt
                        )
                        if response and response.text:
                            report_text = response.text
                            break
                    except Exception as e:
                        last_error = str(e)
                        try:
                            response = client.models.generate_content(
                                model=model_name,
                                contents=[chart_image, prompt]
                            )
                            if response and response.text:
                                report_text = response.text
                                break
                        except Exception as e2:
                            last_error = str(e2)
                            time.sleep(0.5)
                            continue
                if report_text:
                    break
                time.sleep(1)

            st.divider()
            st.subheader(f"🤖 {ticker} 2~3주 스윙 확정 전략표 (ML + AI 결합)")
            if report_text:
                st.markdown(report_text)
            else:
                st.warning("AI 서버 일시 지연으로 머신러닝 + 퀀트 확정 수치 엔진 결과를 출력합니다.")
                win_prob_val = ml_res["win_prob"] if ml_res else 50.0
                if win_prob_val >= 58 and band_pos <= 65:
                    action_call = f"즉시 시장가 진입 (ML 스윙 승률 {win_prob_val:.1f}% 우위 확인)"
                    entry_p = round(current_price, 2)
                elif win_prob_val >= 48 and band_pos <= 35:
                    action_call = f"지정가 눌림목 대기 (과매도 구간 / ML 승률 {win_prob_val:.1f}%)"
                    entry_p = round(min(current_price, lower_band * 1.01), 2)
                else:
                    action_call = f"진입 금지(회피) (ML 승률 {win_prob_val:.1f}% 열위 또는 단기 과열)"
                    entry_p = round((ma20_line + lower_band) / 2, 2)

                target_1 = round(max(ma20_line, entry_p * 1.06), 2)
                target_2 = round(max(upper_band * 0.98, entry_p * 1.12), 2)
                stop_p = round(min(lower_band * 0.97, entry_p * 0.94), 2)
                gain_pct = ((target_2 - entry_p) / entry_p) * 100
                loss_pct = ((entry_p - stop_p) / entry_p) * 100
                rr_ratio = round(gain_pct / loss_pct, 1) if loss_pct > 0 else 0

                st.markdown(f"""
### 🎯 최종 행동 지침: {action_call}
* **진입가:** ${entry_p:.2f}
* **1차 목표가 (50% 익절):** ${target_1:.2f} (+{((target_1 - entry_p) / entry_p) * 100:.1f}%)
* **2차 목표가 (전량 익절):** ${target_2:.2f} (+{gain_pct:.1f}%)
* **절대 손절가:** ${stop_p:.2f} (-{loss_pct:.1f}% / 종가 이탈 시 즉시 손절)
* **손익비:** 1 : {rr_ratio}
* **실적발표 일정:** {earnings_date_str} ({earnings_dday}) — 발표 전날 장 마감 전 전량 청산한다.
""")
