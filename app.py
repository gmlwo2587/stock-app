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

import streamlit as st
import pandas as pd
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt
from PIL import Image
from google import genai

# 1. 제미나이 API 키 설정
API_KEY = "AQ.Ab8RN6K-H5QtYUZjmhQYMix1By598gclgzdeZVO8-bRQ_vxeug"

st.set_page_config(page_title="AI 단기 스윙 주식 분석기", layout="wide")
st.title("📈 2~3주 단기 스윙 AI 주식 분석기")
st.write("티커를 입력하면 볼린저 밴드, RSI, 5년 EPS 추이, 실적발표일, VIX를 계산해 명확한 매매 타점과 손익비를 제시합니다.")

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


if run_btn:
    ticker = ticker_input.strip().upper()
    with st.spinner(f"[{ticker}] 주가 차트, 5년 EPS 추이, 실적발표일, 시장 심리를 분석 중입니다..."):
        stock = yf.Ticker(ticker)
        df = stock.history(period="6mo")

        if df.empty:
            st.error(f"'{ticker}' 데이터를 찾을 수 없습니다. 티커를 확인해 주세요.")
        else:
            # 볼린저 밴드 및 14일 RSI 계산
            df['MA20'] = df['Close'].rolling(window=20).mean()
            df['Std'] = df['Close'].rolling(window=20).std()
            df['Upper'] = df['MA20'] + (df['Std'] * 2)
            df['Lower'] = df['MA20'] - (df['Std'] * 2)

            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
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

            # 공포지수(VIX) 수집
            try:
                vix_df = yf.Ticker("^VIX").history(period="5d")
                current_vix = float(vix_df['Close'].iloc[-1])
                if current_vix < 15:
                    market_mood = f"{current_vix:.2f} (낙관/탐욕)"
                elif current_vix < 22:
                    market_mood = f"{current_vix:.2f} (중립/평온)"
                else:
                    market_mood = f"{current_vix:.2f} (공포/주의)"
            except Exception:
                market_mood = "확인 불가"

            # 상단 핵심 지표 요약 표시
            m1, m2, m3 = st.columns(3)
            m1.metric("현재 주가", f"${current_price:.2f}")
            m2.metric("밴드 내 위치(%B)", f"{band_pos:.1f}%")
            m3.metric("14일 RSI", f"{current_rsi:.1f}")

            m4, m5, m6 = st.columns(3)
            m4.metric("예상 EPS (Forward)", f"{forward_eps}")
            m5.metric("시장 공포지수(VIX)", market_mood)
            m6.metric("📅 다음 실적발표일", earnings_date_str, delta=earnings_dday, delta_color="off")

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

            # AI 스윙 분석 요청 (단정적이고 수치 중심적인 지시 프롬프트)
            client = genai.Client(api_key=API_KEY)
            chart_image = Image.open(chart_filename)

            prompt = f"""
너는 2~3주 단기 스윙 트레이딩 전문 퀀트 트레이더다.
나와 지인들만 보는 실전 매매 기준표이므로 애매모호한 표현을 완전히 배제하고 확실한 숫자와 단정적인 행동 지침만 제시해라.

[절대 규칙 - 어길 시 실격]
1. "~할 수 있습니다", "~로 보입니다", "상황에 따라 다릅니다", "신중한 접근이 필요합니다", "개인 판단에 맡깁니다" 같은 회피성·추측성 문장을 절대 쓰지 마라. 모든 문장은 "~이다", "~한다", "~에서 매수하고 ~에서 손절한다"로 단정 지어 끝내라.
2. 가격을 두루뭉술한 범위로 뭉개지 말고 정확한 단일 달러 가격($000.00)으로 지정해라.
3. 진입가 대비 1차·2차 목표가 수익률(+%)과 손절가 손실률(-%), 손익비(Risk:Reward = 1 : X.X)를 반드시 계산해서 적어라.

[분석 대상 데이터: {ticker}]
- 현재 주가: ${current_price:.2f} (최근 5거래일 종가: {recent_trend_str})
- 볼린저 밴드: 상단 ${upper_band:.2f} / 중심선(20일선) ${ma20_line:.2f} / 하단 ${lower_band:.2f}
- 밴드 내 위치(%B): {band_pos:.1f}% / 14일 RSI: {current_rsi:.1f}
- 연간 EPS 추이(과거 -> 향후 예상): {eps_trend_summary}
- 최근 12개월 EPS: {trailing_eps} / 향후 예상 EPS: {forward_eps} / 월가 평균 목표주가: ${target_mean}
- 다음 실적발표 예정일: {earnings_date_str} ({earnings_dday})
- 시장 공포지수(VIX): {market_mood}

아래 양식 그대로 군더더기 없이 작성해라:

### 🎯 최종 행동 지침: [즉시 시장가 진입 / 지정가 눌림목 대기 / 진입 금지(회피)] 중 택1
* **핵심 근거 3줄 요약:** (차트 위치, RSI, EPS 성장성을 숫자로 3줄 단정 요약)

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
            st.subheader(f"🤖 {ticker} 2~3주 스윙 확정 전략표")
            if report_text:
                st.markdown(report_text)
            else:
                st.warning("AI 서버 일시 지연으로 퀀트 확정 수치 엔진 결과를 출력합니다.")
                if band_pos <= 25 and current_rsi <= 35:
                    action_call = "지정가 눌림목 대기 (과매도 반등 노림)"
                    entry_p = round(min(current_price, lower_band * 1.01), 2)
                elif band_pos <= 60 and current_price >= ma20_line:
                    action_call = "즉시 시장가 진입 (20일선 지지 상승 추세)"
                    entry_p = round(current_price, 2)
                else:
                    action_call = "진입 금지(회피) (단기 과열 또는 하락 추세 구간)"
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
* **실적발표 일정:** {earnings_date_str} ({earnings_dday}) — 발표 직전 변동성 회피를 위해 발표일 전날 장 마감 전 청산한다.
""")
