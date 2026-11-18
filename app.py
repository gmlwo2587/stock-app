import os
import sys
import time
import subprocess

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
import yfinance as yf
import mplfinance as mpf
from PIL import Image
from google import genai

# 1. 새로 발급받은 제미나이 API 키 적용 완료
API_KEY = "AQ.Ab8RN6K-H5QtYUZjmhQYMix1By598gclgzdeZVO8-bRQ_vxeug"

st.set_page_config(page_title="AI 단기 스윙 주식 분석기", layout="wide")
st.title("📈 2~3주 단기 스윙 AI 주식 분석기")
st.write("미국 주식 티커를 입력하면 볼린저 밴드 차트, RSI, 실적(EPS), 공포지수(VIX)를 종합해 매매 타점을 분석합니다.")

col_input, col_btn = st.columns([3, 1])
with col_input:
    ticker_input = st.text_input("분석할 미국 주식 티커 입력 (예: MU, NVDA, ASML, AMD)", value="NVDA")
with col_btn:
    st.write("")
    st.write("")
    run_btn = st.button("🚀 AI 스윙 분석 시작", use_container_width=True)

if run_btn:
    ticker = ticker_input.strip().upper()
    with st.spinner(f"[{ticker}] 차트, 실적(EPS), 시장 심리를 분석 중입니다..."):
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

            # 실적(EPS) 및 월가 목표주가 수집
            info = stock.info
            trailing_eps = info.get('trailingEps', '정보 없음')
            forward_eps = info.get('forwardEps', '정보 없음')
            target_mean = info.get('targetMeanPrice', '정보 없음')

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
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("현재 주가", f"${current_price:.2f}")
            m2.metric("밴드 내 위치(%B)", f"{band_pos:.1f}%")
            m3.metric("14일 RSI", f"{current_rsi:.1f}")
            m4.metric("예상 EPS (Forward)", f"{forward_eps}")
            m5.metric("시장 공포지수(VIX)", market_mood)

            # 볼린저 밴드 차트 이미지 생성
            chart_filename = f"{ticker}_chart.png"
            apds = [
                mpf.make_addplot(df['Upper'], color='red', linestyle='--'),
                mpf.make_addplot(df['MA20'], color='blue'),
                mpf.make_addplot(df['Lower'], color='green', linestyle='--')
            ]
            mpf.plot(df, type='candle', volume=True, style='yahoo',
                     addplot=apds, title=f"{ticker} 6-Month Bollinger Bands",
                     savefig=chart_filename)

            client = genai.Client(api_key=API_KEY)
            chart_image = Image.open(chart_filename)

            prompt = f"""
너는 2~3주 보유를 원칙으로 하는 주식 단기 스윙 트레이딩 전문가야.
{ticker}의 6개월 일봉 차트와 아래의 기술적·실적·시장 심리 지표를 종합해 매매 전략을 분석해 줘.

[1. 기술적 지표 및 최근 추세]
- 현재 주가: ${current_price:.2f} (최근 5거래일 종가 흐름: {recent_trend_str})
- 볼린저 밴드 상단: ${upper_band:.2f} / 중심선(20일선): ${ma20_line:.2f} / 하단: ${lower_band:.2f}
- 밴드 내 위치(%B): {band_pos:.1f}% (0%=하단, 50%=중심선, 100%=상단)
- 14일 RSI: {current_rsi:.1f}

[2. 실적(EPS) 및 펀더멘털]
- 최근 1년 EPS(Trailing): {trailing_eps} / 향후 예상 EPS(Forward): {forward_eps}
- 월가 애널리스트 평균 목표주가: ${target_mean}

[3. 시장 공포·탐욕 심리]
- 현재 시장 상태(VIX): {market_mood}

다음 항목을 포함해서 읽기 쉽게 리포트를 작성해 줘:
1. 차트 추세 및 볼린저 밴드·RSI 위치 평가
2. EPS 실적 성장성 및 시장 심리(VIX)를 결합한 리스크 진단
3. 현재 시점 매수 적합도 (적극 매수 / 분할 매수 / 관망 / 매도 중 택1 및 근거)
4. 2~3주 스윙 기준 구체적인 추천 매수가, 목표 익절가(1차/2차), 손절 라인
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
                    # 1차: 텍스트 지표로 빠르게 분석 요청 (이미지 전송 과부하 방지)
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
                        # 2차: 이미지 포함 재시도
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

            left_col, right_col = st.columns([1, 1.2])
            with left_col:
                st.subheader(f"📊 {ticker} 볼린저 밴드 일봉 차트")
                st.image(chart_filename, use_container_width=True)
                st.caption(f"상단 밴드(빨강): ${upper_band:.2f} | 20일 중심선(파랑): ${ma20_line:.2f} | 하단 밴드(초록): ${lower_band:.2f}")

            with right_col:
                st.subheader(f"🤖 {ticker} 2~3주 스윙 AI 매매 리포트")
                if report_text:
                    st.markdown(report_text)
                else:
                    st.warning("AI 서버 연결에 실패하여 자체 퀀트 엔진 결과를 표시합니다.")
                    st.error(f"🔍 연결 실패 원인: {last_error}")
                    buy_zone = min(current_price, lower_band) * 0.99 if band_pos < 30 else (ma20_line + lower_band) / 2
                    st.markdown(f"""
                    * **밴드 및 RSI 진단:** 현재 주가는 밴드 하단 대비 **{band_pos:.1f}%** 위치에 있으며, 14일 RSI는 **{current_rsi:.1f}**입니다.
                    * **실적 및 목표가:** 최근 EPS **{trailing_eps}** → 예상 EPS **{forward_eps}** (월가 목표가 **${target_mean}**)
                    * **권장 스윙 타점:** 분할 매수 검토 **${buy_zone:.2f}** 부근 / 1차 목표가 **${ma20_line:.2f}** / 손절 라인 **${min(current_price, lower_band) * 0.95:.2f}**
                    """)
