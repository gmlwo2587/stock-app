import time
import streamlit as st
import yfinance as yf
import mplfinance as mpf
from PIL import Image
from google import genai

API_KEY = "AQ.Ab8RN6IlHZwfhQlYyBMZ4pVzs-IlLmMK-WlzG1dqAtJZ--ieIg"

st.set_page_config(page_title="AI 스윙 주식 분석기", layout="wide")
st.title("📈 2~3주 단기 스윙 AI 주식 분석기")

ticker_input = st.text_input("미국 주식 티커 입력 (예: MU, NVDA, ASML, AMD)", value="MU")
run_btn = st.button("🚀 AI 스윙 분석 시작", use_container_width=True)

if run_btn:
    ticker = ticker_input.strip().upper()
    with st.spinner(f"[{ticker}] 차트, 실적(EPS), 시장 심리를 분석 중입니다..."):
        stock = yf.Ticker(ticker)
        df = stock.history(period="6mo")

        if df.empty:
            st.error(f"'{ticker}' 데이터를 찾을 수 없습니다. 티커를 확인해 주세요.")
        else:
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

            info = stock.info
            trailing_eps = info.get('trailingEps', '정보 없음')
            forward_eps = info.get('forwardEps', '정보 없음')
            target_mean = info.get('targetMeanPrice', '정보 없음')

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

            c1, c2, c3 = st.columns(3)
            c1.metric("현재 주가", f"${current_price:.2f}")
            c2.metric("밴드 위치(%B)", f"{band_pos:.1f}%")
            c3.metric("14일 RSI", f"{current_rsi:.1f}")

            c4, c5 = st.columns(2)
            c4.metric("예상 EPS", f"{forward_eps}")
            c5.metric("공포지수(VIX)", market_mood)

            chart_filename = f"{ticker}_chart.png"
            apds = [
                mpf.make_addplot(df['Upper'], color='red', linestyle='--'),
                mpf.make_addplot(df['MA20'], color='blue'),
                mpf.make_addplot(df['Lower'], color='green', linestyle='--')
            ]
            mpf.plot(df, type='candle', volume=True, style='yahoo',
                     addplot=apds, title=f"{ticker} 6-Month Bollinger Bands",
                     savefig=chart_filename)

            st.subheader(f"📊 {ticker} 볼린저 밴드 일봉 차트")
            st.image(chart_filename, use_container_width=True)
            st.caption(f"상단: ${upper_band:.2f} | 중심선(20일): ${ma20_line:.2f} | 하단: ${lower_band:.2f}")

            client = genai.Client(api_key=API_KEY)
            chart_image = Image.open(chart_filename)

            prompt = f"""
너는 2~3주 보유를 원칙으로 하는 주식 단기 스윙 트레이딩 전문가야.
첨부된 {ticker}의 6개월 일봉 차트와 아래의 기술적·실적·시장 심리 지표를 종합해 매매 전략을 분석해 줘.

- 현재 주가: ${current_price:.2f} (상단: ${upper_band:.2f} / 20일선: ${ma20_line:.2f} / 하단: ${lower_band:.2f})
- 밴드 내 위치(%B): {band_pos:.1f}% / 14일 RSI: {current_rsi:.1f}
- 최근 EPS: {trailing_eps} / 예상 EPS: {forward_eps} / 월가 평균 목표가: ${target_mean}
- 현재 시장 상태(VIX): {market_mood}

다음 항목을 포함해서 읽기 쉽게 리포트를 작성해 줘:
1. 차트 추세 및 볼린저 밴드·RSI 위치 평가
2. EPS 실적 성장성 및 시장 심리(VIX)를 결합한 리스크 진단
3. 현재 시점 매수 적합도 (적극 매수 / 분할 매수 / 관망 / 매도 중 택1 및 근거)
4. 2~3주 스윙 기준 구체적인 추천 매수가, 목표 익절가(1차/2차), 손절 라인
"""

            candidate_models = [
                "gemini-4-hydrogen",
                "gemini-3.1-flash-lite",
                "gemini-omni-flash-preview",
                "gemini-3.8-flash",
                "gemini-4-argon",
                "gemini-4-carbon"
            ]

            report_text = None
            for model_name in candidate_models:
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=[chart_image, prompt]
                    )
                    report_text = response.text
                    break
                except Exception as e:
                    if "404" in str(e):
                        continue
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt
                        )
                        report_text = response.text
                        break
                    except Exception:
                        time.sleep(1)
                        continue

            st.subheader(f"🤖 {ticker} 2~3주 스윙 AI 매매 리포트")
            if report_text:
                st.markdown(report_text)
            else:
                st.warning("현재 구글 AI 서버 접속량이 많아 자체 퀀트 엔진 분석 결과를 표시합니다.")
                st.markdown(f"""
                * **밴드 및 RSI 진단:** 밴드 하단 대비 **{band_pos:.1f}%** 위치, 14일 RSI **{current_rsi:.1f}**
                * **실적 및 목표가:** 최근 EPS **{trailing_eps}** → 예상 EPS **{forward_eps}** (목표가 **${target_mean}**)
                * **권장 스윙 타점:** 매수 검토 **${(ma20_line + lower_band)/2:.2f}** / 1차 목표가 **${ma20_line:.2f}** / 손절 라인 **${lower_band * 0.97:.2f}**
                """)
