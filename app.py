import os
import re
import sys
import json
import time
import subprocess
import urllib.request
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
from google import genai
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


def load_gemini_api_key():
    """Streamlit Cloud Secrets 또는 환경변수에서 API 키 안전 로드"""
    try:
        val = st.secrets.get("GEMINI_API_KEY", "")
        if val:
            return str(val).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


API_KEY = load_gemini_api_key()
HORIZON_DAYS = 15  # 스윙 기준 기간 (15거래일 = 3주)

st.set_page_config(page_title="AI 단기 스윙 매수·매도 확률 분석기", layout="wide")
st.title("📈 2~3주 단기 스윙 AI 매수·매도 확률 분석기")
st.write("V2 5년 머신러닝 패턴 학습 + 120일 추세선 + VIX + CNN 공포탐욕지수를 결합해 현재 자리가 매수 우위인지 매도 우위인지 확률로 판정합니다.")

col_input, col_btn = st.columns([3, 1])
with col_input:
    ticker_input = st.text_input("분석할 미국 주식 티커 입력 (예: MU, NVDA, ASML, AMD, TSLA)", value="MU")
with col_btn:
    st.write("")
    st.write("")
    run_btn = st.button("🚀 매수·매도 확률 분석 시작", use_container_width=True)


def normalize_df(df_raw):
    """MultiIndex 컬럼 및 타임존 안전 정규화"""
    df_out = df_raw.copy()
    if isinstance(df_out.columns, pd.MultiIndex):
        df_out.columns = df_out.columns.get_level_values(0)
    idx = pd.to_datetime(df_out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df_out.index = idx.normalize()
    df_out = df_out[~df_out.index.duplicated(keep="last")].sort_index()
    return df_out


def calc_wilder_rsi(close_series, period=14):
    """증권사 차트(HTS/MTS) 표준 Wilder EMA 기반 RSI 계산"""
    delta = close_series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0, 100.0)


def classify_cnn_score(score):
    """CNN 공포탐욕지수 점수(0~100) 한국어 단계 분류"""
    if score < 25:
        return "극단적 공포 (Extreme Fear)"
    elif score < 45:
        return "공포 (Fear)"
    elif score <= 55:
        return "중립 (Neutral)"
    elif score <= 75:
        return "탐욕 (Greed)"
    else:
        return "극단적 탐욕 (Extreme Greed)"


def get_cnn_fear_and_greed():
    """CNN Fear & Greed Index 실시간 데이터 조회"""
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://edition.cnn.com/markets/fear-and-greed",
        "Origin": "https://edition.cnn.com",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw_text = resp.read().decode("utf-8")
            payload = json.loads(raw_text)

        fg = payload.get("fear_and_greed", {})
        score = fg.get("score")
        if score is None:
            return None

        score_val = float(score)
        prev_close = fg.get("previous_close")
        prev_1w = fg.get("previous_1_week")
        prev_1m = fg.get("previous_1_month")

        diff_1d = score_val - float(prev_close) if prev_close is not None else None
        diff_1w = score_val - float(prev_1w) if prev_1w is not None else None

        return {
            "score": score_val,
            "label_kr": classify_cnn_score(score_val),
            "prev_close": float(prev_close) if prev_close is not None else None,
            "prev_1w": float(prev_1w) if prev_1w is not None else None,
            "prev_1m": float(prev_1m) if prev_1m is not None else None,
            "diff_1d": diff_1d,
            "diff_1w": diff_1w,
        }
    except Exception:
        return None


def get_earnings_date_info(stock_obj, info_dict):
    """다음 실적발표 예정일, D-Day, 남은 일수 반환"""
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
        return "일정 미정", "확인 불가", None

    future_dates = sorted([d for d in candidate_dates if d >= now_date])
    target_date = future_dates[0] if future_dates else sorted(candidate_dates)[-1]
    diff_days = (target_date - now_date).days

    if diff_days > 0:
        return target_date.strftime("%Y-%m-%d"), f"D-{diff_days}", diff_days
    elif diff_days == 0:
        return target_date.strftime("%Y-%m-%d"), "오늘 발표", 0
    else:
        return target_date.strftime("%Y-%m-%d"), f"{abs(diff_days)}일 전 발표", diff_days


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


def call_gemini_auto(api_key, prompt_text):
    """현재 API 키에서 실제 사용 가능한 모델을 서버에서 자동 조회해 호출"""
    if not api_key:
        return None, "Streamlit Secrets에 GEMINI_API_KEY가 등록되지 않았습니다."

    clients_to_try = [("AI Studio", genai.Client(api_key=api_key))]
    if api_key.startswith("AQ."):
        clients_to_try.append(("Vertex Express", genai.Client(vertexai=True, api_key=api_key)))

    fallback_models = [
        "gemini-3.8-flash",
        "gemini-3.8-flash-preview",
        "gemini-flash-latest",
        "gemini-3.5-flash",
        "gemini-3.0-flash",
        "gemini-2.5-flash-lite",
    ]
    exclude_keywords = (
        "embedding", "imagen", "veo", "tts", "audio",
        "image", "aqa", "robotics", "computer-use", "deep-research"
    )

    def model_priority(name):
        low = name.lower()
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
        ver = float(m.group(1)) if m else 0.0
        is_38_flash = 0 if low == "gemini-3.8-flash" else 1
        is_flash = 0 if "flash" in low else 1
        is_preview = 1 if ("preview" in low or "exp" in low) else 0
        return (is_38_flash, is_flash, -ver, is_preview, low)

    error_logs = []

    for mode_name, active_client in clients_to_try:
        discovered = []
        try:
            for m in active_client.models.list():
                m_name = getattr(m, "name", "") or ""
                short_name = m_name.replace("models/", "")
                if not short_name.startswith("gemini"):
                    continue
                if short_name == "gemini-2.5-flash":
                    continue
                if any(k in short_name.lower() for k in exclude_keywords):
                    continue
                actions = (
                    getattr(m, "supported_actions", None)
                    or getattr(m, "supported_generation_methods", None)
                    or []
                )
                if actions and "generateContent" not in actions:
                    continue
                discovered.append(short_name)
        except Exception as e:
            error_logs.append(f"[{mode_name} 목록조회] {str(e)[:120]}")

        discovered_sorted = sorted(list(set(discovered)), key=model_priority)
        if discovered_sorted:
            models_to_try = discovered_sorted[:6]
        else:
            models_to_try = fallback_models

        for model_name in models_to_try:
            try:
                response = active_client.models.generate_content(
                    model=model_name,
                    contents=prompt_text
                )
                if response and response.text:
                    return response.text, f"{mode_name} / {model_name}"
            except Exception as e:
                error_logs.append(f"[{mode_name} / {model_name}] {str(e)[:140]}")
                time.sleep(0.3)
                continue

    return None, " | ".join(error_logs[:4]) if error_logs else "알 수 없는 오류"


def run_v2_directional_model(stock_obj, df_5y, vix_5y=None, qqq_5y=None, cnn_fg=None, earnings_diff_days=None):
    """V2 5년 머신러닝 패턴 학습 + CNN 공포탐욕지수 + VIX + 120일선 위치 결합"""
    data = normalize_df(df_5y)

    # 1. 이동평균선 (20일, 60일, 120일) 및 볼린저 밴드
    data["MA20"] = data["Close"].rolling(20).mean()
    data["MA60"] = data["Close"].rolling(60).mean()
    data["MA120"] = data["Close"].rolling(120).mean()
    data["Std20"] = data["Close"].rolling(20).std()
    data["Upper"] = data["MA20"] + (data["Std20"] * 2)
    data["Lower"] = data["MA20"] - (data["Std20"] * 2)

    band_range = (data["Upper"] - data["Lower"]).replace(0, np.nan)
    data["Band_Pos"] = (data["Close"] - data["Lower"]) / band_range * 100.0
    data["Band_Width"] = band_range / data["MA20"].replace(0, np.nan) * 100.0
    data["RSI"] = calc_wilder_rsi(data["Close"], 14)

    # 2. 3일 궤적 및 이격도·기울기
    data["RSI_1d"] = data["RSI"].shift(1)
    data["RSI_2d"] = data["RSI"].shift(2)
    data["Band_Pos_2d"] = data["Band_Pos"].shift(2)

    data["RSI_Chg1"] = data["RSI"] - data["RSI_1d"]
    data["RSI_Chg2"] = data["RSI"] - data["RSI_2d"]
    data["RSI_Bounce5"] = data["RSI"] - data["RSI"].rolling(5).min()
    data["Band_Pos_Chg2"] = data["Band_Pos"] - data["Band_Pos_2d"]
    data["MA20_Slope5"] = (data["MA20"] / data["MA20"].shift(5) - 1.0) * 100.0
    data["MA60_Disp"] = (data["Close"] / data["MA60"] - 1.0) * 100.0
    data["MA120_Disp"] = (data["Close"] / data["MA120"] - 1.0) * 100.0

    # 3. 수급(거래량 추세, MFI), 추세강도(ADX), 변동성(ATR14)
    vol_ma20 = data["Volume"].rolling(20).mean().replace(0, np.nan)
    data["Vol_Trend3"] = data["Volume"].rolling(3).mean() / vol_ma20

    prev_close = data["Close"].shift(1)
    tr = pd.concat([
        data["High"] - data["Low"],
        (data["High"] - prev_close).abs(),
        (data["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    data["ATR14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    tp = (data["High"] + data["Low"] + data["Close"]) / 3.0
    rmf = tp * data["Volume"]
    tp_diff = tp.diff()
    pos_mf = rmf.where(tp_diff > 0, 0.0).rolling(14).sum()
    neg_mf = rmf.where(tp_diff < 0, 0.0).rolling(14).sum()
    mfr = pos_mf / neg_mf.replace(0, np.nan)
    data["MFI14"] = (100.0 - (100.0 / (1.0 + mfr))).where(neg_mf != 0, 100.0)

    up_move = data["High"].diff()
    down_move = -data["Low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=data.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=data.index)
    tr_smooth = data["ATR14"].replace(0, np.nan)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / tr_smooth)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / tr_smooth)
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    data["ADX14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # 4. 주봉 큰 추세 필터
    weekly = data["Close"].resample("W-FRI").last().dropna()
    w_ma20 = weekly.rolling(20).mean()
    data["W_MA20_Disp"] = ((weekly / w_ma20 - 1.0) * 100.0).reindex(data.index, method="ffill")
    data["W_RSI14"] = calc_wilder_rsi(weekly, 14).reindex(data.index, method="ffill")

    feature_cols = [
        "Band_Pos", "Band_Pos_Chg2", "Band_Width",
        "RSI", "RSI_Chg1", "RSI_Chg2", "RSI_Bounce5",
        "MA20_Slope5", "MA60_Disp", "MA120_Disp",
        "Vol_Trend3", "MFI14", "ADX14",
        "W_MA20_Disp", "W_RSI14"
    ]
    feature_kr_map = {
        "Band_Pos": "볼린저 위치(%B)",
        "Band_Pos_Chg2": "%B 2일 변화폭",
        "Band_Width": "변동성(밴드폭)",
        "RSI": "표준 RSI(14)",
        "RSI_Chg1": "RSI 1일 변화",
        "RSI_Chg2": "RSI 2일 궤적",
        "RSI_Bounce5": "5일 저점 대비 RSI 반등",
        "MA20_Slope5": "20일선 기울기",
        "MA60_Disp": "60일선 이격도",
        "MA120_Disp": "120일선 이격도",
        "Vol_Trend3": "3일 거래량 추세",
        "MFI14": "자금흐름(MFI)",
        "ADX14": "추세강도(ADX)",
        "W_MA20_Disp": "주봉 20주선 이격",
        "W_RSI14": "주봉 RSI",
        "RS_QQQ_10d": "QQQ 대비 상대강도",
        "QQQ_MA20_Disp": "나스닥(QQQ) 20일 이격",
        "VIX": "공포지수(VIX)"
    }

    if qqq_5y is not None and not qqq_5y.empty:
        q_df = normalize_df(qqq_5y)
        q_close = q_df["Close"].reindex(data.index).ffill()
        q_ma20 = q_close.rolling(20).mean()
        data["RS_QQQ_10d"] = (data["Close"].pct_change(10) - q_close.pct_change(10)) * 100.0
        data["QQQ_MA20_Disp"] = (q_close / q_ma20 - 1.0) * 100.0
        if data["RS_QQQ_10d"].notna().sum() > 100:
            feature_cols.extend(["RS_QQQ_10d", "QQQ_MA20_Disp"])

    if vix_5y is not None and not vix_5y.empty:
        v_df = normalize_df(vix_5y)
        data["VIX"] = v_df["Close"].reindex(data.index).ffill().bfill()
        if data["VIX"].notna().sum() > 100:
            feature_cols.append("VIX")

    # 5. 순수 ATR 파동 정답지 생성 (+2.0 ATR 상승 우선 vs -1.5 ATR 하락 우선, 15거래일)
    closes = data["Close"].values
    highs = data["High"].values
    lows = data["Low"].values
    atrs = data["ATR14"].values
    n = len(data)

    targets = np.full(n, np.nan)
    future_rets = np.full(n, np.nan)

    for i in range(n - HORIZON_DAYS):
        if np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        entry = closes[i]
        tp_price = entry + (atrs[i] * 2.0)
        sl_price = entry - (atrs[i] * 1.5)
        win_flag = None

        for j in range(i + 1, i + HORIZON_DAYS + 1):
            if lows[j] <= sl_price:
                win_flag = 0
                break
            if highs[j] >= tp_price:
                win_flag = 1
                break

        if win_flag is None:
            win_flag = 1 if closes[i + HORIZON_DAYS] > entry else 0

        targets[i] = win_flag
        future_rets[i] = (closes[i + HORIZON_DAYS] / entry - 1.0) * 100.0

    data["Target"] = targets
    data["Future_Ret15"] = future_rets

    # 6. 과거 실적발표 직전 3거래일 제외 마스킹
    exclude_mask = pd.Series(False, index=data.index)
    try:
        ed_df = stock_obj.get_earnings_dates(limit=24)
        if ed_df is not None and not ed_df.empty:
            ed_idx = pd.to_datetime(ed_df.index)
            if ed_idx.tz is not None:
                ed_idx = ed_idx.tz_localize(None)
            for ed in ed_idx.normalize().unique():
                diff_days = (ed - data.index).days
                exclude_mask |= (diff_days >= 0) & (diff_days <= 5)
    except Exception:
        pass
    data["Pre_Earnings"] = exclude_mask

    latest_valid = data.dropna(subset=feature_cols).tail(1)
    raw_train_df = data.dropna(subset=feature_cols + ["Target"]).copy()
    excluded_earnings_days = int(raw_train_df["Pre_Earnings"].sum())
    train_df = raw_train_df[~raw_train_df["Pre_Earnings"]].copy()
    if len(train_df) < 120:
        train_df = raw_train_df
        excluded_earnings_days = 0

    if latest_valid.empty or len(train_df) < 120 or train_df["Target"].nunique() < 2:
        return None, data

    X_all = train_df[feature_cols].values
    y_all = train_df["Target"].astype(int).values
    X_latest = latest_valid[feature_cols].values

    # 7. 시계열 검증 정확도 계산
    split_idx = int(len(X_all) * 0.8)
    w_train = np.exp(np.linspace(0.0, np.log(3.0), split_idx))
    val_model = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=12, random_state=42
    )
    val_model.fit(X_all[:split_idx], y_all[:split_idx], sample_weight=w_train)
    val_probs = val_model.predict_proba(X_all[split_idx:])[:, 1]
    y_val = y_all[split_idx:]
    val_acc = float(((val_probs >= 0.5).astype(int) == y_val).mean()) * 100.0

    hc_mask = val_probs >= 0.55
    hc_count = int(hc_mask.sum())
    hc_win_rate = float(y_val[hc_mask].mean() * 100.0) if hc_count > 0 else None

    # 8. 전체 5년 최신 데이터 최종 학습 (Time-Decay 1.0x -> 3.0x)
    w_all = np.exp(np.linspace(0.0, np.log(3.0), len(X_all)))
    final_model = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=12, random_state=42
    )
    final_model.fit(X_all, y_all, sample_weight=w_all)
    ml_buy_prob = float(final_model.predict_proba(X_latest)[0][1]) * 100.0

    importances = final_model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:3]
    top_factors = [
        f"{feature_kr_map.get(feature_cols[idx], feature_cols[idx])}({importances[idx]*100:.0f}%)"
        for idx in top_idx
    ]

    # 9. 과거 유사 3일 궤적 패턴 10회 매칭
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
    sim_win_rate = (sim_wins / sim_total) * 100.0 if sim_total > 0 else 0.0
    sim_avg_ret = float(sim_df["Future_Ret15"].mean()) if sim_total > 0 else 0.0

    sim_records = []
    for dt_idx, row in sim_df.iterrows():
        sim_records.append({
            "과거 날짜": dt_idx.strftime("%Y-%m-%d"),
            "당시 주가": f"${row['Close']:.2f}",
            "120일선 이격": f"{row['MA120_Disp']:+.1f}%",
            "RSI 3일 흐름": f"{row['RSI_2d']:.0f}→{row['RSI_1d']:.0f}→{row['RSI']:.0f}",
            "MFI / ADX": f"{row['MFI14']:.0f} / {row['ADX14']:.0f}",
            "3주 후 수익률": f"{row['Future_Ret15']:+.1f}%",
            "파동 결과": "🟢 상승(+2ATR)" if row["Target"] == 1 else "🔴 하락(-1.5ATR)"
        })

    # 10. 종합 매수 확률 vs 매도(하락) 확률 산출
    cur = latest_valid.iloc[0]
    cur_close = float(cur["Close"])
    cur_rsi = float(cur["RSI"])
    cur_bp = float(cur["Band_Pos"])
    ma120_val = float(cur["MA120"]) if pd.notna(cur["MA120"]) else np.nan
    ma120_disp_val = float(cur["MA120_Disp"]) if pd.notna(cur["MA120_Disp"]) else 0.0
    ma20_slope_val = float(cur["MA20_Slope5"])
    vix_val = float(cur["VIX"]) if "VIX" in cur and pd.notna(cur["VIX"]) else 20.0
    atr_val = float(cur["ATR14"])

    is_above_ma120 = pd.notna(ma120_val) and (cur_close >= ma120_val)
    regime_text = (
        f"120일선(${ma120_val:.2f}) 위 상승 추세 구간 ({ma120_disp_val:+.1f}%)"
        if is_above_ma120
        else (
            f"120일선(${ma120_val:.2f}) 아래 조정·하락 구간 ({ma120_disp_val:+.1f}%)"
            if pd.notna(ma120_val)
            else "120일선 데이터 부족"
        )
    )

    sentiment_adj = 0.0
    sentiment_notes = []
    cnn_score = cnn_fg["score"] if cnn_fg else None
    is_oversold = (cur_rsi <= 35.0) or (cur_bp <= 20.0)
    is_overbought = (cur_rsi >= 70.0) or (cur_bp >= 85.0)

    if cnn_score is not None:
        if cnn_score <= 25.0 and is_oversold:
            sentiment_adj += 3.5
            sentiment_notes.append(f"CNN 극단적 공포({cnn_score:.0f}점) + 과매도 겹침(역발상 반등 우위 +3.5%p)")
        elif cnn_score < 45.0 and is_oversold:
            sentiment_adj += 2.0
            sentiment_notes.append(f"CNN 공포 구간({cnn_score:.0f}점) + 과매도 반등 여력(+2.0%p)")
        elif cnn_score >= 75.0 and is_overbought:
            sentiment_adj -= 3.5
            sentiment_notes.append(f"CNN 극단적 탐욕({cnn_score:.0f}점) + 단기 과열(차익 매도 압력 -3.5%p)")
        elif cnn_score > 60.0 and is_overbought:
            sentiment_adj -= 2.0
            sentiment_notes.append(f"CNN 탐욕 구간({cnn_score:.0f}점) + 상단 과열(-2.0%p)")
        else:
            sentiment_notes.append(f"CNN 공포탐욕지수 {cnn_score:.0f}점({cnn_fg['label_kr']})")

    if vix_val >= 28.0:
        if is_oversold:
            sentiment_adj += 1.5
            sentiment_notes.append(f"VIX 급등({vix_val:.1f}) 속 투매 과매도(단기 반등 탄력 +1.5%p)")
        else:
            sentiment_adj -= 1.5
            sentiment_notes.append(f"VIX 고변동성({vix_val:.1f}) 하방 압력 주의(-1.5%p)")

    if earnings_diff_days is not None and 0 <= earnings_diff_days <= 4:
        sentiment_adj -= 2.5
        sentiment_notes.append(f"실적발표 D-{earnings_diff_days} 임박 변동성 경계(-2.5%p)")

    buy_prob = float(np.clip(ml_buy_prob + sentiment_adj, 5.0, 95.0))
    sell_prob = 100.0 - buy_prob

    if buy_prob >= 60.0:
        direction_verdict = "강력 매수 우위 (상승 확률 우세)"
        direction_side = "BUY"
    elif buy_prob >= 53.0:
        direction_verdict = "매수 우위 (상승 확률이 더 높음)"
        direction_side = "BUY"
    elif sell_prob >= 60.0:
        direction_verdict = "강력 매도 우위 (하락 확률 우세)"
        direction_side = "SELL"
    elif sell_prob >= 53.0:
        direction_verdict = "매도 우위 (하락 확률이 더 높음)"
        direction_side = "SELL"
    else:
        higher_side = "매수 쪽 근소 우위" if buy_prob >= sell_prob else "매도 쪽 근소 우위"
        direction_verdict = f"중립 접전 ({higher_side})"
        direction_side = "NEUTRAL"

    tp1_price = cur_close + (atr_val * 1.2)
    be_trigger_price = cur_close + (atr_val * 1.6)
    be_stop_price = cur_close * 1.0015
    tp2_price = cur_close + (atr_val * 2.0)
    sl_price = cur_close - (atr_val * 1.5)

    tp1_pct = (tp1_price / cur_close - 1.0) * 100.0
    be_trig_pct = (be_trigger_price / cur_close - 1.0) * 100.0
    tp2_pct = (tp2_price / cur_close - 1.0) * 100.0
    sl_pct = (sl_price / cur_close - 1.0) * 100.0

    result_dict = {
        "ml_buy_prob": ml_buy_prob,
        "sentiment_adj": sentiment_adj,
        "sentiment_notes": " / ".join(sentiment_notes) if sentiment_notes else "특이 심리 보정 없음",
        "buy_prob": buy_prob,
        "sell_prob": sell_prob,
        "direction_verdict": direction_verdict,
        "direction_side": direction_side,
        "is_above_ma120": is_above_ma120,
        "regime_text": regime_text,
        "val_acc": val_acc,
        "hc_win_rate": hc_win_rate,
        "hc_count": hc_count,
        "train_samples": len(train_df),
        "excluded_earnings_days": excluded_earnings_days,
        "sim_wins": sim_wins,
        "sim_total": sim_total,
        "sim_win_rate": sim_win_rate,
        "sim_avg_ret": sim_avg_ret,
        "top_factors": ", ".join(top_factors),
        "sim_table": pd.DataFrame(sim_records),
        "ma120_val": ma120_val,
        "ma120_disp": ma120_disp_val,
        "ma20_slope5": ma20_slope_val,
        "atr_val": atr_val,
        "tp1_price": tp1_price,
        "tp1_pct": tp1_pct,
        "be_trigger_price": be_trigger_price,
        "be_trig_pct": be_trig_pct,
        "be_stop_price": be_stop_price,
        "tp2_price": tp2_price,
        "tp2_pct": tp2_pct,
        "sl_price": sl_price,
        "sl_pct": sl_pct,
        "rsi_traj": f"{cur['RSI_2d']:.1f} -> {cur['RSI_1d']:.1f} -> {cur['RSI']:.1f}",
        "bp_traj": f"{cur['Band_Pos_2d']:.1f}% -> {cur['Band_Pos']:.1f}%",
        "mfi14": float(cur["MFI14"]),
        "adx14": float(cur["ADX14"]),
        "w_ma20_disp": float(cur["W_MA20_Disp"]),
        "w_rsi14": float(cur["W_RSI14"]),
        "rs_qqq_10d": float(cur["RS_QQQ_10d"]) if "RS_QQQ_10d" in cur and pd.notna(cur["RS_QQQ_10d"]) else None,
        "qqq_ma20_disp": float(cur["QQQ_MA20_Disp"]) if "QQQ_MA20_Disp" in cur and pd.notna(cur["QQQ_MA20_Disp"]) else None
    }
    return result_dict, data


if run_btn:
    ticker = ticker_input.strip().upper()
    with st.spinner(f"[{ticker}] 5년 패턴 학습 + CNN 공포탐욕지수 + VIX + 120일선 매수·매도 확률 분석 중..."):
        stock = yf.Ticker(ticker)
        df_5y = stock.history(period="5y")

        if df_5y.empty or len(df_5y) < 150:
            st.error(f"'{ticker}' 데이터를 찾을 수 없거나 상장 기간이 너무 짧습니다. 티커를 확인해 주세요.")
        else:
            cnn_fg = get_cnn_fear_and_greed()

            vix_5y = None
            qqq_5y = None
            try:
                vix_5y = yf.Ticker("^VIX").history(period="5y")
                vix_clean = normalize_df(vix_5y)
                current_vix = float(vix_clean["Close"].iloc[-1])
                if current_vix < 15:
                    market_mood = f"{current_vix:.2f} (낙관/안정)"
                elif current_vix < 22:
                    market_mood = f"{current_vix:.2f} (중립/평온)"
                elif current_vix < 28:
                    market_mood = f"{current_vix:.2f} (경계/변동성 확대)"
                else:
                    market_mood = f"{current_vix:.2f} (공포/극심한 변동성)"
            except Exception:
                market_mood = "확인 불가"

            try:
                qqq_5y = yf.Ticker("QQQ").history(period="5y")
            except Exception:
                qqq_5y = None

            info = stock.info
            trailing_eps = info.get("trailingEps", "정보 없음")
            forward_eps = info.get("forwardEps", "정보 없음")
            target_mean = info.get("targetMeanPrice", "정보 없음")
            earnings_date_str, earnings_dday, earnings_diff_days = get_earnings_date_info(stock, info)

            ml_res, full_data = run_v2_directional_model(
                stock, df_5y, vix_5y, qqq_5y, cnn_fg, earnings_diff_days
            )

            df = full_data.tail(126).copy()
            current_price = float(df["Close"].iloc[-1])
            upper_band = float(df["Upper"].iloc[-1])
            ma20_line = float(df["MA20"].iloc[-1])
            lower_band = float(df["Lower"].iloc[-1])
            current_rsi = float(df["RSI"].iloc[-1])
            band_pos = float(df["Band_Pos"].iloc[-1])

            recent_closes = [f"${float(p):.2f}" for p in df["Close"].tail(5)]
            recent_trend_str = " -> ".join(recent_closes)

            # 최상단 매수 vs 매도 확률 판정 배너 및 확률 게이지
            if ml_res:
                b_prob = ml_res["buy_prob"]
                s_prob = ml_res["sell_prob"]
                verdict = ml_res["direction_verdict"]

                if ml_res["direction_side"] == "BUY":
                    st.success(
                        f"🟢 **[{ticker} 현재 판정: {verdict}]**  |  "
                        f"**매수(상승) 확률 {b_prob:.1f}%**  vs  매도(하락) 확률 {s_prob:.1f}%  "
                        f"*(순수 ML 승률 {ml_res['ml_buy_prob']:.1f}%, 심리보정 {ml_res['sentiment_adj']:+.1f}%p)*"
                    )
                elif ml_res["direction_side"] == "SELL":
                    st.error(
                        f"🔴 **[{ticker} 현재 판정: {verdict}]**  |  "
                        f"매수(상승) 확률 {b_prob:.1f}%  vs  **매도(하락) 확률 {s_prob:.1f}%**  "
                        f"*(순수 ML 승률 {ml_res['ml_buy_prob']:.1f}%, 심리보정 {ml_res['sentiment_adj']:+.1f}%p)*"
                    )
                else:
                    st.warning(
                        f"🟡 **[{ticker} 현재 판정: {verdict}]**  |  "
                        f"**매수(상승) 확률 {b_prob:.1f}%**  vs  **매도(하락) 확률 {s_prob:.1f}%**  "
                        f"*(순수 ML 승률 {ml_res['ml_buy_prob']:.1f}%, 심리보정 {ml_res['sentiment_adj']:+.1f}%p)*"
                    )

                st.progress(
                    int(round(b_prob)),
                    text=f"🟢 매수(상승) 우위도 {b_prob:.1f}%  ◀━━━━━━━━━━▶  🔴 매도(하락) 우위도 {s_prob:.1f}%"
                )

            # 상단 핵심 지표 카드 (1줄)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("현재 주가", f"${current_price:.2f}")
            if ml_res:
                m2.metric(
                    "⚖️ 매수 vs 매도 확률",
                    f"매수 {ml_res['buy_prob']:.1f}%",
                    delta=f"매도 {ml_res['sell_prob']:.1f}% ({ml_res['direction_verdict'].split('(')[0].strip()})",
                    delta_color="off"
                )
            else:
                m2.metric("⚖️ 매수 vs 매도 확률", "데이터 부족")

            if ml_res and pd.notna(ml_res["ma120_val"]):
                ma120_pos_tag = "120일선 위 (상승추세)" if ml_res["is_above_ma120"] else "120일선 아래 (조정·하락구간)"
                m3.metric(
                    "120일선 위치 (이격도)",
                    f"{ml_res['ma120_disp']:+.1f}%",
                    delta=f"${ml_res['ma120_val']:.2f} · {ma120_pos_tag}",
                    delta_color="off"
                )
            else:
                m3.metric("120일선 위치", "계산 불가")

            m4.metric(
                "20일선 기울기 (5일)",
                f"{ml_res['ma20_slope5']:+.2f}%" if ml_res else "확인 불가",
                delta="단기 우상향(+)" if (ml_res and ml_res["ma20_slope5"] > 0) else "단기 하향(-)",
                delta_color="off"
            )

            # 상단 핵심 지표 카드 (2줄)
            m5, m6, m7, m8 = st.columns(4)
            if cnn_fg:
                cnn_delta_parts = [cnn_fg["label_kr"]]
                if cnn_fg["diff_1w"] is not None:
                    cnn_delta_parts.append(f"1주전 대비 {cnn_fg['diff_1w']:+.1f}p")
                m5.metric(
                    "🧭 CNN 공포탐욕지수",
                    f"{cnn_fg['score']:.1f} / 100",
                    delta=" · ".join(cnn_delta_parts),
                    delta_color="off"
                )
            else:
                m5.metric("🧭 CNN 공포탐욕지수", "조회 지연")

            m6.metric("시장 공포지수(VIX)", market_mood)
            m7.metric("예상 EPS (Forward)", f"{forward_eps}")
            m8.metric("📅 다음 실적발표일", earnings_date_str, delta=earnings_dday, delta_color="off")

            # 상단 보조 지표 및 ATR 타점 바 (3줄)
            if ml_res:
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("표준 RSI(14) / 밴드(%B)", f"{current_rsi:.1f} / {band_pos:.1f}%", delta=f"RSI 3일: {ml_res['rsi_traj']}", delta_color="off")
                s2.metric("자금흐름(MFI) / 추세(ADX)", f"{ml_res['mfi14']:.1f} / {ml_res['adx14']:.1f}", delta=f"주봉 20주선 이격 {ml_res['w_ma20_disp']:+.1f}%", delta_color="off")
                s3.metric(
                    "📊 유사 3일궤적 10회",
                    f"{ml_res['sim_wins']}승 {ml_res['sim_total'] - ml_res['sim_wins']}패 ({ml_res['sim_win_rate']:.0f}%)",
                    delta=f"3주 평균 {ml_res['sim_avg_ret']:+.1f}%",
                    delta_color="off"
                )
                s4.metric(
                    "ATR 파동 기준 (+2 / -1.5)",
                    f"+{ml_res['tp2_pct']:.1f}% / {ml_res['sl_pct']:.1f}%",
                    delta=f"목표 ${ml_res['tp2_price']:.2f} / 손절 ${ml_res['sl_price']:.2f}",
                    delta_color="off"
                )

            # 볼린저 밴드 + 120일선 통합 일봉 차트 생성
            chart_filename = f"{ticker}_chart.png"
            apds = [
                mpf.make_addplot(df["Upper"], color="red", linestyle="--"),
                mpf.make_addplot(df["MA20"], color="blue"),
                mpf.make_addplot(df["Lower"], color="green", linestyle="--")
            ]
            if "MA120" in df.columns and df["MA120"].notna().sum() > 10:
                apds.append(mpf.make_addplot(df["MA120"], color="purple", width=1.6))

            mpf.plot(df, type="candle", volume=True, style="yahoo",
                     addplot=apds, title=f"{ticker} 6-Month Bollinger Bands & 120-Day MA",
                     savefig=chart_filename)

            # 5년 EPS 및 향후 예상 EPS 그래프 생성
            eps_chart_filename, eps_trend_summary = build_eps_chart(stock, info, ticker)

            # 2개 차트 배치
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                st.subheader(f"📊 {ticker} 볼린저 밴드 & 120일 추세선 차트")
                st.image(chart_filename, use_container_width=True)
                ma120_cap = f" | 120일선(보라): ${ml_res['ma120_val']:.2f}" if (ml_res and pd.notna(ml_res["ma120_val"])) else ""
                st.caption(f"상단(빨강): ${upper_band:.2f} | 20일선(파랑): ${ma20_line:.2f} | 하단(초록): ${lower_band:.2f}{ma120_cap}")

            with chart_col2:
                st.subheader(f"📈 {ticker} 5년 EPS 추이 및 예상 EPS")
                if eps_chart_filename:
                    st.image(eps_chart_filename, use_container_width=True)
                    st.caption(f"추이: {eps_trend_summary} | 📅 실적발표 예정일: {earnings_date_str} ({earnings_dday})")
                else:
                    st.info("해당 종목의 과거 5년 EPS 상세 데이터를 불러올 수 없습니다.")

            # 머신러닝 검증 상세 표
            if ml_res:
                hc_str = (
                    f"{ml_res['hc_win_rate']:.1f}% ({ml_res['hc_count']}회 신호)"
                    if ml_res["hc_win_rate"] is not None
                    else "최근 1년 내 55%↑ 신호 없음"
                )
                with st.expander(
                    f"🧠 머신러닝 5년 패턴 학습 검증표 (표본 {ml_res['train_samples']}일 / 어닝 직전 {ml_res['excluded_earnings_days']}일 제외 / 최근 55%↑ 실제 승률: {hc_str})",
                    expanded=True
                ):
                    st.write(
                        f"**핵심 판단 기준 Top 3:** {ml_res['top_factors']}  |  "
                        f"**순수 ML 매수 승률:** **{ml_res['ml_buy_prob']:.1f}%**  |  "
                        f"**심리 보정:** {ml_res['sentiment_adj']:+.1f}%p ({ml_res['sentiment_notes']})"
                    )
                    st.dataframe(ml_res["sim_table"], use_container_width=True, hide_index=True)

                rs_prompt_str = (
                    f"{ml_res['rs_qqq_10d']:+.1f}%p (QQQ 20일선 이격 {ml_res['qqq_ma20_disp']:+.1f}%)"
                    if ml_res["rs_qqq_10d"] is not None
                    else "확인 불가"
                )

                if cnn_fg:
                    cnn_prompt_str = (
                        f"{cnn_fg['score']:.1f}점 / 100 ({cnn_fg['label_kr']}) | "
                        f"어제 대비 {cnn_fg['diff_1d']:+.1f}p, 1주일 전 대비 {cnn_fg['diff_1w']:+.1f}p"
                        if (cnn_fg["diff_1d"] is not None and cnn_fg["diff_1w"] is not None)
                        else f"{cnn_fg['score']:.1f}점 / 100 ({cnn_fg['label_kr']})"
                    )
                else:
                    cnn_prompt_str = "조회 불가"

                ml_prompt_block = f"""
[4. 매수 vs 매도 확률 종합 판정 및 머신러닝 5년 학습 결과 (최핵심 근거)]
- 최종 방향성 판정: {ml_res['direction_verdict']}
- 종합 매수(상승) 확률: {ml_res['buy_prob']:.1f}% vs 종합 매도(하락) 확률: {ml_res['sell_prob']:.1f}%
- 순수 V2 ML 3주 상승 승률: {ml_res['ml_buy_prob']:.1f}% / 심리 보정치: {ml_res['sentiment_adj']:+.1f}%p ({ml_res['sentiment_notes']})
- 120일 이동평균선 상태: {ml_res['regime_text']} (120일선 아래나 VIX 28 이상이라고 무조건 금지하지 말고, 역발상 과매도 반등 기회인지 하락 추세 연장인지 확률로 판단할 것)
- 20일 이동평균선 5일 기울기: {ml_res['ma20_slope5']:+.2f}%
- 과거 유사 3일 궤적 {ml_res['sim_total']}회 실제 성적: {ml_res['sim_wins']}승 {ml_res['sim_total'] - ml_res['sim_wins']}패 (상승 승률 {ml_res['sim_win_rate']:.1f}%, 3주 평균 수익률 {ml_res['sim_avg_ret']:+.1f}%)
- 핵심 영향 변수 Top 3: {ml_res['top_factors']}

[5. 시장 공포·탐욕 심리 (CNN Fear & Greed + VIX)]
- CNN 공포탐욕지수: {cnn_prompt_str}
- VIX 공포지수: {market_mood}

[6. 실전 ATR 타점 및 주요 기준선 수치]
- 현재가: ${current_price:.2f} (14일 ATR: ${ml_res['atr_val']:.2f})
- 1차 부분 익절 (+1.2 ATR): ${ml_res['tp1_price']:.2f} (+{ml_res['tp1_pct']:.1f}%)
- 본절 보호 발동 (+1.6 ATR): ${ml_res['be_trigger_price']:.2f} (+{ml_res['be_trig_pct']:.1f}%) -> 도달 시 다음 날부터 손절선을 ${ml_res['be_stop_price']:.2f}(본절 +0.15%)로 상향
- 최종 목표 익절 (+2.0 ATR): ${ml_res['tp2_price']:.2f} (+{ml_res['tp2_pct']:.1f}%)
- 초기 절대 손절 (-1.5 ATR): ${ml_res['sl_price']:.2f} ({ml_res['sl_pct']:.1f}%)
- 120일 이동평균선: ${ml_res['ma120_val']:.2f}
- 보조 지표: RSI 3일 궤적({ml_res['rsi_traj']}), MFI({ml_res['mfi14']:.1f}), ADX({ml_res['adx14']:.1f}), 주봉 20주선 이격({ml_res['w_ma20_disp']:+.1f}%), QQQ 상대강도({rs_prompt_str})
"""
            else:
                ml_prompt_block = "\n[4. 분석 결과]\n- 상장 기간 부족으로 머신러닝 확률 미산출\n"

            prompt = f"""
너는 5년 머신러닝 확률 모델, 120일 추세선, VIX, CNN 공포탐욕지수를 결합해 2~3주 단기 스윙의 '매수 우위 vs 매도 우위'를 판정하는 실전 트레이더다.
나와 지인들만 보는 실전 매매 기준표이므로 애매모호한 표현을 완전히 배제하고 확실한 확률 숫자와 단정적인 행동 지침만 제시해라.

[절대 규칙 - 어길 시 실격]
1. "~할 수 있습니다", "~로 보입니다", "상황에 따라 다릅니다", "신중한 접근이 필요합니다", "개인 판단에 맡깁니다" 같은 회피성·추측성 문장을 절대 쓰지 마라. 모든 문장은 "~이다", "~한다", "~에서 매수하고 ~에서 매도한다"로 단정 지어 끝내라.
2. 120일선 아래에 있거나 VIX가 28 이상이라고 해서 무조건 '진입 금지'로 퉁치지 마라. 반드시 제공된 **매수(상승) 확률(%)과 매도(하락) 확률(%)**을 직접 비교해 어느 쪽 확률이 더 높은지 명확히 선언해라.
3. 모든 가격은 단일 달러 가격($000.00)으로 명확히 기재해라.

[분석 대상 데이터: {ticker}]
[1. 기술적 지표 및 최근 추세]
- 현재 주가: ${current_price:.2f} (최근 5거래일 종가: {recent_trend_str})
- 볼린저 밴드: 상단 ${upper_band:.2f} / 중심선(20일선) ${ma20_line:.2f} / 하단 ${lower_band:.2f}
- 밴드 내 위치(%B): {band_pos:.1f}% / 표준 14일 RSI: {current_rsi:.1f}

[2. 5년 실적(EPS) 추이, 향후 예상치 및 실적발표 일정]
- 연간 EPS 추이(과거 -> 향후 예상): {eps_trend_summary}
- 최근 12개월 EPS: {trailing_eps} / 향후 예상 EPS: {forward_eps} / 월가 평균 목표주가: ${target_mean}
- 다음 실적발표 예정일: {earnings_date_str} ({earnings_dday})
{ml_prompt_block}

아래 양식 그대로 군더더기 없이 작성해라:

### ⚖️ 최종 확률 판정: [{ml_res['direction_verdict'] if ml_res else '판정 불가'}] (매수 {ml_res['buy_prob']:.1f}% vs 매도 {ml_res['sell_prob']:.1f}%)
* **매수·매도 확률 핵심 근거 (4줄 요약):**
  1. (머신러닝 3주 상승 승률과 과거 유사 3일 궤적 10회 결과 기반 매수 vs 매도 우위 해석)
  2. (120일선 위치, 20일선 기울기, RSI 3일 궤적, MFI/ADX 수급 판정)
  3. (CNN 공포탐욕지수 점수와 VIX를 결합한 시장 심리 및 역발상/추세 해석)
  4. (5년 EPS 추세 및 향후 예상 EPS 방향성 판정)

### 💰 매수 관점 실전 스윙 타점표 (매수 진입 시 기준)
* **매수 기준가:** $000.00 (현재가 기준 또는 눌림목 지정가)
* **1차 부분 익절 (+1.2 ATR):** $000.00 (+0.0%)
* **본절 보호 발동 (+1.6 ATR):** $000.00 (+0.0%) 도달 시 다음 날부터 손절선을 **$000.00(본절 +0.15%)**으로 상향 고정한다.
* **최종 목표 익절 (+2.0 ATR):** $000.00 (+0.0% / 전량 익절)
* **절대 손절가 (-1.5 ATR):** $000.00 (-0.0% / 종가 기준 이탈 시 손절)

### 🛡️ 매도 및 리스크 관리 기준선 (보유자·하락 방어 기준)
* **반등 시 매도 저항선:** **$000.00** (매도 우위 구간이거나 120일선 아래 반등 시 물량 축소·이익 실현 가격)
* **추세 기준선 (120일선):** **$000.00** (현재가 대비 위치 및 종가 이탈/돌파 시 대응 행동)
* **실적발표({earnings_date_str}, {earnings_dday}) 대응:** ({earnings_dday} 기준 15거래일 보유 기간 내 실적발표 포함 여부를 따져 '발표 전날 장 마감 전 전량 청산한다' 또는 '발표일 전까지 스윙 보유한다' 중 하나로 명확히 지시)
"""

            report_text, ai_status = call_gemini_auto(API_KEY, prompt)

            st.divider()
            st.subheader(f"🤖 {ticker} 2~3주 스윙 매수·매도 확률 전략표")
            if report_text:
                st.caption(f"⚡ 연결된 AI 모델: {ai_status}")
                st.markdown(report_text)
            elif ml_res:
                st.warning(f"AI 응답 실패 ({ai_status}) — 퀀트 확률 엔진 결과를 직접 출력합니다.")
                st.markdown(f"""
### ⚖️ 최종 확률 판정: {ml_res['direction_verdict']} (매수 {ml_res['buy_prob']:.1f}% vs 매도 {ml_res['sell_prob']:.1f}%)
* **현재 추세 위치:** {ml_res['regime_text']} / 20일선 기울기 {ml_res['ma20_slope5']:+.2f}%
* **시장 심리:** {ml_res['sentiment_notes']} / VIX {market_mood}

### 💰 매수 관점 실전 스윙 타점표
* **매수 기준가:** ${current_price:.2f}
* **1차 부분 익절 (+1.2 ATR):** ${ml_res['tp1_price']:.2f} (+{ml_res['tp1_pct']:.1f}%)
* **본절 보호 발동 (+1.6 ATR):** ${ml_res['be_trigger_price']:.2f} (+{ml_res['be_trig_pct']:.1f}%) 도달 시 다음 날부터 손절선을 **${ml_res['be_stop_price']:.2f}**으로 상향 고정한다.
* **최종 목표 익절 (+2.0 ATR):** ${ml_res['tp2_price']:.2f} (+{ml_res['tp2_pct']:.1f}%)
* **절대 손절가 (-1.5 ATR):** ${ml_res['sl_price']:.2f} ({ml_res['sl_pct']:.1f}%)

### 🛡️ 매도 및 리스크 관리 기준선
* **반등 시 매도 저항선:** **${max(ma20_line, ml_res['tp1_price']):.2f}**
* **120일 이동평균선:** **${ml_res['ma120_val']:.2f}**
* **실적발표 일정:** {earnings_date_str} ({earnings_dday}) — 발표 전날 장 마감 전 전량 청산한다.
""")
