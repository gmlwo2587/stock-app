import os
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
from PIL import Image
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
        train
