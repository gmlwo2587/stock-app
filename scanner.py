import gc
import os
import re
import sys
import json
import time
import subprocess
import urllib.request
from datetime import datetime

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
from sklearn.ensemble import RandomForestClassifier

HORIZON_DAYS = 15  # V2 스윙 기준 기간 (15거래일 = 3주)
CHUNK_SIZE = 40    # 무료 서버 메모리·속도 안정화를 위한 분할 다운로드 단위

# 실시간 순위 조회 실패 시 즉시 대체되는 미국 시가총액 상위 200종목 백업 리스트
FALLBACK_US_TOP200 = [
    # 1 ~ 50
    "AAPL", "NVDA", "MSFT", "GOOGL", "AMZN", "TSM", "META", "TSLA", "AVGO", "LLY",
    "BRK-B", "WMT", "JPM", "MU", "V", "AMD", "XOM", "JNJ", "MA", "ABBV",
    "COST", "PLTR", "CVX", "KO", "PG", "CSCO", "MRK", "HD", "GE", "BAC",
    "ORCL", "PANW", "INTC", "UNH", "PM", "MS", "RTX", "CAT", "TXN", "AMAT",
    "AMGN", "TMO", "WFC", "LRCX", "ANET", "GS", "NFLX", "LIN", "IBM", "CRWD",
    # 51 ~ 100
    "ASML", "DELL", "DIS", "GILD", "AXP", "GEV", "APH", "C", "VZ", "PEP",
    "MCD", "KLAC", "WELL", "NEE", "UNP", "ABT", "DE", "TMUS", "BLK", "CRM",
    "QCOM", "ARM", "ISRG", "NOW", "UBER", "BKNG", "SCHW", "SPGI", "TJX", "SYK",
    "BSX", "LOW", "HON", "ETN", "DHR", "PFE", "T", "APP", "ACN", "INTU",
    "PGR", "VRTX", "NVO", "BX", "LMT", "BA", "ADI", "COP", "COF", "CB",
    # 101 ~ 150
    "PLD", "MDT", "MMC", "ADP", "CEG", "VRT", "VST", "SO", "DUK", "SBUX",
    "NKE", "CMCSA", "FI", "ICE", "CME", "MCO", "BMY", "CI", "ELV", "REGN",
    "HCA", "SHW", "PH", "TT", "WM", "NOC", "GD", "ITW", "EMR", "MMM",
    "UPS", "FDX", "CSX", "NSC", "PWR", "JCI", "CTAS", "TDG", "HWM", "URI",
    "SNPS", "CDNS", "MRVL", "NXPI", "MSI", "FTNT", "ADBE", "WDAY", "ADSK", "ROP",
    # 151 ~ 200
    "PYPL", "COIN", "HOOD", "MSTR", "SHOP", "SPOT", "ABNB", "DASH", "MELI", "SE",
    "NET", "DDOG", "SNOW", "ZS", "RBLX", "ORLY", "AZO", "MAR", "HLT", "CMG",
    "RCL", "GM", "F", "CL", "MDLZ", "MO", "TGT", "KR", "MNST", "SYY",
    "SLB", "EOG", "WMB", "KMI", "OKE", "LNG", "PSX", "MPC", "VLO", "CCJ",
    "AMT", "EQIX", "DLR", "O", "SPG", "FCX", "NEM", "ECL", "APD", "USB"
]

MEGA_ADRS = ["TSM", "ASML", "ARM", "NVO"]
DUPLICATE_CLASSES = {"GOOG", "FOX", "NWSA", "BF-A"}

THEME_PRESETS = {
    "미국 시가총액 상위 100종목 (약 35초)": "TOP100",
    "미국 시가총액 상위 200종목 (약 75초)": "TOP200",
    "AI · 반도체 핵심주 (12종목)": [
        "NVDA", "MU", "AMD", "ASML", "TSM", "AVGO", "QCOM", "ARM", "LRCX", "AMAT", "MRVL", "SMCI"
    ],
    "미국 빅테크 · 성장주 (10종목)": [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "NFLX", "PLTR", "ORCL", "CRM"
    ],
    "AI 전력 · 냉각 · 원전 인프라 (10종목)": [
        "VST", "CEG", "GEV", "VRT", "ETN", "PWR", "SMR", "OKLO", "CCJ", "NEE"
    ],
    "직접 입력만 스캔": []
}

st.set_page_config(page_title="V2 미국 시총 TOP 200 매수확률 스캐너", layout="wide")
st.title("🔎 V2 미국 시가총액 TOP 100/200 매수확률 스캐너")
st.write("V2 5년 머신러닝(18개 지표) + CNN 공포탐욕지수 + VIX를 일괄 계산해 미국 시가총액 상위 종목 중 매수확률이 가장 높은 순으로 정렬합니다. (AI API 미사용 · 무제한 스캔)")


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_live_sp500_ranked():
    """S&P 500 실시간 시가총액 비중 순위 조회 (6시간 캐시, 실패 시 빈 리스트 반환)"""
    url = "https://www.slickcharts.com/sp500"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        raw_syms = re.findall(r'/symbol/([A-Z0-9.\-]+)"', html)
        cleaned = []
        seen = set()
        for sym in raw_syms:
            yf_sym = sym.replace(".", "-").upper()
            if yf_sym in DUPLICATE_CLASSES or yf_sym in seen:
                continue
            seen.add(yf_sym)
            cleaned.append(yf_sym)
        if len(cleaned) >= 200:
            return cleaned
    except Exception:
        pass
    return []


def build_top_cap_list(limit=100, include_adrs=True):
    """실시간 시총 순위 우선 로드, 실패 시 내장 TOP 200 사용"""
    live_list = fetch_live_sp500_ranked()
    if live_list:
        source_label = "S&P 500 실시간 시총 순위"
        base = list(live_list)
        if include_adrs:
            # S&P 500에 없는 미국 상장 초대형 ADR(TSM, ASML, ARM, NVO) 상단 반영
            extra = [t for t in MEGA_ADRS if t not in base]
            base = base[:10] + extra + base[10:]
            source_label += " + 초대형 ADR(TSM·ASML·ARM·NVO)"
        return base[:limit], source_label
    else:
        source_label = "내장 미국 시총 TOP 200 리스트"
        base = list(FALLBACK_US_TOP200)
        if not include_adrs:
            base = [t for t in base if t not in MEGA_ADRS]
        return base[:limit], source_label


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


def extract_ticker_df(batch_raw, ticker):
    """yf.download 일괄 결과에서 개별 티커 OHLCV 안전 추출"""
    if batch_raw is None or batch_raw.empty:
        return pd.DataFrame()
    if isinstance(batch_raw.columns, pd.MultiIndex):
        lvl0 = batch_raw.columns.get_level_values(0)
        lvl1 = batch_raw.columns.get_level_values(1)
        if ticker in lvl0:
            sub = batch_raw[ticker].copy()
        elif ticker in lvl1:
            sub = batch_raw.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    else:
        sub = batch_raw.copy()

    req_cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in sub.columns for c in req_cols):
        return pd.DataFrame()
    sub = sub[req_cols].dropna(subset=["Close", "High", "Low"])
    return normalize_df(sub)


def calc_wilder_rsi(close_series, period=14):
    """증권사 차트 표준 Wilder EMA 기반 RSI"""
    delta = close_series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0, 100.0)


def classify_cnn_score(score):
    if score < 25:
        return "극단적 공포"
    elif score < 45:
        return "공포"
    elif score <= 55:
        return "중립"
    elif score <= 75:
        return "탐욕"
    else:
        return "극단적 탐욕"


def get_cnn_fear_and_greed():
    """CNN Fear & Greed Index 실시간 조회"""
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
            payload = json.loads(resp.read().decode("utf-8"))
        fg = payload.get("fear_and_greed", {})
        score = fg.get("score")
        if score is None:
            return None
        score_val = float(score)
        prev_1w = fg.get("previous_1_week")
        diff_1w = score_val - float(prev_1w) if prev_1w is not None else None
        return {
            "score": score_val,
            "label_kr": classify_cnn_score(score_val),
            "diff_1w": diff_1w
        }
    except Exception:
        return None


def score_single_stock_v2(ticker, df_5y, vix_df, qqq_df, cnn_fg, n_trees=120):
    """단일 종목 V2 ML 매수확률 + 정석 통과/과매도 여부 + ATR 타점 계산"""
    if df_5y is None or df_5y.empty or len(df_5y) < 180:
        return None

    data = df_5y.copy()

    # 1. 이동평균선 및 볼린저 밴드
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
    data["RSI_Chg1"] = data["RSI"] - data["RSI"].shift(1)
    data["RSI_Chg2"] = data["RSI"] - data["RSI"].shift(2)
    data["RSI_Bounce5"] = data["RSI"] - data["RSI"].rolling(5).min()
    data["Band_Pos_Chg2"] = data["Band_Pos"] - data["Band_Pos"].shift(2)
    data["MA20_Slope5"] = (data["MA20"] / data["MA20"].shift(5) - 1.0) * 100.0
    data["MA60_Disp"] = (data["Close"] / data["MA60"] - 1.0) * 100.0
    data["MA120_Disp"] = (data["Close"] / data["MA120"] - 1.0) * 100.0

    # 3. 수급(MFI), 추세강도(ADX), 변동성(ATR14)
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
    tr_s = data["ATR14"].replace(0, np.nan)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / tr_s)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / tr_s)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["ADX14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # 4. 주봉 큰 추세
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

    if qqq_df is not None and not qqq_df.empty:
        q_close = qqq_df["Close"].reindex(data.index).ffill()
        q_ma20 = q_close.rolling(20).mean()
        data["RS_QQQ_10d"] = (data["Close"].pct_change(10) - q_close.pct_change(10)) * 100.0
        data["QQQ_MA20_Disp"] = (q_close / q_ma20 - 1.0) * 100.0
        if data["RS_QQQ_10d"].notna().sum() > 100:
            feature_cols.extend(["RS_QQQ_10d", "QQQ_MA20_Disp"])

    if vix_df is not None and not vix_df.empty:
        data["VIX"] = vix_df["Close"].reindex(data.index).ffill().bfill()
        if data["VIX"].notna().sum() > 100:
            feature_cols.append("VIX")

    # 5. 순수 ATR 파동 정답지 (+2.0 ATR 익절 vs -1.5 ATR 손절, 15거래일)
    closes = data["Close"].values
    highs = data["High"].values
    lows = data["Low"].values
    atrs = data["ATR14"].values
    n = len(data)
    targets = np.full(n, np.nan)

    for i in range(n - HORIZON_DAYS):
        if np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        entry = closes[i]
        tp_p = entry + (atrs[i] * 2.0)
        sl_p = entry - (atrs[i] * 1.5)
        win_flag = None
        for j in range(i + 1, i + HORIZON_DAYS + 1):
            if lows[j] <= sl_p:
                win_flag = 0
                break
            if highs[j] >= tp_p:
                win_flag = 1
                break
        if win_flag is None:
            win_flag = 1 if closes[i + HORIZON_DAYS] > entry else 0
        targets[i] = win_flag

    data["Target"] = targets
    data = data.replace([np.inf, -np.inf], np.nan)

    latest_valid = data.dropna(subset=feature_cols).tail(1)
    train_df = data.dropna(subset=feature_cols + ["Target"])

    if latest_valid.empty or len(train_df) < 120 or train_df["Target"].nunique() < 2:
        return None

    X_all = train_df[feature_cols].values.astype(np.float32)
    y_all = train_df["Target"].astype(np.int8).values
    X_latest = latest_valid[feature_cols].values.astype(np.float32)

    w_all = np.exp(np.linspace(0.0, np.log(3.0), len(X_all)))
    model = RandomForestClassifier(
        n_estimators=n_trees, max_depth=5, min_samples_leaf=12, random_state=42, n_jobs=1
    )
    model.fit(X_all, y_all, sample_weight=w_all)
    ml_buy_prob = float(model.predict_proba(X_latest)[0][1]) * 100.0

    # 6. 최신 수치 및 CNN/VIX 심리 보정 (메인 앱과 동일 공식)
    cur = latest_valid.iloc[0]
    cur_close = float(cur["Close"])
    cur_rsi = float(cur["RSI"])
    cur_bp = float(cur["Band_Pos"])
    ma120_val = float(cur["MA120"]) if pd.notna(cur["MA120"]) else np.nan
    ma120_disp = float(cur["MA120_Disp"]) if pd.notna(cur["MA120_Disp"]) else 0.0
    ma20_slope = float(cur["MA20_Slope5"])
    vix_val = float(cur["VIX"]) if "VIX" in cur and pd.notna(cur["VIX"]) else 20.0
    atr_val = float(cur["ATR14"])

    sentiment_adj = 0.0
    cnn_score = cnn_fg["score"] if cnn_fg else None
    is_oversold = (cur_rsi <= 35.0) or (cur_bp <= 20.0)
    is_overbought = (cur_rsi >= 70.0) or (cur_bp >= 85.0)

    if cnn_score is not None:
        if cnn_score <= 25.0 and is_oversold:
            sentiment_adj += 3.5
        elif cnn_score < 45.0 and is_oversold:
            sentiment_adj += 2.0
        elif cnn_score >= 75.0 and is_overbought:
            sentiment_adj -= 3.5
        elif cnn_score > 60.0 and is_overbought:
            sentiment_adj -= 2.0

    if vix_val >= 28.0:
        sentiment_adj += 1.5 if is_oversold else -1.5

    buy_prob = float(np.clip(ml_buy_prob + sentiment_adj, 5.0, 95.0))

    # V2 정석 추세 통과 여부 (백테스트 +167.3% 기준)
    v2_classic_pass = (
        pd.notna(ma120_val)
        and (cur_close > ma120_val * 1.02)
        and (ma20_slope > 0.0)
        and (buy_prob >= 55.0)
    )
    # 과매도 역발상 반등 후보 여부
    oversold_rebound = (
        pd.notna(ma120_val)
        and (cur_close < ma120_val)
        and is_oversold
        and (buy_prob >= 55.0)
    )

    if buy_prob >= 60.0:
        verdict = "🟢 강력 매수"
    elif buy_prob >= 53.0:
        verdict = "🟢 매수 우위"
    elif buy_prob <= 40.0:
        verdict = "🔴 강력 매도"
    elif buy_prob <= 47.0:
        verdict = "🔴 매도 우위"
    else:
        verdict = "🟡 중립 접전"

    if v2_classic_pass:
        style_tag = "🔥 V2정석"
    elif oversold_rebound:
        style_tag = "⚡ 역발상"
    else:
        style_tag = "➖ 일반"

    tp_price = cur_close + (atr_val * 2.0)
    be_price = cur_close + (atr_val * 1.6)
    sl_price = cur_close - (atr_val * 1.5)
    tp_pct = (tp_price / cur_close - 1.0) * 100.0
    sl_pct = (sl_price / cur_close - 1.0) * 100.0

    return {
        "티커": ticker,
        "판정": verdict,
        "유형": style_tag,
        "매수확률(%)": round(buy_prob, 1),
        "순수ML(%)": round(ml_buy_prob, 1),
        "현재가($)": round(cur_close, 2),
        "120일선 이격(%)": round(ma120_disp, 1),
        "20일 기울기(%)": round(ma20_slope, 2),
        "RSI(14)": round(cur_rsi, 1),
        "밴드%B": round(cur_bp, 1),
        "목표가(+2ATR)": f"${tp_price:.2f} (+{tp_pct:.1f}%)",
        "본절발동(+1.6ATR)": f"${be_price:.2f}",
        "손절가(-1.5ATR)": f"${sl_price:.2f} ({sl_pct:.1f}%)",
        "120일선($)": round(ma120_val, 2) if pd.notna(ma120_val) else np.nan,
        "_v2_classic": v2_classic_pass,
        "_oversold": oversold_rebound,
    }


# ==========================================
# 상단 스캔 설정 영역
# ==========================================
col_set1, col_set2 = st.columns([1.3, 2.0])
with col_set1:
    selected_preset = st.selectbox("스캔할 종목군 선택", list(THEME_PRESETS.keys()), index=0)
with col_set2:
    custom_tickers_str = st.text_input(
        "추가할 관심 티커 (쉼표로 구분, 선택 사항)",
        placeholder="예: IONQ, RKLB, SMCI, SOXL, OKLO"
    )

include_adrs = st.checkbox(
    "시총 상위 스캔 시 미국 상장 초대형 반도체·글로벌 ADR 포함 (TSM, ASML, ARM, NVO)",
    value=True
)

scan_btn = st.button("🚀 매수확률 TOP 종목 일괄 스캔 시작", type="primary", use_container_width=True)

if scan_btn:
    t_start = time.time()
    preset_val = THEME_PRESETS[selected_preset]
    source_note = selected_preset

    if preset_val == "TOP100":
        base_list, source_note = build_top_cap_list(limit=100, include_adrs=include_adrs)
    elif preset_val == "TOP200":
        base_list, source_note = build_top_cap_list(limit=200, include_adrs=include_adrs)
    else:
        base_list = list(preset_val)

    extra_list = [t.strip().upper().replace(".", "-") for t in custom_tickers_str.split(",") if t.strip()]
    target_tickers = list(dict.fromkeys(base_list + extra_list))

    if not target_tickers:
        st.warning("스캔할 티커를 1개 이상 선택하거나 입력해 주세요.")
    else:
        progress_bar = st.progress(0, text="시장 지수(CNN 공포탐욕지수 · VIX · QQQ) 불러오는 중...")
        cnn_fg = get_cnn_fear_and_greed()

        try:
            vix_df = normalize_df(yf.Ticker("^VIX").history(period="5y"))
            current_vix = float(vix_df["Close"].iloc[-1])
        except Exception:
            vix_df = None
            current_vix = None

        try:
            qqq_df = normalize_df(yf.Ticker("QQQ").history(period="5y"))
        except Exception:
            qqq_df = None

        total_n = len(target_tickers)
        n_trees = 120 if total_n >= 80 else 180
        results = []
        failed_tickers = []
        processed = 0

        # 40종목씩 분할 다운로드 및 즉시 계산·메모리 해제 (200종목 안정 처리)
        for chunk_start in range(0, total_n, CHUNK_SIZE):
            chunk = target_tickers[chunk_start: chunk_start + CHUNK_SIZE]
            chunk_end = chunk_start + len(chunk)
            pct_dl = 5 + int((processed / total_n) * 90)
            progress_bar.progress(
                min(pct_dl, 98),
                text=f"주가 다운로드 중 ({chunk_start + 1}~{chunk_end} / {total_n}종목)..."
            )

            try:
                batch_raw = yf.download(
                    tickers=chunk,
                    period="5y",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False
                )
            except Exception:
                batch_raw = None

            for tk in chunk:
                processed += 1
                pct_calc = 5 + int((processed / total_n) * 94)
                progress_bar.progress(
                    min(pct_calc, 99),
                    text=f"[{processed}/{total_n}] {tk} V2 머신러닝 매수확률 계산 중..."
                )

                sub_df = extract_ticker_df(batch_raw, tk)
                if sub_df.empty:
                    try:
                        sub_df = normalize_df(yf.Ticker(tk).history(period="5y"))
                    except Exception:
                        sub_df = pd.DataFrame()

                row_res = score_single_stock_v2(tk, sub_df, vix_df, qqq_df, cnn_fg, n_trees=n_trees)
                if row_res:
                    results.append(row_res)
                else:
                    failed_tickers.append(tk)

            del batch_raw
            gc.collect()

        elapsed_sec = time.time() - t_start
        progress_bar.progress(100, text="스캔 완료!")
        progress_bar.empty()

        if results:
            res_df = pd.DataFrame(results).sort_values(
                by=["매수확률(%)", "순수ML(%)"], ascending=[False, False]
            ).reset_index(drop=True)
            st.session_state["scan_df"] = res_df
            st.session_state["scan_cnn"] = cnn_fg
            st.session_state["scan_vix"] = current_vix
            st.session_state["scan_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            st.session_state["scan_elapsed"] = elapsed_sec
            st.session_state["scan_source"] = source_note
            st.session_state["scan_failed"] = failed_tickers
        else:
            st.error("분석 가능한 종목 데이터가 없습니다. 잠시 후 다시 시도해 주세요.")


# ==========================================
# 스캔 결과 출력 및 실시간 필터링 영역
# ==========================================
if "scan_df" in st.session_state:
    res_df = st.session_state["scan_df"]
    cnn_fg = st.session_state.get("scan_cnn")
    cur_vix = st.session_state.get("scan_vix")
    scan_time = st.session_state.get("scan_time", "")
    scan_elapsed = st.session_state.get("scan_elapsed", 0.0)
    scan_source = st.session_state.get("scan_source", "")
    failed_list = st.session_state.get("scan_failed", [])

    st.divider()
    st.caption(f"📌 스캔 기준: {scan_source} | 소요 시간: {scan_elapsed:.1f}초")

    # 시장 환경 요약 바
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("스캔 완료 종목", f"{len(res_df)}개", delta=f"기준 시각 {scan_time}", delta_color="off")
    v2_pass_cnt = int(res_df["_v2_classic"].sum())
    os_cnt = int(res_df["_oversold"].sum())
    c2.metric("🔥 V2 정석 통과 / ⚡ 역발상", f"{v2_pass_cnt}개 / {os_cnt}개", delta="120일선 추세 vs 과매도 반등", delta_color="off")
    if cnn_fg:
        w_str = f" (1주전 {cnn_fg['diff_1w']:+.1f}p)" if cnn_fg["diff_1w"] is not None else ""
        c3.metric("🧭 CNN 공포탐욕지수", f"{cnn_fg['score']:.1f} / 100", delta=f"{cnn_fg['label_kr']}{w_str}", delta_color="off")
    else:
        c3.metric("🧭 CNN 공포탐욕지수", "조회 지연")
    c4.metric("시장 공포지수(VIX)", f"{cur_vix:.2f}" if cur_vix is not None else "확인 불가")

    # 실시간 필터 컨트롤 (재스캔 없이 즉시 반영)
    f_col1, f_col2 = st.columns([2, 1.2])
    with f_col1:
        filter_mode = st.radio(
            "필터 모드",
            ["전체 랭킹 보기", "🔥 V2 정석 통과주만 (120일선+2% & 20일선↑ & 55%↑)", "⚡ 과매도 역발상 반등주만 (120일선↓ & 과매도 & 55%↑)"],
            horizontal=True
        )
    with f_col2:
        min_prob = st.slider("최소 매수확률(%) 필터", min_value=0, max_value=80, value=55, step=5)

    filtered = res_df[res_df["매수확률(%)"] >= min_prob].copy()
    if filter_mode.startswith("🔥"):
        filtered = filtered[filtered["_v2_classic"]]
    elif filter_mode.startswith("⚡"):
        filtered = filtered[filtered["_oversold"]]

    filtered = filtered.reset_index(drop=True)
    filtered.insert(0, "순위", range(1, len(filtered) + 1))

    # TOP 3 하이라이트 카드
    if not filtered.empty:
        st.subheader(f"🏆 조건 충족 매수확률 TOP {min(3, len(filtered))} (총 {len(filtered)}종목 검색됨)")
        top_cols = st.columns(min(3, len(filtered)))
        for i in range(min(3, len(filtered))):
            row = filtered.iloc[i]
            with top_cols[i]:
                st.info(
                    f"**#{i+1} {row['티커']}** ({row['유형']})  \n"
                    f"### 매수확률 {row['매수확률(%)']:.1f}%  \n"
                    f"현재가 **${row['현재가($)']:.2f}** | 120일선 이격 **{row['120일선 이격(%)']:+.1f}%**  \n"
                    f"🎯 목표: {row['목표가(+2ATR)']}  \n"
                    f"🛡️ 손절: {row['손절가(-1.5ATR)']}"
                )

        # 전체 랭킹 테이블
        display_cols = [
            "순위", "티커", "판정", "유형", "매수확률(%)", "순수ML(%)",
            "현재가($)", "120일선 이격(%)", "20일 기울기(%)", "RSI(14)",
            "목표가(+2ATR)", "본절발동(+1.6ATR)", "손절가(-1.5ATR)", "120일선($)"
        ]
        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "매수확률(%)": st.column_config.ProgressColumn(
                    "매수확률(%)", format="%.1f%%", min_value=0, max_value=100
                ),
                "현재가($)": st.column_config.NumberColumn("현재가($)", format="$%.2f"),
                "120일선($)": st.column_config.NumberColumn("120일선($)", format="$%.2f"),
            }
        )

        st.caption(
            "※ 고속 스캔을 위해 실적발표(어닝) 임박 여부와 5년 EPS 그래프는 제외했습니다. "
            "상위 1~3위 종목은 기존 정밀 분석 앱에서 티커를 검색해 실적발표일과 EPS 추이를 최종 확인하세요."
        )

        csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 스캔 결과 CSV 엑셀 다운로드",
            data=csv_bytes,
            file_name=f"v2_top_scanner_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
    else:
        st.warning("선택한 필터 조건을 만족하는 종목이 없습니다. 최소 매수확률 슬라이더를 낮추거나 '전체 랭킹 보기'로 전환해 보세요.")

    if failed_list:
        st.caption(f"데이터 부족 또는 조회 실패로 제외된 티커 ({len(failed_list)}개): {', '.join(failed_list)}")
