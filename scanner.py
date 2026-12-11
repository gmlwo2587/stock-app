import gc
import os
import re
import sys
import json
import time
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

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
from sklearn.ensemble import RandomForestRegressor

# ==========================================
# V5-Rot 챔피언 엔진 파라미터 (백테스트 검증 원본)
# ==========================================
HORIZON_DAYS = 15        # 15거래일(3주) 뒤 기대수익률(%) 예측
RET_CLIP = 30.0          # 이상치 왜곡 방지 클리핑 (±30%)
TRAIN_WINDOW = 1000      # 직전 4년 롤링 학습
TIME_DECAY_MAX = 2.0     # 최근 데이터 최대 가중치 2배
RANK_WINDOW = 252        # 종목별 최근 1년(252거래일) 상대 백분위
BUY_PCT_TH = 70.0        # 상위 30% 이상 매수
SELL_PCT_TH = 35.0       # 하위 35% 이하 일괄 청산
MIN_EXP_RET = 2.0        # V5-Agree 절대 기대수익 하한선 (+2.0% 초과)
CHUNK_SIZE = 40          # 무료 서버 RAM 안정화용 분할 단위

# V2 일봉 15개 지표 (ADX14, 주봉 제거)
V2_FEATURES = [
    "Band_Pos", "Band_Pos_Chg2", "Band_Width",
    "RSI_Wilder", "RSI_Chg1", "RSI_Chg2", "RSI_Bounce5",
    "MA20_Slope5", "MA60_Disp", "MA120_Disp",
    "Vol_Trend3", "MFI14",
    "RS_QQQ_10d", "QQQ_MA20_Disp", "VIX"
]

# V4 직교 3축 지표
V4_FEATURES = [
    "MA120_Disp",        # 1축: 추세 (120일선 이격도)
    "Vol_Flow",          # 2축: 수급 (ln 5일/20일 거래량 비율)
    "NonPrice_Axis"      # 3축: 비가격 (확정 EPS 서프라이즈 %, 부족 시 VIX 대체)
]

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
    "미국 시가총액 상위 100종목 (약 50~70초)": "TOP100",
    "미국 시가총액 상위 200종목 (약 1분 40초)": "TOP200",
    "V5 백테스트 검증 30종목 풀 (약 20초)": [
        "NVDA", "MU", "AMD", "ASML", "TSM", "AVGO", "QCOM", "AMAT", "LRCX", "TXN",
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NFLX", "ORCL", "CRM",
        "TSLA", "V", "DIS", "GE", "CAT", "ETN", "PWR", "NEE", "LLY", "UNH", "JPM", "COST"
    ],
    "AI · 반도체 핵심주 (12종목)": [
        "NVDA", "MU", "AMD", "ASML", "TSM", "AVGO", "QCOM", "ARM", "LRCX", "AMAT", "MRVL", "SMCI"
    ],
    "AI 전력 · 냉각 · 원전 인프라 (10종목)": [
        "VST", "CEG", "GEV", "VRT", "ETN", "PWR", "SMR", "OKLO", "CCJ", "NEE"
    ],
    "직접 입력만 스캔": []
}

st.set_page_config(page_title="V5-Rot 미국 시총 TOP 200 스캐너", layout="wide")
st.title("🔎 V5-Rot 미국 시가총액 TOP 100/200 실전 스캐너")
st.write(
    "**V5-Rot 챔피언 엔진** (V2 15일봉 회귀 + V4 직교 3축·EPS 회귀 · 2배 가중 · 최근 1년 상대 백분위) | "
    "**고정 5슬롯(종목당 20%) · V5 하위 35% 일괄 청산 · 평균 호흡 1~1.5개월(33.5거래일) 중기 스윙**"
)


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_live_sp500_ranked():
    url = "https://www.slickcharts.com/sp500"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        raw_syms = re.findall(r'/symbol/([A-Z0-9.\-]+)"', html)
        cleaned, seen = [], set()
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
    live_list = fetch_live_sp500_ranked()
    if live_list:
        source_label = "S&P 500 실시간 시총 순위"
        base = list(live_list)
        if include_adrs:
            extra = [t for t in MEGA_ADRS if t not in base]
            base = base[:10] + extra + base[10:]
            source_label += " + 초대형 ADR(TSM·ASML·ARM·NVO)"
        return base[:limit], source_label
    source_label = "내장 미국 시총 TOP 200 리스트"
    base = list(FALLBACK_US_TOP200)
    if not include_adrs:
        base = [t for t in base if t not in MEGA_ADRS]
    return base[:limit], source_label


def normalize_df(df_raw):
    df_out = df_raw.copy()
    if isinstance(df_out.columns, pd.MultiIndex):
        df_out.columns = df_out.columns.get_level_values(0)
    idx = pd.to_datetime(df_out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df_out.index = idx.normalize()
    return df_out[~df_out.index.duplicated(keep="last")].sort_index()


def extract_ticker_df(batch_raw, ticker):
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
    delta = close_series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0, 100.0)


def fetch_earnings_safe(ticker):
    try:
        return ticker, yf.Ticker(ticker).get_earnings_dates(limit=28)
    except Exception:
        return ticker, None


def parse_earnings_meta(ed_df, data_index, vix_series):
    """
    1) V4 비가격 3축(확정 EPS 서프라이즈 %, 발표 다음 날 +1일 반영)
    2) 직전 확정 분기 EPS 서프라이즈(%) 및 발표일
    3) 다음 실적발표일(D-day) 및 어닝 5일 전 블랙아웃 여부
    """
    today_ts = pd.Timestamp(datetime.now().date())
    next_earn_dt = None
    days_to_earn = None
    latest_eps_surp = np.nan
    latest_eps_date = None
    exclude_mask = pd.Series(False, index=data_index)
    non_price_series = vix_series.copy()
    axis_label = "VIX(대체)"

    if ed_df is not None and not ed_df.empty:
        ed_idx = pd.to_datetime(ed_df.index)
        if ed_idx.tz is not None:
            ed_idx = ed_idx.tz_localize(None)
        ed_norm = ed_idx.normalize()

        # 학습 노이즈 제외용 어닝 0~5일 전 마스킹
        for ed in ed_norm.unique():
            diff_days = (ed - data_index).days
            exclude_mask |= (diff_days >= 0) & (diff_days <= 5)

        # 다음 예정 실적발표일(D-day)
        future_dates = sorted([d for d in ed_norm.unique() if d >= today_ts])
        if future_dates:
            next_earn_dt = future_dates[0]
            days_to_earn = int((next_earn_dt - today_ts).days)

        # 과거 확정 EPS 서프라이즈 계산
        if "Reported EPS" in ed_df.columns and "EPS Estimate" in ed_df.columns:
            valid = ed_df[["EPS Estimate", "Reported EPS"]].copy()
            valid.index = ed_norm
            valid = valid.dropna()
            valid = valid[valid.index <= today_ts]
            valid = valid[~valid.index.duplicated(keep="last")].sort_index()

            if not valid.empty:
                est = valid["EPS Estimate"].astype(float)
                rep = valid["Reported EPS"].astype(float)
                surp_pct = ((rep - est) / np.maximum(np.abs(est), 0.05)) * 100.0
                surp_pct = surp_pct.clip(-100.0, 100.0)

                latest_eps_surp = float(surp_pct.iloc[-1])
                latest_eps_date = valid.index[-1].strftime("%Y-%m-%d")

                if len(valid) >= 6:
                    shifted = surp_pct.copy()
                    shifted.index = shifted.index + pd.Timedelta(days=1)
                    aligned = shifted.reindex(data_index, method="ffill")
                    cutoff_pos = max(len(aligned) - RANK_WINDOW, 1)
                    if aligned.iloc[:cutoff_pos].notna().sum() >= 120:
                        non_price_series = aligned
                        axis_label = "EPS"

    return {
        "non_price": non_price_series,
        "axis_label": axis_label,
        "pre_earn_mask": exclude_mask,
        "latest_eps_surp": latest_eps_surp,
        "latest_eps_date": latest_eps_date,
        "next_earn_dt": next_earn_dt.strftime("%Y-%m-%d") if next_earn_dt is not None else "-",
        "days_to_earn": days_to_earn,
        "earn_warning": (days_to_earn is not None and 0 <= days_to_earn <= 5)
    }


def generate_fast_wf_scores(data, wf_idx, feature_cols, max_depth, min_leaf, max_features, n_trees, retrain_step):
    """블록 벡터화 워크포워드 회귀 예측 + 최신 당일 정밀 재학습"""
    m = len(wf_idx)
    scores = np.full(m, np.nan, dtype=np.float64)

    X_mat = data[feature_cols].values.astype(np.float32)
    y_vec = data["Target_Ret"].values.astype(np.float32)
    pre_earn = data["Pre_Earnings"].values
    valid_row = (~np.isnan(X_mat).any(axis=1)) & (~np.isnan(y_vec))

    last_train_t = -999
    for start_k in range(0, m, retrain_step):
        t_train = int(wf_idx[start_k])
        train_end = t_train - HORIZON_DAYS
        train_start = max(0, train_end - TRAIN_WINDOW)
        if train_end <= train_start + 120:
            continue

        mask_clean = valid_row[train_start:train_end] & (~pre_earn[train_start:train_end])
        use_mask = mask_clean if mask_clean.sum() >= 120 else valid_row[train_start:train_end]
        n_tr = int(use_mask.sum())
        if n_tr < 120:
            continue

        X_tr = X_mat[train_start:train_end][use_mask]
        y_tr = y_vec[train_start:train_end][use_mask]
        w = np.exp(np.linspace(0.0, np.log(TIME_DECAY_MAX), n_tr))

        model = RandomForestRegressor(
            n_estimators=n_trees,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features=max_features,
            random_state=42,
            n_jobs=1
        )
        model.fit(X_tr, y_tr, sample_weight=w)
        last_train_t = t_train

        end_k = min(start_k + retrain_step, m)
        blk_idx = wf_idx[start_k:end_k]
        X_blk = X_mat[blk_idx]
        ok_blk = ~np.isnan(X_blk).any(axis=1)
        if ok_blk.any():
            preds = model.predict(X_blk[ok_blk])
            scores[start_k:end_k][ok_blk] = preds

    # 당일 최신 시점(t_last) 정밀 반영 (최신 학습일과 5거래일 이상 차이나면 당일 기준 재학습)
    t_last = int(wf_idx[-1])
    if (t_last - last_train_t >= 5) and (not np.isnan(X_mat[t_last]).any()):
        train_end = t_last - HORIZON_DAYS
        train_start = max(0, train_end - TRAIN_WINDOW)
        mask_clean = valid_row[train_start:train_end] & (~pre_earn[train_start:train_end])
        use_mask = mask_clean if mask_clean.sum() >= 120 else valid_row[train_start:train_end]
        n_tr = int(use_mask.sum())
        if n_tr >= 120:
            X_tr = X_mat[train_start:train_end][use_mask]
            y_tr = y_vec[train_start:train_end][use_mask]
            w = np.exp(np.linspace(0.0, np.log(
