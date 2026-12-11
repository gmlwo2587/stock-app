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
            scores[-1] = float(model.predict(X_mat[t_last].reshape(1, -1))[0])

    return scores


def calc_latest_percentile(score_arr, window=RANK_WINDOW, min_obs=60):
    cur = score_arr[-1]
    if np.isnan(cur):
        return np.nan
    hist = score_arr[max(0, len(score_arr) - window):]
    hist = hist[~np.isnan(hist)]
    if len(hist) < min_obs:
        return np.nan
    return float(((np.sum(hist < cur) + 0.5 * np.sum(hist == cur)) / len(hist)) * 100.0)


def score_single_stock_v5(ticker, df_raw, ed_df, vix_df, qqq_df, n_trees=50, retrain_step=42):
    """단일 종목 V5-Rot 점수 · 1년 백분위 · 어닝/EPS 방어 정보 산출"""
    if df_raw is None or df_raw.empty or len(df_raw) < 420:
        return None

    data = df_raw.copy()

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

    # 2. V2 일봉 15지표 + V4 수급 축
    data["RSI_Wilder"] = calc_wilder_rsi(data["Close"], 14)
    data["RSI_Chg1"] = data["RSI_Wilder"] - data["RSI_Wilder"].shift(1)
    data["RSI_Chg2"] = data["RSI_Wilder"] - data["RSI_Wilder"].shift(2)
    data["RSI_Bounce5"] = data["RSI_Wilder"] - data["RSI_Wilder"].rolling(5).min()
    data["Band_Pos_Chg2"] = data["Band_Pos"] - data["Band_Pos"].shift(2)
    data["MA20_Slope5"] = (data["MA20"] / data["MA20"].shift(5) - 1.0) * 100.0
    data["MA60_Disp"] = (data["Close"] / data["MA60"] - 1.0) * 100.0
    data["MA120_Disp"] = (data["Close"] / data["MA120"] - 1.0) * 100.0

    vol_ma20 = data["Volume"].rolling(20).mean().replace(0, np.nan)
    vol_ma5 = data["Volume"].rolling(5).mean()
    data["Vol_Trend3"] = data["Volume"].rolling(3).mean() / vol_ma20
    data["Vol_Flow"] = np.log((vol_ma5 / vol_ma20).clip(lower=1e-4))

    tp = (data["High"] + data["Low"] + data["Close"]) / 3.0
    rmf = tp * data["Volume"]
    tp_diff = tp.diff()
    pos_mf = rmf.where(tp_diff > 0, 0.0).rolling(14).sum()
    neg_mf = rmf.where(tp_diff < 0, 0.0).rolling(14).sum()
    data["MFI14"] = (100.0 - (100.0 / (1.0 + pos_mf / neg_mf.replace(0, np.nan)))).where(neg_mf != 0, 100.0)

    q_close = qqq_df["Close"].reindex(data.index).ffill()
    q_ma20 = q_close.rolling(20).mean()
    data["RS_QQQ_10d"] = (data["Close"].pct_change(10) - q_close.pct_change(10)) * 100.0
    data["QQQ_MA20_Disp"] = (q_close / q_ma20 - 1.0) * 100.0
    data["VIX"] = vix_df["Close"].reindex(data.index).ffill().bfill()

    # 3. 어닝/EPS 메타데이터 결합
    e_meta = parse_earnings_meta(ed_df, data.index, data["VIX"])
    data["Pre_Earnings"] = e_meta["pre_earn_mask"]
    data["NonPrice_Axis"] = e_meta["non_price"]

    # 4. 15거래일 수익률 정답지 (±30% 클리핑)
    fwd_ret = (data["Close"].shift(-HORIZON_DAYS) / data["Close"] - 1.0) * 100.0
    data["Target_Ret"] = fwd_ret.clip(-RET_CLIP, RET_CLIP)
    data = data.replace([np.inf, -np.inf], np.nan)

    n = len(data)
    wf_start = max(250, n - RANK_WINDOW - 5)
    if n - wf_start < 120:
        return None
    wf_idx = np.arange(wf_start, n)

    s_v2_arr = generate_fast_wf_scores(
        data, wf_idx, V2_FEATURES, max_depth=5, min_leaf=12,
        max_features="sqrt", n_trees=n_trees, retrain_step=retrain_step
    )
    s_v4_arr = generate_fast_wf_scores(
        data, wf_idx, V4_FEATURES, max_depth=4, min_leaf=20,
        max_features=None, n_trees=n_trees, retrain_step=retrain_step
    )
    s_v5_arr = (s_v2_arr + s_v4_arr) / 2.0

    p_v2 = calc_latest_percentile(s_v2_arr, window=RANK_WINDOW)
    p_v4 = calc_latest_percentile(s_v4_arr, window=RANK_WINDOW)
    p_v5 = calc_latest_percentile(s_v5_arr, window=RANK_WINDOW)
    cur_sv2, cur_sv4, cur_sv5 = float(s_v2_arr[-1]), float(s_v4_arr[-1]), float(s_v5_arr[-1])

    if any(np.isnan(x) for x in [p_v2, p_v4, p_v5, cur_sv2, cur_sv4, cur_sv5]):
        return None

    # V5-Agree 매수 합의 & V5-Rot 청산 판정
    v5_agree = (p_v2 >= BUY_PCT_TH) and (p_v4 >= BUY_PCT_TH) and (cur_sv2 > MIN_EXP_RET) and (cur_sv4 > MIN_EXP_RET)
    v5_exit = (p_v5 <= SELL_PCT_TH)
    earn_warn = e_meta["earn_warning"]

    if v5_agree and not earn_warn:
        signal_tag = "🟢 V5-Agree 매수"
    elif v5_agree and earn_warn:
        signal_tag = "🟡 합의(어닝주의)"
    elif v5_exit:
        signal_tag = "🔴 청산구간(35%↓)"
    else:
        signal_tag = "➖ 관망/보유유지"

    if earn_warn:
        earn_badge = f"⚠️ 어닝 D-{e_meta['days_to_earn']}"
    elif e_meta["days_to_earn"] is not None:
        earn_badge = f"✅ 안전 (D-{e_meta['days_to_earn']})"
    else:
        earn_badge = "➖ 일정없음"

    cur = data.iloc[-1]
    eps_val = e_meta["latest_eps_surp"]

    return {
        "티커": ticker,
        "시그널": signal_tag,
        "어닝경고": earn_badge,
        "V5기대수익(%)": round(cur_sv5, 2),
        "V5백분위": round(p_v5, 1),
        "V2백분위": round(p_v2, 1),
        "V2예측(%)": round(cur_sv2, 2),
        "V4백분위": round(p_v4, 1),
        "V4예측(%)": round(cur_sv4, 2),
        "직전EPS서프(%)": round(eps_val, 1) if pd.notna(eps_val) else np.nan,
        "3축기준": e_meta["axis_label"],
        "현재가($)": round(float(cur["Close"]), 2),
        "120일선 이격(%)": round(float(cur["MA120_Disp"]), 1) if pd.notna(cur["MA120_Disp"]) else np.nan,
        "RSI(14)": round(float(cur["RSI_Wilder"]), 1) if pd.notna(cur["RSI_Wilder"]) else np.nan,
        "_v5_agree": v5_agree,
        "_v5_agree_safe": v5_agree and (not earn_warn),
        "_v5_exit": v5_exit,
        "_earn_warn": earn_warn,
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
        placeholder="예: IONQ, RKLB, SMCI, OKLO, PLTR"
    )

include_adrs = st.checkbox(
    "시총 상위 스캔 시 미국 상장 초대형 반도체·글로벌 ADR 포함 (TSM, ASML, ARM, NVO)",
    value=True
)

scan_btn = st.button("🚀 V5-Rot 매수후보 일괄 스캔 시작", type="primary", use_container_width=True)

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
        start_str = (datetime.now() - timedelta(days=365 * 6)).strftime("%Y-%m-%d")
        progress_bar = st.progress(0, text="시장 기준 데이터(VIX · QQQ) 6년 치 불러오는 중...")

        try:
            vix_df = normalize_df(yf.Ticker("^VIX").history(start=start_str))
            qqq_df = normalize_df(yf.Ticker("QQQ").history(start=start_str))
            current_vix = float(vix_df["Close"].iloc[-1])
        except Exception as e:
            st.error(f"시장 기준 데이터(VIX/QQQ) 조회 실패: {e}")
            st.stop()

        total_n = len(target_tickers)
        n_trees = 45 if total_n >= 80 else 60
        retrain_step = 42 if total_n >= 80 else 21

        results, failed_tickers = [], []
        processed = 0

        for chunk_start in range(0, total_n, CHUNK_SIZE):
            chunk = target_tickers[chunk_start: chunk_start + CHUNK_SIZE]
            chunk_end = chunk_start + len(chunk)
            pct_dl = 5 + int((processed / total_n) * 90)
            progress_bar.progress(
                min(pct_dl, 96),
                text=f"주가 및 분기 EPS 일괄 다운로드 중 ({chunk_start + 1}~{chunk_end} / {total_n}종목)..."
            )

            try:
                batch_raw = yf.download(
                    tickers=chunk,
                    start=start_str,
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False
                )
            except Exception:
                batch_raw = None

            # 분기 EPS 및 다음 어닝 일정 병렬 수집
            earn_map = {}
            with ThreadPoolExecutor(max_workers=6) as ex:
                for tk_e, ed_e in ex.map(fetch_earnings_safe, chunk):
                    earn_map[tk_e] = ed_e

            for tk in chunk:
                processed += 1
                pct_calc = 5 + int((processed / total_n) * 94)
                progress_bar.progress(
                    min(pct_calc, 99),
                    text=f"[{processed}/{total_n}] {tk} V5-Rot(V2+V4) 회귀 점수 및 백분위 계산 중..."
                )

                sub_df = extract_ticker_df(batch_raw, tk)
                if sub_df.empty:
                    try:
                        sub_df = normalize_df(yf.Ticker(tk).history(start=start_str))
                    except Exception:
                        sub_df = pd.DataFrame()

                row_res = score_single_stock_v5(
                    tk, sub_df, earn_map.get(tk), vix_df, qqq_df,
                    n_trees=n_trees, retrain_step=retrain_step
                )
                if row_res:
                    results.append(row_res)
                else:
                    failed_tickers.append(tk)

            del batch_raw, earn_map
            gc.collect()

        elapsed_sec = time.time() - t_start
        progress_bar.progress(100, text="스캔 완료!")
        progress_bar.empty()

        if results:
            # V5-Agree 안전 매수 후보 최우선 -> V5 기대수익률 높은 순 정렬
            res_df = pd.DataFrame(results).sort_values(
                by=["_v5_agree_safe", "_v5_agree", "V5기대수익(%)", "V5백분위"],
                ascending=[False, False, False, False]
            ).reset_index(drop=True)
            st.session_state["v5_scan_df"] = res_df
            st.session_state["v5_scan_vix"] = current_vix
            st.session_state["v5_scan_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            st.session_state["v5_scan_elapsed"] = elapsed_sec
            st.session_state["v5_scan_source"] = source_note
            st.session_state["v5_scan_failed"] = failed_tickers
        else:
            st.error("분석 가능한 종목 데이터가 없습니다. 잠시 후 다시 시도해 주세요.")


# ==========================================
# 스캔 결과 출력 및 실시간 필터링
# ==========================================
if "v5_scan_df" in st.session_state:
    res_df = st.session_state["v5_scan_df"]
    cur_vix = st.session_state.get("v5_scan_vix")
    scan_time = st.session_state.get("v5_scan_time", "")
    scan_elapsed = st.session_state.get("v5_scan_elapsed", 0.0)
    scan_source = st.session_state.get("v5_scan_source", "")
    failed_list = st.session_state.get("v5_scan_failed", [])

    st.divider()
    st.caption(
        f"📌 스캔 기준: {scan_source} | 소요 시간: {scan_elapsed:.1f}초 | "
        f"운용 원칙: 고정 5슬롯(종목당 20%) · 빈 슬롯 발생 시 V5 기대수익 최상위 순 진입 · V5 하위 35% 일괄 청산"
    )

    agree_safe_cnt = int(res_df["_v5_agree_safe"].sum())
    agree_all_cnt = int(res_df["_v5_agree"].sum())
    exit_cnt = int(res_df["_v5_exit"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("스캔 완료 종목", f"{len(res_df)}개", delta=f"기준 {scan_time}", delta_color="off")
    c2.metric("🟢 V5-Agree 매수 (어닝안전)", f"{agree_safe_cnt}개", delta=f"어닝임박 포함 {agree_all_cnt}개", delta_color="off")
    c3.metric("🔴 보유 시 청산 경고 (35%↓)", f"{exit_cnt}개", delta="V5 하위 35% 이탈 종목", delta_color="off")
    c4.metric("현재 VIX 공포지수", f"{cur_vix:.2f}" if cur_vix is not None else "-")

    f_col1, f_col2 = st.columns([2.2, 1.0])
    with f_col1:
        filter_mode = st.radio(
            "필터 모드",
            [
                "🟢 V5-Agree 매수 후보만 (어닝 5일 전 제외)",
                "🟡 V5-Agree 전체 (어닝 임박 포함)",
                "🔴 보유 시 청산 경고 (V5 백분위 ≤ 35%)",
                "전체 종목 랭킹 보기"
            ],
            horizontal=True
        )
    with f_col2:
        min_eps_only = st.checkbox("직전 분기 EPS 서프라이즈 플러스(+)만 보기", value=False)

    filtered = res_df.copy()
    if filter_mode.startswith("🟢"):
        filtered = filtered[filtered["_v5_agree_safe"]]
    elif filter_mode.startswith("🟡"):
        filtered = filtered[filtered["_v5_agree"]]
    elif filter_mode.startswith("🔴"):
        filtered = filtered[filtered["_v5_exit"]].sort_values(by="V5백분위", ascending=True)

    if min_eps_only:
        filtered = filtered[filtered["직전EPS서프(%)"].fillna(-999) > 0]

    filtered = filtered.reset_index(drop=True)
    filtered.insert(0, "순위", range(1, len(filtered) + 1))

    if not filtered.empty:
        # 매수 후보 TOP 5 슬롯 하이라이트
        if filter_mode.startswith("🟢") or filter_mode.startswith("🟡"):
            top_k = min(3, len(filtered))
            st.subheader(f"🏆 V5-Rot 빈 슬롯 최우선 진입 후보 TOP {top_k} (총 {len(filtered)}종목 충족)")
            top_cols = st.columns(top_k)
            for i in range(top_k):
                row = filtered.iloc[i]
                eps_txt = f"{row['직전EPS서프(%)']:+.1f}%" if pd.notna(row["직전EPS서프(%)"]) else "데이터없음"
                with top_cols[i]:
                    st.info(
                        f"**#{i+1} {row['티커']}** | {row['어닝경고']}  \n"
                        f"### V5 기대수익 {row['V5기대수익(%)']:+.2f}% (백분위 {row['V5백분위']:.1f}%)  \n"
                        f"현재가 **${row['현재가($)']:.2f}** | 직전 EPS 서프라이즈 **{eps_txt}**  \n"
                        f"V2: **{row['V2백분위']:.1f}%** ({row['V2예측(%)']:+.1f}%) / "
                        f"V4: **{row['V4백분위']:.1f}%** ({row['V4예측(%)']:+.1f}%)"
                    )

        display_cols = [
            "순위", "티커", "시그널", "어닝경고",
            "V5기대수익(%)", "V5백분위", "V2백분위", "V2예측(%)", "V4백분위", "V4예측(%)",
            "직전EPS서프(%)", "3축기준", "현재가($)", "120일선 이격(%)", "RSI(14)"
        ]
        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "V5백분위": st.column_config.ProgressColumn("V5백분위", format="%.1f%%", min_value=0, max_value=100),
                "V2백분위": st.column_config.NumberColumn("V2백분위", format="%.1f%%"),
                "V4백분위": st.column_config.NumberColumn("V4백분위", format="%.1f%%"),
                "현재가($)": st.column_config.NumberColumn("현재가($)", format="$%.2f"),
            }
        )

        st.caption(
            "※ V5-Rot 실전 운용 가이드: 총자산 5분할(종목당 20%) 고정 · 평균 호흡 1~1.5개월(33.5거래일) 중기 스윙 · "
            "진입 전 정밀 분석 앱(app.py)에서 직전 분기 EPS 추이와 미보유/보유 중 상세 전략을 최종 확인하세요."
        )

        csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 V5-Rot 스캔 결과 CSV 다운로드",
            data=csv_bytes,
            file_name=f"v5_rot_scanner_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )
    else:
        st.warning("현재 조건을 충족하는 종목이 없습니다. '전체 종목 랭킹 보기'로 전환해 상위 종목의 V5 백분위를 확인하세요.")

    if failed_list:
        st.caption(f"상장 기간 부족(420거래일 미만) 또는 조회 실패로 제외된 티커 ({len(failed_list)}개): {', '.join(failed_list)}")
