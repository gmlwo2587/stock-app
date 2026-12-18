import gc
import os
import re
import sys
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
# V5-Rot 미국장 챔피언 엔진 파라미터 (백테스트 검증 원본)
# ==========================================
HORIZON_DAYS = 15        # 15거래일(3주) 뒤 기대수익률(%) 예측
RET_CLIP = 30.0          # 이상치 왜곡 방지 클리핑 (±30%)
TRAIN_WINDOW = 1000      # 직전 4년 롤링 학습
TIME_DECAY_MAX = 2.0     # 최근 데이터 최대 가중치 2배
RANK_WINDOW = 252        # 종목별 최근 1년(252거래일) 상대 백분위
BUY_PCT_TH = 70.0        # 상위 30% 이상 매수
SELL_PCT_TH = 35.0       # 하위 35% 이하 일괄 청산
MIN_EXP_RET = 2.0        # V5-Agree 절대 기대수익 하한선 (+2.0% 초과)
CHUNK_SIZE = 40          # 스트림릿 무료 서버 RAM 안정화 분할 단위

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

st.set_page_config(page_title="V5-Rot 미국장 스캐너 & 정밀분석", layout="wide")
st.title("🇺🇸 V5-Rot 미국장(US) 스캐너 & 정밀 분석기")
st.write(
    "**V5-Rot 챔피언 엔진** (6년 백테스트 +656.8% · 승률 65.1% · PF 2.99) | "
    "**고정 5슬롯(종목당 20%) · V5 하위 35% 일괄 청산 · 평균 호흡 1~1.5개월(33.5거래일) 중기 스윙**"
)

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_live_sp500_ranked():
    url = "https://www.slickcharts.com/sp500"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        import requests
        resp = requests.get(url, headers=headers, timeout=12)
        resp.raise_for_status()
        html = resp.text
    except ImportError:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

    if "<tbody>" not in html:
        raise RuntimeError("Slickcharts 순위표(tbody)를 찾지 못했습니다.")
    body_html = html.split("<tbody>", 1)[1].split("</tbody>", 1)[0]

    raw_syms = re.findall(r'href="/symbol/([A-Za-z0-9.\-]+)"', body_html)
    cleaned, seen = [], set()
    for sym in raw_syms:
        yf_sym = sym.replace(".", "-").upper()
        if (not yf_sym) or (yf_sym in DUPLICATE_CLASSES) or (yf_sym in seen):
            continue
        seen.add(yf_sym)
        cleaned.append(yf_sym)

    if len(cleaned) < 200:
        raise RuntimeError(f"실시간 수집 종목 수 부족 ({len(cleaned)}개)")
    return cleaned, datetime.now().strftime("%Y-%m-%d %H:%M")


def build_top_cap_list(limit=100, include_adrs=True):
    try:
        live_list, fetched_at = fetch_live_sp500_ranked()
        source_label = f"S&P 500 실시간 시총 순위 (갱신: {fetched_at})"
        base = list(live_list)
        if include_adrs:
            extra = [t for t in MEGA_ADRS if t not in base]
            base = base[:10] + extra + base[10:]
            source_label += " + 초대형 ADR(TSM·ASML·ARM·NVO)"
        return base[:limit], source_label
    except Exception as e:
        st.warning(f"⚠️ 실시간 시총 순위 조회 실패로 이번 스캔만 고정 백업 리스트를 사용합니다. (사유: {e})")
        source_label = "내장 미국 시총 TOP 200 고정 백업 리스트"
        base = list(FALLBACK_US_TOP200)
        if not include_adrs:
            base = [t for t in base if t not in MEGA_ADRS]
        return base[:limit], source_label



def normalize_df(df_raw):
    if df_raw is None or df_raw.empty:
        return pd.DataFrame()
    df_out = df_raw.copy()
    if isinstance(df_out.columns, pd.MultiIndex):
        df_out.columns = df_out.columns.get_level_values(0)
    idx = pd.to_datetime(df_out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df_out.index = idx.normalize()
    df_out = df_out[~df_out.index.duplicated(keep="last")].sort_index()
    if "Close" in df_out.columns:
        df_out = df_out[df_out["Close"] > 0]
    return df_out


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


@st.cache_data(ttl=1800, show_spinner=False)
def load_us_benchmarks(start_str):
    vix_df = normalize_df(yf.Ticker("^VIX").history(start=start_str))
    qqq_df = normalize_df(yf.Ticker("QQQ").history(start=start_str))
    return vix_df, qqq_df


def fetch_earnings_safe(ticker):
    try:
        return ticker, yf.Ticker(ticker).get_earnings_dates(limit=28)
    except Exception:
        return ticker, None


def parse_earnings_meta(ed_df, data_index, vix_series, build_history=False, cutoff_mult=1):
    today_ts = pd.Timestamp(datetime.now().date())
    next_earn_dt = None
    days_to_earn = None
    latest_eps_surp = np.nan
    latest_eps_date = "-"
    eps_history_df = pd.DataFrame()
    exclude_mask = pd.Series(False, index=data_index)
    non_price_series = vix_series.copy()
    axis_label = "VIX(대체)"
    axis_label_detail = "VIX (과거 EPS 데이터 부족 대체)"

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
                surp_clipped = surp_pct.clip(-100.0, 100.0)

                latest_eps_surp = float(surp_clipped.iloc[-1])
                latest_eps_date = valid.index[-1].strftime("%Y-%m-%d")

                if build_history:
                    eps_history_df = pd.DataFrame({
                        "발표일": valid.index.strftime("%Y-%m-%d"),
                        "추정 EPS($)": est.round(2).values,
                        "실제 EPS($)": rep.round(2).values,
                        "서프라이즈(%)": surp_pct.round(1).values,
                        "결과": [
                            "🟢 어닝비트" if v > 0 else ("🔴 어닝쇼크" if v < 0 else "➖ 부합")
                            for v in surp_pct.values
                        ]
                    }).iloc[::-1].head(8).reset_index(drop=True)

                if len(valid) >= 6:
                    shifted = surp_clipped.copy()
                    shifted.index = shifted.index + pd.Timedelta(days=1)
                    aligned = shifted.reindex(data_index, method="ffill")
                    cutoff_pos = max(len(aligned) - RANK_WINDOW * cutoff_mult, 1)
                    if aligned.iloc[:cutoff_pos].notna().sum() >= 120:
                        non_price_series = aligned
                        axis_label = "EPS"
                        axis_label_detail = "확정 EPS 서프라이즈(%)"

    return {
        "non_price": non_price_series,
        "axis_label": axis_label,
        "axis_label_detail": axis_label_detail,
        "pre_earn_mask": exclude_mask,
        "latest_eps_surp": latest_eps_surp,
        "latest_eps_date": latest_eps_date,
        "eps_history_df": eps_history_df,
        "next_earn_dt": next_earn_dt.strftime("%Y-%m-%d") if next_earn_dt is not None else "일정 미정",
        "days_to_earn": days_to_earn,
        "earn_warning": (days_to_earn is not None and 0 <= days_to_earn <= 5)
    }


def build_us_features(df_raw, ed_df, vix_df, qqq_df, build_history=False, cutoff_mult=1):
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

    vol_clean = data["Volume"].replace(0, np.nan).ffill().bfill()
    vol_ma20 = vol_clean.rolling(20).mean().replace(0, np.nan)
    vol_ma5 = vol_clean.rolling(5).mean()
    data["Vol_Trend3"] = vol_clean.rolling(3).mean() / vol_ma20
    data["Vol_Flow"] = np.log((vol_ma5 / vol_ma20).clip(lower=1e-4))

    tp = (data["High"] + data["Low"] + data["Close"]) / 3.0
    rmf = tp * vol_clean
    tp_diff = tp.diff()
    pos_mf = rmf.where(tp_diff > 0, 0.0).rolling(14).sum()
    neg_mf = rmf.where(tp_diff < 0, 0.0).rolling(14).sum()
    data["MFI14"] = (100.0 - (100.0 / (1.0 + pos_mf / neg_mf.replace(0, np.nan)))).where(neg_mf != 0, 100.0)

    q_close = qqq_df["Close"].reindex(data.index).ffill().bfill()
    q_ma20 = q_close.rolling(20).mean()
    data["RS_QQQ_10d"] = (data["Close"].pct_change(10) - q_close.pct_change(10)) * 100.0
    data["QQQ_MA20_Disp"] = (q_close / q_ma20 - 1.0) * 100.0
    data["VIX"] = vix_df["Close"].reindex(data.index).ffill().bfill()

    # 3. 어닝/EPS 메타데이터 결합
    e_meta = parse_earnings_meta(
        ed_df, data.index, data["VIX"],
        build_history=build_history, cutoff_mult=cutoff_mult
    )
    data["Pre_Earnings"] = e_meta["pre_earn_mask"]
    data["NonPrice_Axis"] = e_meta["non_price"]

    # 4. 15거래일 수익률 정답지 (±30% 클리핑)
    fwd_ret = (data["Close"].shift(-HORIZON_DAYS) / data["Close"] - 1.0) * 100.0
    data["Target_Ret"] = fwd_ret.clip(-RET_CLIP, RET_CLIP)
    return data.replace([np.inf, -np.inf], np.nan), e_meta


def generate_wf_scores(data, wf_idx, feature_cols, max_depth, min_leaf, max_features, n_trees, retrain_step):
    """블록 벡터화 워크포워드 회귀 예측 + 당일 최신 정밀 재학습"""
    m = len(wf_idx)
    if m == 0:
        return np.array([], dtype=np.float64)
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
            scores[start_k:end_k][ok_blk] = model.predict(X_blk[ok_blk])

    # 당일 최신 시점 정밀 재학습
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
    if len(score_arr) == 0 or np.isnan(score_arr[-1]):
        return np.nan
    cur = score_arr[-1]
    hist = score_arr[max(0, len(score_arr) - window):]
    hist = hist[~np.isnan(hist)]
    if len(hist) < min_obs:
        return np.nan
    return float(((np.sum(hist < cur) + 0.5 * np.sum(hist == cur)) / len(hist)) * 100.0)


def calc_rolling_percentile_series(score_series, window=RANK_WINDOW, min_obs=60):
    vals = score_series.values
    n = len(vals)
    pcts = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        cur = vals[i]
        if np.isnan(cur):
            continue
        hist = vals[max(0, i - window + 1):i + 1]
        hist = hist[~np.isnan(hist)]
        if len(hist) >= min_obs:
            pcts[i] = ((np.sum(hist < cur) + 0.5 * np.sum(hist == cur)) / len(hist)) * 100.0
    return pd.Series(pcts, index=score_series.index)


def score_single_stock_v5(ticker, df_raw, ed_df, vix_df, qqq_df, n_trees=50, retrain_step=42):
    if df_raw is None or df_raw.empty or len(df_raw) < 420:
        return None

    data, e_meta = build_us_features(
        df_raw, ed_df, vix_df, qqq_df, build_history=False, cutoff_mult=1
    )
    n = len(data)
    wf_start = max(250, n - RANK_WINDOW - 5)
    if n - wf_start < 120:
        return None
    wf_idx = np.arange(wf_start, n)

    s_v2_arr = generate_wf_scores(
        data, wf_idx, V2_FEATURES, max_depth=5, min_leaf=12,
        max_features="sqrt", n_trees=n_trees, retrain_step=retrain_step
    )
    s_v4_arr = generate_wf_scores(
        data, wf_idx, V4_FEATURES, max_depth=4, min_leaf=20,
        max_features=None, n_trees=n_trees, retrain_step=retrain_step
    )
    s_v5_arr = (s_v2_arr + s_v4_arr) / 2.0

    p_v2 = calc_latest_percentile(s_v2_arr)
    p_v4 = calc_latest_percentile(s_v4_arr)
    p_v5 = calc_latest_percentile(s_v5_arr)
    cur_sv2, cur_sv4, cur_sv5 = float(s_v2_arr[-1]), float(s_v4_arr[-1]), float(s_v5_arr[-1])

    if any(np.isnan(x) for x in [p_v2, p_v4, p_v5, cur_sv2, cur_sv4, cur_sv5]):
        return None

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


def analyze_ticker_v5(ticker):
    start_str = (datetime.now() - timedelta(days=365 * 6 + 60)).strftime("%Y-%m-%d")
    vix_df, qqq_df = load_us_benchmarks(start_str)

    stock_obj = yf.Ticker(ticker)
    raw = stock_obj.history(start=start_str, auto_adjust=True)
    df_norm = normalize_df(raw)
    if df_norm.empty or len(df_norm) < 420:
        return None, "상장 기간이 짧거나(420거래일 미만) 야후 파이낸스 데이터를 불러올 수 없습니다."

    try:
        ed_df = stock_obj.get_earnings_dates(limit=32)
    except Exception:
        ed_df = None

    data, e_meta = build_us_features(
        df_norm, ed_df, vix_df, qqq_df, build_history=True, cutoff_mult=2
    )

    n = len(data)
    wf_start = max(250, n - RANK_WINDOW * 2)
    wf_idx = np.arange(wf_start, n)

    s_v2_arr = generate_wf_scores(
        data, wf_idx, V2_FEATURES, max_depth=5, min_leaf=12,
        max_features="sqrt", n_trees=100, retrain_step=21
    )
    s_v4_arr = generate_wf_scores(
        data, wf_idx, V4_FEATURES, max_depth=4, min_leaf=20,
        max_features=None, n_trees=100, retrain_step=21
    )
    s_v5_arr = (s_v2_arr + s_v4_arr) / 2.0

    idx_wf = data.index[wf_idx]
    s_v2 = pd.Series(s_v2_arr, index=idx_wf)
    s_v4 = pd.Series(s_v4_arr, index=idx_wf)
    s_v5 = pd.Series(s_v5_arr, index=idx_wf)

    p_v2 = calc_rolling_percentile_series(s_v2, window=RANK_WINDOW)
    p_v4 = calc_rolling_percentile_series(s_v4, window=RANK_WINDOW)
    p_v5 = calc_rolling_percentile_series(s_v5, window=RANK_WINDOW)

    hist_df = pd.DataFrame({
        "Close": data["Close"].reindex(idx_wf),
        "MA120": data["MA120"].reindex(idx_wf),
        "s_v2": s_v2, "s_v4": s_v4, "s_v5": s_v5,
        "p_v2": p_v2, "p_v4": p_v4, "p_v5": p_v5
    }).dropna(subset=["p_v2", "p_v4", "p_v5"])

    if hist_df.empty:
        return None, "유효한 V5 백분위 이력을 산출하지 못했습니다."

    return {
        "ticker": ticker,
        "hist": hist_df,
        "latest": data.iloc[-1],
        "latest_dt": data.index[-1].strftime("%Y-%m-%d"),
        "s_v2": float(hist_df["s_v2"].iloc[-1]),
        "s_v4": float(hist_df["s_v4"].iloc[-1]),
        "s_v5": float(hist_df["s_v5"].iloc[-1]),
        "p_v2": float(hist_df["p_v2"].iloc[-1]),
        "p_v4": float(hist_df["p_v4"].iloc[-1]),
        "p_v5": float(hist_df["p_v5"].iloc[-1]),
        "e_meta": e_meta
    }, None


def build_dual_view_strategies(res, avg_buy_price=0.0):
    sv2, sv4, sv5 = res["s_v2"], res["s_v4"], res["s_v5"]
    pv2, pv4, pv5 = res["p_v2"], res["p_v4"], res["p_v5"]
    cur_close = float(res["latest"]["Close"])
    ma120_disp = float(res["latest"]["MA120_Disp"]) if pd.notna(res["latest"]["MA120_Disp"]) else 0.0
    rsi_val = float(res["latest"]["RSI_Wilder"]) if pd.notna(res["latest"]["RSI_Wilder"]) else 50.0
    e_meta = res["e_meta"]
    earn_warn = e_meta["earn_warning"]
    days_to_earn = e_meta["days_to_earn"]
    eps_surp = e_meta["latest_eps_surp"]

    cond_pv2 = pv2 >= BUY_PCT_TH
    cond_pv4 = pv4 >= BUY_PCT_TH
    cond_sv2 = sv2 > MIN_EXP_RET
    cond_sv4 = sv4 > MIN_EXP_RET
    v5_agree = cond_pv2 and cond_pv4 and cond_sv2 and cond_sv4

    # 1) 미보유 중 (신규 진입 관점)
    unheld_reasons = []
    if v5_agree and not earn_warn:
        unheld_level = "success"
        unheld_action = "🟢 매수 진입 권장 (1슬롯 · 총자산의 20%)"
        unheld_reasons.append(
            f"**V5-Agree 4대 조건 만장일치 통과:** 단기 V2(백분위 **{pv2:.1f}%**, 예측 **{sv2:+.2f}%**)와 "
            f"중기·실적 V4(백분위 **{pv4:.1f}%**, 예측 **{sv4:+.2f}%**)가 모두 최근 1년 상위 30% + 기대수익 +2%를 돌파했습니다."
        )
        unheld_reasons.append(
            f"**어닝 지뢰 안전:** 다음 실적발표까지 **{days_to_earn}일** 이상 여유(일정: {e_meta['next_earn_dt']})가 있어 "
            f"단기 갭하락 블랙아웃(D-5)을 비켜간 상태입니다."
            if days_to_earn is not None else
            "**어닝 블랙아웃 해당 없음:** 5일 이내 예정된 실적발표가 확인되지 않아 진입 가능합니다."
        )
        if pd.notna(eps_surp):
            if eps_surp > 0:
                unheld_reasons.append(f"**펀더멘털 뒷받침:** 직전 분기 확정 EPS 서프라이즈가 **{eps_surp:+.1f}%**로 어닝 비트를 기록 중입니다.")
            else:
                unheld_reasons.append(f"**참고(실적 확인):** 직전 분기 EPS 서프라이즈가 **{eps_surp:+.1f}%**로 마이너스이므로, 다른 매수 후보가 있다면 EPS 플러스 종목을 우선하세요.")
        unheld_reasons.append("**운용 호흡 안내:** 매수 후 평균 보유 기간은 **1~1.5개월(33.5거래일)**입니다. 섣부른 단기 손절 대신 **V5 백분위 35% 이탈 시 일괄 청산** 원칙을 따르세요.")

    elif v5_agree and earn_warn:
        unheld_level = "warning"
        unheld_action = f"🟡 신규 진입 보류 (어닝 D-{days_to_earn} 임박)"
        unheld_reasons.append(
            f"**V5-Agree 조건은 모두 충족** (V5 기대수익 **{sv5:+.2f}%**, 백분위 **{pv5:.1f}%**)했으나, "
            f"실적발표일({e_meta['next_earn_dt']})이 **D-{days_to_earn}**로 5일 이내입니다."
        )
        unheld_reasons.append(
            "**보류 이유:** 실적발표 직전 진입은 통계적 우위가 아닌 갭상승·갭하락 복불복 영역입니다. "
            "발표 직후 주가 변동성과 신규 EPS 서프라이즈가 확정된 다음 날 다시 확인하고 진입하세요."
        )

    elif pv5 <= SELL_PCT_TH:
        unheld_level = "error"
        unheld_action = "🔴 매수 금지 (V5 청산·약세 구간)"
        unheld_reasons.append(
            f"**V5 백분위가 {pv5:.1f}%**로 최근 1년 하위 35% 청산 구간에 빠져 있습니다(V5 기대수익 **{sv5:+.2f}%**)."
        )
        unheld_reasons.append(
            "**금지 이유:** 현재는 기존 보유자도 전량 탈출해야 하는 자리입니다. '많이 빠졌으니 싸 보인다'며 떨어지는 칼날을 잡으면 승률이 급락합니다."
        )

    else:
        unheld_level = "info"
        unheld_action = "⚪ 관망 (매수 조건 미충족 · 현금 보유)"
        missing = []
        if not cond_pv2:
            missing.append(f"V2 백분위 부족 ({pv2:.1f}% < 70%)")
        if not cond_pv4:
            missing.append(f"V4 백분위 부족 ({pv4:.1f}% < 70%)")
        if not cond_sv2:
            missing.append(f"V2 기대수익 미달 ({sv2:+.2f}% ≤ +2.0%)")
        if not cond_sv4:
            missing.append(f"V4 기대수익 미달 ({sv4:+.2f}% ≤ +2.0%)")
        unheld_reasons.append("**미충족 항목:** " + " / ".join(missing))
        unheld_reasons.append(
            f"**관망 이유:** V5-Rot의 65% 승률은 단기(V2)와 중기·실적(V4)이 동시에 동의하는 확실한 자리만 골라 먹을 때 나옵니다. "
            f"현재 V5 백분위(**{pv5:.1f}%**)는 애매한 중립 구간이므로 억지 진입 대신 스캐너 탭에서 4개 조건을 모두 깬 종목을 찾으세요."
        )
        if earn_warn:
            unheld_reasons.append(f"**추가 주의:** 어닝 발표가 **D-{days_to_earn}**로 임박해 변동성 위험도 큽니다.")

    # 2) 보유 중 (홀딩 / 50% 비중축소 / 전액 청산 관점)
    pnl_pct = ((cur_close / avg_buy_price) - 1.0) * 100.0 if avg_buy_price > 0 else None
    is_loss = (pnl_pct is not None and pnl_pct < 0)
    is_profit = (pnl_pct is not None and pnl_pct >= 0)
    exit_word = "전액 손절" if is_loss else ("전량 익절" if is_profit else "전량 청산(익절/손절)")
    half_word = "50% 부분 손절" if is_loss else ("50% 부분 익절" if is_profit else "50% 비중 축소(부분 매도)")

    held_reasons = []
    if pv5 <= SELL_PCT_TH:
        held_level = "error"
        held_action = f"🔴 {exit_word} 즉시 집행 (100% 매도)"
        held_reasons.append(
            f"**V5-Rot 핵심 청산선 붕괴:** V5 합산 백분위가 **{pv5:.1f}%**로 최근 1년 하위 **35% 이하**로 내려왔습니다 "
            f"(V5 15일 기대수익 **{sv5:+.2f}%**)."
        )
        held_reasons.append(
            f"**전량 매도 이유:** 단기 V2(**{pv2:.1f}%**)와 중기·실적 V4(**{pv4:.1f}%**)를 합친 상승 에너지가 꺾였습니다. "
            f"백테스트에서 이 선을 무시하고 버티거나 반만 팔면 하락장 손실이 눈덩이처럼 불어났습니다. 전액 현금화 후 빈 슬롯을 더 강한 종목으로 교체하세요."
        )
        if pnl_pct is not None:
            held_reasons.append(f"**내 포지션 현황:** 평균 매수가 `${avg_buy_price:.2f}` 대비 현재 **{pnl_pct:+.2f}%** 구간입니다. 수익/손실 여부에 흔들리지 말고 기계적으로 전량 정리하세요.")

    elif (pv2 <= SELL_PCT_TH and pv5 <= 50.0) or (sv5 < 0.0 and pv5 <= 45.0):
        held_level = "warning"
        held_action = f"🟠 경고: {half_word} 검토 (원칙상 전량 홀딩 한계선)"
        held_reasons.append(
            f"**선행 경보 발동:** V5 백분위(**{pv5:.1f}%**)는 아직 35% 청산선 위지만, "
            f"단기 일봉 모멘텀 V2가 **{pv2:.1f}%**로 먼저 꺾였거나 V5 기대수익(**{sv5:+.2f}%**)이 약화됐습니다."
        )
        held_reasons.append(
            "**두 가지 선택 기준:**\n"
            "  - **공격적 수익 극대화(V5-Rot 원본 원칙):** V5 35% 이탈 전까지는 흔들림을 견디고 **전량 홀딩** (백테스트 최고 수익 +656.8%).\n"
            f"  - **보수적 리스크 관리:** 종목 비중이 20%를 넘었거나 변동성이 부담스럽다면 지금 **{half_word}**로 리스크를 반으로 줄이고, 남은 50%만 V5 35%까지 끌고 가세요."
        )
        if pnl_pct is not None:
            held_reasons.append(
                f"**내 포지션 현황:** 현재 평가손익 **{pnl_pct:+.2f}%**입니다. " + (
                    "손실 폭이 커져 멘탈이 흔들린다면 50% 선제 축소로 방어막을 세우는 편이 현실적입니다." if pnl_pct <= -10.0
                    else "확보된 수익이나 원금을 지키고 싶다면 50% 먼저 챙기고 잔량으로 추세를 지켜보세요."
                )
            )

    elif earn_warn:
        held_level = "warning"
        held_action = f"🟡 어닝 D-{days_to_earn} 임박: 원칙 홀딩 vs {half_word} 선택"
        held_reasons.append(
            f"**현재 추세는 정상:** V5 백분위 **{pv5:.1f}%** (기대수익 **{sv5:+.2f}%**)로 청산 신호(35%↓)는 아직 뜨지 않았습니다."
        )
        held_reasons.append(
            f"**어닝 리스크 대응:** 다만 **{e_meta['next_earn_dt']} (D-{days_to_earn})** 실적발표 결과에 따라 장 마감 후 급등락 갭이 발생할 수 있습니다. "
            f"원본 V5-Rot은 그대로 돌파하지만, 실적 도박이 부담스럽다면 발표 전 **{half_word}**로 변동성을 절반만 맞으세요."
        )

    else:
        held_level = "success"
        held_action = "🟢 전량 홀딩 (추세 유지 · 흔들리지 말 것)"
        held_reasons.append(
            f"**청산선까지 여유 충분:** V5 백분위가 **{pv5:.1f}%**(기대수익 **{sv5:+.2f}%**)로 "
            f"일괄 청산 기준(35%↓)보다 **{pv5 - SELL_PCT_TH:.1f}%p** 여유 있게 위에 있습니다."
        )
        held_reasons.append(
            f"**전량 보유 이유:** 단기 V2(**{pv2:.1f}%**)와 중기·실적 V4(**{pv4:.1f}%**) 모두 정상 궤도입니다. "
            f"V5-Rot은 평균 **33.5거래일(1~1.5개월)** 끌고 가며 대시세를 먹는 전략이며, 중간에 50% 먼저 팔거나 -15% 고정 손절을 거는 순간 6년 수익률이 크게 깎였습니다."
        )
        if pnl_pct is not None:
            if pnl_pct <= -15.0:
                held_reasons.append(
                    f"**⚠️ 깊은 손실 구간 주의({pnl_pct:+.2f}%):** V5-Rot 원본은 -15% 고정 손절 없이 V5 35%까지 버텼을 때 회복력이 더 좋았습니다. "
                    f"단, 총자산의 20%(1슬롯) 원칙을 어기고 과도하게 몰빵한 상태라면 리스크 관리 차원에서 초과분만 덜어내세요."
                )
            else:
                held_reasons.append(
                    f"**내 포지션 현황:** 평균 매수가 `${avg_buy_price:.2f}` 대비 **{pnl_pct:+.2f}%** "
                    f"(120일선 이격 {ma120_disp:+.1f}%, RSI {rsi_val:.1f}). V5 35% 이탈 전까지 그대로 끌고 가세요."
                )

    return {
        "unheld": {"level": unheld_level, "action": unheld_action, "reasons": unheld_reasons},
        "held": {"level": held_level, "action": held_action, "reasons": held_reasons, "pnl_pct": pnl_pct},
        "checks": {
            "V2 백분위 ≥ 70%": (cond_pv2, f"{pv2:.1f}%"),
            "V4 백분위 ≥ 70%": (cond_pv4, f"{pv4:.1f}%"),
            "V2 기대수익 > +2.0%": (cond_sv2, f"{sv2:+.2f}%"),
            "V4 기대수익 > +2.0%": (cond_sv4, f"{sv4:+.2f}%"),
            "어닝 5일 전 안전": (not earn_warn, f"D-{days_to_earn}" if days_to_earn is not None else "일정없음"),
        }
    }


# ==========================================
# 메인 탭 구성: 탭1(미국장 스캐너) / 탭2(개별 종목 정밀 분석)
# ==========================================
tab_scan, tab_detail = st.tabs(["🔎 미국장 시총 TOP 200 스캐너", "🎯 개별 종목 정밀 분석 (미보유 · 보유 중)"])

# ------------------------------------------
# TAB 1: 미국장 시총 TOP 100/200 일괄 스캐너
# ------------------------------------------
with tab_scan:
    col_set1, col_set2 = st.columns([1.3, 2.0])
    with col_set1:
        selected_preset = st.selectbox(
            "스캔할 미국 종목군 선택",
            list(THEME_PRESETS.keys()),
            index=0,
            key="us_preset"
        )
    with col_set2:
        custom_tickers_str = st.text_input(
            "추가할 관심 티커 (쉼표로 구분, 선택 사항)",
            placeholder="예: IONQ, RKLB, SMCI, OKLO, PLTR",
            key="us_custom"
        )

    include_adrs = st.checkbox(
        "시총 상위 스캔 시 미국 상장 초대형 반도체·글로벌 ADR 포함 (TSM, ASML, ARM, NVO)",
        value=True,
        key="us_adr"
    )

    scan_btn = st.button(
        "🚀 V5-Rot 미국장 매수후보 일괄 스캔 시작",
        type="primary",
        use_container_width=True,
        key="us_scan_btn"
    )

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
                vix_df, qqq_df = load_us_benchmarks(start_str)
                current_vix = float(vix_df["Close"].iloc[-1]) if not vix_df.empty else np.nan
                current_qqq = float(qqq_df["Close"].iloc[-1]) if not qqq_df.empty else np.nan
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
                            sub_df = normalize_df(yf.Ticker(tk).history(start=start_str, auto_adjust=True))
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
                res_df = pd.DataFrame(results).sort_values(
                    by=["_v5_agree_safe", "_v5_agree", "V5기대수익(%)", "V5백분위"],
                    ascending=[False, False, False, False]
                ).reset_index(drop=True)
                st.session_state["v5_scan_df"] = res_df
                st.session_state["v5_scan_meta"] = {
                    "vix": current_vix,
                    "qqq": current_qqq,
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "elapsed": elapsed_sec,
                    "source": source_note,
                    "failed": failed_tickers,
                }
            else:
                st.error("분석 가능한 종목 데이터가 없습니다. 잠시 후 다시 시도해 주세요.")

    if "v5_scan_df" in st.session_state:
        res_df = st.session_state["v5_scan_df"]
        s_meta = st.session_state["v5_scan_meta"]

        st.divider()
        st.caption(
            f"📌 스캔 기준: {s_meta['source']} | 소요 시간: {s_meta['elapsed']:.1f}초 | "
            f"운용 원칙: 고정 5슬롯(종목당 20%) · 빈 슬롯 발생 시 V5 기대수익 최상위 순 진입 · V5 하위 35% 일괄 청산"
        )

        agree_safe_cnt = int(res_df["_v5_agree_safe"].sum())
        agree_all_cnt = int(res_df["_v5_agree"].sum())
        exit_cnt = int(res_df["_v5_exit"].sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("스캔 완료 종목", f"{len(res_df)}개", delta=f"기준 {s_meta['time']}", delta_color="off")
        c2.metric("🟢 V5-Agree 매수 (어닝안전)", f"{agree_safe_cnt}개", delta=f"어닝임박 포함 {agree_all_cnt}개", delta_color="off")
        c3.metric("🔴 보유 시 청산 경고 (35%↓)", f"{exit_cnt}개", delta="V5 하위 35% 이탈 종목", delta_color="off")
        c4.metric(
            "현재 VIX 공포지수",
            f"{s_meta['vix']:.2f}" if pd.notna(s_meta["vix"]) else "-",
            delta=f"QQQ ${s_meta['qqq']:.2f}" if pd.notna(s_meta["qqq"]) else None,
            delta_color="off"
        )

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
                horizontal=True,
                key="us_filter_mode"
            )
        with f_col2:
            min_eps_only = st.checkbox(
                "직전 분기 EPS 서프라이즈 플러스(+)만 보기",
                value=False,
                key="us_eps_only"
            )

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
                "진입 전 오른쪽 [개별 종목 정밀 분석] 탭에서 최근 8분기 EPS 추이와 미보유/보유 중 상세 전략을 최종 확인하세요."
            )

            csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 V5-Rot 미국장 스캔 결과 CSV 다운로드",
                data=csv_bytes,
                file_name=f"v5_rot_us_scanner_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv"
            )
        else:
            st.warning("현재 조건을 충족하는 종목이 없습니다. '전체 종목 랭킹 보기'로 전환해 상위 종목의 V5 백분위를 확인하세요.")

        if s_meta["failed"]:
            st.caption(f"상장 기간 부족(420거래일 미만) 또는 조회 실패로 제외된 티커 ({len(s_meta['failed'])}개): {', '.join(s_meta['failed'])}")


# ------------------------------------------
# TAB 2: 미국장 개별 종목 정밀 분석 (미보유 vs 보유 중)
# ------------------------------------------
with tab_detail:
    in_col1, in_col2, in_col3 = st.columns([1.4, 1.4, 1.0])
    with in_col1:
        ticker_input = st.text_input(
            "분석할 미국 주식 티커 입력",
            value="NVDA",
            key="us_ticker_input"
        ).strip().upper().replace(".", "-")
    with in_col2:
        avg_price_input = st.number_input(
            "내 평균 매수가($) — 보유 중일 때만 입력 (미보유 시 0)",
            min_value=0.0, value=0.0, step=1.0, format="%.2f",
            key="us_avg_price"
        )
    with in_col3:
        st.write("")
        st.write("")
        run_btn = st.button(
            "🔍 V5-Rot 정밀 분석 실행",
            type="primary",
            use_container_width=True,
            key="us_detail_btn"
        )

    if run_btn and ticker_input:
        with st.spinner(f"[{ticker_input}] 6년 주가 + 분기 EPS 수집 및 V5-Rot 정밀 워크포워드 계산 중..."):
            res, err_msg = analyze_ticker_v5(ticker_input)
        if err_msg:
            st.error(err_msg)
        else:
            st.session_state["v5_detail_res"] = res

    if "v5_detail_res" in st.session_state:
        res = st.session_state["v5_detail_res"]
        dual = build_dual_view_strategies(res, avg_buy_price=avg_price_input)
        e_meta = res["e_meta"]
        cur_close = float(res["latest"]["Close"])
        ma120_val = float(res["latest"]["MA120"]) if pd.notna(res["latest"]["MA120"]) else np.nan
        ma120_disp = float(res["latest"]["MA120_Disp"]) if pd.notna(res["latest"]["MA120_Disp"]) else np.nan

        st.divider()
        st.subheader(f"📌 {res['ticker']} 정밀 진단 리포트 (데이터 기준일: {res['latest_dt']})")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("현재 주가", f"${cur_close:.2f}", delta=f"120일선 대비 {ma120_disp:+.1f}%" if pd.notna(ma120_disp) else None, delta_color="off")
        k2.metric("V5 합산 백분위", f"{res['p_v5']:.1f}%", delta=f"15일 기대수익 {res['s_v5']:+.2f}%", delta_color="off")
        k3.metric("V2 단기 일봉 (15지표)", f"{res['p_v2']:.1f}%", delta=f"기대수익 {res['s_v2']:+.2f}%", delta_color="off")
        k4.metric("V4 직교 3축 (추세·수급·EPS)", f"{res['p_v4']:.1f}%", delta=f"기대수익 {res['s_v4']:+.2f}%", delta_color="off")
        eps_disp = f"{e_meta['latest_eps_surp']:+.1f}%" if pd.notna(e_meta["latest_eps_surp"]) else "없음"
        earn_delta = f"다음 어닝 D-{e_meta['days_to_earn']} ({e_meta['next_earn_dt']})" if e_meta["days_to_earn"] is not None else "어닝 일정 없음"
        k5.metric("직전 확정 EPS 서프라이즈", eps_disp, delta=earn_delta, delta_color="off")

        st.markdown("### ⚖️ 포지션별 실전 대응 전략 (미보유 중 vs 보유 중)")
        col_unheld, col_held = st.columns(2)

        def render_strategy_box(container, title, view_dict):
            with container:
                st.markdown(f"#### {title}")
                lvl = view_dict["level"]
                if lvl == "success":
                    st.success(f"### {view_dict['action']}")
                elif lvl == "warning":
                    st.warning(f"### {view_dict['action']}")
                elif lvl == "error":
                    st.error(f"### {view_dict['action']}")
                else:
                    st.info(f"### {view_dict['action']}")

                for r_txt in view_dict["reasons"]:
                    st.markdown(f"- {r_txt}")

        render_strategy_box(col_unheld, "🛒 미보유 중이라면 (신규 진입 관점)", dual["unheld"])
        held_title = "💼 보유 중이라면 (홀딩 · 50% 축소 · 전량 청산 관점)"
        if dual["held"]["pnl_pct"] is not None:
            held_title += f" — 현재 {dual['held']['pnl_pct']:+.2f}%"
        render_strategy_box(col_held, held_title, dual["held"])

        st.divider()

        d_col1, d_col2 = st.columns([1.1, 1.3])
        with d_col1:
            st.markdown("#### ✅ V5-Agree 진입 조건 & 직교 3축 현황")
            chk_rows = [
                {"항목": k_name, "현재 수치": val_str, "통과 여부": "🟢 통과" if passed else "🔴 미달"}
                for k_name, (passed, val_str) in dual["checks"].items()
            ]
            st.dataframe(pd.DataFrame(chk_rows), use_container_width=True, hide_index=True)

            lat = res["latest"]
            st.markdown(
                f"- **V4 1축 (120일선 이격도):** `{lat['MA120_Disp']:+.1f}%` (120일선 `${ma120_val:.2f}`)\n"
                f"- **V4 2축 (거래량 수급 Vol_Flow):** `{lat['Vol_Flow']:+.2f}` (0 이상이면 5일 거래량 유입)\n"
                f"- **V4 3축 (비가격 축 기준):** `{e_meta['axis_label_detail']}` | 최근 확정일 `{e_meta['latest_eps_date']}`\n"
                f"- **V2 주요 일봉 참고:** RSI(14) `{lat['RSI_Wilder']:.1f}` | 볼린저 %B `{lat['Band_Pos']:.1f}%` | MFI `{lat['MFI14']:.1f}`"
            )

        with d_col2:
            st.markdown("#### 📊 최근 8분기 확정 EPS 서프라이즈 이력 (생존 편향 점검)")
            if not e_meta["eps_history_df"].empty:
                st.dataframe(e_meta["eps_history_df"], use_container_width=True, hide_index=True)
            else:
                st.info("야후 파이낸스에서 과거 분기 EPS 서프라이즈 이력을 제공하지 않는 종목이라 V4 3축을 VIX로 대체했습니다.")

        st.markdown("#### 📈 최근 1년 V5 · V2 · V4 상대 백분위 추이 (매수선 70% / 일괄청산선 35%)")
        chart_df = res["hist"].tail(252).copy()
        pct_chart = pd.DataFrame({
            "V5 합산 백분위": chart_df["p_v5"],
            "V2 단기 백분위": chart_df["p_v2"],
            "V4 중기·EPS 백분위": chart_df["p_v4"],
            "매수선(70%)": 70.0,
            "청산선(35%)": 35.0
        }, index=chart_df.index)
        st.line_chart(pct_chart, height=320)

        price_chart = pd.DataFrame({
            "종가($)": chart_df["Close"],
            "120일선($)": chart_df["MA120"]
        }, index=chart_df.index)
        st.markdown("#### 💵 최근 1년 주가 vs 120일 이동평균선")
        st.line_chart(price_chart, height=260)
# ===== 여기까지 전부 복사 =====
