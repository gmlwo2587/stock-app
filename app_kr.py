import gc
import os
import sys
import time
import subprocess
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
# V5-Rot KR 엔진 파라미터 (미국장 챔피언 구조 동일)
# ==========================================
HORIZON_DAYS = 15        # 15거래일(3주) 뒤 기대수익률(%) 예측
RET_CLIP = 30.0          # 이상치 왜곡 방지 클리핑 (±30%)
TRAIN_WINDOW = 1000      # 직전 4년 롤링 학습
TIME_DECAY_MAX = 2.0     # 최근 데이터 최대 가중치 2배
RANK_WINDOW = 252        # 종목별 최근 1년(252거래일) 상대 백분위
BUY_PCT_TH = 70.0        # 상위 30% 이상 매수
SELL_PCT_TH = 35.0       # 하위 35% 이하 일괄 청산
MIN_EXP_RET = 2.0        # V5-Agree 절대 기대수익 하한선 (+2.0% 초과)
CHUNK_SIZE = 35          # 스트림릿 무료 서버 RAM 안정화 분할 단위

# V2 일봉 15개 지표 (ADX14·주봉 제거, 시장 지수는 코스피/코스닥 자동 매칭)
V2_FEATURES = [
    "Band_Pos", "Band_Pos_Chg2", "Band_Width",
    "RSI_Wilder", "RSI_Chg1", "RSI_Chg2", "RSI_Bounce5",
    "MA20_Slope5", "MA60_Disp", "MA120_Disp",
    "Vol_Trend3", "MFI14",
    "RS_MKT_10d", "MKT_MA20_Disp", "VIX"
]

# V4 직교 3축 지표 (국내장 특화: 120일선 이격 + 거래량 수급 + 원/달러 환율 이격)
V4_FEATURES = [
    "MA120_Disp",        # 1축: 추세 (120일선 이격도)
    "Vol_Flow",          # 2축: 수급 (ln 5일/20일 거래량 비율)
    "NonPrice_Axis"      # 3축: 비가격 매크로 (원/달러 환율 20일 이격도 %, 실패 시 VIX)
]

# ==========================================
# 국내 대표 주도주 마스터 사전 (코스피 + 코스닥 핵심 72종목)
# ==========================================
KR_STOCKS = {
    # 반도체 · IT · 전자
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "042700.KS": "한미반도체",
    "007660.KS": "이수페타시스",
    "009150.KS": "삼성전기",
    "066570.KS": "LG전자",
    "011070.KS": "LG이노텍",
    "018260.KS": "삼성SDS",
    "034220.KS": "LG디스플레이",
    # 전력 · 원전 · 조선 · 방산 (국내 주도 섹터)
    "267260.KS": "HD현대일렉트릭",
    "298040.KS": "효성중공업",
    "010120.KS": "LS ELECTRIC",
    "034020.KS": "두산에너빌리티",
    "015760.KS": "한국전력",
    "012450.KS": "한화에어로스페이스",
    "064350.KS": "현대로템",
    "079550.KS": "LIG넥스원",
    "047810.KS": "한국항공우주",
    "272210.KS": "한화시스템",
    "009540.KS": "HD한국조선해양",
    "329180.KS": "HD현대중공업",
    "042660.KS": "한화오션",
    "010140.KS": "삼성중공업",
    # 자동차 · 2차전지 · 소재
    "005380.KS": "현대차",
    "000270.KS": "기아",
    "012330.KS": "현대모비스",
    "373220.KS": "LG에너지솔루션",
    "006400.KS": "삼성SDI",
    "051910.KS": "LG화학",
    "005490.KS": "POSCO홀딩스",
    "003670.KS": "포스코퓨처엠",
    "010130.KS": "고려아연",
    # 바이오 · 헬스케어 (코스피)
    "207940.KS": "삼성바이오로직스",
    "068270.KS": "셀트리온",
    "000100.KS": "유한양행",
    "128940.KS": "한미약품",
    "326030.KS": "SK바이오팜",
    # 인터넷 · 게임 · 엔터 · 소비재
    "035420.KS": "NAVER",
    "035720.KS": "카카오",
    "259960.KS": "크래프톤",
    "352820.KS": "하이브",
    "090430.KS": "아모레퍼시픽",
    "003230.KS": "삼양식품",
    "033780.KS": "KT&G",
    "278470.KS": "에이피알",
    # 금융 · 지주 · 통신 · 운송
    "105560.KS": "KB금융",
    "055550.KS": "신한지주",
    "086790.KS": "하나금융지주",
    "316140.KS": "우리금융지주",
    "138040.KS": "메리츠금융지주",
    "000810.KS": "삼성화재",
    "032830.KS": "삼성생명",
    "028260.KS": "삼성물산",
    "402340.KS": "SK스퀘어",
    "017670.KS": "SK텔레콤",
    "030200.KS": "KT",
    "003490.KS": "대한항공",
    "011200.KS": "HMM",
    # 코스닥 핵심 주도주 (바이오 · 2차전지 · 소부장 · 로봇 · 엔터)
    "196170.KQ": "알테오젠",
    "028300.KQ": "HLB",
    "141080.KQ": "리가켐바이오",
    "145020.KQ": "휴젤",
    "000250.KQ": "삼천당제약",
    "214150.KQ": "클래시스",
    "247540.KQ": "에코프로비엠",
    "086520.KQ": "에코프로",
    "058470.KQ": "리노공업",
    "403870.KQ": "HPSP",
    "039030.KQ": "이오테크닉스",
    "277810.KQ": "레인보우로보틱스",
    "263750.KQ": "펄어비스",
    "035900.KQ": "JYP Ent.",
    "041510.KQ": "에스엠",
}

CODE_TO_TICKER = {tk.split(".")[0]: tk for tk in KR_STOCKS}
NAME_NORM_TO_TICKER = {name.replace(" ", "").upper(): tk for tk, name in KR_STOCKS.items()}

KR_PRESETS = {
    "국내 대표 주도주 전체 (코스피+코스닥 73종목 · 약 40초)": list(KR_STOCKS.keys()),
    "코스피 대형주 핵심 (58종목 · 약 30초)": [k for k in KR_STOCKS if k.endswith(".KS")],
    "코스닥 주도주 핵심 (15종목 · 약 10초)": [k for k in KR_STOCKS if k.endswith(".KQ")],
    "전력 · 원전 · 조선 · 방산 (14종목)": [
        "267260.KS", "298040.KS", "010120.KS", "034020.KS", "015760.KS",
        "012450.KS", "064350.KS", "079550.KS", "047810.KS", "272210.KS",
        "009540.KS", "329180.KS", "042660.KS", "010140.KS"
    ],
    "반도체 · IT · 소부장 (12종목)": [
        "005930.KS", "000660.KS", "042700.KS", "007660.KS", "009150.KS", "066570.KS",
        "011070.KS", "018260.KS", "034220.KS", "058470.KQ", "403870.KQ", "039030.KQ"
    ],
    "바이오 · 2차전지 · 자동차 (18종목)": [
        "005380.KS", "000270.KS", "012330.KS", "373220.KS", "006400.KS", "051910.KS",
        "005490.KS", "003670.KS", "207940.KS", "068270.KS", "000100.KS", "128940.KS",
        "196170.KQ", "028300.KQ", "141080.KQ", "145020.KQ", "247540.KQ", "086520.KQ"
    ],
    "금융 · 배당 · 소비재 · 인터넷 (21종목)": [
        "105560.KS", "055550.KS", "086790.KS", "316140.KS", "138040.KS", "000810.KS",
        "032830.KS", "028260.KS", "402340.KS", "017670.KS", "030200.KS", "003490.KS",
        "011200.KS", "035420.KS", "035720.KS", "259960.KS", "352820.KS", "090430.KS",
        "003230.KS", "033780.KS", "278470.KS"
    ],
    "직접 입력만 스캔": []
}

st.set_page_config(page_title="V5-Rot 국내장(KRX) 스캐너 & 정밀분석", layout="wide")
st.title("🇰🇷 V5-Rot 국내장(코스피·코스닥) 스캐너 & 정밀 분석기")
st.write(
    "**V5-Rot KR 엔진** (V2 15일봉 회귀 + V4 직교 3축[추세·수급·원/달러환율] 회귀 · 2배 가중 · 최근 1년 상대 백분위) | "
    "**고정 5슬롯(종목당 20%) · V5 하위 35% 일괄 청산 · 중기 스윙(1~1.5개월 호흡)**"
)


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
def load_kr_benchmarks(start_str):
    kospi_df = normalize_df(yf.Ticker("^KS11").history(start=start_str))
    kosdaq_df = normalize_df(yf.Ticker("^KQ11").history(start=start_str))
    vix_df = normalize_df(yf.Ticker("^VIX").history(start=start_str))
    krw_df = normalize_df(yf.Ticker("KRW=X").history(start=start_str))
    return kospi_df, kosdaq_df, vix_df, krw_df


@st.cache_data(ttl=86400, show_spinner=False)
def probe_kr_suffix(code6):
    for suffix in (".KS", ".KQ"):
        cand = f"{code6}{suffix}"
        try:
            chk = yf.Ticker(cand).history(period="5d")
            if chk is not None and not chk.empty:
                return cand
        except Exception:
            pass
    return None


def resolve_kr_ticker(raw_text):
    """한글 종목명 / 6자리 종목코드 / .KS·.KQ 티커를 야후 티커로 자동 변환"""
    q = raw_text.strip()
    if not q:
        return None, None
    q_up = q.upper()
    q_norm = q_up.replace(" ", "")

    # 1) 이미 .KS / .KQ 형식인 경우
    if q_up.endswith(".KS") or q_up.endswith(".KQ"):
        return q_up, KR_STOCKS.get(q_up, q_up)

    # 2) 내장 종목명 정확 일치
    if q_norm in NAME_NORM_TO_TICKER:
        tk = NAME_NORM_TO_TICKER[q_norm]
        return tk, KR_STOCKS[tk]

    # 3) 6자리 숫자 코드인 경우
    if q_norm.isdigit() and len(q_norm) == 6:
        if q_norm in CODE_TO_TICKER:
            tk = CODE_TO_TICKER[q_norm]
            return tk, KR_STOCKS[tk]
        probed = probe_kr_suffix(q_norm)
        if probed:
            return probed, q_norm
        return None, None

    # 4) 내장 종목명 부분 일치 (예: "하이닉스" -> "SK하이닉스")
    for norm_name, tk in NAME_NORM_TO_TICKER.items():
        if q_norm in norm_name:
            return tk, KR_STOCKS[tk]

    return None, None


def get_next_earnings_kr_safe(ticker):
    """야후 파이낸스에 국내 종목 다음 어닝 일정이 있을 때만 D-day 산출"""
    try:
        ed_df = yf.Ticker(ticker).get_earnings_dates(limit=8)
        if ed_df is None or ed_df.empty:
            return None, None
        today_ts = pd.Timestamp(datetime.now().date())
        ed_idx = pd.to_datetime(ed_df.index)
        if ed_idx.tz is not None:
            ed_idx = ed_idx.tz_localize(None)
        future_dates = sorted([d for d in ed_idx.normalize().unique() if d >= today_ts])
        if future_dates:
            nxt = future_dates[0]
            return nxt.strftime("%Y-%m-%d"), int((nxt - today_ts).days)
    except Exception:
        pass
    return None, None


def build_kr_features(df_raw, ticker, kospi_df, kosdaq_df, vix_df, krw_df):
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

    # 거래량 0일(거래정지 등) 방어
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

    # 소속 시장 지수 자동 선택 (코스닥 .KQ -> ^KQ11 / 코스피 .KS -> ^KS11)
    mkt_df = kosdaq_df if (ticker.endswith(".KQ") and not kosdaq_df.empty) else kospi_df
    mkt_close = mkt_df["Close"].reindex(data.index).ffill().bfill()
    mkt_ma20 = mkt_close.rolling(20).mean()
    data["RS_MKT_10d"] = (data["Close"].pct_change(10) - mkt_close.pct_change(10)) * 100.0
    data["MKT_MA20_Disp"] = (mkt_close / mkt_ma20 - 1.0) * 100.0
    data["VIX"] = vix_df["Close"].reindex(data.index).ffill().bfill()

    # V4 비가격 3축: 원/달러 환율 20일선 이격도(%) (실패 시 VIX 대체)
    if krw_df is not None and not krw_df.empty:
        krw_close = krw_df["Close"].reindex(data.index).ffill().bfill()
        krw_ma20 = krw_close.rolling(20).mean()
        data["USDKRW_Disp"] = (krw_close / krw_ma20 - 1.0) * 100.0
        data["NonPrice_Axis"] = data["USDKRW_Disp"]
        axis_label = "원/달러 환율 20일 이격(%)"
    else:
        data["USDKRW_Disp"] = np.nan
        data["NonPrice_Axis"] = data["VIX"]
        axis_label = "VIX(환율조회실패대체)"

    # 15거래일 수익률 정답지 (±30% 클리핑)
    fwd_ret = (data["Close"].shift(-HORIZON_DAYS) / data["Close"] - 1.0) * 100.0
    data["Target_Ret"] = fwd_ret.clip(-RET_CLIP, RET_CLIP)
    return data.replace([np.inf, -np.inf], np.nan), axis_label


def generate_wf_scores(data, wf_idx, feature_cols, max_depth, min_leaf, max_features, n_trees, retrain_step):
    m = len(wf_idx)
    if m == 0:
        return np.array([], dtype=np.float64)
    scores = np.full(m, np.nan, dtype=np.float64)

    X_mat = data[feature_cols].values.astype(np.float32)
    y_vec = data["Target_Ret"].values.astype(np.float32)
    valid_row = (~np.isnan(X_mat).any(axis=1)) & (~np.isnan(y_vec))

    last_train_t = -999
    for start_k in range(0, m, retrain_step):
        t_train = int(wf_idx[start_k])
        train_end = t_train - HORIZON_DAYS
        train_start = max(0, train_end - TRAIN_WINDOW)
        if train_end <= train_start + 120:
            continue

        use_mask = valid_row[train_start:train_end]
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
        use_mask = valid_row[train_start:train_end]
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


def score_kr_scanner_row(ticker, name, df_raw, kospi_df, kosdaq_df, vix_df, krw_df, n_trees=50, retrain_step=42):
    if df_raw is None or df_raw.empty or len(df_raw) < 420:
        return None

    data, axis_label = build_kr_features(df_raw, ticker, kospi_df, kosdaq_df, vix_df, krw_df)
    n = len(data)
    wf_start = max(250, n - RANK_WINDOW - 5)
    if n - wf_start < 120:
        return None
    wf_idx = np.arange(wf_start, n)

    s_v2 = generate_wf_scores(
        data, wf_idx, V2_FEATURES, max_depth=5, min_leaf=12,
        max_features="sqrt", n_trees=n_trees, retrain_step=retrain_step
    )
    s_v4 = generate_wf_scores(
        data, wf_idx, V4_FEATURES, max_depth=4, min_leaf=20,
        max_features=None, n_trees=n_trees, retrain_step=retrain_step
    )
    s_v5 = (s_v2 + s_v4) / 2.0

    p_v2 = calc_latest_percentile(s_v2)
    p_v4 = calc_latest_percentile(s_v4)
    p_v5 = calc_latest_percentile(s_v5)
    cur_sv2, cur_sv4, cur_sv5 = float(s_v2[-1]), float(s_v4[-1]), float(s_v5[-1])

    if any(np.isnan(x) for x in [p_v2, p_v4, p_v5, cur_sv2, cur_sv4, cur_sv5]):
        return None

    v5_agree = (p_v2 >= BUY_PCT_TH) and (p_v4 >= BUY_PCT_TH) and (cur_sv2 > MIN_EXP_RET) and (cur_sv4 > MIN_EXP_RET)
    v5_exit = (p_v5 <= SELL_PCT_TH)

    if v5_agree:
        sig_tag = "🟢 V5-Agree 매수"
    elif v5_exit:
        sig_tag = "🔴 청산구간(35%↓)"
    else:
        sig_tag = "➖ 관망/보유유지"

    cur = data.iloc[-1]
    mkt_tag = "코스닥" if ticker.endswith(".KQ") else "코스피"

    return {
        "종목명": name,
        "코드": ticker.split(".")[0],
        "시장": mkt_tag,
        "시그널": sig_tag,
        "V5기대수익(%)": round(cur_sv5, 2),
        "V5백분위": round(p_v5, 1),
        "V2백분위": round(p_v2, 1),
        "V2예측(%)": round(cur_sv2, 2),
        "V4백분위": round(p_v4, 1),
        "V4예측(%)": round(cur_sv4, 2),
        "현재가(원)": int(round(float(cur["Close"]))),
        "120일선 이격(%)": round(float(cur["MA120_Disp"]), 1) if pd.notna(cur["MA120_Disp"]) else np.nan,
        "RSI(14)": round(float(cur["RSI_Wilder"]), 1) if pd.notna(cur["RSI_Wilder"]) else np.nan,
        "티커": ticker,
        "_v5_agree": v5_agree,
        "_v5_exit": v5_exit,
    }


def analyze_kr_detail(ticker, name):
    start_str = (datetime.now() - timedelta(days=365 * 6 + 60)).strftime("%Y-%m-%d")
    kospi_df, kosdaq_df, vix_df, krw_df = load_kr_benchmarks(start_str)

    raw = yf.Ticker(ticker).history(start=start_str, auto_adjust=True)
    df_norm = normalize_df(raw)
    if df_norm.empty or len(df_norm) < 420:
        return None, f"{name}({ticker}): 상장 기간이 짧거나(420거래일 미만) 야후 파이낸스 데이터를 불러올 수 없습니다."

    data, axis_label = build_kr_features(df_norm, ticker, kospi_df, kosdaq_df, vix_df, krw_df)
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
        return None, "유효한 V5 백분위 이력을 계산하지 못했습니다."

    nxt_earn_dt, days_to_earn = get_next_earnings_kr_safe(ticker)
    cur_krw = float(krw_df["Close"].iloc[-1]) if not krw_df.empty else np.nan
    mkt_name = "코스닥(KOSDAQ)" if ticker.endswith(".KQ") else "코스피(KOSPI)"

    return {
        "ticker": ticker,
        "name": name,
        "mkt_name": mkt_name,
        "axis_label": axis_label,
        "hist": hist_df,
        "latest": data.iloc[-1],
        "latest_dt": data.index[-1].strftime("%Y-%m-%d"),
        "s_v2": float(hist_df["s_v2"].iloc[-1]),
        "s_v4": float(hist_df["s_v4"].iloc[-1]),
        "s_v5": float(hist_df["s_v5"].iloc[-1]),
        "p_v2": float(hist_df["p_v2"].iloc[-1]),
        "p_v4": float(hist_df["p_v4"].iloc[-1]),
        "p_v5": float(hist_df["p_v5"].iloc[-1]),
        "cur_krw": cur_krw,
        "next_earn_dt": nxt_earn_dt,
        "days_to_earn": days_to_earn,
        "earn_warning": (days_to_earn is not None and 0 <= days_to_earn <= 5),
    }, None


def build_kr_dual_view(res, avg_buy_price=0):
    sv2, sv4, sv5 = res["s_v2"], res["s_v4"], res["s_v5"]
    pv2, pv4, pv5 = res["p_v2"], res["p_v4"], res["p_v5"]
    cur_close = float(res["latest"]["Close"])
    ma120_disp = float(res["latest"]["MA120_Disp"]) if pd.notna(res["latest"]["MA120_Disp"]) else 0.0
    rsi_val = float(res["latest"]["RSI_Wilder"]) if pd.notna(res["latest"]["RSI_Wilder"]) else 50.0
    krw_disp = float(res["latest"]["USDKRW_Disp"]) if pd.notna(res["latest"]["USDKRW_Disp"]) else np.nan
    earn_warn = res["earn_warning"]
    days_to_earn = res["days_to_earn"]

    cond_pv2 = pv2 >= BUY_PCT_TH
    cond_pv4 = pv4 >= BUY_PCT_TH
    cond_sv2 = sv2 > MIN_EXP_RET
    cond_sv4 = sv4 > MIN_EXP_RET
    v5_agree = cond_pv2 and cond_pv4 and cond_sv2 and cond_sv4

    # 1) 미보유 중 (신규 진입 관점)
    unheld_reasons = []
    if v5_agree and not earn_warn:
        unheld_level = "success"
        unheld_action = "🟢 매수 진입 권장 (1슬롯 · 국내장 시드의 20%)"
        unheld_reasons.append(
            f"**V5-Agree 4대 조건 만장일치 통과:** 단기 V2(백분위 **{pv2:.1f}%**, 예측 **{sv2:+.2f}%**)와 "
            f"중기·환율매크로 V4(백분위 **{pv4:.1f}%**, 예측 **{sv4:+.2f}%**)가 모두 최근 1년 상위 30% + 기대수익 +2%를 돌파했습니다."
        )
        if pd.notna(krw_disp):
            fx_note = "환율 안정·하락 구간(외국인 수급 우호적)" if krw_disp <= 0.5 else "환율 단기 상승 구간(외국인 매도 경계)"
            unheld_reasons.append(f"**국내장 환율 매크로 점검:** 원/달러 환율 20일 이격 **{krw_disp:+.2f}%** — {fx_note}.")
        unheld_reasons.append(
            "**공시·실적 체크 필수:** 국내 종목은 야후 파이낸스에 잠정실적·유상증자 공시 일정이 누락되는 경우가 많습니다. "
            "매수 버튼 누르기 전 **DART(전자공시)나 증권사 앱에서 5일 이내 실적발표·악재 공시가 없는지만 10초 확인**하세요."
        )
        unheld_reasons.append("**운용 호흡 안내:** 1~1.5개월 중기 스윙 호흡으로 진입하고, 청산은 **V5 백분위 35% 이하 이탈 시 일괄 정리** 원칙을 따르세요.")

    elif v5_agree and earn_warn:
        unheld_level = "warning"
        unheld_action = f"🟡 신규 진입 보류 (실적발표 D-{days_to_earn} 임박)"
        unheld_reasons.append(
            f"**V5-Agree 조건은 통과**(V5 기대수익 **{sv5:+.2f}%**, 백분위 **{pv5:.1f}%**)했지만 "
            f"실적발표 예정일({res['next_earn_dt']})이 **D-{days_to_earn}**로 5일 이내입니다."
        )
        unheld_reasons.append("**보류 이유:** 실적 발표 직전 진입은 통계적 우위가 아닌 갭등락 도박입니다. 실적 확정 후 다음 거래일 시그널을 다시 보고 들어가세요.")

    elif pv5 <= SELL_PCT_TH:
        unheld_level = "error"
        unheld_action = "🔴 매수 금지 (V5 청산·약세 구간)"
        unheld_reasons.append(f"**V5 백분위가 {pv5:.1f}%**로 최근 1년 하위 35% 청산 구간에 빠져 있습니다(V5 기대수익 **{sv5:+.2f}%**).")
        unheld_reasons.append("**금지 이유:** 보유자도 전량 탈출해야 하는 하락·약세 구간입니다. 국내장은 특히 저가 매수 착시로 떨어지는 칼날을 잡으면 수개월 물리기 십상입니다.")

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
            f"**관망 이유:** 현재 V5 백분위(**{pv5:.1f}%**)는 단기와 중기·매크로가 일치하지 않는 중립 구간입니다. "
            f"억지로 들어가지 말고 스캐너 탭에서 4개 조건을 모두 깬 주도주를 고르세요."
        )

    # 2) 보유 중 (홀딩 / 50% 비중축소 / 전량 청산 관점)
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
            f"**전량 매도 이유:** 단기 V2(**{pv2:.1f}%**)와 중기·매크로 V4(**{pv4:.1f}%**)의 상승 에너지가 모두 꺾였습니다. "
            f"국내장은 한 번 추세가 꺾이면 장기 소외로 이어지는 경우가 많으므로 미련 없이 전액 현금화하고 강한 종목으로 교체하세요."
        )
        if pnl_pct is not None:
            held_reasons.append(f"**내 포지션 현황:** 평단가 `{avg_buy_price:,.0f}원` 대비 현재 **{pnl_pct:+.2f}%**입니다. 본전 심리 버리고 원칙대로 전량 정리하세요.")

    elif (pv2 <= SELL_PCT_TH and pv5 <= 50.0) or (sv5 < 0.0 and pv5 <= 45.0):
        held_level = "warning"
        held_action = f"🟠 경고: {half_word} 검토 (원칙상 전량 홀딩 한계선)"
        held_reasons.append(
            f"**선행 경보 발동:** V5 백분위(**{pv5:.1f}%**)는 아직 35% 청산선 위지만, "
            f"단기 일봉 V2(**{pv2:.1f}%**)가 먼저 꺾였거나 V5 기대수익(**{sv5:+.2f}%**)이 약화됐습니다."
        )
        held_reasons.append(
            "**두 가지 선택 기준:**\n"
            "  - **공격적 원칙(V5-Rot 원본):** V5 35% 이탈 전까지는 흔들림을 견디고 **전량 홀딩**.\n"
            f"  - **보수적 방어:** 국내장 특유의 윗꼬리·변동성이 부담스럽거나 비중이 20%를 넘었다면 지금 **{half_word}**로 리스크를 반으로 줄이고 잔량만 V5 35%까지 가져가세요."
        )
        if pnl_pct is not None:
            held_reasons.append(f"**내 포지션 현황:** 현재 평가손익 **{pnl_pct:+.2f}%** 구간입니다.")

    elif earn_warn:
        held_level = "warning"
        held_action = f"🟡 실적발표 D-{days_to_earn} 임박: 원칙 홀딩 vs {half_word} 선택"
        held_reasons.append(f"**현재 추세는 정상:** V5 백분위 **{pv5:.1f}%** (기대수익 **{sv5:+.2f}%**)로 청산선(35%↓) 위에 있습니다.")
        held_reasons.append(f"**어닝 리스크 대응:** 예정일({res['next_earn_dt']}) 전후 급등락이 부담스럽다면 **{half_word}**로 변동성을 절반만 맞으세요.")

    else:
        held_level = "success"
        held_action = "🟢 전량 홀딩 (추세 유지 · 잔파동 무시)"
        held_reasons.append(
            f"**청산선까지 여유 충분:** V5 백분위가 **{pv5:.1f}%**(기대수익 **{sv5:+.2f}%**)로 "
            f"일괄 청산선(35%↓)보다 **{pv5 - SELL_PCT_TH:.1f}%p** 여유 있게 위에 있습니다."
        )
        held_reasons.append(
            f"**전량 보유 이유:** 단기 V2(**{pv2:.1f}%**)와 중기·매크로 V4(**{pv4:.1f}%**) 모두 정상 궤도입니다. "
            f"중간에 섣불리 50% 먼저 팔거나 기계적 손절선을 걸면 대시세 구간을 다 놓칩니다."
        )
        if pnl_pct is not None:
            if pnl_pct <= -15.0:
                held_reasons.append(
                    f"**⚠️ 깊은 손실 구간 주의({pnl_pct:+.2f}%):** 원칙상 V5 35%까지 버티는 구조지만, "
                    f"1슬롯(20%) 한도를 넘겨 과도하게 물린 상태라면 초과 비중만 먼저 덜어내 리스크를 통제하세요."
                )
            else:
                held_reasons.append(f"**내 포지션 현황:** 평단가 `{avg_buy_price:,.0f}원` 대비 **{pnl_pct:+.2f}%** (120일선 이격 {ma120_disp:+.1f}%, RSI {rsi_val:.1f}).")

    return {
        "unheld": {"level": unheld_level, "action": unheld_action, "reasons": unheld_reasons},
        "held": {"level": held_level, "action": held_action, "reasons": held_reasons, "pnl_pct": pnl_pct},
        "checks": {
            "V2 백분위 ≥ 70%": (cond_pv2, f"{pv2:.1f}%"),
            "V4 백분위 ≥ 70%": (cond_pv4, f"{pv4:.1f}%"),
            "V2 기대수익 > +2.0%": (cond_sv2, f"{sv2:+.2f}%"),
            "V4 기대수익 > +2.0%": (cond_sv4, f"{sv4:+.2f}%"),
        }
    }


# ==========================================
# 메인 탭 구성: 탭1(국내장 스캐너) / 탭2(개별 종목 정밀 분석)
# ==========================================
tab_scan, tab_detail = st.tabs(["🔎 국내장 주도주 스캐너", "🎯 개별 종목 정밀 분석 (미보유 · 보유 중)"])

# ------------------------------------------
# TAB 1: 국내장 시총 상위 / 섹터 스캐너
# ------------------------------------------
with tab_scan:
    s_col1, s_col2 = st.columns([1.3, 1.8])
    with s_col1:
        selected_preset = st.selectbox("스캔할 국내 종목군 선택", list(KR_PRESETS.keys()), index=0)
    with s_col2:
        extra_kr_str = st.text_input(
            "추가할 국내 종목 (종목명 또는 6자리 코드, 쉼표 구분)",
            placeholder="예: 삼성전자, 000660, 267260, 레인보우로보틱스"
        )

    run_scan_btn = st.button("🚀 국내장 V5-Rot 일괄 스캔 시작", type="primary", use_container_width=True)

    if run_scan_btn:
        t0 = time.time()
        base_tickers = list(KR_PRESETS[selected_preset])
        target_map = {tk: KR_STOCKS.get(tk, tk) for tk in base_tickers}
        unresolved = []

        for raw_item in [x.strip() for x in extra_kr_str.split(",") if x.strip()]:
            tk_res, nm_res = resolve_kr_ticker(raw_item)
            if tk_res:
                target_map[tk_res] = nm_res
            else:
                unresolved.append(raw_item)

        target_tickers = list(target_map.keys())
        if not target_tickers:
            st.warning("스캔할 종목을 1개 이상 선택하거나 입력해 주세요.")
        else:
            start_str = (datetime.now() - timedelta(days=365 * 6)).strftime("%Y-%m-%d")
            pbar = st.progress(0, text="코스피 · 코스닥 · 원/달러 환율 · VIX 6년 기준 데이터 로딩 중...")

            try:
                kospi_df, kosdaq_df, vix_df, krw_df = load_kr_benchmarks(start_str)
                cur_kospi = float(kospi_df["Close"].iloc[-1]) if not kospi_df.empty else np.nan
                cur_kosdaq = float(kosdaq_df["Close"].iloc[-1]) if not kosdaq_df.empty else np.nan
                cur_krw = float(krw_df["Close"].iloc[-1]) if not krw_df.empty else np.nan
                cur_vix = float(vix_df["Close"].iloc[-1]) if not vix_df.empty else np.nan
            except Exception as e:
                st.error(f"시장 기준 지수 조회 실패: {e}")
                st.stop()

            total_n = len(target_tickers)
            n_trees = 45 if total_n >= 50 else 60
            retrain_step = 42 if total_n >= 50 else 21

            rows, failed = [], []
            done = 0

            for chunk_start in range(0, total_n, CHUNK_SIZE):
                chunk = target_tickers[chunk_start:chunk_start + CHUNK_SIZE]
                chunk_end = chunk_start + len(chunk)
                pbar.progress(
                    min(5 + int((done / total_n) * 90), 96),
                    text=f"국내 주가 6년 치 일괄 다운로드 중 ({chunk_start + 1}~{chunk_end} / {total_n}종목)..."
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

                for tk in chunk:
                    done += 1
                    nm = target_map[tk]
                    pbar.progress(
                        min(5 + int((done / total_n) * 94), 99),
                        text=f"[{done}/{total_n}] {nm}({tk.split('.')[0]}) V5-Rot KR 점수 계산 중..."
                    )
                    sub_df = extract_ticker_df(batch_raw, tk)
                    if sub_df.empty:
                        try:
                            sub_df = normalize_df(yf.Ticker(tk).history(start=start_str, auto_adjust=True))
                        except Exception:
                            sub_df = pd.DataFrame()

                    row = score_kr_scanner_row(
                        tk, nm, sub_df, kospi_df, kosdaq_df, vix_df, krw_df,
                        n_trees=n_trees, retrain_step=retrain_step
                    )
                    if row:
                        rows.append(row)
                    else:
                        failed.append(f"{nm}({tk})")

                del batch_raw
                gc.collect()

            elapsed = time.time() - t0
            pbar.progress(100, text="스캔 완료!")
            pbar.empty()

            if rows:
                scan_df = pd.DataFrame(rows).sort_values(
                    by=["_v5_agree", "V5기대수익(%)", "V5백분위"],
                    ascending=[False, False, False]
                ).reset_index(drop=True)
                st.session_state["kr_scan_df"] = scan_df
                st.session_state["kr_scan_meta"] = {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "elapsed": elapsed,
                    "kospi": cur_kospi,
                    "kosdaq": cur_kosdaq,
                    "krw": cur_krw,
                    "vix": cur_vix,
                    "failed": failed,
                    "unresolved": unresolved,
                    "preset": selected_preset,
                }
            else:
                st.error("분석 가능한 국내 종목 데이터가 없습니다. 잠시 후 다시 시도해 주세요.")

    if "kr_scan_df" in st.session_state:
        sdf = st.session_state["kr_scan_df"]
        meta = st.session_state["kr_scan_meta"]

        st.divider()
        st.caption(
            f"📌 스캔 기준: {meta['preset']} | 완료: {meta['time']} ({meta['elapsed']:.1f}초 소요) | "
            f"국내장 매수 전 DART 공시·실적 일정(D-5) 필수 확인"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("🟢 V5-Agree 매수후보", f"{int(sdf['_v5_agree'].sum())}종목", delta=f"총 {len(sdf)}종목 스캔", delta_color="off")
        m2.metric("🔴 청산경고(35%↓)", f"{int(sdf['_v5_exit'].sum())}종목")
        m3.metric("코스피 (KOSPI)", f"{meta['kospi']:,.1f}" if pd.notna(meta["kospi"]) else "-")
        m4.metric("코스닥 (KOSDAQ)", f"{meta['kosdaq']:,.1f}" if pd.notna(meta["kosdaq"]) else "-")
        m5.metric("원/달러 환율", f"{meta['krw']:,.1f}원" if pd.notna(meta["krw"]) else "-", delta=f"VIX {meta['vix']:.1f}" if pd.notna(meta["vix"]) else None, delta_color="off")

        f1, f2 = st.columns([2.2, 1.0])
        with f1:
            f_mode = st.radio(
                "필터 모드",
                ["🟢 V5-Agree 매수 후보만", "🔴 보유 시 청산 경고 (V5 ≤ 35%)", "전체 종목 랭킹 보기"],
                horizontal=True
            )
        with f2:
            mkt_filter = st.selectbox("시장 필터", ["전체 (코스피+코스닥)", "코스피만", "코스닥만"])

        view_df = sdf.copy()
        if f_mode.startswith("🟢"):
            view_df = view_df[view_df["_v5_agree"]]
        elif f_mode.startswith("🔴"):
            view_df = view_df[view_df["_v5_exit"]].sort_values(by="V5백분위", ascending=True)

        if mkt_filter == "코스피만":
            view_df = view_df[view_df["시장"] == "코스피"]
        elif mkt_filter == "코스닥만":
            view_df = view_df[view_df["시장"] == "코스닥"]

        view_df = view_df.reset_index(drop=True)
        view_df.insert(0, "순위", range(1, len(view_df) + 1))

        if not view_df.empty:
            if f_mode.startswith("🟢"):
                top_k = min(3, len(view_df))
                st.subheader(f"🏆 국내장 V5-Rot 빈 슬롯 최우선 후보 TOP {top_k} (총 {len(view_df)}종목)")
                tcols = st.columns(top_k)
                for i in range(top_k):
                    r = view_df.iloc[i]
                    with tcols[i]:
                        st.info(
                            f"**#{i+1} {r['종목명']}** ({r['코드']} · {r['시장']})  \n"
                            f"### V5 기대수익 {r['V5기대수익(%)']:+.2f}% (백분위 {r['V5백분위']:.1f}%)  \n"
                            f"현재가 **{r['현재가(원)']:,}원** | 120일선 이격 **{r['120일선 이격(%)']:+.1f}%**  \n"
                            f"V2: **{r['V2백분위']:.1f}%** ({r['V2예측(%)']:+.1f}%) / "
                            f"V4: **{r['V4백분위']:.1f}%** ({r['V4예측(%)']:+.1f}%)"
                        )

            disp_cols = [
                "순위", "종목명", "코드", "시장", "시그널",
                "V5기대수익(%)", "V5백분위", "V2백분위", "V2예측(%)", "V4백분위", "V4예측(%)",
                "현재가(원)", "120일선 이격(%)", "RSI(14)"
            ]
            st.dataframe(
                view_df[disp_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "V5백분위": st.column_config.ProgressColumn("V5백분위", format="%.1f%%", min_value=0, max_value=100),
                    "V2백분위": st.column_config.NumberColumn("V2백분위", format="%.1f%%"),
                    "V4백분위": st.column_config.NumberColumn("V4백분위", format="%.1f%%"),
                    "현재가(원)": st.column_config.NumberColumn("현재가(원)", format="%d원"),
                }
            )

            csv_bytes = view_df[disp_cols].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "📥 국내장 스캔 결과 CSV 다운로드",
                data=csv_bytes,
                file_name=f"v5_rot_kr_scanner_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv"
            )
        else:
            st.warning("현재 조건을 충족하는 종목이 없습니다. '전체 종목 랭킹 보기'로 전환해 상위 종목을 확인하세요.")

        if meta["unresolved"]:
            st.caption(f"인식하지 못한 입력값: {', '.join(meta['unresolved'])}")
        if meta["failed"]:
            st.caption(f"상장 기간 부족(420거래일 미만) 또는 데이터 누락 제외 ({len(meta['failed'])}개): {', '.join(meta['failed'])}")


# ------------------------------------------
# TAB 2: 국내장 개별 종목 정밀 분석 (미보유 vs 보유 중)
# ------------------------------------------
with tab_detail:
    d_in1, d_in2, d_in3 = st.columns([1.4, 1.4, 1.0])
    with d_in1:
        kr_query = st.text_input(
            "분석할 국내 종목명 또는 6자리 코드 입력",
            value="삼성전자",
            placeholder="예: 삼성전자, SK하이닉스, 267260, 알테오젠"
        )
    with d_in2:
        kr_avg_price = st.number_input(
            "내 평균 매수가(원) — 보유 중일 때만 입력 (미보유 시 0)",
            min_value=0, value=0, step=500, format="%d"
        )
    with d_in3:
        st.write("")
        st.write("")
        run_detail_btn = st.button("🔍 국내 종목 정밀 분석 실행", type="primary", use_container_width=True)

    if run_detail_btn and kr_query.strip():
        tk_resolved, nm_resolved = resolve_kr_ticker(kr_query)
        if not tk_resolved:
            st.error(f"'{kr_query}' 종목을 찾지 못했습니다. 정확한 종목명(예: 삼성전자)이나 6자리 종목코드(예: 005930)를 입력해 주세요.")
        else:
            with st.spinner(f"[{nm_resolved} ({tk_resolved})] 6년 주가 + 환율·지수 결합 및 V5-Rot 정밀 분석 중..."):
                res_kr, err_kr = analyze_kr_detail(tk_resolved, nm_resolved)
            if err_kr:
                st.error(err_kr)
            else:
                st.session_state["kr_detail_res"] = res_kr

    if "kr_detail_res" in st.session_state:
        res = st.session_state["kr_detail_res"]
        dual = build_kr_dual_view(res, avg_buy_price=kr_avg_price)
        cur_close = float(res["latest"]["Close"])
        ma120_val = float(res["latest"]["MA120"]) if pd.notna(res["latest"]["MA120"]) else np.nan
        ma120_disp = float(res["latest"]["MA120_Disp"]) if pd.notna(res["latest"]["MA120_Disp"]) else np.nan
        krw_disp = float(res["latest"]["USDKRW_Disp"]) if pd.notna(res["latest"]["USDKRW_Disp"]) else np.nan

        st.divider()
        st.subheader(f"📌 {res['name']} ({res['ticker']} · {res['mkt_name']}) 정밀 리포트 — 기준일: {res['latest_dt']}")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("현재 주가", f"{cur_close:,.0f}원", delta=f"120일선 대비 {ma120_disp:+.1f}%" if pd.notna(ma120_disp) else None, delta_color="off")
        k2.metric("V5 합산 백분위", f"{res['p_v5']:.1f}%", delta=f"15일 기대수익 {res['s_v5']:+.2f}%", delta_color="off")
        k3.metric("V2 단기 일봉 (15지표)", f"{res['p_v2']:.1f}%", delta=f"기대수익 {res['s_v2']:+.2f}%", delta_color="off")
        k4.metric("V4 직교 3축 (추세·수급·환율)", f"{res['p_v4']:.1f}%", delta=f"기대수익 {res['s_v4']:+.2f}%", delta_color="off")
        fx_txt = f"{res['cur_krw']:,.1f}원" if pd.notna(res["cur_krw"]) else "-"
        fx_delta = f"20일 이격 {krw_disp:+.2f}%" if pd.notna(krw_disp) else None
        k5.metric("원/달러 환율 (3축 매크로)", fx_txt, delta=fx_delta, delta_color="off")

        # 핵심: 미보유 중 vs 보유 중 2가지 관점 전략 카드
        st.markdown("### ⚖️ 포지션별 실전 대응 전략 (미보유 중 vs 보유 중)")
        col_u, col_h = st.columns(2)

        def render_kr_box(container, title, view_dict):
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

        render_kr_box(col_u, "🛒 미보유 중이라면 (신규 진입 관점)", dual["unheld"])
        h_title = "💼 보유 중이라면 (홀딩 · 50% 축소 · 전량 청산 관점)"
        if dual["held"]["pnl_pct"] is not None:
            h_title += f" — 현재 {dual['held']['pnl_pct']:+.2f}%"
        render_kr_box(col_h, h_title, dual["held"])

        st.divider()

        c_left, c_right = st.columns([1.1, 1.3])
        with c_left:
            st.markdown("#### ✅ V5-Agree 4대 조건 체크리스트")
            chk_rows = [
                {"항목": k_name, "현재 수치": v_str, "통과 여부": "🟢 통과" if passed else "🔴 미달"}
                for k_name, (passed, v_str) in dual["checks"].items()
            ]
            st.dataframe(pd.DataFrame(chk_rows), use_container_width=True, hide_index=True)

        with c_right:
            lat = res["latest"]
            st.markdown("#### 🔬 V4 직교 3축 & 주요 일봉 지표 현황")
            st.markdown(
                f"- **V4 1축 (120일선 이격도):** `{lat['MA120_Disp']:+.1f}%` (120일선 `{ma120_val:,.0f}원`)\n"
                f"- **V4 2축 (거래량 수급 Vol_Flow):** `{lat['Vol_Flow']:+.2f}` (0 이상이면 5일 거래량 유입)\n"
                f"- **V4 3축 (비가격 매크로):** `{res['axis_label']}` (`{krw_disp:+.2f}%`)\n"
                f"- **V2 일봉 핵심:** RSI(14) `{lat['RSI_Wilder']:.1f}` | 볼린저 %B `{lat['Band_Pos']:.1f}%` | MFI `{lat['MFI14']:.1f}` | 시장대비 10일 강도 `{lat['RS_MKT_10d']:+.1f}%`\n"
                f"- **실적발표 일정:** " + (
                    f"`{res['next_earn_dt']} (D-{res['days_to_earn']})`" if res["days_to_earn"] is not None
                    else "`야후 일정 미제공 — 매수 전 DART/증권사 공시 10초 확인 필수`"
                )
            )

        st.markdown("#### 📈 최근 1년 V5 · V2 · V4 상대 백분위 추이 (매수선 70% / 일괄청산선 35%)")
        chart_df = res["hist"].tail(252).copy()
        pct_chart = pd.DataFrame({
            "V5 합산 백분위": chart_df["p_v5"],
            "V2 단기 백분위": chart_df["p_v2"],
            "V4 중기·환율 백분위": chart_df["p_v4"],
            "매수선(70%)": 70.0,
            "청산선(35%)": 35.0
        }, index=chart_df.index)
        st.line_chart(pct_chart, height=320)

        price_chart = pd.DataFrame({
            "종가(원)": chart_df["Close"],
            "120일선(원)": chart_df["MA120"]
        }, index=chart_df.index)
        st.markdown("#### 💵 최근 1년 주가 vs 120일 이동평균선")
        st.line_chart(price_chart, height=260)
