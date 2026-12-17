import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor

try:
    from zoneinfo import ZoneInfo
    NY_TZ = ZoneInfo("America/New_York")
except Exception:
    NY_TZ = timezone(timedelta(hours=-5))

# ==========================================
# V5-Rot 미국장 모의투자 자동매매 봇 (Alpaca Paper 전용)
# - 보안: API 키는 오직 환경변수(GitHub Secrets)에서만 로드
# - 안전: Paper Trading URL 하드코딩 (실계좌 주문 원천 차단)
# ==========================================
ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"

TARGET_US_30 = [
    "NVDA", "MU", "AMD", "ASML", "TSM", "AVGO", "QCOM", "AMAT", "LRCX", "TXN",
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NFLX", "ORCL", "CRM",
    "TSLA", "V", "DIS", "GE", "CAT", "ETN", "PWR", "NEE", "LLY", "UNH", "JPM", "COST"
]

# V5-Rot 챔피언 엔진 파라미터 (6년 백테스트 검증 원본)
HORIZON_DAYS = 15
RET_CLIP = 30.0
TRAIN_WINDOW = 1000
TIME_DECAY_MAX = 2.0
RANK_WINDOW = 252
N_TREES = 80
RETRAIN_STEP = 21
MAX_SLOTS = 5
BUY_PCT_TH = 70.0
SELL_PCT_TH = 35.0
MIN_EXP_RET = 2.0

V2_FEATURES = [
    "Band_Pos", "Band_Pos_Chg2", "Band_Width",
    "RSI_Wilder", "RSI_Chg1", "RSI_Chg2", "RSI_Bounce5",
    "MA20_Slope5", "MA60_Disp", "MA120_Disp",
    "Vol_Trend3", "MFI14",
    "RS_QQQ_10d", "QQQ_MA20_Disp", "VIX"
]

V4_FEATURES = [
    "MA120_Disp",        # 1축: 추세 (120일선 이격도)
    "Vol_Flow",          # 2축: 수급 (ln 5일/20일 거래량 비율)
    "NonPrice_Axis"      # 3축: 비가격 (확정 EPS 서프라이즈 %, 부족 시 VIX)
]


# ==========================================
# 1. 알파카 Paper REST API 클라이언트
# ==========================================
class AlpacaPaperClient:
    def __init__(self, api_key, secret_key):
        self.base_url = ALPACA_PAPER_URL
        self.headers = {
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": secret_key,
            "Content-Type": "application/json",
        }

    def _req(self, method, path, params=None, payload=None):
        url = f"{self.base_url}{path}"
        resp = requests.request(
            method, url, headers=self.headers, params=params, json=payload, timeout=20
        )
        if not resp.ok:
            raise RuntimeError(f"Alpaca API 오류 [{resp.status_code}] {path}: {resp.text}")
        return resp.json() if resp.text.strip() else {}

    def get_clock(self):
        return self._req("GET", "/v2/clock")

    def get_account(self):
        return self._req("GET", "/v2/account")

    def get_positions(self):
        return self._req("GET", "/v2/positions")

    def get_open_orders(self):
        return self._req("GET", "/v2/orders", params={"status": "open"})

    def close_position(self, symbol):
        return self._req("DELETE", f"/v2/positions/{symbol}")

    def market_buy_qty(self, symbol, qty):
        payload = {
            "symbol": symbol,
            "qty": str(int(qty)),
            "side": "buy",
            "type": "market",
            "time_in_force": "day",
        }
        return self._req("POST", "/v2/orders", payload=payload)


# ==========================================
# 2. V5-Rot 데이터 전처리 & 스코어링 엔진
# ==========================================
def to_alpaca_sym(yf_tk):
    return yf_tk.replace("-", ".").upper()


def to_yf_sym(alp_sym):
    return alp_sym.replace(".", "-").upper()


def normalize_df(df_raw, today_ny_date, is_market_open):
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
    # 장중 미완성 당일 봉 제외 -> 직전 확정 종가 기준 (백테스트와 100% 동일)
    if is_market_open and not df_out.empty and df_out.index[-1].date() >= today_ny_date:
        df_out = df_out.iloc[:-1]
    return df_out


def extract_ticker_df(batch_raw, ticker, today_ny_date, is_market_open):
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
    sub = sub[req_cols].dropna(subset=["Open", "High", "Low", "Close"])
    return normalize_df(sub, today_ny_date, is_market_open)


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


def build_us_features(df_raw, ed_df, vix_df, qqq_df, today_ny_date):
    data = df_raw.copy()

    data["MA20"] = data["Close"].rolling(20).mean()
    data["MA60"] = data["Close"].rolling(60).mean()
    data["MA120"] = data["Close"].rolling(120).mean()
    data["Std20"] = data["Close"].rolling(20).std()
    data["Upper"] = data["MA20"] + (data["Std20"] * 2)
    data["Lower"] = data["MA20"] - (data["Std20"] * 2)

    band_range = (data["Upper"] - data["Lower"]).replace(0, np.nan)
    data["Band_Pos"] = (data["Close"] - data["Lower"]) / band_range * 100.0
    data["Band_Width"] = band_range / data["MA20"].replace(0, np.nan) * 100.0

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

    today_ts = pd.Timestamp(today_ny_date)
    exclude_mask = pd.Series(False, index=data.index)
    non_price = data["VIX"].copy()
    days_to_earn = None

    if ed_df is not None and not ed_df.empty:
        ed_idx = pd.to_datetime(ed_df.index)
        if ed_idx.tz is not None:
            ed_idx = ed_idx.tz_localize(None)
        ed_norm = ed_idx.normalize()

        for ed in ed_norm.unique():
            diff_d = (ed - data.index).days
            exclude_mask |= (diff_d >= 0) & (diff_d <= 5)

        future_dates = sorted([d for d in ed_norm.unique() if d >= today_ts])
        if future_dates:
            days_to_earn = int((future_dates[0] - today_ts).days)

        if "Reported EPS" in ed_df.columns and "EPS Estimate" in ed_df.columns:
            valid = ed_df[["EPS Estimate", "Reported EPS"]].copy()
            valid.index = ed_norm
            valid = valid.dropna()
            valid = valid[valid.index <= today_ts]
            valid = valid[~valid.index.duplicated(keep="last")].sort_index()
            if len(valid) >= 6:
                est = valid["EPS Estimate"].astype(float)
                rep = valid["Reported EPS"].astype(float)
                surp = (((rep - est) / np.maximum(np.abs(est), 0.05)) * 100.0).clip(-100.0, 100.0)
                surp.index = surp.index + pd.Timedelta(days=1)
                aligned = surp.reindex(data.index, method="ffill")
                cutoff_pos = max(len(aligned) - RANK_WINDOW, 1)
                if aligned.iloc[:cutoff_pos].notna().sum() >= 120:
                    non_price = aligned

    data["Pre_Earnings"] = exclude_mask
    data["NonPrice_Axis"] = non_price
    data["Target_Ret"] = ((data["Close"].shift(-HORIZON_DAYS) / data["Close"] - 1.0) * 100.0).clip(-RET_CLIP, RET_CLIP)
    earn_warn = (days_to_earn is not None and 0 <= days_to_earn <= 5)
    return data.replace([np.inf, -np.inf], np.nan), earn_warn, days_to_earn


def generate_wf_scores(data, wf_idx, feature_cols, max_depth, min_leaf, max_features):
    m = len(wf_idx)
    if m == 0:
        return np.array([], dtype=np.float64)
    scores = np.full(m, np.nan, dtype=np.float64)

    X_mat = data[feature_cols].values.astype(np.float32)
    y_vec = data["Target_Ret"].values.astype(np.float32)
    pre_earn = data["Pre_Earnings"].values
    valid_row = (~np.isnan(X_mat).any(axis=1)) & (~np.isnan(y_vec))

    last_train_t = -999
    for start_k in range(0, m, RETRAIN_STEP):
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
            n_estimators=N_TREES,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features=max_features,
            random_state=42,
            n_jobs=1
        )
        model.fit(X_tr, y_tr, sample_weight=w)
        last_train_t = t_train

        end_k = min(start_k + RETRAIN_STEP, m)
        blk_idx = wf_idx[start_k:end_k]
        X_blk = X_mat[blk_idx]
        ok_blk = ~np.isnan(X_blk).any(axis=1)
        if ok_blk.any():
            scores[start_k:end_k][ok_blk] = model.predict(X_blk[ok_blk])

    # 최신 거래일 정밀 재학습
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
                n_estimators=N_TREES,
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


def score_stock_v5(ticker, df_raw, ed_df, vix_df, qqq_df, today_ny_date):
    if df_raw is None or df_raw.empty or len(df_raw) < 420:
        return None
    data, earn_warn, days_to_earn = build_us_features(df_raw, ed_df, vix_df, qqq_df, today_ny_date)
    n = len(data)
    wf_start = max(250, n - RANK_WINDOW - 5)
    if n - wf_start < 120:
        return None
    wf_idx = np.arange(wf_start, n)

    s_v2 = generate_wf_scores(data, wf_idx, V2_FEATURES, max_depth=5, min_leaf=12, max_features="sqrt")
    s_v4 = generate_wf_scores(data, wf_idx, V4_FEATURES, max_depth=4, min_leaf=20, max_features=None)
    s_v5 = (s_v2 + s_v4) / 2.0

    p_v2 = calc_latest_percentile(s_v2)
    p_v4 = calc_latest_percentile(s_v4)
    p_v5 = calc_latest_percentile(s_v5)
    sv2, sv4, sv5 = float(s_v2[-1]), float(s_v4[-1]), float(s_v5[-1])
    if any(np.isnan(x) for x in [p_v2, p_v4, p_v5, sv2, sv4, sv5]):
        return None

    v5_agree = (p_v2 >= BUY_PCT_TH) and (p_v4 >= BUY_PCT_TH) and (sv2 > MIN_EXP_RET) and (sv4 > MIN_EXP_RET)
    return {
        "ticker": ticker,
        "alpaca_sym": to_alpaca_sym(ticker),
        "close": float(data["Close"].iloc[-1]),
        "last_dt": data.index[-1].strftime("%Y-%m-%d"),
        "s_v2": sv2, "s_v4": sv4, "s_v5": sv5,
        "p_v2": p_v2, "p_v4": p_v4, "p_v5": p_v5,
        "v5_agree": v5_agree,
        "v5_agree_safe": v5_agree and (not earn_warn),
        "v5_exit": (p_v5 <= SELL_PCT_TH),
        "earn_warn": earn_warn,
        "days_to_earn": days_to_earn,
    }


# ==========================================
# 3. 메인 자동매매 실행 로직
# ==========================================
def main():
    api_key = os.environ.get("ALPACA_API_KEY", "").strip()
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
    dry_run = os.environ.get("DRY_RUN", "false").lower() == "true"
    force_run = os.environ.get("FORCE_RUN", "false").lower() == "true"

    if not api_key or not secret_key:
        print("❌ 환경변수 ALPACA_API_KEY / ALPACA_SECRET_KEY가 비어 있습니다. GitHub Secrets 설정을 확인하세요!", flush=True)
        sys.exit(1)

    ny_now = datetime.now(NY_TZ)
    today_ny_date = ny_now.date()
    print("=" * 80, flush=True)
    print(f"🤖 V5-Rot 미국장 모의투자 자동매매 봇 시작 | 뉴욕시각: {ny_now.strftime('%Y-%m-%d %H:%M:%S %Z')}", flush=True)
    print(f"   모드: {'🧪 DRY-RUN (주문 미전송 테스트)' if dry_run else '⚡ PAPER LIVE (모의계좌 실주문)'} | 강제실행: {force_run}", flush=True)
    print("=" * 80, flush=True)

    client = AlpacaPaperClient(api_key, secret_key)
    clock = client.get_clock()
    is_open = bool(clock.get("is_open", False))

    # 스케줄 자동 실행 시: 휴장일·개장 전·썸머타임 중복 실행(10:30 이후) 자동 스킵
    if not force_run:
        if not is_open:
            print(f"⏸️ 현재 미국장 미개장/휴장 상태입니다 (다음 개장: {clock.get('next_open')}). 안전하게 종료합니다.", flush=True)
            return
        if (ny_now.hour > 10) or (ny_now.hour == 10 and ny_now.minute >= 30):
            print("⏸️ 썸머타임 중복 스케줄 시간대(10:30 ET 이후)이므로 스킵하고 종료합니다.", flush=True)
            return
    elif not is_open and not dry_run:
        print("⚠️ 현재 미국장이 닫혀 있어 실주문을 보낼 수 없습니다. 장 개장 시간(한국 밤 11:30~새벽 6:00)에 실행하거나 DRY_RUN으로 테스트하세요.", flush=True)
        return

    acct = client.get_account()
    equity = float(acct["equity"])
    cash = float(acct["cash"])
    print(f"💰 모의계좌 현황 | 총자산: ${equity:,.2f} | 가용현금: ${cash:,.2f} | 상태: {acct.get('status')}", flush=True)

    open_orders = client.get_open_orders()
    pending_syms = {o["symbol"].upper() for o in open_orders}
    if pending_syms:
        print(f"⏳ 미체결 대기 주문 존재: {', '.join(sorted(pending_syms))} (중복 주문 방지)", flush=True)

    raw_positions = client.get_positions()
    pos_map = {p["symbol"].upper(): p for p in raw_positions}
    managed_syms = {to_alpaca_sym(t) for t in TARGET_US_30}
    held_managed = {sym: p for sym, p in pos_map.items() if sym in managed_syms}

    print(f"📦 현재 보유 종목 ({len(held_managed)}/{MAX_SLOTS}슬롯):", flush=True)
    if not held_managed:
        print("   - 보유 종목 없음 (100% 현금)", flush=True)
    else:
        for sym, p in held_managed.items():
            mv = float(p["market_value"])
            plpc = float(p["unrealized_plpc"]) * 100.0
            print(f"   - {sym:6s} | 수량 {p['qty']}주 | 평가액 ${mv:,.2f} | 손익 {plpc:+.2f}%", flush=True)

    # V5-Rot 30종목 최신 데이터 수집 & 스코어 계산
    start_str = (datetime.now() - timedelta(days=365 * 6 + 30)).strftime("%Y-%m-%d")
    print(f"\n🔎 [1/2] VIX · QQQ 및 미국 30종목 6년 주가 + 분기 EPS 수집 중...", flush=True)
    vix_df = normalize_df(yf.Ticker("^VIX").history(start=start_str), today_ny_date, is_open)
    qqq_df = normalize_df(yf.Ticker("QQQ").history(start=start_str), today_ny_date, is_open)
    if vix_df.empty or qqq_df.empty:
        print("❌ VIX/QQQ 기준 지수 수집 실패로 종료합니다.", flush=True)
        sys.exit(1)

    batch_raw = yf.download(
        tickers=TARGET_US_30,
        start=start_str,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False
    )
    earn_map = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for tk_e, ed_e in ex.map(fetch_earnings_safe, TARGET_US_30):
            earn_map[tk_e] = ed_e

    print("🧠 [2/2] V5-Rot(V2+V4) 워크포워드 점수 및 백분위 계산 중...", flush=True)
    scores = {}
    for tk in TARGET_US_30:
        sub_df = extract_ticker_df(batch_raw, tk, today_ny_date, is_open)
        if sub_df.empty:
            try:
                sub_df = normalize_df(yf.Ticker(tk).history(start=start_str, auto_adjust=True), today_ny_date, is_open)
            except Exception:
                sub_df = pd.DataFrame()
        res = score_stock_v5(tk, sub_df, earn_map.get(tk), vix_df, qqq_df, today_ny_date)
        if res:
            scores[res["alpaca_sym"]] = res

    print(f"✅ 분석 완료: {len(scores)}/{len(TARGET_US_30)}종목 (기준 종가일: {next(iter(scores.values()))['last_dt'] if scores else '-'})", flush=True)

    # ------------------------------------------
    # STEP A: 보유 종목 청산 검사 (V5 백분위 <= 35%)
    # ------------------------------------------
    sold_today = set()
    print("\n📉 [STEP 1] 보유 종목 청산 점검 (기준: V5 백분위 ≤ 35.0%)", flush=True)
    for sym, p in list(held_managed.items()):
        rec = scores.get(sym)
        if not rec:
            print(f"   - {sym}: 데이터 조회 실패로 보유 유지", flush=True)
            continue
        status_txt = "🔴 청산 신호!" if rec["v5_exit"] else "🟢 보유 유지"
        print(
            f"   - {sym:6s} | V5백분위 {rec['p_v5']:5.1f}% | 기대수익 {rec['s_v5']:+5.2f}% -> {status_txt}",
            flush=True
        )
        if rec["v5_exit"]:
            if sym in pending_syms:
                print(f"     ⚠️ {sym} 미체결 주문 존재 -> 스킵", flush=True)
                continue
            if dry_run:
                print(f"     🧪 [DRY-RUN] {sym} 전량 시장가 매도 예정 ({p['qty']}주)", flush=True)
            else:
                client.close_position(sym)
                print(f"     ✅ [매도 완료] {sym} 전량 시장가 청산 주문 전송!", flush=True)
            sold_today.add(sym)
            del held_managed[sym]

    # 매도 발생 시 체결·현금 반영 대기 후 계좌 재조회
    if sold_today and not dry_run:
        time.sleep(3)
        acct = client.get_account()
        equity = float(acct["equity"])
        cash = float(acct["cash"])
        print(f"   🔄 매도 후 잔고 재조회 | 총자산: ${equity:,.2f} | 가용현금: ${cash:,.2f}", flush=True)

    # ------------------------------------------
    # STEP B: 빈 슬롯 신규 매수 스캔 (V5-Agree + 어닝 D-5 안전)
    # ------------------------------------------
    free_slots = max(0, MAX_SLOTS - len(held_managed))
    print(f"\n📈 [STEP 2] 신규 매수 후보 스캔 (빈 슬롯: {free_slots}개 / 총 {MAX_SLOTS}슬롯)", flush=True)

    candidates = [
        rec for sym, rec in scores.items()
        if rec["v5_agree_safe"] and (sym not in held_managed) and (sym not in sold_today) and (sym not in pending_syms)
    ]
    candidates.sort(key=lambda r: r["s_v5"], reverse=True)

    if candidates:
        print(f"   🟢 오늘의 V5-Agree 매수 후보 ({len(candidates)}종목):", flush=True)
        for rank_i, c in enumerate(candidates[:8], 1):
            print(
                f"     #{rank_i} {c['alpaca_sym']:6s} | V5기대수익 {c['s_v5']:+5.2f}% (백분위 {c['p_v5']:5.1f}%) | "
                f"V2 {c['p_v2']:4.1f}% / V4 {c['p_v4']:4.1f}% | 종가 ${c['close']:.2f}",
                flush=True
            )
    else:
        print("   ⚪ 오늘 V5-Agree (어닝 안전) 조건을 통과한 신규 후보가 없습니다.", flush=True)

    if free_slots > 0 and candidates:
        slot_cap = equity / MAX_SLOTS
        avail_cash = max(0.0, cash)
        rem_slots = free_slots

        for rec in candidates[:free_slots]:
            sym = rec["alpaca_sym"]
            alloc = min(avail_cash / rem_slots, slot_cap * 1.02)
            # 장 시초가 1.5% 갭상승 여유를 두고 현금 초과 없는 정수 주수 계산 (마진 0%)
            qty = int(alloc // (rec["close"] * 1.015))
            if qty <= 0:
                print(f"   ⚠️ {sym}: 할당 예산(${alloc:,.2f})이 1주 가격(${rec['close']:.2f}) 미만이라 스킵", flush=True)
                rem_slots -= 1
                continue

            est_cost = qty * rec["close"]
            if dry_run:
                print(
                    f"   🧪 [DRY-RUN] {sym} {qty}주 시장가 매수 예정 (예상 ${est_cost:,.2f}, 자산의 {est_cost/equity*100:.1f}%)",
                    flush=True
                )
            else:
                client.market_buy_qty(sym, qty)
                print(
                    f"   ✅ [매수 완료] {sym} {qty}주 시장가 주문 전송! (예상 ${est_cost:,.2f}, 자산의 {est_cost/equity*100:.1f}%)",
                    flush=True
                )
            avail_cash = max(0.0, avail_cash - est_cost)
            rem_slots -= 1

    print("\n🏁 오늘의 V5-Rot 자동매매 사이클 완료!", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
# ===== 여기까지 전부 복사 =====
