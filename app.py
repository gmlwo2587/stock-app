import os
import sys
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
# V5-Rot 정밀 분석 엔진 파라미터 (백테스트 원본 100% 동일)
# ==========================================
HORIZON_DAYS = 15        # 15거래일(3주) 뒤 기대수익률(%) 예측
RET_CLIP = 30.0          # 이상치 클리핑 (±30%)
RETRAIN_STEP = 21        # 21거래일(약 1개월)마다 정밀 재학습
TRAIN_WINDOW = 1000      # 직전 4년 롤링 학습
TIME_DECAY_MAX = 2.0     # 최근 데이터 최대 가중치 2배
N_TREES = 100            # 단일 종목 정밀 연산용 트리 수
RANK_WINDOW = 252        # 최근 1년(252거래일) 상대 백분위
BUY_PCT_TH = 70.0        # 상위 30% 이상 매수
SELL_PCT_TH = 35.0       # 하위 35% 이하 일괄 청산
MIN_EXP_RET = 2.0        # V5-Agree 절대 기대수익 하한선 (+2.0% 초과)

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
    "NonPrice_Axis"      # 3축: 비가격 (확정 EPS 서프라이즈 %, 부족 시 VIX 대체)
]

st.set_page_config(page_title="V5-Rot 정밀 분석기 (미보유/보유 전략)", layout="wide")
st.title("🎯 V5-Rot 종목 정밀 분석기 (미보유 · 보유 중 2가지 관점 전략)")
st.write(
    "**V5-Rot 챔피언 엔진** (6년 백테스트 +656.8% · 승률 65.1% · PF 2.99) | "
    "**고정 5슬롯(종목당 20%) · V5 하위 35% 일괄 청산 · 평균 보유 호흡 1~1.5개월(33.5거래일)**"
)


def normalize_df(df_raw):
    df_out = df_raw.copy()
    if isinstance(df_out.columns, pd.MultiIndex):
        df_out.columns = df_out.columns.get_level_values(0)
    idx = pd.to_datetime(df_out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df_out.index = idx.normalize()
    return df_out[~df_out.index.duplicated(keep="last")].sort_index()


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
def load_market_benchmarks(start_str):
    vix_df = normalize_df(yf.Ticker("^VIX").history(start=start_str))
    qqq_df = normalize_df(yf.Ticker("QQQ").history(start=start_str))
    return vix_df, qqq_df


def parse_earnings_detail(ed_df, data_index, vix_series):
    today_ts = pd.Timestamp(datetime.now().date())
    next_earn_dt = None
    days_to_earn = None
    latest_eps_surp = np.nan
    latest_eps_date = "-"
    eps_history_df = pd.DataFrame()
    exclude_mask = pd.Series(False, index=data_index)
    non_price_series = vix_series.copy()
    axis_label = "VIX (과거 EPS 데이터 부족 대체)"

    if ed_df is not None and not ed_df.empty:
        ed_idx = pd.to_datetime(ed_df.index)
        if ed_idx.tz is not None:
            ed_idx = ed_idx.tz_localize(None)
        ed_norm = ed_idx.normalize()

        for ed in ed_norm.unique():
            diff_days = (ed - data_index).days
            exclude_mask |= (diff_days >= 0) & (diff_days <= 5)

        future_dates = sorted([d for d in ed_norm.unique() if d >= today_ts])
        if future_dates:
            next_earn_dt = future_dates[0]
            days_to_earn = int((next_earn_dt - today_ts).days)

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

                eps_history_df = pd.DataFrame({
                    "발표일": valid.index.strftime("%Y-%m-%d"),
                    "추정 EPS($)": est.round(2).values,
                    "실제 EPS($)": rep.round(2).values,
                    "서프라이즈(%)": surp_pct.round(1).values,
                    "결과": ["🟢 어닝비트" if v > 0 else ("🔴 어닝쇼크" if v < 0 else "➖ 부합") for v in surp_pct.values]
                }).iloc[::-1].head(8).reset_index(drop=True)

                if len(valid) >= 6:
                    shifted = surp_clipped.copy()
                    shifted.index = shifted.index + pd.Timedelta(days=1)
                    aligned = shifted.reindex(data_index, method="ffill")
                    cutoff_pos = max(len(aligned) - RANK_WINDOW * 2, 1)
                    if aligned.iloc[:cutoff_pos].notna().sum() >= 120:
                        non_price_series = aligned
                        axis_label = "확정 EPS 서프라이즈(%)"

    return {
        "non_price": non_price_series,
        "axis_label": axis_label,
        "pre_earn_mask": exclude_mask,
        "latest_eps_surp": latest_eps_surp,
        "latest_eps_date": latest_eps_date,
        "eps_history_df": eps_history_df,
        "next_earn_dt": next_earn_dt.strftime("%Y-%m-%d") if next_earn_dt is not None else "일정 미정",
        "days_to_earn": days_to_earn,
        "earn_warning": (days_to_earn is not None and 0 <= days_to_earn <= 5)
    }


def generate_wf_scores_exact(data, wf_idx, feature_cols, max_depth, min_leaf, max_features):
    """단일 종목 정밀 워크포워드 회귀 예측 (21거래일 재학습 + 당일 최신 재학습)"""
    m = len(wf_idx)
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
                n_estimators=N_TREES,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                max_features=max_features,
                random_state=42,
                n_jobs=1
            )
            model.fit(X_tr, y_tr, sample_weight=w)
            scores[-1] = float(model.predict(X_mat[t_last].reshape(1, -1))[0])

    return pd.Series(scores, index=data.index[wf_idx])


def calc_rolling_percentile(score_series, window=RANK_WINDOW, min_obs=60):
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


def analyze_ticker_v5(ticker):
    start_str = (datetime.now() - timedelta(days=365 * 6 + 60)).strftime("%Y-%m-%d")
    vix_df, qqq_df = load_market_benchmarks(start_str)

    stock_obj = yf.Ticker(ticker)
    raw = stock_obj.history(start=start_str, auto_adjust=True)
    if raw is None or raw.empty or len(raw) < 420:
        return None, "상장 기간이 짧거나(420거래일 미만) 야후 파이낸스 데이터를 불러올 수 없습니다."

    data = normalize_df(raw)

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

    # 2. 일봉 15지표 + V4 수급 축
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

    # 3. 실적발표 및 EPS 3축
    try:
        ed_df = stock_obj.get_earnings_dates(limit=32)
    except Exception:
        ed_df = None

    e_meta = parse_earnings_detail(ed_df, data.index, data["VIX"])
    data["Pre_Earnings"] = e_meta["pre_earn_mask"]
    data["NonPrice_Axis"] = e_meta["non_price"]

    # 4. 15거래일 수익률 정답지
    fwd_ret = (data["Close"].shift(-HORIZON_DAYS) / data["Close"] - 1.0) * 100.0
    data["Target_Ret"] = fwd_ret.clip(-RET_CLIP, RET_CLIP)
    data = data.replace([np.inf, -np.inf], np.nan)

    # 최근 1년 차트까지 온전한 252일 백분위를 그리도록 최근 ~504거래일 워크포워드 수행
    n = len(data)
    wf_start = max(250, n - RANK_WINDOW * 2)
    wf_idx = np.arange(wf_start, n)

    s_v2 = generate_wf_scores_exact(data, wf_idx, V2_FEATURES, max_depth=5, min_leaf=12, max_features="sqrt")
    s_v4 = generate_wf_scores_exact(data, wf_idx, V4_FEATURES, max_depth=4, min_leaf=20, max_features=None)
    s_v5 = (s_v2 + s_v4) / 2.0

    p_v2 = calc_rolling_percentile(s_v2, window=RANK_WINDOW)
    p_v4 = calc_rolling_percentile(s_v4, window=RANK_WINDOW)
    p_v5 = calc_rolling_percentile(s_v5, window=RANK_WINDOW)

    hist_df = pd.DataFrame({
        "Close": data["Close"].reindex(s_v5.index),
        "MA120": data["MA120"].reindex(s_v5.index),
        "s_v2": s_v2, "s_v4": s_v4, "s_v5": s_v5,
        "p_v2": p_v2, "p_v4": p_v4, "p_v5": p_v5
    }).dropna(subset=["p_v2", "p_v4", "p_v5"])

    if hist_df.empty:
        return None, "유효한 V5 백분위 이력을 산출하지 못했습니다."

    return {
        "ticker": ticker,
        "data": data,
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
    """
    미보유 중 관점 vs 보유 중 관점 전략 및 상세 근거 자동 생성
    """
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

    # ==========================================
    # 1) 미보유 중 (신규 진입 관점)
    # ==========================================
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
            f"현재 V5 백분위(**{pv5:.1f}%**)는 애매한 중립 구간이므로 억지 진입 대신 스캐너에서 4개 조건을 모두 깬 종목을 찾으세요."
        )
        if earn_warn:
            unheld_reasons.append(f"**추가 주의:** 어닝 발표가 **D-{days_to_earn}**로 임박해 변동성 위험도 큽니다.")

    # ==========================================
    # 2) 보유 중 (홀딩 / 50% 비중축소 / 전액 청산 관점)
    # ==========================================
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
            held_reasons.append(f"**내 포지션 현황:** 현재 평가손익 **{pnl_pct:+.2f}%**입니다. " + (
                "손실 폭이 커져 멘탈이 흔들린다면 50% 선제 축소로 방어막을 세우는 편이 현실적입니다." if pnl_pct <= -10.0
                else "확보된 수익이나 원금을 지키고 싶다면 50% 먼저 챙기고 잔량으로 추세를 지켜보세요."
            ))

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
                held_reasons.append(f"**내 포지션 현황:** 평균 매수가 `${avg_buy_price:.2f}` 대비 **{pnl_pct:+.2f}%** (120일선 이격 {ma120_disp:+.1f}%, RSI {rsi_val:.1f}). V5 35% 이탈 전까지 그대로 끌고 가세요.")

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
# 상단 입력 컨트롤
# ==========================================
in_col1, in_col2, in_col3 = st.columns([1.4, 1.4, 1.0])
with in_col1:
    ticker_input = st.text_input("분석할 미국 주식 티커 입력", value="NVDA").strip().upper().replace(".", "-")
with in_col2:
    avg_price_input = st.number_input(
        "내 평균 매수가($) — 보유 중일 때만 입력 (미보유 시 0)",
        min_value=0.0, value=0.0, step=1.0, format="%.2f"
    )
with in_col3:
    st.write("")
    st.write("")
    run_btn = st.button("🔍 V5-Rot 정밀 분석 실행", type="primary", use_container_width=True)

if run_btn and ticker_input:
    with st.spinner(f"[{ticker_input}] 6년 주가 + 분기 EPS 수집 및 V5-Rot 정밀 워크포워드 계산 중..."):
        res, err_msg = analyze_ticker_v5(ticker_input)
    if err_msg:
        st.error(err_msg)
    else:
        st.session_state["v5_detail_res"] = res

if "v5_detail_res" in st.session_state:
    res = st.session_state["v5_detail_res"]
    # 티커가 바뀌지 않았다면 평단가만 바꿔도 즉시 전략 카드 재계산
    dual = build_dual_view_strategies(res, avg_buy_price=avg_price_input)
    e_meta = res["e_meta"]
    cur_close = float(res["latest"]["Close"])
    ma120_val = float(res["latest"]["MA120"]) if pd.notna(res["latest"]["MA120"]) else np.nan
    ma120_disp = float(res["latest"]["MA120_Disp"]) if pd.notna(res["latest"]["MA120_Disp"]) else np.nan

    st.divider()
    st.subheader(f"📌 {res['ticker']} 정밀 진단 리포트 (데이터 기준일: {res['latest_dt']})")

    # 상단 핵심 지표 5개
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("현재 주가", f"${cur_close:.2f}", delta=f"120일선 대비 {ma120_disp:+.1f}%" if pd.notna(ma120_disp) else None, delta_color="off")
    k2.metric("V5 합산 백분위", f"{res['p_v5']:.1f}%", delta=f"15일 기대수익 {res['s_v5']:+.2f}%", delta_color="off")
    k3.metric("V2 단기 일봉 (15지표)", f"{res['p_v2']:.1f}%", delta=f"기대수익 {res['s_v2']:+.2f}%", delta_color="off")
    k4.metric("V4 직교 3축 (추세·수급·EPS)", f"{res['p_v4']:.1f}%", delta=f"기대수익 {res['s_v4']:+.2f}%", delta_color="off")
    eps_disp = f"{e_meta['latest_eps_surp']:+.1f}%" if pd.notna(e_meta["latest_eps_surp"]) else "없음"
    earn_delta = f"다음 어닝 D-{e_meta['days_to_earn']} ({e_meta['next_earn_dt']})" if e_meta["days_to_earn"] is not None else "어닝 일정 없음"
    k5.metric("직전 확정 EPS 서프라이즈", eps_disp, delta=earn_delta, delta_color="off")

    # ==========================================
    # 핵심: 미보유 중 vs 보유 중 2가지 관점 전략 카드
    # ==========================================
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

    # ==========================================
    # 하단 상세 분석: 체크리스트 / EPS 이력 / 1년 차트
    # ==========================================
    d_col1, d_col2 = st.columns([1.1, 1.3])
    with d_col1:
        st.markdown("#### ✅ V5-Agree 진입 조건 & 직교 3축 현황")
        chk_rows = []
        for k_name, (passed, val_str) in dual["checks"].items():
            chk_rows.append({"항목": k_name, "현재 수치": val_str, "통과 여부": "🟢 통과" if passed else "🔴 미달"})
        st.dataframe(pd.DataFrame(chk_rows), use_container_width=True, hide_index=True)

        lat = res["latest"]
        st.markdown(
            f"- **V4 1축 (120일선 이격도):** `{lat['MA120_Disp']:+.1f}%` (120일선 `${ma120_val:.2f}`)\n"
            f"- **V4 2축 (거래량 수급 Vol_Flow):** `{lat['Vol_Flow']:+.2f}` (0 이상이면 5일 거래량 유입)\n"
            f"- **V4 3축 (비가격 축 기준):** `{e_meta['axis_label']}` | 최근 확정일 `{e_meta['latest_eps_date']}`\n"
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
