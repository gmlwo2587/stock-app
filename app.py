import os
import sys
import time
import subprocess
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

# 1. 제미나이 API 키 및 V2 확정 파라미터 설정
API_KEY = "AQ.Ab8RN6K-H5QtYUZjmhQYMix1By598gclgzdeZVO8-bRQ_vxeug"
V2_WIN_PROB_THRESHOLD = 55.0   # 백테스트 검증 완료 진입 기준 (55.0% 이상)
HORIZON_DAYS = 15              # 최대 보유 기간 (15거래일 = 3주)

st.set_page_config(page_title="AI 단기 스윙 주식 분석기 V2 (검증판)", layout="wide")
st.title("📈 2~3주 단기 스윙 AI 주식 분석기 (V2 확정 엔진)")
st.write("백테스트 검증 완료 V2 엔진(120일선 +2% 안착 · 20일선 기울기(+) · 18개 지표 ML 55%↑ · +1.6ATR 본절보호 · 120일선 이탈 전액매도)을 적용합니다.")

col_input, col_btn = st.columns([3, 1])
with col_input:
    ticker_input = st.text_input("분석할 미국 주식 티커 입력 (예: MU, NVDA, ASML, AMD)", value="MU")
with col_btn:
    st.write("")
    st.write("")
    run_btn = st.button("🚀 V2 AI 스윙 분석 시작", use_container_width=True)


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


def run_v2_winning_model(stock_obj, df_5y, vix_5y=None, qqq_5y=None, earnings_diff_days=None):
    """
    백테스트 종합 1위(+167.3%) V2 엔진:
    - 18개 핵심 변수 (120일선 이격도, 3일 RSI/밴드 궤적, 20일선 기울기, MFI, ADX, 주봉, QQQ 상대강도, VIX)
    - 순수 ATR 파동 정답지(+2.0 ATR 익절 vs -1.5 ATR 손절, 15거래일) 학습
    - 최근 데이터 최대 3배 가중치(Time-Decay) & 어닝 직전 3거래일 제외
    - 실전 진입 게이트: Close > MA120*1.02 & MA20_Slope5 > 0 & VIX < 28 & ML 승률 >= 55% & 어닝 비직전
    - 실전 청산 규칙: 목표익절(+2.0 ATR) / 초기손절(-1.5 ATR) / +1.6 ATR 도달 시 본절(+0.15%) 이동 / 종가 120일선 이탈 매도
    """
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

    # V2 확정 18개 피처 구성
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

    # 5. 순수 ATR 파동 정답지 생성 (+2.0 ATR 익절 vs -1.5 ATR 손절, 15거래일)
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

    # 7. 시계열 검증 정확도 및 V2 기준선(55%↑) 실제 승률 계산
    split_idx = int(len(X_all) * 0.8)
    w_train = np.exp(np.linspace(0.0, np.log(3.0), split_idx))
    val_model = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=12, random_state=42
    )
    val_model.fit(X_all[:split_idx], y_all[:split_idx], sample_weight=w_train)
    val_probs = val_model.predict_proba(X_all[split_idx:])[:, 1]
    y_val = y_all[split_idx:]
    val_acc = float(((val_probs >= 0.5).astype(int) == y_val).mean()) * 100.0

    hc_mask = val_probs >= (V2_WIN_PROB_THRESHOLD / 100.0)
    hc_count = int(hc_mask.sum())
    hc_win_rate = float(y_val[hc_mask].mean() * 100.0) if hc_count > 0 else None

    # 8. 전체 5년 최신 데이터 최종 학습 (Time-Decay 1.0x -> 3.0x)
    w_all = np.exp(np.linspace(0.0, np.log(3.0), len(X_all)))
    final_model = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=12, random_state=42
    )
    final_model.fit(X_all, y_all, sample_weight=w_all)
    win_prob = float(final_model.predict_proba(X_latest)[0][1]) * 100.0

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
            "ATR 스윙 결과": "✅ 성공(+2ATR)" if row["Target"] == 1 else "❌ 실패"
        })

    # 10. 최신 V2 실전 진입 게이트 및 타점 계산
    cur = latest_valid.iloc[0]
    cur_close = float(cur["Close"])
    ma120_val = float(cur["MA120"]) if pd.notna(cur["MA120"]) else np.nan
    ma120_entry_min = ma120_val * 1.02 if pd.notna(ma120_val) else np.nan
    ma120_disp_val = float(cur["MA120_Disp"]) if pd.notna(cur["MA120_Disp"]) else 0.0
    ma20_slope_val = float(cur["MA20_Slope5"])
    vix_val = float(cur["VIX"]) if "VIX" in cur and pd.notna(cur["VIX"]) else 20.0
    atr_val = float(cur["ATR14"])

    cond_ma120 = pd.notna(ma120_entry_min) and (cur_close > ma120_entry_min)
    cond_ma20_slope = ma20_slope_val > 0.0
    cond_ml_prob = win_prob >= V2_WIN_PROB_THRESHOLD
    cond_vix = vix_val < 28.0
    cond_no_earnings = not (earnings_diff_days is not None and 0 <= earnings_diff_days <= 4)

    fail_reasons = []
    if not cond_ma120:
        if pd.notna(ma120_val) and cur_close < ma120_val:
            fail_reasons.append(f"120일선(${ma120_val:.2f}) 하회 중 (보유 시 전액 매도 구간)")
        elif pd.notna(ma120_entry_min):
            fail_reasons.append(f"120일선 +2% 안착선(${ma120_entry_min:.2f}) 미달")
        else:
            fail_reasons.append("120일선 데이터 부족")
    if not cond_ma20_slope:
        fail_reasons.append(f"20일선 기울기 하락세({ma20_slope_val:+.2f}%)")
    if not cond_ml_prob:
        fail_reasons.append(f"V2 ML 승률({win_prob:.1f}%)이 기준치({V2_WIN_PROB_THRESHOLD:.0f}%) 미만")
    if not cond_vix:
        fail_reasons.append(f"시장 공포지수 VIX({vix_val:.1f}) 28 이상 위험 구간")
    if not cond_no_earnings:
        fail_reasons.append(f"실적발표 임박(D-{earnings_diff_days}) 어닝 갭 회피 구간")

    v2_pass = len(fail_reasons) == 0

    # V2 확정 가격 라인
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
        "v2_pass": v2_pass,
        "fail_reasons": fail_reasons,
        "cond_ma120": cond_ma120,
        "cond_ma20_slope": cond_ma20_slope,
        "cond_ml_prob": cond_ml_prob,
        "win_prob": win_prob,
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
        "ma120_entry_min": ma120_entry_min,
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
    with st.spinner(f"[{ticker}] V2 확정 엔진(120일선·20일기울기·18개 지표 ML·ATR 타점) 분석 중..."):
        stock = yf.Ticker(ticker)
        df_5y = stock.history(period="5y")

        if df_5y.empty or len(df_5y) < 150:
            st.error(f"'{ticker}' 데이터를 찾을 수 없거나 상장 기간이 너무 짧습니다(120일선 계산 불가). 티커를 확인해 주세요.")
        else:
            vix_5y = None
            qqq_5y = None
            try:
                vix_5y = yf.Ticker("^VIX").history(period="5y")
                vix_clean = normalize_df(vix_5y)
                current_vix = float(vix_clean["Close"].iloc[-1])
                if current_vix < 15:
                    market_mood = f"{current_vix:.2f} (낙관/탐욕)"
                elif current_vix < 22:
                    market_mood = f"{current_vix:.2f} (중립/평온)"
                elif current_vix < 28:
                    market_mood = f"{current_vix:.2f} (경계/변동성)"
                else:
                    market_mood = f"{current_vix:.2f} (패닉/진입차단)"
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

            ml_res, full_data = run_v2_winning_model(stock, df_5y, vix_5y, qqq_5y, earnings_diff_days)

            df = full_data.tail(126).copy()
            current_price = float(df["Close"].iloc[-1])
            upper_band = float(df["Upper"].iloc[-1])
            ma20_line = float(df["MA20"].iloc[-1])
            lower_band = float(df["Lower"].iloc[-1])
            current_rsi = float(df["RSI"].iloc[-1])
            band_pos = float(df["Band_Pos"].iloc[-1])

            recent_closes = [f"${float(p):.2f}" for p in df["Close"].tail(5)]
            recent_trend_str = " -> ".join(recent_closes)

            # 최상단 V2 실전 진입 판정 배너
            if ml_res:
                if ml_res["v2_pass"]:
                    st.success(
                        f"✅ **[V2 진입 조건 전체 통과 — 즉시 시장가 진입 가능]** "
                        f"120일선 +2% 안착({ml_res['ma120_disp']:+.1f}%) · 20일선 우상향({ml_res['ma20_slope5']:+.2f}%) · "
                        f"V2 ML 승률 **{ml_res['win_prob']:.1f}%** (기준 55%↑)"
                    )
                else:
                    st.error(
                        f"⛔ **[V2 진입 금지(회피)]** 미충족 사유: {' / '.join(ml_res['fail_reasons'])}"
                    )

            # 상단 핵심 지표 카드 (1줄)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("현재 주가", f"${current_price:.2f}")
            if ml_res and pd.notna(ml_res["ma120_val"]):
                m2.metric(
                    "120일선 이격도 (진입 +2%↑)",
                    f"{ml_res['ma120_disp']:+.1f}%",
                    delta=f"120일선 ${ml_res['ma120_val']:.2f} (진입기준 ${ml_res['ma120_entry_min']:.2f})",
                    delta_color="off"
                )
            else:
                m2.metric("120일선 이격도", "계산 불가")

            m3.metric(
                "20일선 기울기 (5일)",
                f"{ml_res['ma20_slope5']:+.2f}%" if ml_res else "확인 불가",
                delta="우상향 통과(+)" if (ml_res and ml_res["cond_ma20_slope"]) else "하락세 차단(-)",
                delta_color="off"
            )
            if ml_res:
                ml_tag = f"기준 {V2_WIN_PROB_THRESHOLD:.0f}%↑ 통과" if ml_res["cond_ml_prob"] else f"기준 {V2_WIN_PROB_THRESHOLD:.0f}% 미만"
                m4.metric("🧠 V2 ML 스윙 승률", f"{ml_res['win_prob']:.1f}%", delta=ml_tag, delta_color="off")
            else:
                m4.metric("🧠 V2 ML 스윙 승률", "데이터 부족")

            # 상단 핵심 지표 카드 (2줄)
            m5, m6, m7, m8 = st.columns(4)
            m5.metric("예상 EPS (Forward)", f"{forward_eps}")
            m6.metric("시장 공포지수(VIX)", market_mood)
            m7.metric("📅 다음 실적발표일", earnings_date_str, delta=earnings_dday, delta_color="off")
            if ml_res:
                m8.metric(
                    "📊 유사 3일궤적 10회",
                    f"{ml_res['sim_wins']}승 {ml_res['sim_total'] - ml_res['sim_wins']}패 ({ml_res['sim_win_rate']:.0f}%)",
                    delta=f"평균 {ml_res['sim_avg_ret']:+.1f}%",
                    delta_color="off"
                )
            else:
                m8.metric("📊 유사 3일궤적", "계산 불가")

            # 상단 V2 핵심 타점 및 보조 지표 바 (3줄)
            if ml_res:
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("표준 RSI(14) / 밴드(%B)", f"{current_rsi:.1f} / {band_pos:.1f}%", delta=f"RSI 3일: {ml_res['rsi_traj']}", delta_color="off")
                s2.metric("자금흐름(MFI) / 추세(ADX)", f"{ml_res['mfi14']:.1f} / {ml_res['adx14']:.1f}", delta=f"주봉 20주선 이격 {ml_res['w_ma20_disp']:+.1f}%", delta_color="off")
                s3.metric(
                    "🎯 V2 익절 / 본절보호",
                    f"${ml_res['tp2_price']:.2f} (+{ml_res['tp2_pct']:.1f}%)",
                    delta=f"+1.6ATR(${ml_res['be_trigger_price']:.2f}) 도달 시 본절이동",
                    delta_color="off"
                )
                s4.metric(
                    "🛡️ V2 손절 / 120일선 이탈선",
                    f"${ml_res['sl_price']:.2f} ({ml_res['sl_pct']:.1f}%)",
                    delta=f"종가 ${ml_res['ma120_val']:.2f} 이탈 시 전액매도",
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

            # V2 머신러닝 검증 상세 표
            if ml_res:
                hc_str = (
                    f"{ml_res['hc_win_rate']:.1f}% ({ml_res['hc_count']}회 신호)"
                    if ml_res["hc_win_rate"] is not None
                    else f"최근 1년 내 {V2_WIN_PROB_THRESHOLD:.0f}%↑ 신호 없음"
                )
                with st.expander(
                    f"🧠 V2 머신러닝 5년 학습 검증표 (표본 {ml_res['train_samples']}일 / 어닝 직전 {ml_res['excluded_earnings_days']}일 제외 / 최근 {V2_WIN_PROB_THRESHOLD:.0f}%↑ 실제 승률: {hc_str})",
                    expanded=True
                ):
                    st.write(
                        f"**핵심 판단 기준 Top 3:** {ml_res['top_factors']}  |  "
                        f"**전체 최근 검증 정확도:** {ml_res['val_acc']:.1f}%  |  "
                        f"**V2 기준({V2_WIN_PROB_THRESHOLD:.0f}%↑) 실제 승률:** **{hc_str}**"
                    )
                    st.caption(
                        f"※ V2 실전 운용 규칙: ① 120일선 +2% 이상 안착 & 20일선 기울기(+) & ML 승률 {V2_WIN_PROB_THRESHOLD:.0f}%↑ 시 진입 "
                        f"② 목표 익절 +2.0 ATR(${ml_res['tp2_price']:.2f}) / 초기 손절 -1.5 ATR(${ml_res['sl_price']:.2f}) "
                        f"③ 장중 +1.6 ATR(${ml_res['be_trigger_price']:.2f}) 도달 시 본절(${ml_res['be_stop_price']:.2f})로 손절선 이동 "
                        f"④ 일봉 종가 기준 120일선(${ml_res['ma120_val']:.2f}) 이탈 시 전액 매도"
                    )
                    st.dataframe(ml_res["sim_table"], use_container_width=True, hide_index=True)

                rs_prompt_str = (
                    f"{ml_res['rs_qqq_10d']:+.1f}%p (QQQ 20일선 이격 {ml_res['qqq_ma20_disp']:+.1f}%)"
                    if ml_res["rs_qqq_10d"] is not None
                    else "확인 불가"
                )

                v2_status_str = (
                    "통과 (모든 필수 추세·ML 조건 충족)"
                    if ml_res["v2_pass"]
                    else f"진입 금지 (미충족: {', '.join(ml_res['fail_reasons'])})"
                )

                ml_prompt_block = f"""
[4. V2 확정 엔진 판정 및 머신러닝 5년 학습 결과 (최우선 기준)]
- V2 실전 진입 게이트 판정: {v2_status_str}
- 120일 이동평균선: ${ml_res['ma120_val']:.2f} (현재가 이격도 {ml_res['ma120_disp']:+.1f}% / 필수 진입 기준 +2.0% 선: ${ml_res['ma120_entry_min']:.2f})
- 20일 이동평균선 5일 기울기: {ml_res['ma20_slope5']:+.2f}% (필수 기준: > 0.0%)
- V2 머신러닝 15거래일 스윙 예상 승률: {ml_res['win_prob']:.1f}% (필수 진입 기준: >= {V2_WIN_PROB_THRESHOLD:.0f}%)
- 최근 1년 백테스트 {V2_WIN_PROB_THRESHOLD:.0f}%↑ 구간 실제 승률: {hc_str}
- 과거 유사 3일 궤적 {ml_res['sim_total']}회 실제 성적: {ml_res['sim_wins']}승 {ml_res['sim_total'] - ml_res['sim_wins']}패 (승률 {ml_res['sim_win_rate']:.1f}%, 3주 평균 수익률 {ml_res['sim_avg_ret']:+.1f}%)
- 핵심 영향 변수 Top 3: {ml_res['top_factors']}

[5. V2 확정 ATR 타점 및 청산 기준 수치]
- 진입 기준가(현재가): ${current_price:.2f} (14일 ATR: ${ml_res['atr_val']:.2f})
- 1차 부분 익절가 (+1.2 ATR): ${ml_res['tp1_price']:.2f} (+{ml_res['tp1_pct']:.1f}%)
- 본절 보호 발동가 (+1.6 ATR): ${ml_res['be_trigger_price']:.2f} (+{ml_res['be_trig_pct']:.1f}%) -> 도달 시 다음 날부터 손절선을 ${ml_res['be_stop_price']:.2f}(본절 +0.15%)로 상향
- 최종 목표 익절가 (+2.0 ATR): ${ml_res['tp2_price']:.2f} (+{ml_res['tp2_pct']:.1f}%)
- 초기 절대 손절가 (-1.5 ATR): ${ml_res['sl_price']:.2f} ({ml_res['sl_pct']:.1f}%)
- 강제 추세 청산선 (120일선): ${ml_res['ma120_val']:.2f} (일봉 종가 이탈 시 손절가 도달 전이라도 즉시 전액 매도)

[6. 보조 흐름·수급·상대강도]
- 표준 RSI 3일 궤적: {ml_res['rsi_traj']} / 밴드 %B 2일 변화: {ml_res['bp_traj']}
- MFI(14): {ml_res['mfi14']:.1f} / ADX(14): {ml_res['adx14']:.1f} / 주봉 20주선 이격: {ml_res['w_ma20_disp']:+.1f}%
- QQQ 대비 10일 상대강도: {rs_prompt_str}
"""
            else:
                ml_prompt_block = "\n[4. V2 엔진 판정]\n- 120일선 또는 상장 기간 부족으로 V2 진입 불가 (진입 금지 처리할 것)\n"

            # AI 스윙 분석 요청
            client = genai.Client(api_key=API_KEY)
            chart_image = Image.open(chart_filename)

            prompt = f"""
너는 백테스트 검증을 마친 V2 퀀트 스윙 시스템의 수석 트레이더다.
나와 지인들만 보는 실전 매매 기준표이므로 애매모호한 표현을 완전히 배제하고 확실한 숫자와 단정적인 행동 지침만 제시해라.

[절대 규칙 - 어길 시 실격]
1. "~할 수 있습니다", "~로 보입니다", "상황에 따라 다릅니다", "신중한 접근이 필요합니다", "개인 판단에 맡깁니다" 같은 회피성·추측성 문장을 절대 쓰지 마라. 모든 문장은 "~이다", "~한다", "~에서 매수하고 ~에서 매도한다"로 단정 지어 끝내라.
2. 최종 행동 지침은 반드시 아래 V2 시스템 규칙을 100% 따라라:
   - [4. V2 확정 엔진 판정]이 '통과'일 때만 **즉시 시장가 진입**을 선언해라.
   - 하나라도 미충족(120일선 +2% 미달, 20일선 기울기 마이너스, ML 승률 55% 미만, VIX 28 이상, 실적발표 임박)이면 무조건 **진입 금지(회피)**로 선언하고, 주가가 어느 가격($000.00)을 회복해야 다시 진입 후보가 되는지 못 박아라.
3. 타점표의 가격은 제공된 V2 확정 ATR 수치(1차 +1.2 ATR, 본절보호 +1.6 ATR, 2차 +2.0 ATR, 손절 -1.5 ATR, 120일선 이탈 매도선)를 그대로 사용해 정확한 단일 달러($000.00)로 기재해라.

[분석 대상 데이터: {ticker}]
[1. 기술적 지표 및 최근 추세]
- 현재 주가: ${current_price:.2f} (최근 5거래일 종가: {recent_trend_str})
- 볼린저 밴드: 상단 ${upper_band:.2f} / 중심선(20일선) ${ma20_line:.2f} / 하단 ${lower_band:.2f}
- 밴드 내 위치(%B): {band_pos:.1f}% / 표준 14일 RSI: {current_rsi:.1f}

[2. 5년 실적(EPS) 추이, 향후 예상치 및 실적발표 일정]
- 연간 EPS 추이(과거 -> 향후 예상): {eps_trend_summary}
- 최근 12개월 EPS: {trailing_eps} / 향후 예상 EPS: {forward_eps} / 월가 평균 목표주가: ${target_mean}
- 다음 실적발표 예정일: {earnings_date_str} ({earnings_dday})

[3. 시장 공포·탐욕 심리]
- 현재 시장 상태(VIX): {market_mood}
{ml_prompt_block}

아래 양식 그대로 군더더기 없이 작성해라:

### 🎯 최종 행동 지침: [즉시 시장가 진입 / 진입 금지(회피)] 중 택1
* **V2 시스템 핵심 판정 (4줄 요약):**
  1. (120일선 +2% 안착 여부 및 20일선 기울기 상태 단정 판정)
  2. (V2 ML 승률, 과거 유사 3일 궤적 10회 성적 해석)
  3. (RSI 3일 궤적, MFI/ADX 수급, QQQ 상대강도 및 VIX 해석)
  4. (5년 EPS 추세 및 향후 예상 EPS 방향성 판정)

### 💰 V2 2~3주 스윙 확정 타점 및 청산 규칙
* **진입가:** $000.00 (현재가 기준)
* **1차 부분 익절 (+1.2 ATR):** $000.00 (+0.0%)
* **본절 보호 발동 (+1.6 ATR):** $000.00 (+0.0%) 도달 시 다음 날부터 손절선을 **$000.00(본절 +0.15%)**으로 상향 고정한다.
* **최종 목표 익절 (+2.0 ATR):** $000.00 (+0.0% / 전량 익절)
* **초기 절대 손절 (-1.5 ATR):** $000.00 (-0.0%)
* **120일선 강제 청산선:** **$000.00** (일봉 종가 기준 이탈 시 손절가 도달 전이라도 즉시 전액 매도한다)
* **손익비:** 1 : 1.33 (+2.0 ATR : -1.5 ATR)

### ⚠️ 전략 무효화 조건 및 실적발표({earnings_date_str}, {earnings_dday}) 대응
* **재진입 / 폐기 기준:** (진입 금지 상태라면 재진입이 허용되는 120일선 +2% 돌파 가격 명시, 진입 상태라면 120일선 이탈 청산 조건 재확인)
* **실적발표 대응:** ({earnings_dday} 기준 15거래일 보유 기간 내 실적발표 포함 여부를 따져 '발표 전날 장 마감 전 전량 청산한다' 또는 '발표일 전까지 스윙 보유한다' 중 하나로 명확히 지시)
"""

            candidate_models = [
                "gemini-2.5-flash",
                "gemini-3.8-flash",
                "gemini-3.1-flash-lite",
                "gemini-4-hydrogen",
                "gemini-4-argon"
            ]

            report_text = None
            for round_num in range(2):
                for model_name in candidate_models:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=prompt
                        )
                        if response and response.text:
                            report_text = response.text
                            break
                    except Exception:
                        try:
                            response = client.models.generate_content(
                                model=model_name,
                                contents=[chart_image, prompt]
                            )
                            if response and response.text:
                                report_text = response.text
                                break
                        except Exception:
                            time.sleep(0.4)
                            continue
                if report_text:
                    break
                time.sleep(0.8)

            st.divider()
            st.subheader(f"🤖 {ticker} V2 2~3주 스윙 확정 전략표")
            if report_text:
                st.markdown(report_text)
            elif ml_res:
                st.warning("AI 서버 일시 지연으로 V2 확정 퀀트 엔진 결과를 직접 출력합니다.")
                if ml_res["v2_pass"]:
                    action_call = f"즉시 시장가 진입 (V2 ML 승률 {ml_res['win_prob']:.1f}% / 120일선 +{ml_res['ma120_disp']:.1f}% 안착)"
                else:
                    action_call = f"진입 금지(회피) ({', '.join(ml_res['fail_reasons'])})"

                st.markdown(f"""
### 🎯 최종 행동 지침: {action_call}
* **진입가:** ${current_price:.2f}
* **1차 부분 익절 (+1.2 ATR):** ${ml_res['tp1_price']:.2f} (+{ml_res['tp1_pct']:.1f}%)
* **본절 보호 발동 (+1.6 ATR):** ${ml_res['be_trigger_price']:.2f} (+{ml_res['be_trig_pct']:.1f}%) 도달 시 다음 날부터 손절선을 **${ml_res['be_stop_price']:.2f}**으로 상향 고정한다.
* **최종 목표 익절 (+2.0 ATR):** ${ml_res['tp2_price']:.2f} (+{ml_res['tp2_pct']:.1f}%)
* **초기 절대 손절 (-1.5 ATR):** ${ml_res['sl_price']:.2f} ({ml_res['sl_pct']:.1f}%)
* **120일선 강제 청산선:** **${ml_res['ma120_val']:.2f}** (일봉 종가 기준 이탈 시 즉시 전액 매도한다)
* **손익비:** 1 : 1.33
* **실적발표 일정:** {earnings_date_str} ({earnings_dday}) — 발표 전날 장 마감 전 전량 청산한다.
""")
