"""Enhanced multi-factor adaptive strategies per asset class (v148).

Additions: Coppock Curve proxy and KST (Know Sure Thing) proxy for longer-term momentum confirmation,
refined adaptive weighting with regime-based dynamic adjustment incorporating new factors,
enhanced multi-horizon (6-period ROC), improved anomaly detection via z-score + kurtosis + indicator correlation disagreement.
Builds on v147 and zeekiankok92. Paper-only research system.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))

def _macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd - signal_line

def _bb_percent_b(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> pd.Series:
    ma = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = ma + std_dev * std
    lower = ma - std_dev * std
    return (series - lower) / (upper - lower + 1e-8)

def _donchian_percent(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    upper = high.rolling(period).max()
    lower = low.rolling(period).min()
    return (close - lower) / (upper - lower + 1e-8)

def _keltner_percent(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20, mult: float = 2.0) -> pd.Series:
    ema = close.ewm(span=period, adjust=False).mean()
    atr = (high - low).rolling(period).mean()
    upper = ema + mult * atr
    lower = ema - mult * atr
    return (close - lower) / (upper - lower + 1e-8)

def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - sma) / (0.015 * mad + 1e-8)

def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    lowest_low = low.rolling(period).min()
    highest_high = high.rolling(period).max()
    return 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-8)

def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    highest_high = high.rolling(period).max()
    lowest_low = low.rolling(period).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low + 1e-8)

def _momentum(series: pd.Series, period: int = 10) -> pd.Series:
    return series - series.shift(period)

def _roc(series: pd.Series, period: int = 12) -> pd.Series:
    return (series - series.shift(period)) / (series.shift(period) + 1e-8) * 100

def _cmo_proxy(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    sum_up = delta.where(delta > 0, 0).rolling(period).sum()
    sum_down = (-delta.where(delta < 0, 0)).rolling(period).sum()
    return 100 * (sum_up - sum_down) / (sum_up + sum_down + 1e-10)

def _mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    typical = (high + low + close) / 3
    money_flow = typical * volume
    positive_flow = money_flow.where(typical > typical.shift(1), 0).rolling(period).sum()
    negative_flow = money_flow.where(typical < typical.shift(1), 0).rolling(period).sum()
    mfi = 100 - (100 / (1 + positive_flow / (negative_flow + 1e-8)))
    return mfi

def _cmf(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    mfm = ((close - low) - (high - close)) / (high - low + 1e-8)
    mfv = mfm * volume
    return mfv.rolling(period).sum() / (volume.rolling(period).sum() + 1e-8)

def _obv_proxy(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0))
    return (direction * volume).cumsum()

def _sar_proxy(high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    if len(close) < 5:
        return 0.0
    recent_high = high.tail(10).max()
    recent_low = low.tail(10).min()
    mid = (recent_high + recent_low) / 2
    if close.iloc[-1] > mid * 1.002:
        return 1.0
    elif close.iloc[-1] < mid * 0.998:
        return -1.0
    return 0.0

def _supertrend_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, mult: float = 3.0) -> float:
    if len(close) < period + 5:
        return 0.0
    atr = (high - low).rolling(period).mean().iloc[-1] or 0.01
    hl2 = (high + low) / 2
    upper = hl2.iloc[-1] + mult * atr
    lower = hl2.iloc[-1] - mult * atr
    if close.iloc[-1] > upper:
        return 1.0
    elif close.iloc[-1] < lower:
        return -1.0
    return 0.0

def _adx_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    plus_di = 100 * (plus_dm.rolling(period).mean() / (tr.rolling(period).mean() + 1e-8))
    minus_di = 100 * (minus_dm.rolling(period).mean() / (tr.rolling(period).mean() + 1e-8))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    return float(dx.rolling(period).mean().iloc[-1] or 0)

def _ichimoku_proxy(high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    if len(close) < 52:
        return 0.0
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    cloud_top = max(senkou_a.iloc[-1], senkou_b.iloc[-1])
    cloud_bot = min(senkou_a.iloc[-1], senkou_b.iloc[-1])
    if close.iloc[-1] > cloud_top and tenkan.iloc[-1] > kijun.iloc[-1]:
        return 1.0
    elif close.iloc[-1] < cloud_bot and tenkan.iloc[-1] < kijun.iloc[-1]:
        return -1.0
    return 0.0

def _vwap_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> float:
    if len(close) < period:
        return 0.0
    typical = (high + low + close) / 3
    vwap = (typical * volume).rolling(period).sum() / (volume.rolling(period).sum() + 1e-8)
    return float((close.iloc[-1] - vwap.iloc[-1]) / (close.iloc[-1] + 1e-8))

def _heikin_ashi_proxy(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    if len(close) < 5:
        return 0.0
    ha_close = (open_ + high + low + close) / 4
    ha_open = (open_.shift(1) + close.shift(1)) / 2
    ha_open = ha_open.fillna(ha_close)
    if ha_close.iloc[-1] > ha_open.iloc[-1] and ha_close.iloc[-1] > ha_close.iloc[-2]:
        return 1.0
    elif ha_close.iloc[-1] < ha_open.iloc[-1] and ha_close.iloc[-1] < ha_close.iloc[-2]:
        return -1.0
    return 0.0

def _volume_profile_proxy(close: pd.Series, volume: pd.Series, bins: int = 10) -> float:
    if len(close) < 20:
        return 0.5
    recent = close.tail(50)
    vol_recent = volume.tail(50)
    hist, edges = np.histogram(recent, bins=bins, weights=vol_recent)
    max_vol = hist.max()
    total = hist.sum() + 1e-8
    return float(max_vol / total)

def _hurst_proxy(series: pd.Series, lags: int = 20) -> float:
    if len(series) < lags * 2:
        return 0.5
    lags_range = range(2, lags)
    tau = [np.std(np.subtract(series[lag:], series[:-lag])) for lag in lags_range]
    poly = np.polyfit(np.log(lags_range), np.log(tau), 1)
    return float(poly[0] * 2.0)

def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1] or 0.01)

def _tsi_proxy(series: pd.Series, long_period: int = 25, short_period: int = 13) -> float:
    if len(series) < long_period + 5:
        return 0.0
    pc = series.diff()
    double_smoothed_pc = pc.ewm(span=long_period, adjust=False).mean().ewm(span=short_period, adjust=False).mean()
    double_smoothed_abs_pc = pc.abs().ewm(span=long_period, adjust=False).mean().ewm(span=short_period, adjust=False).mean()
    tsi = 100 * double_smoothed_pc / (double_smoothed_abs_pc + 1e-8)
    return float(tsi.iloc[-1] or 0)

def _vortex_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    if len(close) < period + 2:
        return 0.0
    vm_plus = (high - low.shift()).abs()
    vm_minus = (low - high.shift()).abs()
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    vi_plus = vm_plus.rolling(period).sum() / (tr.rolling(period).sum() + 1e-8)
    vi_minus = vm_minus.rolling(period).sum() / (tr.rolling(period).sum() + 1e-8)
    return float((vi_plus - vi_minus).iloc[-1] or 0)

def _drawdown_proxy(series: pd.Series, window: int = 50) -> float:
    if len(series) < window:
        return 0.0
    peak = series.rolling(window).max()
    dd = (series - peak) / (peak + 1e-8)
    return float(dd.iloc[-1] or 0)

def _force_index_proxy(close: pd.Series, volume: pd.Series, period: int = 13) -> float:
    if len(close) < period + 2:
        return 0.0
    fi = close.diff() * volume
    return float(fi.ewm(span=period, adjust=False).mean().iloc[-1] or 0)

def _ultimate_oscillator_proxy(high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    if len(close) < 30:
        return 50.0
    bp = close - pd.concat([low, close.shift(1)], axis=1).min(axis=1)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    avg7 = bp.rolling(7).sum() / (tr.rolling(7).sum() + 1e-8)
    avg14 = bp.rolling(14).sum() / (tr.rolling(14).sum() + 1e-8)
    avg28 = bp.rolling(28).sum() / (tr.rolling(28).sum() + 1e-8)
    uo = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7
    return float(uo.iloc[-1] or 50.0)

def _coppock_proxy(series: pd.Series, wma_period: int = 10, roc1: int = 11, roc2: int = 14) -> float:
    """Coppock Curve proxy: weighted sum of two ROCs, smoothed."""
    if len(series) < max(roc1, roc2) + wma_period + 5:
        return 0.0
    roc_long = _roc(series, roc2)
    roc_short = _roc(series, roc1)
    coppock = (roc_long + roc_short).ewm(span=wma_period, adjust=False).mean()
    return float(coppock.iloc[-1] or 0)

def _kst_proxy(series: pd.Series) -> float:
    """Know Sure Thing (KST) proxy using multi-ROC smoothed."""
    if len(series) < 50:
        return 0.0
    roc1 = _roc(series, 10).ewm(span=10, adjust=False).mean()
    roc2 = _roc(series, 15).ewm(span=10, adjust=False).mean()
    roc3 = _roc(series, 20).ewm(span=10, adjust=False).mean()
    roc4 = _roc(series, 30).ewm(span=15, adjust=False).mean()
    kst = roc1 * 1 + roc2 * 2 + roc3 * 3 + roc4 * 4
    return float(kst.iloc[-1] or 0)

def _anomaly_score(returns: pd.Series, indicators: Dict[str, float]) -> float:
    """Enhanced anomaly score: z-score of recent returns + kurtosis + indicator disagreement."""
    if len(returns) < 10:
        return 0.0
    z = (returns.iloc[-1] - returns.mean()) / (returns.std() + 1e-8)
    kurt = float(returns.kurtosis() or 0)
    norms = []
    for k, v in indicators.items():
        if k in ("rsi", "mfi", "stoch", "will_r", "cmo", "uo"):
            norms.append((v - 50) / 50)
        elif k in ("tsi", "vortex", "cmf"):
            norms.append(np.tanh(v))
    disagreement = float(np.std(norms)) if norms else 0.0
    return float(abs(z) * 0.5 + abs(kurt) * 0.1 + disagreement * 0.4)

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    if len(df) < 50:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    open_ = df.get("open", close.shift(1).fillna(close))
    atr = _atr(high, low, close)
    vol = close.pct_change().rolling(20).std().iloc[-1] or 0.02
    atr_norm = atr / (close.iloc[-1] + 1e-8)
    adaptive_thresh = max(1.5, min(3.0, 2.0 + (vol - 0.02) * 20 + atr_norm * 10))

    returns = close.pct_change().dropna().tail(30)
    if len(returns) > 5:
        hist, _ = np.histogram(returns, bins=8, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log(hist + 1e-8)) / np.log(len(hist) + 1e-8) if len(hist) > 1 else 0.5
    else:
        entropy = 0.5

    hurst = _hurst_proxy(close)
    rsi = _rsi(close).iloc[-1]
    macd_h = _macd_hist(close).iloc[-1]
    bb_b = _bb_percent_b(close).iloc[-1]
    donchian_b = _donchian_percent(high, low, close).iloc[-1]
    keltner_b = _keltner_percent(high, low, close).iloc[-1]
    cci = _cci(high, low, close).iloc[-1]
    stoch = _stochastic(high, low, close).iloc[-1]
    will_r = _williams_r(high, low, close).iloc[-1]
    mom = _momentum(close).iloc[-1]
    roc6 = _roc(close, 6).iloc[-1]
    roc12 = _roc(close, 12).iloc[-1]
    roc24 = _roc(close, 24).iloc[-1]
    roc48 = _roc(close, 48).iloc[-1] if len(close) > 50 else roc24
    roc96 = _roc(close, 96).iloc[-1] if len(close) > 100 else roc48
    cmo = _cmo_proxy(close).iloc[-1]
    mfi = _mfi(high, low, close, volume).iloc[-1]
    cmf = _cmf(high, low, close, volume).iloc[-1]
    adx = _adx_proxy(high, low, close)
    sar_dir = _sar_proxy(high, low, close)
    st_dir = _supertrend_proxy(high, low, close)
    ichi_dir = _ichimoku_proxy(high, low, close)
    vwap_dev = _vwap_proxy(high, low, close, volume)
    ha_dir = _heikin_ashi_proxy(open_, high, low, close)
    vp_conc = _volume_profile_proxy(close, volume)
    tsi = _tsi_proxy(close)
    vortex = _vortex_proxy(high, low, close)
    dd = _drawdown_proxy(close)
    force_idx = _force_index_proxy(close, volume)
    uo = _ultimate_oscillator_proxy(high, low, close)
    coppock = _coppock_proxy(close)
    kst = _kst_proxy(close)
    ema9 = close.ewm(span=9).mean().iloc[-1]
    ema21 = close.ewm(span=21).mean().iloc[-1]
    ema50 = close.ewm(span=50).mean().iloc[-1]
    ema200 = close.ewm(span=200).mean().iloc[-1] if len(close) > 200 else close.ewm(span=100).mean().iloc[-1]
    trend = 1 if (ema9 > ema21 > ema50 > ema200) else (-1 if (ema9 < ema21 < ema50 < ema200) else 0)
    ema_short = close.ewm(span=5).mean().iloc[-1]
    ema_med = close.ewm(span=13).mean().iloc[-1]
    mtf_align = 1 if ema_short > ema_med else (-1 if ema_short < ema_med else 0)

    vol_delta = (volume.diff().fillna(0) * np.sign(close.diff().fillna(0))).rolling(10).mean().iloc[-1]
    vol_ma = volume.rolling(20).mean().iloc[-1] or 1
    vol_confirm = volume.iloc[-1] > vol_ma * 1.15
    obv = _obv_proxy(close, volume)
    obv_slope = obv.diff().rolling(10).mean().iloc[-1] or 0
    liquidity = df.get("liquidity_proxy", volume).iloc[-1] if "liquidity_proxy" in df.columns else vol_ma

    indicators_for_anomaly = {
        "rsi": float(rsi), "mfi": float(mfi), "stoch": float(stoch),
        "will_r": float(will_r), "cmo": float(cmo), "uo": float(uo),
        "tsi": float(tsi), "vortex": float(vortex), "cmf": float(cmf)
    }
    anomaly = _anomaly_score(returns, indicators_for_anomaly)

    # Asset-class specific weighting + regime adaptation (refined for v148)
    if asset_class in ("high_vol", "small_alt", "meme"):
        rsi_w, bb_w, macd_w, stoch_w, cci_w, don_w, kel_w, mom_w, mfi_w, cmo_w = 0.12, 0.08, 0.05, 0.10, 0.07, 0.08, 0.08, 0.07, 0.10, 0.07
        thresh_mult = 1.42 if asset_class == "meme" else 1.36
    elif asset_class == "stable":
        rsi_w, bb_w, macd_w, stoch_w, cci_w, don_w, kel_w, mom_w, mfi_w, cmo_w = 0.06, 0.28, 0.04, 0.04, 0.02, 0.06, 0.08, 0.05, 0.08, 0.04
        thresh_mult = 0.50
    elif asset_class == "perp":
        rsi_w, bb_w, macd_w, stoch_w, cci_w, don_w, kel_w, mom_w, mfi_w, cmo_w = 0.11, 0.08, 0.16, 0.06, 0.05, 0.06, 0.08, 0.07, 0.07, 0.07
        thresh_mult = 1.08
    elif asset_class == "defi":
        rsi_w, bb_w, macd_w, stoch_w, cci_w, don_w, kel_w, mom_w, mfi_w, cmo_w = 0.09, 0.10, 0.10, 0.06, 0.05, 0.08, 0.08, 0.08, 0.07, 0.07
        thresh_mult = 1.15
    else:
        rsi_w, bb_w, macd_w, stoch_w, cci_w, don_w, kel_w, mom_w, mfi_w, cmo_w = 0.11, 0.10, 0.11, 0.08, 0.05, 0.08, 0.08, 0.06, 0.05, 0.06
        thresh_mult = 1.0

    # Regime boost incorporating Hurst, ATR, Vortex, TSI, drawdown, CMO, Force, UO, Coppock, KST alignment
    cmo_bias = 1 if cmo > 0 else (-1 if cmo < 0 else 0)
    uo_bias = 1 if uo > 50 else (-1 if uo < 50 else 0)
    coppock_bias = 1 if coppock > 0 else (-1 if coppock < 0 else 0)
    kst_bias = 1 if kst > 0 else (-1 if kst < 0 else 0)
    alignment = (st_dir == trend) and (sar_dir == trend) and (ichi_dir == trend or ichi_dir == 0) and (ha_dir == trend or ha_dir == 0) and (np.sign(vortex) == trend or vortex == 0) and (cmo_bias == trend or cmo_bias == 0) and (uo_bias == trend or uo_bias == 0) and (coppock_bias == trend or coppock_bias == 0) and (kst_bias == trend or kst_bias == 0)
    mtf_boost = 0.78 if mtf_align == trend and abs(trend) == 1 else 1.0
    entropy_boost = 0.82 if entropy < 0.6 and abs(trend) == 1 else 1.0
    hurst_boost = 0.84 if (hurst > 0.55 and abs(trend) == 1) or (hurst < 0.45 and abs(trend) == 0) else 1.0
    atr_boost = 0.87 if atr_norm < 0.03 and abs(trend) == 1 else 1.0
    dd_boost = 0.89 if dd > -0.15 and abs(trend) == 1 else 1.0
    anomaly_boost = 1.35 if anomaly > 2.5 else (0.82 if anomaly < 0.8 and abs(trend) == 1 else 1.0)
    if abs(trend) == 1 and adx > 20 and vol_confirm and alignment and np.sign(obv_slope) == trend:
        thresh_mult *= 0.58 * mtf_boost * entropy_boost * hurst_boost * atr_boost * dd_boost * anomaly_boost
    elif adx < 14 or entropy > 0.85 or (hurst > 0.6 and abs(trend) == 0) or atr_norm > 0.08 or dd < -0.25 or anomaly > 3.0:
        thresh_mult *= 1.32

    multi_roc = (roc6 * 0.30 + roc12 * 0.25 + roc24 * 0.20 + roc48 * 0.15 + roc96 * 0.10)
    force_norm = np.tanh(force_idx / (close.iloc[-1] * vol_ma * 0.01 + 1e-8))
    coppock_norm = np.tanh(coppock / 5)
    kst_norm = np.tanh(kst / 10)
    score = (
        (50 - rsi) / 50 * rsi_w +
        (0.5 - bb_b) * 2 * bb_w +
        np.tanh(macd_h / (close.iloc[-1] * 0.001 + 1e-8)) * macd_w +
        (50 - stoch) / 50 * stoch_w +
        np.tanh(cci / 100) * cci_w +
        (0.5 - donchian_b) * 2 * don_w +
        (0.5 - keltner_b) * 2 * kel_w +
        np.tanh(mom / (close.iloc[-1] * 0.01 + 1e-8)) * mom_w +
        (50 - mfi) / 50 * mfi_w +
        (cmo / 100) * cmo_w +
        np.tanh(cmf * 5) * 0.035 +
        np.tanh(multi_roc / 5) * 0.045 +
        np.tanh(vol_delta / (vol_ma + 1e-8)) * 0.025 +
        np.tanh(obv_slope / (vol_ma + 1e-8)) * 0.035 +
        (adx / 50) * 0.045 * (1 if trend != 0 else 0.5) +
        st_dir * 0.025 +
        sar_dir * 0.018 +
        ichi_dir * 0.025 +
        np.tanh(vwap_dev * 50) * 0.035 +
        mtf_align * 0.018 +
        ha_dir * 0.018 +
        (vp_conc - 0.3) * 0.018 +
        np.tanh(tsi / 50) * 0.035 +
        np.tanh(vortex * 2) * 0.035 +
        np.tanh(dd * 5) * 0.025 +
        force_norm * 0.030 +
        ((uo - 50) / 50) * 0.035 +
        coppock_norm * 0.040 +
        kst_norm * 0.038 +
        (np.log1p(liquidity) / 20) * 0.025 if asset_class in ("defi", "meme") else 0 +
        np.tanh((0.02 - atr_norm) * 20) * 0.018 -
        (anomaly * 0.055)
    ) * (1 if trend >= 0 else -1)

    signals = []
    last_close = float(close.iloc[-1])
    if score > adaptive_thresh * thresh_mult * 0.18:
        signals.append({
            "side": "buy",
            "asset_class": asset_class,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi),
            "cmo": float(cmo),
            "mfi": float(mfi),
            "cmf": float(cmf),
            "roc6": float(roc6),
            "roc12": float(roc12),
            "roc24": float(roc24),
            "roc48": float(roc48),
            "roc96": float(roc96),
            "bb_percent_b": float(bb_b),
            "hurst": float(hurst),
            "entropy": float(entropy),
            "atr": float(atr),
            "tsi": float(tsi),
            "vortex": float(vortex),
            "drawdown": float(dd),
            "force_index": float(force_idx),
            "ultimate_osc": float(uo),
            "coppock": float(coppock),
            "kst": float(kst),
            "anomaly_score": float(anomaly),
            "adx_proxy": float(adx),
            "supertrend_dir": float(st_dir),
            "heikin_ashi_dir": float(ha_dir),
            "vol_confirm": bool(vol_confirm),
            "reason": "multi_factor_bullish_v148"
        })
    elif score < -adaptive_thresh * thresh_mult * 0.18:
        signals.append({
            "side": "sell",
            "asset_class": asset_class,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi),
            "cmo": float(cmo),
            "mfi": float(mfi),
            "cmf": float(cmf),
            "roc6": float(roc6),
            "roc12": float(roc12),
            "roc24": float(roc24),
            "roc48": float(roc48),
            "roc96": float(roc96),
            "bb_percent_b": float(bb_b),
            "hurst": float(hurst),
            "entropy": float(entropy),
            "atr": float(atr),
            "tsi": float(tsi),
            "vortex": float(vortex),
            "drawdown": float(dd),
            "force_index": float(force_idx),
            "ultimate_osc": float(uo),
            "coppock": float(coppock),
            "kst": float(kst),
            "anomaly_score": float(anomaly),
            "adx_proxy": float(adx),
            "supertrend_dir": float(st_dir),
            "heikin_ashi_dir": float(ha_dir),
            "vol_confirm": bool(vol_confirm),
            "reason": "multi_factor_bearish_v148"
        })
    else:
        signals.append({
            "side": "hold",
            "asset_class": asset_class,
            "price": last_close,
            "score": float(score),
            "cmo": float(cmo),
            "hurst": float(hurst),
            "entropy": float(entropy),
            "atr": float(atr),
            "tsi": float(tsi),
            "vortex": float(vortex),
            "drawdown": float(dd),
            "force_index": float(force_idx),
            "ultimate_osc": float(uo),
            "coppock": float(coppock),
            "kst": float(kst),
            "anomaly_score": float(anomaly),
            "reason": "neutral"
        })
    return signals
