"""
Quantitative Algorithmic Trading Model With Built in Metrics
=========================================================================
Top Section   : IMMUTABLE CORE (Data, Metrics, Backtest/CI, Killswitches, Execution)
Bottom Section: EDITABLE ZONE (Custom Strategies, Optional Built-ins, Magazine Queue)
"""

from __future__ import annotations

import json
import math
import os
import smtplib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import pandas_ta as ta  # Install `pandas-ta-classic` if needed
except ImportError:
    ta = None

try:
    import ccxt
except ImportError:
    ccxt = None

try:
    import requests
except ImportError:
    requests = None

try:
    from dotenv import load_dotenv
    # Specify a custom env filename in the current working directory via
    # dotenv_path="ENV_NAME_HERE" (e.g., apikeys.env), or a full/relative
    # path via dotenv_path="PATH/TO/YOUR/FILE" if your key file lives elsewhere.
    # Alternatively, remove dotenv_path and keep load_dotenv() to search for a
    # file named ".env" automatically.
    load_dotenv(dotenv_path="ENV_FILE_HERE or PATH/TO/YOUR/FILE")
except ImportError:
    pass


# ==============================================================================
# 1. IMMUTABLE ENGINE CONSTANTS & CONFIGURATION
# ==============================================================================

RISK_PER_TRADE_FRACTION: float = 0.02     # Fixed 0.02 (2%) account equity = 1.0R
MIN_LOWER_BOUND_R: float = 0.08           # Required lower bound of 95% CI on R
Z_SCORE_95: float = 1.96                  # Two-sided 95% confidence interval z-score
MIN_RR_START: float = 2.0                 # Minimum entry reward-to-risk ratio (2:1)
RR_STEP: float = 0.2                      # Scaling step (+0.2:1)
MAX_RR_CAP: float = 50.0                  # Extreme anomaly ceiling (50:1)
OUTLIER_IGNORE_R_THRESHOLD: float = 8.0   # Trades >= 8.0R excluded from CI estimation

# When True, prints per-slot bar evaluation counts to help diagnose 0-trade runs
DEBUG_DIAGNOSTICS: bool = False

# If True, closes an open trade at market when a single-bar volatility spike occurs;
# if False, lets SL/TP/timeout manage the trade while still blocking new entries on the spike bar.
CLOSE_TRADE_ON_OUTLIER_BAR: bool = True

# Minimum trades required in lookback window before strategy is eligible
MIN_TRADES_FOR_WINDOW: Dict[str, int] = {
    "1m": 60, "5m": 60, "10m": 60,
    "15m": 60, "30m": 60, "45m": 60,
    "50m": 60, "1h": 60,
    "2h": 60,
    "4h": 60,
    "1d": 60,
}

# Lookback months required to satisfy the minimum-trade rule by timeframe
MIN_SAMPLE_MONTHS_BY_TF: Dict[str, int] = {
    "1m": 4, "5m": 4, "10m": 4,
    "15m": 4, "30m": 4, "45m": 4,
    "50m": 4, "1h": 4,
    "2h": 8,
    "3h": 12,
    "4h": 16,
    "1d": 24,
}

# Max holding duration in hours before force-closing at market
TIMEOUT_HOURS_BY_TF: Dict[str, float] = {
    "1m": 1.0,
    "5m": 8.0, "10m": 8.0, "15m": 8.0,
    "30m": 24.0, "45m": 24.0,
    "50m": 48.0, "1h": 48.0,
    "2h": 120.0, "3h": 120.0, "4h": 120.0,
    "1d": 1000.0,
}

# Single-candle price move thresholds (%) flagged as volatility anomalies
OUTLIER_MOVE_PCT: Dict[str, float] = {
    "crypto_major": 10.0,     # BTC, ETH
    "crypto_alt": 15.0,       # Other altcoins
    "stock_midcap": 7.0,      # $2B - $10B market cap
    "stock_smallcap": 12.0,   # <= $2B market cap (and below)
    "commodity_metal": 4.0,   # Gold, Silver
    "commodity_energy": 8.0,  # Oil, Natural Gas
    "commodity_other": 6.0,   # Other commodities
    "forex": 1.5,             # All forex pairs
}

LOG_DIR = Path("quantalgo_logs")
CACHE_DIR = Path("data_cache")
AUDIT_LOG_PATH = LOG_DIR / "audit_log.jsonl"


# ==============================================================================
# 2. DATA STRUCTURES
# ==============================================================================
# Here we define the core typed records passed across backtesting, signal evaluation,
# and strategy queue management so that the model can use these data classes to inspect trade outcomes,
# statistical validation results, strategy signals, and slot configurations.

# Individual simulated trade record with entry/exit prices, R outcome, and decay weight.
@dataclass
class TradeResult:
    entry_index: int
    exit_index: int
    direction: str          # "LONG" or "SHORT"
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    planned_rr: float
    realized_r: float
    exit_reason: str        # "TP", "SL", "TIMEOUT", "EARLY_EXIT", "OUTLIER_EXIT"
    age_months: float
    weight: float


# Aggregated backtest summary and killswitch pass/fail flags for a strategy slot.
@dataclass
class EvaluationReport:
    strategy_name: str
    symbol: str
    timeframe: str
    total_trades: int
    wins: int
    losses: int
    mean_r: float
    ci_low_r: float
    ci_high_r: float
    excluded_high_r_count: int
    passed_sample_check: bool
    passed_edge_check: bool
    passed_outlier_check: bool
    reason: str
    trades: List[TradeResult] = field(default_factory=list)


# Per-bar trading instruction returned by a strategy evaluation function.
@dataclass
class SignalDecision:
    action: str                     # "LONG", "SHORT", or "HOLD"
    stop_distance: Optional[float] = None
    max_take_profit_distance: Optional[float] = None
    early_exit: bool = False
    note: str = ""


# Configuration binding a strategy function to a market, asset, timeframe, and parameters.
@dataclass
class StrategySlot:
    name: str
    market: str                     # "crypto", "stocks", "forex", "commodities"
    symbol: str
    timeframe: str
    evaluate_bar: Callable[[pd.DataFrame, int, Dict[str, Any]], SignalDecision]
    sub_segment: str = "crypto_major"
    enabled: bool = True
    params: Dict[str, Any] = field(default_factory=dict)


# ==============================================================================
# 3. TIMEFRAME BINS & WILSON DECAY WEIGHTS
# ==============================================================================
# Here we convert timeframe metrics into bar counts and time-decay weighting rules.
# Older trades lose their value weight based on candle age and adjusted with a
# Wilson-style lower-bound factor so recent performance carries more influence on the Prediction Interval.

# Parses timeframe strings like "15m", "4h", or "1d" into integer minutes.
def timeframe_to_minutes(tf: str) -> int:
    tf = tf.strip().lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    raise ValueError(f"Unsupported timeframe: {tf}")


# Converts maximum holding hours of a trade  into an equivalent number of timeframe bars
# For example: a 5 minute chart timeframe with a limit time of an open trade is 5 hours
# So we make the 5 hours limit translated into 60 bars because 60 bars of 5 minutes is 5 hours.
def get_timeout_bars(timeframe: str) -> int:
    tf_norm = timeframe.strip().lower()
    hours = TIMEOUT_HOURS_BY_TF.get(tf_norm)
    if hours is None:
        mins = timeframe_to_minutes(tf_norm)
        hours = 48.0 if mins <= 60 else 120.0
    minutes_per_bar = max(1, timeframe_to_minutes(tf_norm))
    return max(1, int(round((hours * 60.0) / minutes_per_bar)))


# Selects the lookback window (in months) and age-decay function for a timeframe.
def get_lookback_months_and_decay_fn(timeframe: str) -> Tuple[Optional[int], Callable[[float], float]]:
    """
    Returns (max_months_or_none_for_all, decay_weight_fn(age_in_months)).
    age_in_months = 0.0 is most recent candle; larger numbers are older candles.
    """
    tf = timeframe.strip().lower()
    mins = timeframe_to_minutes(tf)

    if mins <= 10:
        def w_10m(age: float) -> float:
            age_weeks = age * 4.348
            if age_weeks <= 1.0:
                return 1.0
            if age_weeks <= 2.0:
                return 0.6
            if age_weeks <= 3.0:
                return 0.4
            if age_weeks <= 5.0:
                return 0.2
            return 0.0
        return 3, w_10m

    if 15 <= mins <= 45:
        def w_15_45m(age: float) -> float:
            if age <= 2.0:
                return 1.0
            if age <= 4.0:
                return 0.7
            if age <= 7.0:
                return 0.5
            if age <= 12.0:
                return 0.2
            return 0.0
        return 12, w_15_45m

    if 50 <= mins <= 60:
        def w_50m_1h(age: float) -> float:
            if age <= 2.0:
                return 1.0
            if age <= 5.0:
                return 0.8
            if age <= 9.0:
                return 0.6
            if age <= 12.0:
                return 0.4
            if age <= 18.0:
                return 0.2
            return 0.0
        return 18, w_50m_1h

    if mins == 120:
        def w_2h(age: float) -> float:
            if age <= 4.0:
                return 1.0
            if age <= 10.0:
                return 0.8
            if age <= 16.0:
                return 0.6
            if age <= 24.0:
                return 0.4
            if age <= 36.0:
                return 0.2
            return 0.0
        return 36, w_2h

    if mins == 180:
        def w_3h(age: float) -> float:
            if age <= 8.0:
                return 1.0
            if age <= 16.0:
                return 0.8
            if age <= 24.0:
                return 0.6
            if age <= 48.0:
                return 0.4
            if age <= 54.0:
                return 0.2
            return 0.0
        return 54, w_3h

    if mins == 240:
        def w_4h(age: float) -> float:
            if age <= 8.0:
                return 1.0
            if age <= 24.0:
                return 0.8
            if age <= 36.0:
                return 0.6
            if age <= 48.0:
                return 0.4
            if age <= 72.0:
                return 0.2
            return 0.0
        return 72, w_4h

    def w_1d(age: float) -> float:
        if age <= 12.0:
            return 1.0
        if age <= 24.0:
            return 0.8
        if age <= 48.0:
            return 0.6
        if age <= 96.0:
            return 0.4
        if age <= 120.0:
            return 0.2
        return 0.0
    return 120, w_1d


# Returns the age_in_months cutoff covering the 1.0 weight period and the second most valuable period.
def _get_recent_sample_cutoff_months(timeframe: str) -> float:
    tf = timeframe.strip().lower()
    mins = timeframe_to_minutes(tf)

    if mins <= 10:
        return 2.0 / 4.348
    if 15 <= mins <= 45:
        return 4.0
    if 50 <= mins <= 60:
        return 5.0
    if mins == 120:
        return 10.0
    if mins == 180:
        return 16.0
    if mins == 240:
        return 24.0
    return 24.0


# Applies a conservative lower-bound adjustment to a raw decay weight in [0, 1].
def wilson_adjusted_weight(raw_decay_weight: float, z: float = Z_SCORE_95) -> float:
    p = max(0.0, min(1.0, float(raw_decay_weight)))
    if p <= 0.0:
        return 0.0
    denom = 1.0 + (z * z)
    centre = p + (z * z) * 0.5
    spread = z * math.sqrt((p * (1.0 - p)) + ((z * z) * 0.25))
    return max(0.0, min(1.0, (centre - spread) / denom))


# ==============================================================================
# 4. MARKET DATA ADAPTERS (CCXT FOR CRYPTO, TWELVE DATA FOR OTHERS)
# ==============================================================================
# Here the model retrieves historical OHLCV(Open, High, Low, Close, Volume) candle series from Binance (via CCXT) for crypto
# or Twelve Data for non-crypto markets, with local Parquet caching and date slicing.

def _cache_file(market: str, symbol: str, timeframe: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_sym = symbol.replace("/", "_").replace(":", "_")
    return CACHE_DIR / f"{market}_{safe_sym}_{timeframe}.parquet"


# Loads cached OHLCV candles if available or fetches and caches fresh historical data.
def fetch_ohlcv_data(
    market: str,
    symbol: str,
    timeframe: str,
    max_months: Optional[int] = 12,
    use_cache: bool = True,
) -> pd.DataFrame:
    cache_path = _cache_file(market, symbol, timeframe)
    if use_cache and cache_path.exists():
        df_cached = pd.read_parquet(cache_path)
        if not df_cached.empty:
            return _slice_months(df_cached, max_months)

    market_norm = market.strip().lower()
    if market_norm == "crypto":
        df = _fetch_crypto_ccxt(symbol, timeframe, max_months)
    else:
        df = _fetch_twelve_data(symbol, timeframe, max_months)

    if df.empty:
        raise RuntimeError(f"No OHLCV data retrieved for {market}:{symbol} ({timeframe}).")

    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    if use_cache:
        df.to_parquet(cache_path, index=False)

    return _slice_months(df, max_months)


# Filters a DataFrame to rows within `max_months` of the latest timestamp.
def _slice_months(df: pd.DataFrame, max_months: Optional[int]) -> pd.DataFrame:
    if max_months is None or df.empty:
        return df.sort_values("timestamp").reset_index(drop=True)
    latest_ts = pd.to_datetime(df["timestamp"], utc=True).max()
    cutoff = latest_ts - pd.DateOffset(months=int(max_months))
    sliced = df[pd.to_datetime(df["timestamp"], utc=True) >= cutoff].copy()
    return sliced.sort_values("timestamp").reset_index(drop=True)


# Paginates historical OHLCV candles from Binance using CCXT.
def _fetch_crypto_ccxt(symbol: str, timeframe: str, max_months: Optional[int]) -> pd.DataFrame:
    if ccxt is None:
        raise ImportError("Install `ccxt` to fetch crypto OHLCV data.")
    exchange = ccxt.binance({"enableRateLimit": True})
    if not exchange.has.get("fetchOHLCV"):
        raise RuntimeError("Selected CCXT exchange does not support fetchOHLCV.")

    now_ms = exchange.milliseconds()
    months = max_months if max_months is not None else 120
    since_ms = now_ms - int(months * 30.4375 * 24 * 60 * 60 * 1000)

    all_rows: List[List[Any]] = []
    limit = 1000
    step_ms = max(60_000, timeframe_to_minutes(timeframe) * 60_000)

    # Loop fetches batches forward in time until reaching the current timestamp.
    while since_ms < now_ms:
        batch = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = batch[-1][0]
        next_since = max(last_ts + step_ms, since_ms + step_ms * len(batch))
        if next_since <= since_ms:
            break
        since_ms = next_since
        time.sleep(exchange.rateLimit / 1000.0 if exchange.rateLimit else 0.1)

    if not all_rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    out = pd.DataFrame(all_rows, columns=["ts_ms", "open", "high", "low", "close", "volume"])
    out["timestamp"] = pd.to_datetime(out["ts_ms"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out[["timestamp", "open", "high", "low", "close", "volume"]].dropna().reset_index(drop=True)


def _map_tf_to_twelvedata(timeframe: str) -> str:
    tf = timeframe.strip().lower()
    mapping = {
        "1m": "1min", "5m": "5min", "10m": "10min",
        "15m": "15min", "30m": "30min", "45m": "45min",
        "50m": "1h", "1h": "1h",
        "2h": "2h", "3h": "3h", "4h": "4h",
        "1d": "1day",
    }
    return mapping.get(tf, tf)


# Queries the Twelve Data time_series endpoint for non-crypto instruments.
def _fetch_twelve_data(symbol: str, timeframe: str, max_months: Optional[int]) -> pd.DataFrame:
    if requests is None:
        raise ImportError("Install `requests` to query Twelve Data API.")
    api_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if not api_key:
        raise ValueError("TWELVEDATA_API_KEY is missing in environment / .env.")

    interval = _map_tf_to_twelvedata(timeframe)
    months = max_months if max_months is not None else 120
    start_dt = (datetime.now(timezone.utc) - pd.DateOffset(months=int(months))).strftime("%Y-%m-%d %H:%M:%S")

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "start_date": start_dt,
        "outputsize": 5000,
        "apikey": api_key,
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("status") == "error" or "values" not in payload:
        raise RuntimeError(f"Twelve Data error for {symbol}: {payload.get('message', payload)}")

    rows = payload["values"]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["datetime"], utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = 0.0
    return df[["timestamp", "open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)


# ==============================================================================
# 5. OPTIONAL PRE-BUILT METRICS LIBRARY (SUMMONED ON DEMAND)
# ==============================================================================
# Here we have reusable technical indicators and price-structure series such as RSI,
# moving averages, ATR, VWAP/AVWAP, support/resistance ranges, and Fibonacci levels.
# Uses `pandas_ta` when installed with pure pandas/NumPy fallbacks.

class MetricsRegistry:
    """
    Pre-built technical indicators & market-structure metrics.
    Strategies only compute what they explicitly summon.
    """

    @staticmethod
    def rsi(df: pd.DataFrame, length: int = 14) -> pd.Series:
        if ta is not None:
            s = ta.rsi(df["close"], length=length)
            if s is not None:
                return s
        delta = df["close"].diff()
        gain = delta.clip(lower=0.0).rolling(length).mean()
        loss = (-delta.clip(upper=0.0)).rolling(length).mean()
        rs = gain / loss.replace(0.0, np.nan)
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def ema(df: pd.DataFrame, length: int) -> pd.Series:
        if ta is not None:
            s = ta.ema(df["close"], length=length)
            if s is not None:
                return s
        return df["close"].ewm(span=length, adjust=False).mean()

    @staticmethod
    def sma(df: pd.DataFrame, length: int) -> pd.Series:
        if ta is not None:
            s = ta.sma(df["close"], length=length)
            if s is not None:
                return s
        return df["close"].rolling(length).mean()

    @staticmethod
    def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
        if ta is not None:
            s = ta.atr(df["high"], df["low"], df["close"], length=length)
            if s is not None:
                return s
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ], axis=1).max(axis=1)
        return tr.rolling(length).mean()

    @staticmethod
    def support_resistance_zones(df: pd.DataFrame, lookback: int = 96) -> pd.DataFrame:
        return pd.DataFrame({
            "support_low": df["low"].rolling(lookback, min_periods=1).min(),
            "resistance_high": df["high"].rolling(lookback, min_periods=1).max(),
            "mid_50": 0.5 * (
                df["low"].rolling(lookback, min_periods=1).min()
                + df["high"].rolling(lookback, min_periods=1).max()
            ),
        }, index=df.index)

    @staticmethod
    def volume(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
        vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        return pd.DataFrame({
            "volume": vol,
            "volume_sma": vol.rolling(length, min_periods=1).mean(),
        }, index=df.index)

    @staticmethod
    def vwap(df: pd.DataFrame, session_tz: str = "America/New_York") -> pd.Series:
        typical_px = (df["high"] + df["low"] + df["close"]) / 3.0
        vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        pv = typical_px * vol
        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            try:
                session_day = ts.dt.tz_convert(session_tz).dt.date
            except Exception:
                session_day = ts.dt.date
            cum_pv = pv.groupby(session_day).cumsum()
            cum_vol = vol.groupby(session_day).cumsum().replace(0.0, np.nan)
            return (cum_pv / cum_vol).fillna(typical_px)
        cum_vol = vol.cumsum().replace(0.0, np.nan)
        return (pv.cumsum() / cum_vol).fillna(typical_px)

    @staticmethod
    def avwap(
        df: pd.DataFrame,
        anchor_timestamp: Optional[Any] = None,
        anchor_index: int = 0,
    ) -> pd.Series:
        typical_px = (df["high"] + df["low"] + df["close"]) / 3.0
        vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        start_pos = max(0, min(len(df) - 1, int(anchor_index))) if len(df) > 0 else 0
        if anchor_timestamp is not None and "timestamp" in df.columns and len(df) > 0:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            target_ts = pd.to_datetime(anchor_timestamp, utc=True)
            matches = np.where(ts >= target_ts)[0]
            if len(matches) > 0:
                start_pos = int(matches[0])
        mask = pd.Series(np.arange(len(df)) >= start_pos, index=df.index)
        pv_anchored = (typical_px * vol).where(mask, 0.0)
        vol_anchored = vol.where(mask, 0.0)
        cum_vol = vol_anchored.cumsum().replace(0.0, np.nan)
        out = pv_anchored.cumsum() / cum_vol
        return out.where(mask, np.nan)

    @staticmethod
    def fibonacci_retracement(df: pd.DataFrame, lookback: int = 96) -> pd.DataFrame:
        swing_high = df["high"].rolling(lookback, min_periods=1).max()
        swing_low = df["low"].rolling(lookback, min_periods=1).min()
        span = swing_high - swing_low
        return pd.DataFrame({
            "fib_swing_high": swing_high,
            "fib_swing_low": swing_low,
            "fib_0_382": swing_high - (0.382 * span),
            "fib_0_500": swing_high - (0.500 * span),
            "fib_0_618": swing_high - (0.618 * span),
            "fib_0_786": swing_high - (0.786 * span),
        }, index=df.index)


# ==============================================================================
# 6. IMMUTABLE SCREENING, R:R SCALING, PARTIAL EXITS & KILLSWITCH ENGINE
# ==============================================================================
# Here the model simulates trades chronologically bar-by-bar, scales reward-to-risk ratios,
# handles spike bars and early/timeout exits, and computes weighted 95%
# confidence intervals on R to enforce sample and edge killswitches.

# Flags individual bars whose close-to-close percentage move exceeds segment limits.
def get_outlier_flags(df: pd.DataFrame, sub_segment: str) -> Tuple[pd.Series, float, Optional[str]]:
    """
    Identifies individual bars where single-candle close-to-close % move exceeds
    the segment threshold, without discarding the rest of the dataset.
    """
    threshold_pct = OUTLIER_MOVE_PCT.get(sub_segment, 10.0)
    pct_change = df["close"].pct_change().abs() * 100.0
    spike_mask = (pct_change > threshold_pct).fillna(False)
    if spike_mask.any():
        max_jump = float(pct_change[spike_mask].max())
        msg = (
            f"Spike bars detected ({int(spike_mask.sum())} bar(s), "
            f"max {max_jump:.2f}% > {threshold_pct:.2f}% for '{sub_segment}'); handled per-bar."
        )
        return spike_mask, threshold_pct, msg
    return spike_mask, threshold_pct, None


# Expands reward-to-risk from MIN_RR_START in RR_STEP increments up to max_tp_dist or MAX_RR_CAP.
def scale_reward_to_risk(stop_dist: float, max_tp_dist: Optional[float]) -> Optional[float]:
    """
    Starts at 2.0:1 R:R and scales up by +0.2:1 up to 50.0:1 if max_tp_dist permits.
    Rejects setups if even 2.0:1 exceeds max_tp_dist.
    """
    if stop_dist <= 0.0 or math.isnan(stop_dist):
        return None
    if max_tp_dist is not None and max_tp_dist < (MIN_RR_START * stop_dist):
        return None

    rr = MIN_RR_START
    while rr + RR_STEP <= MAX_RR_CAP + 1e-9:
        next_rr = round(rr + RR_STEP, 4)
        if max_tp_dist is not None and (next_rr * stop_dist) > max_tp_dist:
            break
        rr = next_rr
    return min(rr, MAX_RR_CAP)


# Calculates realized R for non-TP/SL exits, floored at -1.0R.
def _compute_partial_r(direction: str, entry: float, stop: float, exit_px: float, risk_dist: float) -> float:
    if risk_dist <= 0.0:
        return 0.0
    raw_pnl = (exit_px - entry) if direction == "LONG" else (entry - exit_px)
    return max(-1.0, raw_pnl / risk_dist)


# Runs a chronological bar-by-bar backtest and evaluates sample and CI killswitches.
def screen_candles_left_to_right(
    slot: StrategySlot,
    df: pd.DataFrame,
) -> EvaluationReport:
    """
    Scans candles strictly left-to-right from the start of the specified data window.
    Handles single-bar volatility spikes per-bar instead of aborting the entire backtest.
    """
    if df.empty:
        min_required = MIN_TRADES_FOR_WINDOW.get(slot.timeframe.strip().lower(), 60)
        return EvaluationReport(
            strategy_name=slot.name,
            symbol=slot.symbol,
            timeframe=slot.timeframe,
            total_trades=0,
            wins=0,
            losses=0,
            mean_r=0.0,
            ci_low_r=0.0,
            ci_high_r=0.0,
            excluded_high_r_count=0,
            passed_sample_check=False,
            passed_edge_check=False,
            passed_outlier_check=True,
            reason=f"Insufficient trades (0 < {min_required} required); empty DataFrame.",
        )

    spike_mask, _, spike_msg = get_outlier_flags(df, slot.sub_segment)
    passed_outlier = not bool(spike_mask.any())

    _, decay_fn = get_lookback_months_and_decay_fn(slot.timeframe)
    timeout_bars = get_timeout_bars(slot.timeframe)

    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    end_ts = timestamps.iloc[-1]

    trades: List[TradeResult] = []
    in_position = False
    active_trade: Optional[Dict[str, Any]] = None

    hold_bars = 0
    raw_entries = 0
    rr_rejected = 0
    spike_bars_seen = 0

    for i in range(len(df)):
        row = df.iloc[i]
        px_high = float(row["high"])
        px_low = float(row["low"])
        px_close = float(row["close"])
        is_spike_bar = bool(spike_mask.iloc[i])
        if is_spike_bar:
            spike_bars_seen += 1

        # Manage active position exits (stop loss, take profit, spike exit, early exit, or timeout).
        if in_position and active_trade is not None:
            bars_held = i - active_trade["entry_idx"]
            direction = active_trade["direction"]
            entry_px = active_trade["entry_px"]
            stop_px = active_trade["stop_px"]
            tp_px = active_trade["tp_px"]
            risk_dist = active_trade["risk_dist"]
            planned_rr = active_trade["planned_rr"]

            decision = slot.evaluate_bar(df, i, slot.params)
            exit_px: Optional[float] = None
            exit_reason: Optional[str] = None

            if direction == "LONG":
                if px_low <= stop_px:
                    exit_px, exit_reason = stop_px, "SL"
                elif px_high >= tp_px:
                    exit_px, exit_reason = tp_px, "TP"
            else:
                if px_high >= stop_px:
                    exit_px, exit_reason = stop_px, "SL"
                elif px_low <= tp_px:
                    exit_px, exit_reason = tp_px, "TP"

            if exit_px is None and is_spike_bar and CLOSE_TRADE_ON_OUTLIER_BAR:
                exit_px, exit_reason = px_close, "OUTLIER_EXIT"
            elif exit_px is None and decision.early_exit:
                exit_px, exit_reason = px_close, "EARLY_EXIT"
            elif exit_px is None and bars_held >= timeout_bars:
                exit_px, exit_reason = px_close, "TIMEOUT"

            if exit_px is not None and exit_reason is not None:
                if exit_reason == "TP":
                    realized_r = planned_rr
                elif exit_reason == "SL":
                    realized_r = -1.0
                else:
                    realized_r = _compute_partial_r(direction, entry_px, stop_px, exit_px, risk_dist)

                age_months = max(0.0, (end_ts - timestamps.iloc[i]).total_seconds() / (30.4375 * 86400.0))
                w = wilson_adjusted_weight(decay_fn(age_months))

                trades.append(TradeResult(
                    entry_index=active_trade["entry_idx"],
                    exit_index=i,
                    direction=direction,
                    entry_price=entry_px,
                    exit_price=float(exit_px),
                    stop_price=stop_px,
                    target_price=tp_px,
                    planned_rr=planned_rr,
                    realized_r=float(realized_r),
                    exit_reason=exit_reason,
                    age_months=age_months,
                    weight=w,
                ))
                in_position = False
                active_trade = None

        # Evaluate new trade entries when flat while skipping spike bars.
        if not in_position:
            if is_spike_bar:
                hold_bars += 1
                continue

            sig = slot.evaluate_bar(df, i, slot.params)
            if sig.action in ("LONG", "SHORT") and sig.stop_distance and sig.stop_distance > 0:
                raw_entries += 1
                rr = scale_reward_to_risk(sig.stop_distance, sig.max_take_profit_distance)
                if rr is not None:
                    entry_px = px_close
                    stop_dist = float(sig.stop_distance)
                    if sig.action == "LONG":
                        stop_px = entry_px - stop_dist
                        tp_px = entry_px + (rr * stop_dist)
                    else:
                        stop_px = entry_px + stop_dist
                        tp_px = entry_px - (rr * stop_dist)

                    in_position = True
                    active_trade = {
                        "entry_idx": i,
                        "direction": sig.action,
                        "entry_px": entry_px,
                        "stop_px": stop_px,
                        "tp_px": tp_px,
                        "risk_dist": stop_dist,
                        "planned_rr": rr,
                    }
                else:
                    rr_rejected += 1
            else:
                hold_bars += 1

    if DEBUG_DIAGNOSTICS:
        print(
            f"[diag:{slot.name}] bars={len(df)} | hold_or_skip={hold_bars} | "
            f"raw_entries={raw_entries} | rr_rejected={rr_rejected} | "
            f"spike_bars={spike_bars_seen} | trades={len(trades)}"
        )

    total_trades = len(trades)
    wins = sum(1 for t in trades if t.realized_r > 0.0)
    losses = sum(1 for t in trades if t.realized_r <= 0.0)

    min_required = MIN_TRADES_FOR_WINDOW.get(slot.timeframe.strip().lower(), 60)
    recent_cutoff_months = _get_recent_sample_cutoff_months(slot.timeframe)
    recent_trades_count = sum(1 for t in trades if t.age_months <= recent_cutoff_months)
    passed_sample = recent_trades_count >= min_required

    ci_trades = [t for t in trades if t.realized_r < OUTLIER_IGNORE_R_THRESHOLD]
    excluded_high_r = total_trades - len(ci_trades)

    # Computes decay-weighted mean R and 95% confidence interval after filtering extreme R outliers.
    if len(ci_trades) >= 2:
        r_vals = np.array([t.realized_r for t in ci_trades], dtype=float)
        w_vals = np.array([max(1e-6, t.weight) for t in ci_trades], dtype=float)
        w_norm = w_vals / np.sum(w_vals)

        mean_r = float(np.sum(w_norm * r_vals))
        var_r = float(np.sum(w_norm * ((r_vals - mean_r) ** 2)))
        n_eff = float((np.sum(w_vals) ** 2) / np.sum(w_vals ** 2))
        se_r = math.sqrt(max(0.0, var_r) / max(1.0, n_eff))
        ci_low_r = mean_r - (Z_SCORE_95 * se_r)
        ci_high_r = mean_r + (Z_SCORE_95 * se_r)
    elif len(ci_trades) == 1:
        mean_r = ci_low_r = ci_high_r = float(ci_trades[0].realized_r)
    else:
        mean_r = ci_low_r = ci_high_r = 0.0

    passed_edge = passed_sample and (ci_low_r >= MIN_LOWER_BOUND_R)

    if not passed_sample:
        reason = (
            f"Insufficient recent trades ({recent_trades_count} < {min_required} required "
            f"within {recent_cutoff_months:.2f} months)."
        )
    elif ci_low_r < MIN_LOWER_BOUND_R:
        reason = f"Lower bound CI ({ci_low_r:.4f}R) < {MIN_LOWER_BOUND_R:.2f}R threshold."
    else:
        reason = f"Validated edge: CI lower bound {ci_low_r:.4f}R >= {MIN_LOWER_BOUND_R:.2f}R."

    if spike_msg:
        reason = f"{reason} [{spike_msg}]"

    return EvaluationReport(
        strategy_name=slot.name,
        symbol=slot.symbol,
        timeframe=slot.timeframe,
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        mean_r=mean_r,
        ci_low_r=ci_low_r,
        ci_high_r=ci_high_r,
        excluded_high_r_count=excluded_high_r,
        passed_sample_check=passed_sample,
        passed_edge_check=passed_edge,
        passed_outlier_check=passed_outlier,
        reason=reason,
        trades=trades,
    )


# ==============================================================================
# 7. PAPER TRADING EXECUTION SUMMONS (.ENV CREDENTIALS)
# ==============================================================================
# Here we use paper-trading credentials from environment variables(.env) and sizes/submits
# market orders based on fixed risk per trade (1.0R) and stop distance across
# Binance Testnet, Alpaca Paper, and OANDA Practice using API keys, with a
# simulated outside-broker fallback when external forex/commodity credentials are absent.

# Loads paper-trading credentials and endpoint settings for the target market.
def summon_paper_execution_client(market: str) -> Dict[str, Any]:
    m = market.strip().lower()
    if m == "crypto":
        return {
            "broker": "binance_testnet",
            "api_key": os.getenv("BINANCE_TESTNET_API_KEY", "").strip(),
            "api_secret": os.getenv("BINANCE_TESTNET_API_SECRET", "").strip(),
            "paper_mode": True,
        }
    if m == "stocks":
        return {
            "broker": "alpaca_paper",
            "api_key": os.getenv("ALPACA_PAPER_API_KEY", "").strip(),
            "api_secret": os.getenv("ALPACA_PAPER_API_SECRET", "").strip(),
            "base_url": os.getenv("ALPACA_PAPER_BASE_URL", "https://paper-api.alpaca.markets").strip(),
            "paper_mode": True,
        }
    if m in ("forex", "commodities"):
        oanda_key = os.getenv("OANDA_PRACTICE_API_KEY", "").strip()
        oanda_acct = os.getenv("OANDA_PRACTICE_ACCOUNT_ID", "").strip()
        if oanda_key and oanda_acct:
            return {
                "broker": "oanda_practice",
                "api_key": oanda_key,
                "account_id": oanda_acct,
                "base_url": os.getenv("OANDA_PRACTICE_BASE_URL", "https://api-fxpractice.oanda.com").strip(),
                "paper_mode": True,
            }
        return {
            "broker": "simulated_outside_broker",
            "paper_mode": True,
            "simulated": True,
        }
    if m == "simulated_paper":
        return {
            "broker": "simulated_outside_broker",
            "paper_mode": True,
            "simulated": True,
        }
    raise ValueError(f"Unsupported execution market: {market}")


# Here the model simulates an external broker accepting a sized paper buy/sell order locally.
# This is specifically for Forex and Commodities which have notorious predicaments to implement
# Trade orders using free API connections,so here,when OANDA practice connections aren't possible,
# The model falls back on this simulation to test algorithms.
def _simulate_outside_broker_order(
    slot: StrategySlot,
    action: str,
    side: str,
    risk_dollars: float,
    units: float,
) -> Tuple[Any, str, Dict[str, Any]]:
    sim_order_id = f"SIM-{int(time.time() * 1000)}-{slot.symbol.replace('/', '_')}"
    sim_response = {
        "simulated": True,
        "broker": "simulated_outside_broker",
        "market": slot.market,
        "symbol": slot.symbol,
        "side": side,
        "action": action.upper(),
        "order_type": "market",
        "risk_1r_usd": round(risk_dollars, 2),
        "position_units": round(units, 6),
        "order_id": sim_order_id,
        "status": "simulated_filled",
    }
    return sim_order_id, "simulated_filled", sim_response


# Calculates position size from risk budget and submits a market order to the paper broker.
def execute_paper_order(
    slot: StrategySlot,
    action: str,
    account_equity: float,
    stop_distance: float,
) -> Dict[str, Any]:
    creds = summon_paper_execution_client(slot.market)
    risk_dollars = account_equity * RISK_PER_TRADE_FRACTION
    units = risk_dollars / max(stop_distance, 1e-9)
    side = "buy" if action.upper() == "LONG" else "sell"
    broker = creds["broker"]

    # Submits the sized market order to the broker API matching the configured slot market.
    if broker == "binance_testnet":
        if ccxt is None:
            raise ImportError("Install `ccxt` to send orders to Binance Testnet.")
        if not creds.get("api_key") or not creds.get("api_secret"):
            raise ValueError("BINANCE_TESTNET_API_KEY or BINANCE_TESTNET_API_SECRET is missing.")
        exchange = ccxt.binance({
            "apiKey": creds["api_key"],
            "secret": creds["api_secret"],
            "enableRateLimit": True,
        })
        exchange.set_sandbox_mode(True)
        exchange.load_markets()
        amount = float(exchange.amount_to_precision(slot.symbol, units))
        broker_response = exchange.create_market_order(slot.symbol, side, amount)
        order_id = broker_response.get("id")
        status = broker_response.get("status", "submitted")

    elif broker == "alpaca_paper":
        if requests is None:
            raise ImportError("Install `requests` to send orders to Alpaca Paper.")
        if not creds.get("api_key") or not creds.get("api_secret"):
            raise ValueError("ALPACA_PAPER_API_KEY or ALPACA_PAPER_API_SECRET is missing.")
        url = f"{creds['base_url'].rstrip('/')}/v2/orders"
        headers = {
            "APCA-API-KEY-ID": creds["api_key"],
            "APCA-API-SECRET-KEY": creds["api_secret"],
            "Content-Type": "application/json",
        }
        body = {
            "symbol": slot.symbol.replace("/", ""),
            "qty": str(round(units, 4)),
            "side": side,
            "type": "market",
            "time_in_force": "day",
        }
        resp = requests.post(url, headers=headers, json=body, timeout=20)
        resp.raise_for_status()
        broker_response = resp.json()
        order_id = broker_response.get("id")
        status = broker_response.get("status", "submitted")

    elif broker == "oanda_practice":
        if requests is None:
            raise ImportError("Install `requests` to send orders to OANDA Practice.")
        if not creds.get("api_key") or not creds.get("account_id"):
            raise ValueError("OANDA_PRACTICE_API_KEY or OANDA_PRACTICE_ACCOUNT_ID is missing.")
        url = f"{creds['base_url'].rstrip('/')}/v3/accounts/{creds['account_id']}/orders"
        headers = {
            "Authorization": f"Bearer {creds['api_key']}",
            "Content-Type": "application/json",
        }
        signed_units = int(round(units)) if side == "buy" else -int(round(units))
        if signed_units == 0:
            signed_units = 1 if side == "buy" else -1
        body = {
            "order": {
                "instrument": slot.symbol.replace("/", "_"),
                "units": str(signed_units),
                "type": "MARKET",
                "timeInForce": "FOK",
                "positionFill": "DEFAULT",
            }
        }
        resp = requests.post(url, headers=headers, json=body, timeout=20)
        resp.raise_for_status()
        broker_response = resp.json()
        order_id = (
            broker_response.get("orderFillTransaction", {}).get("id")
            or broker_response.get("orderCreateTransaction", {}).get("id")
        )
        status = "filled" if "orderFillTransaction" in broker_response else "submitted"

    elif broker == "simulated_outside_broker":
        order_id, status, broker_response = _simulate_outside_broker_order(
            slot=slot,
            action=action,
            side=side,
            risk_dollars=risk_dollars,
            units=units,
        )

    else:
        raise ValueError(f"Unsupported paper broker: {broker}")

    print(f"[PAPER ORDER SENT] {broker} | {slot.symbol} {side.upper()} | units={round(units, 6)} | order_id={order_id} | status={status}")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "strategy": slot.name,
        "broker": broker,
        "market": slot.market,
        "symbol": slot.symbol,
        "side": action,
        "risk_1r_usd": round(risk_dollars, 2),
        "position_units": round(units, 6),
        "order_id": order_id,
        "status": status,
        "broker_response": broker_response,
    }


# ==============================================================================
# 8. AUDIT LOGGING & SINGLE DEGRADATION ALERT
# ==============================================================================
# Here the script sends evaluation and order records as JSON lines to the audit log file, formats
# console summaries, and sends a single SMTP alert per run when a strategy loses its edge.

# Appends a structured JSON record to the audit log file.
def append_audit_log(record: Dict[str, Any]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


# Sends at most one SMTP degradation email per run when SMTP settings are present.
def send_degradation_alert_once(subject: str, body: str, state: Dict[str, bool]) -> None:
    if state.get("alert_sent", False):
        return
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_APP_PASSWORD", "").strip()
    alert_to = os.getenv("ALERT_EMAIL_TO", "").strip()

    if not (smtp_host and smtp_user and smtp_pass and alert_to):
        state["alert_sent"] = True
        return

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = alert_to
    msg.set_content(body)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)

    state["alert_sent"] = True


def print_evaluation_summary(report: EvaluationReport) -> None:
    min_req = MIN_TRADES_FOR_WINDOW.get(report.timeframe.strip().lower(), 60)
    cutoff_months = _get_recent_sample_cutoff_months(report.timeframe)
    recent_trades = sum(1 for t in report.trades if t.age_months <= cutoff_months)

    total = report.total_trades
    win_pct = (report.wins / total * 100.0) if total > 0 else 0.0
    loss_pct = (report.losses / total * 100.0) if total > 0 else 0.0
    partial_count = sum(
        1 for t in report.trades if t.exit_reason in ("TIMEOUT", "EARLY_EXIT", "OUTLIER_EXIT")
    )
    partial_pct = (partial_count / total * 100.0) if total > 0 else 0.0

    print(
        f"[{report.strategy_name}] {report.symbol} ({report.timeframe}) | "
        f"Trades: {recent_trades}/{min_req} min | "
        f"W: {win_pct:.1f}% | L: {loss_pct:.1f}% | Partial: {partial_pct:.1f}% | "
        f"95% CI Mean R Bounds: [{report.ci_low_r:+.4f}R, {report.ci_high_r:+.4f}R]"
    )


def log_evaluation_audit(report: EvaluationReport, event: str = "live_evaluation") -> None:
    append_audit_log({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "strategy": report.strategy_name,
        "symbol": report.symbol,
        "timeframe": report.timeframe,
        "total_trades": report.total_trades,
        "wins": report.wins,
        "losses": report.losses,
        "mean_r": round(report.mean_r, 5),
        "ci_low_r": round(report.ci_low_r, 5),
        "ci_high_r": round(report.ci_high_r, 5),
        "excluded_high_r": report.excluded_high_r_count,
        "passed_edge": report.passed_edge_check,
        "reason": report.reason,
    })

def log_edge_validated_audit(report: EvaluationReport, bar_ts: Any) -> None:
    append_audit_log({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": "setup_edge_validated",
        "strategy": report.strategy_name,
        "symbol": report.symbol,
        "timeframe": report.timeframe,
        "bar_ts": str(bar_ts),
        "ci_low_r": round(report.ci_low_r, 5),
        "ci_high_r": round(report.ci_high_r, 5),
    })


def log_killswitch_audit(report: EvaluationReport, bar_ts: Any, killswitch_msg: str) -> None:
    append_audit_log({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": "killswitch_halted",
        "strategy": report.strategy_name,
        "symbol": report.symbol,
        "timeframe": report.timeframe,
        "bar_ts": str(bar_ts),
        "killswitch_reason": killswitch_msg,
    })


def log_magazine_exhausted_audit(evaluated_count: int, reason: str) -> None:
    append_audit_log({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "event": "magazine_exhausted",
        "evaluated_slots_count": evaluated_count,
        "reason": reason,
    })


# ==============================================================================
# 9. OPTIONAL BUILT-IN STRATEGIES
# ==============================================================================
# Here we have templates of bar-evaluation strategies (VWAP pullback, range mean reversion,
# and volatility breakout) plus a helper to attach requested indicators onto a DataFrame.

# Evaluates a session-constrained VWAP/EMA pullback setup with volume and event filters.
def builtin_strategy_1_vwap_pullback_aapl(df: pd.DataFrame, i: int, params: Dict[str, Any]) -> SignalDecision:
    """
    Strategy 1: VWAP Pullback Template (AAPL/USD, 15m)
    - Session entry window: 09:45 - 11:30 America/New_York (max 1 entry per day)
    - EOD exit: closes open position within 5 min of 16:00 ET close (>= 15:55 ET)
    - Long: Close > VWAP, 20 EMA > 50 EMA, pullback into 20 EMA or VWAP without close < VWAP,
            bullish trigger close > pullback high with volume > 20-bar volume SMA;
            SL = pullback low - $0.05 (no ATR)
    - Short: Close < VWAP, 20 EMA < 50 EMA, pullback into 20 EMA or VWAP without close > VWAP,
             bearish trigger close < pullback low with volume > 20-bar volume SMA;
             SL = pullback high + $0.05 (no ATR)
    """
    if i < 50 or "timestamp" not in df.columns:
        return SignalDecision("HOLD")

    ts_utc = pd.to_datetime(df["timestamp"].iloc[i], utc=True)
    ts_et = ts_utc.tz_convert("America/New_York")
    et_mins = ts_et.hour * 60 + ts_et.minute
    day_key = ts_et.date()

    # Force close 5 minutes before 16:00 ET regular market close
    if et_mins >= (15 * 60 + 55):
        return SignalDecision("HOLD", early_exit=True, note="EOD_5MIN_CLOSE")

    # Unique per-setup day-trading entry window: 09:45 - 11:30 ET only
    if et_mins < (9 * 60 + 45) or et_mins > (11 * 60 + 30):
        return SignalDecision("HOLD")

    # Skip if earnings are beyond the same day of entry (day trading only)
    earnings_dates = params.get("earnings_dates", [])
    for ed in earnings_dates:
        ed_date = pd.to_datetime(ed).date()
        if ed_date > day_key:
            return SignalDecision("HOLD", note="EARNINGS_BEYOND_SAME_DAY")

    # Skip if macro news is within 30 minutes
    macro_times = params.get("macro_news_times_utc", [])
    for mt in macro_times:
        mt_utc = pd.to_datetime(mt, utc=True)
        if abs((ts_utc - mt_utc).total_seconds()) <= 30 * 60:
            return SignalDecision("HOLD", note="MACRO_NEWS_30M_FILTER")

    # Enforce at most one entry search/trigger per trading day for this setup
    cache_id = id(df)
    state_key = "_aapl_vwap_state"
    state = params.get(state_key)
    if state is None or state.get("df_id") != cache_id or i <= state.get("last_idx", -1):
        state = {"df_id": cache_id, "last_idx": i, "traded_days": set()}
        params[state_key] = state
    else:
        state["last_idx"] = i

    if day_key in state["traded_days"]:
        return SignalDecision("HOLD", note="DAILY_WINDOW_DONE")

    ema20 = float(df["ema_20"].iloc[i])
    ema50 = float(df["ema_50"].iloc[i])
    vwap_val = float(df["vwap"].iloc[i])
    vol_now = float(df["volume"].iloc[i])
    vol_avg = float(df["vol_sma_20"].iloc[i])
    o, h, l, c = (
        float(df["open"].iloc[i]),
        float(df["high"].iloc[i]),
        float(df["low"].iloc[i]),
        float(df["close"].iloc[i]),
    )

    if any(math.isnan(x) for x in (ema20, ema50, vwap_val, vol_now, vol_avg)):
        return SignalDecision("HOLD")
    if vol_now <= vol_avg:
        return SignalDecision("HOLD")

    # Inspect recent same-session pullback bars (up to 4 bars prior)
    pb_indices: List[int] = []
    for k in range(max(1, i - 4), i):
        k_et = pd.to_datetime(df["timestamp"].iloc[k], utc=True).tz_convert("America/New_York")
        if k_et.date() == day_key and (k_et.hour * 60 + k_et.minute) >= (9 * 60 + 30):
            pb_indices.append(k)
    if not pb_indices:
        return SignalDecision("HOLD")

    pb_slice = df.iloc[pb_indices]
    pb_high = float(pb_slice["high"].max())
    pb_low = float(pb_slice["low"].min())

    # Long Setup: Close > VWAP, 20 EMA > 50 EMA, pullback into 20 EMA or VWAP without close < VWAP
    if c > vwap_val and ema20 > ema50:
        touched_pb_long = any(
            float(df["low"].iloc[k]) <= max(float(df["ema_20"].iloc[k]), float(df["vwap"].iloc[k]))
            for k in pb_indices
        )
        no_close_below_vwap = all(
            float(df["close"].iloc[k]) >= float(df["vwap"].iloc[k])
            for k in pb_indices
        )
        if touched_pb_long and no_close_below_vwap and c > o and c > pb_high:
            stop_price = pb_low - 0.05
            stop_dist = c - stop_price
            if stop_dist > 0:
                state["traded_days"].add(day_key)
                return SignalDecision(
                    action="LONG",
                    stop_distance=stop_dist,
                    max_take_profit_distance=None,
                )

    # Short Setup: Close < VWAP, 20 EMA < 50 EMA, pullback into 20 EMA or VWAP without close > VWAP
    if c < vwap_val and ema20 < ema50:
        touched_pb_short = any(
            float(df["high"].iloc[k]) >= min(float(df["ema_20"].iloc[k]), float(df["vwap"].iloc[k]))
            for k in pb_indices
        )
        no_close_above_vwap = all(
            float(df["close"].iloc[k]) <= float(df["vwap"].iloc[k])
            for k in pb_indices
        )
        if touched_pb_short and no_close_above_vwap and c < o and c < pb_low:
            stop_price = pb_high + 0.05
            stop_dist = stop_price - c
            if stop_dist > 0:
                state["traded_days"].add(day_key)
                return SignalDecision(
                    action="SHORT",
                    stop_distance=stop_dist,
                    max_take_profit_distance=None,
                )

    return SignalDecision("HOLD")


# Evaluates range boundary mean-reversion signals using S/R zones, RSI, and ATR.
def builtin_strategy_2_range_mean_reversion(df: pd.DataFrame, i: int, params: Dict[str, Any]) -> SignalDecision:
    """
    Strategy 2: Range Mean-Reversion (ETH/USDT, 15m)
    Uses 96-bar support/resistance, 14 RSI, 14 ATR; SL = 1.5 * ATR past S/R, TP at 50% midpoint.
    """
    if i < 96:
        return SignalDecision("HOLD")

    sup = float(df["support_low"].iloc[i])
    res = float(df["resistance_high"].iloc[i])
    mid = float(df["mid_50"].iloc[i])
    rsi14 = float(df["rsi_14"].iloc[i])
    atr14 = float(df["atr_14"].iloc[i])
    o, h, l, c = float(df["open"].iloc[i]), float(df["high"].iloc[i]), float(df["low"].iloc[i]), float(df["close"].iloc[i])

    if any(math.isnan(x) for x in (sup, res, mid, rsi14, atr14)) or atr14 <= 0:
        return SignalDecision("HOLD")

    if l <= sup + (0.25 * atr14) and rsi14 < 30.0 and c > o:
        stop_dist = max(1e-6, (c - sup) + (1.5 * atr14))
        tp_dist = max(0.0, mid - c)
        return SignalDecision("LONG", stop_distance=stop_dist, max_take_profit_distance=tp_dist)

    if h >= res - (0.25 * atr14) and rsi14 > 70.0 and c < o:
        stop_dist = max(1e-6, (res - c) + (1.5 * atr14))
        tp_dist = max(0.0, c - mid)
        return SignalDecision("SHORT", stop_distance=stop_dist, max_take_profit_distance=tp_dist)

    return SignalDecision("HOLD")


# Evaluates trend-aligned breakouts above/below 20-bar extremes with 50 SMA and RSI filters.
def builtin_strategy_3_volatility_breakout(df: pd.DataFrame, i: int, params: Dict[str, Any]) -> SignalDecision:
    """
    Strategy 3: Volatility Breakout (SOL/USDT, 4H)
    Uses 50 SMA, 20-bar high/low breakouts, 14 RSI, 14 ATR; SL = 2.5 * ATR.
    """
    if i < 50:
        return SignalDecision("HOLD")

    sma50 = float(df["sma_50"].iloc[i])
    prev_high_20 = float(df["high"].iloc[max(0, i - 20) : i].max()) if i >= 20 else float("nan")
    prev_low_20 = float(df["low"].iloc[max(0, i - 20) : i].min()) if i >= 20 else float("nan")
    rsi14 = float(df["rsi_14"].iloc[i])
    atr14 = float(df["atr_14"].iloc[i])
    c = float(df["close"].iloc[i])

    if any(math.isnan(x) for x in (sma50, prev_high_20, prev_low_20, rsi14, atr14)) or atr14 <= 0:
        return SignalDecision("HOLD")

    if c > sma50 and c > prev_high_20 and 55.0 <= rsi14 <= 75.0:
        return SignalDecision("LONG", stop_distance=2.5 * atr14, max_take_profit_distance=None)

    if c < sma50 and c < prev_low_20 and 25.0 <= rsi14 <= 45.0:
        return SignalDecision("SHORT", stop_distance=2.5 * atr14, max_take_profit_distance=None)

    return SignalDecision("HOLD")


# Computes and attaches only the indicator columns listed in `needed`.
def attach_builtin_indicators(df: pd.DataFrame, needed: List[str]) -> pd.DataFrame:
    out = df.copy()
    m = MetricsRegistry()
    for name in needed:
        if name == "rsi_14":
            out["rsi_14"] = m.rsi(out, 14)
        elif name == "ema_20":
            out["ema_20"] = m.ema(out, 20)
        elif name == "ema_50":
            out["ema_50"] = m.ema(out, 50)
        elif name == "ema_200":
            out["ema_200"] = m.ema(out, 200)
        elif name == "sma_50":
            out["sma_50"] = m.sma(out, 50)
        elif name == "atr_14":
            out["atr_14"] = m.atr(out, 14)
        elif name == "sr_96":
            sr = m.support_resistance_zones(out, 96)
            out = pd.concat([out, sr], axis=1)
        elif name == "vwap":
            out["vwap"] = m.vwap(out)
        elif name == "avwap":
            out["avwap"] = m.avwap(out)
        elif name == "vol_sma_20":
            vol_df = m.volume(out, 20)
            out["volume"] = vol_df["volume"]
            out["vol_sma_20"] = vol_df["volume_sma"]
        elif name == "fib_96":
            fib = m.fibonacci_retracement(out, 96)
            out = pd.concat([out, fib], axis=1)
    return out


# ==============================================================================
# 10. MAGAZINE RUNNER LOOP
# ==============================================================================
# Here the model organizes sequential backtest screening across queued strategy slots and
# continuous live polling for newly closed bars, dispatching paper orders and
# enforcing killswitches or alerts when checks fail.

def _single_killswitch_reason(report: EvaluationReport) -> str:
    min_req = MIN_TRADES_FOR_WINDOW.get(report.timeframe.strip().lower(), 60)
    cutoff_months = _get_recent_sample_cutoff_months(report.timeframe)
    recent_trades = sum(1 for t in report.trades if t.age_months <= cutoff_months)
    if recent_trades < min_req:
        return (
            f"Killswitch halted: minimum recent trades not met "
            f"({recent_trades}/{min_req} required within {cutoff_months:.2f} months)."
        )
    if report.ci_low_r < MIN_LOWER_BOUND_R:
        return f"Killswitch halted: 95% CI lower bound not satisfied ({report.ci_low_r:+.4f}R < {MIN_LOWER_BOUND_R:+.2f}R)."
    return f"Killswitch halted: {report.reason}"


# Sequentially screens enabled slots and executes a paper order on the first passing slot.
def run_magazine(
    slots: List[StrategySlot],
    account_equity: float = 10_000.0,
) -> Optional[EvaluationReport]:
    """
    Cycles through slots in the magazine until a strategy passes sample & >= 0.08R
    CI lower-bound checks, or exhausts all loaded slots.
    """
    alert_state = {"alert_sent": False}
    last_report: Optional[EvaluationReport] = None

    for slot in slots:
        if not slot.enabled:
            continue

        max_months, _ = get_lookback_months_and_decay_fn(slot.timeframe)
        df = fetch_ohlcv_data(
            market=slot.market,
            symbol=slot.symbol,
            timeframe=slot.timeframe,
            max_months=max_months,
            use_cache=True,
        )

        req_indicators = slot.params.get("indicators", [])
        if req_indicators:
            df = attach_builtin_indicators(df, req_indicators)

        report = screen_candles_left_to_right(
            slot,
            df,
        )
        last_report = report
        print_evaluation_summary(report)

        append_audit_log({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "strategy": report.strategy_name,
            "symbol": report.symbol,
            "timeframe": report.timeframe,
            "total_trades": report.total_trades,
            "wins": report.wins,
            "losses": report.losses,
            "mean_r": round(report.mean_r, 5),
            "ci_low_r": round(report.ci_low_r, 5),
            "ci_high_r": round(report.ci_high_r, 5),
            "excluded_high_r": report.excluded_high_r_count,
            "passed_edge": report.passed_edge_check,
            "reason": report.reason,
        })

        if report.passed_edge_check and report.trades:
            last_trade = report.trades[-1]
            stop_dist = abs(last_trade.entry_price - last_trade.stop_price)
            order_info = execute_paper_order(slot, last_trade.direction, account_equity, stop_dist)
            append_audit_log({"paper_order": order_info})
            return report

        send_degradation_alert_once(
            subject=f"Strategy Slot Degraded / Halted: {slot.name}",
            body=f"Slot '{slot.name}' ({slot.symbol}, {slot.timeframe}) did not pass: {report.reason}\nAdvancing magazine...",
            state=alert_state,
        )

    if last_report is not None:
        print(_single_killswitch_reason(last_report))
    else:
        print("Killswitch halted: no enabled strategy slots to evaluate.")
    return None


LIVE_TRADING_LOOP: bool = True
LIVE_POLL_SECONDS: float = 15.0


# Appends recent OHLCV bars onto the loopback DataFrame and deduplicates by timestamp.
def _merge_fresh_bars(slot: StrategySlot, base_df: pd.DataFrame) -> pd.DataFrame:
    """Fetches fresh latest OHLCV rows from CCXT/TwelveData and merges onto base_df."""
    market_norm = slot.market.strip().lower()
    if market_norm == "crypto":
        if ccxt is None:
            return base_df
        exchange = ccxt.binance({"enableRateLimit": True})
        raw = exchange.fetch_ohlcv(slot.symbol, timeframe=slot.timeframe, limit=250)
        if not raw:
            return base_df
        fresh = pd.DataFrame(raw, columns=["ts_ms", "open", "high", "low", "close", "volume"])
        fresh["timestamp"] = pd.to_datetime(fresh["ts_ms"], unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume"]:
            fresh[col] = pd.to_numeric(fresh[col], errors="coerce")
        fresh = fresh[["timestamp", "open", "high", "low", "close", "volume"]].dropna()
    else:
        fresh = _fetch_twelve_data(slot.symbol, slot.timeframe, max_months=1)

    combined = pd.concat([base_df[["timestamp", "open", "high", "low", "close", "volume"]], fresh], ignore_index=True)
    combined = combined.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    max_months, _ = get_lookback_months_and_decay_fn(slot.timeframe)
    return _slice_months(combined, max_months)


# Polls for new closed candles in a continuous loop, re-validates edge, and places paper orders.
def run_live_paper_loop(
    slots: List[StrategySlot],
    account_equity: float = 10_000.0,
    poll_seconds: float = 15.0,
) -> None:
    """
    Connects to broker credentials, pulls fresh candle bars in a while True loop,
    evaluates the active enabled slot as new closed bars arrive, advances to the next
    enabled slot if the active slot's killswitch triggers, and dispatches paper orders
    when a valid setup has edge and signals. Exits on Ctrl+C or when no enabled slots remain.
    """
    enabled_indices = [idx for idx, s in enumerate(slots) if s.enabled]
    if not enabled_indices:
        print("Killswitch halted: no enabled strategy slots to evaluate.")
        return

    queue_pos = 0
    evaluated_slots: set[str] = set()
    validated_slots: set[str] = set()
    alert_state = {"alert_sent": False}
    last_seen_bar_ts: Dict[str, Any] = {}
    last_acted_bar_ts: Dict[str, Any] = {}

    for slot in slots:
        if not slot.enabled:
            continue
        summon_paper_execution_client(slot.market)

    print(f"[LIVE LOOP ATTEMPT STARTED] poll_seconds={poll_seconds}s | Press Ctrl+C to stop.")

    try:
        while True:
            slot = slots[enabled_indices[queue_pos]]

            max_months, _ = get_lookback_months_and_decay_fn(slot.timeframe)
            base_df = fetch_ohlcv_data(
                market=slot.market,
                symbol=slot.symbol,
                timeframe=slot.timeframe,
                max_months=max_months,
                use_cache=True,
            )
            df = _merge_fresh_bars(slot, base_df)
            if df.empty:
                time.sleep(poll_seconds)
                continue

            req_indicators = slot.params.get("indicators", [])
            if req_indicators:
                df = attach_builtin_indicators(df, req_indicators)

            report = screen_candles_left_to_right(
                slot,
                df,
            )

            # Evaluates the most recently completed candle rather than a still-forming bar.
            latest_closed_idx = len(df) - 2 if len(df) >= 2 else len(df) - 1
            bar_ts = df["timestamp"].iloc[latest_closed_idx]

            if last_seen_bar_ts.get(slot.name) != bar_ts:
                last_seen_bar_ts[slot.name] = bar_ts
                latest_close = float(df["close"].iloc[latest_closed_idx])
                print(
                    f"[LIVE BAR] {slot.name} | {slot.symbol} ({slot.timeframe}) | "
                    f"bar={bar_ts} | close={latest_close} | bars_total={len(df)}"
                )
                if slot.name not in evaluated_slots:
                    print_evaluation_summary(report)
                    log_evaluation_audit(report, event="live_slot_evaluated")
                    evaluated_slots.add(slot.name)

                if not report.passed_edge_check:
                    killswitch_msg = _single_killswitch_reason(report)
                    send_degradation_alert_once(
                        subject=f"Strategy Slot Degraded / Halted: {slot.name}",
                        body=f"Slot '{slot.name}' ({slot.symbol}, {slot.timeframe}) did not pass: {report.reason}",
                        state=alert_state,
                    )
                    print(killswitch_msg)
                    log_killswitch_audit(report, bar_ts, killswitch_msg)

                    queue_pos += 1
                    if queue_pos >= len(enabled_indices):
                        exhausted_msg = "[MAGAZINE EXHAUSTED] No remaining enabled setups in queue."
                        print(exhausted_msg)
                        log_magazine_exhausted_audit(len(evaluated_slots), exhausted_msg)
                        return

                    next_slot = slots[enabled_indices[queue_pos]]
                    print(f"[NEXT SETUP PULLED] Switching to '{next_slot.name}' ({next_slot.symbol}, {next_slot.timeframe}).")
                    continue

                if slot.name not in validated_slots:
                    log_edge_validated_audit(report, bar_ts)
                    validated_slots.add(slot.name)

                sig = slot.evaluate_bar(df, latest_closed_idx, slot.params)
                if sig.action in ("LONG", "SHORT") and sig.stop_distance and sig.stop_distance > 0:
                    rr = scale_reward_to_risk(sig.stop_distance, sig.max_take_profit_distance)
                    if rr is not None and last_acted_bar_ts.get(slot.name) != bar_ts:
                        order_info = execute_paper_order(
                            slot,
                            sig.action,
                            account_equity,
                            float(sig.stop_distance),
                        )
                        append_audit_log({"live_bar_ts": str(bar_ts), "paper_order": order_info})
                        last_acted_bar_ts[slot.name] = bar_ts

            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print("\n[LIVE LOOP STOPPED] Stopped by user.")


# ==============================================================================
# 11. EDITABLE ZONE: CUSTOM STRATEGIES & MAGAZINE QUEUE
# ==============================================================================
# Here we have user-configurable section for defining custom strategy functions, ordering the
# `MAGAZINE_QUEUE` template strategy slots, and starting
# either the live paper loop or one-shot magazine backtest runner.
# By setting the preffered slots as 'True', the model will scan and test them in line order
# one strategy at a time, if the strategy doesn't have edge, the killswitch is activated and
# other setup will follow for evaluation until either one of the setups has edge or no more
# setups are available, ending the script run.

# Starter template for implementing a custom bar-by-bar strategy function.
def custom_strategy_example(df: pd.DataFrame, i: int, params: Dict[str, Any]) -> SignalDecision:
    """
    Write your custom strategy logic here first.
    Return SignalDecision("LONG" | "SHORT" | "HOLD", stop_distance=..., max_take_profit_distance=...).
    """
    if i < 20:
        return SignalDecision("HOLD")
    return SignalDecision("HOLD")


# Ordered list of strategy slots evaluated by the magazine runner or live loop.
# The first one is the custom slot where the personalized strategy market and pair will be specified.
# You can add more custom slots accordingly to the personalized setups and set them as True for the
# Model to run them in line.
MAGAZINE_QUEUE: List[StrategySlot] = [
    StrategySlot(
        name="Custom_Slot_1",
        market="INSERT_MARKET",
        symbol="INSERT_PAIR",
        timeframe="INSERT_TIMEFRAME",
        evaluate_bar=custom_strategy_example,
        sub_segment="INSERT_SUB_SEGMENT",
        enabled=False,
        params={},
    ),
    StrategySlot(
        name="Builtin_1_VWAP_Pullback_AAPL",
        market="stocks",
        symbol="AAPL",
        timeframe="15m",
        evaluate_bar=builtin_strategy_1_vwap_pullback_aapl,
        sub_segment="stock_midcap",
        enabled=False,
        params={
            "indicators": ["vwap", "ema_20", "ema_50", "vol_sma_20"],
            "earnings_dates": [],
            "macro_news_times_utc": [],
        },
    ),
    StrategySlot(
        name="Builtin_2_Range_Mean_Reversion",
        market="crypto",
        symbol="ETH/USDT",
        timeframe="15m",
        evaluate_bar=builtin_strategy_2_range_mean_reversion,
        sub_segment="crypto_major",
        enabled=False,
        params={"indicators": ["sr_96", "rsi_14", "atr_14"]},
    ),
    StrategySlot(
        name="Builtin_3_Volatility_Breakout",
        market="crypto",
        symbol="SOL/USDT",
        timeframe="4h",
        evaluate_bar=builtin_strategy_3_volatility_breakout,
        sub_segment="crypto_alt",
        enabled=False,
        params={"indicators": ["sma_50", "rsi_14", "atr_14"]},
    ),
]


# Entrypoint dispatches into the continuous live loop or single magazine pass.
if __name__ == "__main__":
    if LIVE_TRADING_LOOP:
        run_live_paper_loop(
            MAGAZINE_QUEUE,
            account_equity=10_000.0,
            poll_seconds=LIVE_POLL_SECONDS,
        )
    else:
        run_magazine(
            MAGAZINE_QUEUE,
            account_equity=10_000.0,
        )
