"""
Time-Series Trading Simulation (Backtester)

- Loads price data from CSV and yfinance
- Builds features (returns, rolling mean/std, z-score, momentum)
- Implements 2 classic strategies:
    1. Mean Reversion (z-score)
    2. Momentum (trend)
- Walk-forward backtest (train window + test window, repeated)
- Risk management: position sizing, stop-loss, take-profit, max leverage
- Transaction costs + slippage
- Metrics: CAGR, Sharpe, Max Drawdown, Win rate, avg trade, turnover
- Outputs an "equity curve" and a summary you can paste into your resume.

Execution:
- python backtest.py --csv prices.csv --strategy mean_reversion
- python backtest.py --ticker SPY --strategy momentum
"""

from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd

# -----------------------------
# Utilities
# -----------------------------
def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0

def annualize_factor(freq: str) -> float:
    # Assumes bars are daily by default
    if freq.lower() == "daily":
        return 252.0
    if freq.lower() == "hourly":
        return 252.0 * 6.5
    if freq.lower() == "minutely":
        return 252.0 * 6.5 * 60.0
    raise ValueError("Unsupported freq. Use daily/hourly/minutely.")

def max_drawdown(equity: pd.Series) -> Tuple[float, pd.Timestamp, pd.Timestamp]:
    peak = equity.expanding().max()
    dd = (equity / peak) - 1.0
    trough_time = dd.idxmin()
    peak_time = equity.loc[:trough_time].idxmax()
    return float(dd.min()), peak_time, trough_time

def sharpe_ratio(returns: pd.Series, ann_factor: float) -> float:
    mu = returns.mean()
    sig = returns.std(ddof=0)
    return float((mu / sig) * math.sqrt(ann_factor)) if sig > 0 else 0.0

def cagr(equity: pd.Series, ann_factor: float) -> float:
    if len(equity) < 2:
        return 0.0
    start = equity.iloc[0]
    end = equity.iloc[-1]
    years = len(equity) / ann_factor
    return float((end / start) ** (1.0 / years) - 1.0) if start > 0 and years > 0 else 0.0

# Data loading

def load_from_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # common variants: date, Date, timestamp, Timestamp
    date_col = None
    for c in df.columns:
        if c.lower() in ("date", "timestamp", "datetime", "time"):
            date_col = c
            break
    if date_col is None:
        raise ValueError("CSV must contain a date/timestamp column like 'Date'.")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).set_index(date_col)

    # Expect at least Close
    close_col = None
    for c in df.columns:
        if c.lower() == "close":
            close_col = c
            break
    if close_col is None:
        raise ValueError("CSV must contain 'Close' column.")
    out = pd.DataFrame(index=df.index)
    out["close"] = df[close_col].astype(float)

    for c in df.columns:
        cl = c.lower()
        if cl in ("open", "high", "low", "volume"):
            out[cl] = pd.to_numeric(df[c], errors="coerce")

    out = out.dropna(subset=["close"])
    return out

def load_from_yfinance(ticker: str, start: str = "2016-01-01") -> pd.DataFrame:
    try:
        import yfinance as yf
    except Exception as e:
        raise RuntimeError("yfinance not installed. pip install yfinance") from e

    df = yf.download(ticker, start=start, progress=False)
    if df is None or len(df) == 0:
        raise ValueError("No data returned. Check ticker or internet.")
    df = df.rename(columns={c: c.lower() for c in df.columns})
    out = pd.DataFrame(index=df.index)
    out["close"] = df["close"].astype(float)
    for c in ("open", "high", "low", "volume"):
        if c in df.columns:
            out[c] = df[c]
    out = out.dropna(subset=["close"])
    return out

# Feature engineering
def add_features(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    x = df.copy()
    x["ret"] = x["close"].pct_change()
    x["logret"] = np.log(x["close"]).diff()

    # rolling stats on log returns
    x["mu"] = x["logret"].rolling(lookback).mean()
    x["sig"] = x["logret"].rolling(lookback).std(ddof=0)

    # z-score of price vs rolling mean (on log-price is often nicer)
    logp = np.log(x["close"])
    x["roll_mean_p"] = logp.rolling(lookback).mean()
    x["roll_std_p"] = logp.rolling(lookback).std(ddof=0)
    x["z"] = (logp - x["roll_mean_p"]) / x["roll_std_p"]

    # momentum: cumulative return over window
    x["mom"] = x["close"].pct_change(lookback)

    return x

# Strategy definitions
@dataclass
class StrategyConfig:
    lookback: int = 60
    # mean reversion
    entry_z: float = 1.5
    exit_z: float = 0.3
    # momentum
    mom_thresh: float = 0.02  # 2% over lookback
    # risk/exec
    max_leverage: float = 1.0
    stop_loss: float = 0.05       # 5%
    take_profit: float = 0.10     # 10%
    fee_bps: float = 1.0          # 1 bp = 0.01%
    slippage_bps: float = 2.0     # 2 bps
    freq: str = "daily"

def signal_mean_reversion(feat: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    """
    Long when z-score is very negative (price below mean), short when very positive.
    Exit when z reverts near 0.
    """
    z = feat["z"]
    sig = pd.Series(index=feat.index, data=0.0)

    position = 0.0
    for t in range(len(feat)):
        if np.isnan(z.iloc[t]):
            sig.iloc[t] = 0.0
            continue

        if position == 0.0:
            if z.iloc[t] <= -cfg.entry_z:
                position = +1.0
            elif z.iloc[t] >= cfg.entry_z:
                position = -1.0
        else:
            # exit
            if abs(z.iloc[t]) <= cfg.exit_z:
                position = 0.0

        sig.iloc[t] = position
    return sig

def signal_momentum(feat: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    """
    Trend-following: long if momentum above threshold, short if below -threshold.
    """
    mom = feat["mom"]
    sig = pd.Series(index=feat.index, data=0.0)
    position = 0.0
    for t in range(len(feat)):
        if np.isnan(mom.iloc[t]):
            sig.iloc[t] = 0.0
            continue
        if mom.iloc[t] >= cfg.mom_thresh:
            position = +1.0
        elif mom.iloc[t] <= -cfg.mom_thresh:
            position = -1.0
        else:
            position = 0.0
        sig.iloc[t] = position
    return sig

# Backtester
@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    metrics: Dict[str, float]

def apply_costs_and_pnl(close: pd.Series, position: pd.Series, cfg: StrategyConfig) -> Tuple[pd.Series, pd.DataFrame]:
    """
    position: target position in [-max_leverage, +max_leverage] decided at time t
    Execution assumption:
      - Decide position at end of day t, enter at close(t+1) with slippage + fees.
      - PnL realized from close(t) -> close(t+1) using position held during that interval.
    """
    close = close.astype(float)
    ret = close.pct_change().fillna(0.0)

    # shift positions so pos_t is held over (t -> t+1)
    pos_held = position.shift(1).fillna(0.0).clip(-cfg.max_leverage, cfg.max_leverage)

    gross = pos_held * ret

    # turnover = |pos_t - pos_{t-1}|
    turnover = (position - position.shift(1)).abs().fillna(0.0)

    # costs in return space (bps -> fraction)
    fee = (cfg.fee_bps / 1e4) * turnover
    slip = (cfg.slippage_bps / 1e4) * turnover

    net = gross - fee - slip

    # Build trade blotter (approx)
    # Trade when position changes
    trade_events = pd.DataFrame({
        "close": close,
        "pos": position.clip(-cfg.max_leverage, cfg.max_leverage),
        "turnover": turnover,
        "ret": ret,
        "gross": gross,
        "net": net,
        "fee": fee,
        "slip": slip
    })
    changes = trade_events["turnover"] > 0
    trades = trade_events.loc[changes, ["close", "pos", "turnover"]].copy()
    trades.rename(columns={"close": "exec_price", "pos": "new_pos"}, inplace=True)

    return net, trades

def add_stop_take_logic(close: pd.Series, raw_pos: pd.Series, cfg: StrategyConfig) -> pd.Series:
    """
    Simple stop-loss/take-profit on a per-position basis using close-to-close.
    - When in position, track entry price.
    - Exit to 0 if drawdown beyond stop_loss or gain beyond take_profit.
    """
    pos = raw_pos.copy().fillna(0.0)
    out = pd.Series(index=pos.index, data=0.0)

    entry_price = None
    current_pos = 0.0

    for i in range(len(pos)):
        p = close.iloc[i]
        target = float(pos.iloc[i])

        if current_pos == 0.0:
            # can enter
            current_pos = target
            out.iloc[i] = current_pos
            if current_pos != 0.0:
                entry_price = p
            continue

        # if already in position: check stop/take
        if entry_price is not None and current_pos != 0.0:
            # PnL relative to entry, signed
            signed_return = (p / entry_price - 1.0) * (1.0 if current_pos > 0 else -1.0)
            if signed_return <= -cfg.stop_loss or signed_return >= cfg.take_profit:
                current_pos = 0.0
                entry_price = None

        # if position closed by stop/take, ignore target until next bar (conservative)
        if current_pos == 0.0:
            out.iloc[i] = 0.0
        else:
            # otherwise can update to target (optional). Here we allow target changes.
            current_pos = target
            out.iloc[i] = current_pos
            if current_pos == 0.0:
                entry_price = None
            elif entry_price is None:
                entry_price = p

    return out

def walk_forward_backtest(
    df: pd.DataFrame,
    cfg: StrategyConfig,
    strategy: str,
    train_size: int = 504,  # ~2 years daily
    test_size: int = 126,   # ~6 months daily
) -> BacktestResult:
    ann = annualize_factor(cfg.freq)

    feat = add_features(df, cfg.lookback)

    if strategy == "mean_reversion":
        raw_sig = signal_mean_reversion(feat, cfg)
    elif strategy == "momentum":
        raw_sig = signal_momentum(feat, cfg)
    else:
        raise ValueError("strategy must be mean_reversion or momentum")

    # Apply stop/take
    pos = add_stop_take_logic(df["close"], raw_sig, cfg)

    # Walk-forward mask: only trade in test windows
    mask = pd.Series(index=df.index, data=False)
    n = len(df)
    start = 0
    while True:
        train_end = start + train_size
        test_end = train_end + test_size
        if test_end > n:
            break
        mask.iloc[train_end:test_end] = True
        start = train_end  # roll forward by test window start

    # Only hold positions during masked periods, else flat
    pos_wf = pos.where(mask, 0.0)

    net_ret, trades = apply_costs_and_pnl(df["close"], pos_wf, cfg)
    equity = (1.0 + net_ret).cumprod()

    dd, dd_peak, dd_trough = max_drawdown(equity)

    metrics = {
        "CAGR": cagr(equity, ann),
        "Sharpe": sharpe_ratio(net_ret, ann),
        "MaxDrawdown": dd,
        "TotalReturn": float(equity.iloc[-1] - 1.0),
        "AvgDailyRet": float(net_ret.mean()),
        "VolDaily": float(net_ret.std(ddof=0)),
        "TurnoverAvg": float((pos_wf - pos_wf.shift(1)).abs().fillna(0.0).mean()),
        "NumTrades": float(len(trades)),
    }

    # Win rate approximation: count positive net returns on days when position != 0
    active = pos_wf.shift(1).fillna(0.0) != 0
    active_rets = net_ret.loc[active]
    if len(active_rets) > 0:
        metrics["WinRate_active_days"] = float((active_rets > 0).mean())
    else:
        metrics["WinRate_active_days"] = 0.0

    # Attach DD timing as strings for display
    metrics["MaxDD_Peak"] = str(dd_peak.date()) if hasattr(dd_peak, "date") else str(dd_peak)
    metrics["MaxDD_Trough"] = str(dd_trough.date()) if hasattr(dd_trough, "date") else str(dd_trough)

    return BacktestResult(equity=equity, returns=net_ret, trades=trades, metrics=metrics)


def print_metrics(metrics: Dict[str, float]) -> None:
    def pct(x: float) -> str:
        return f"{x*100:.2f}%"
    def num(x: float) -> str:
        return f"{x:.3f}"

    lines = []
    lines.append("==== Backtest Summary ====")
    lines.append(f"CAGR:         {pct(metrics['CAGR'])}")
    lines.append(f"Total Return: {pct(metrics['TotalReturn'])}")
    lines.append(f"Sharpe:       {num(metrics['Sharpe'])}")
    lines.append(f"Max DD:       {pct(metrics['MaxDrawdown'])}  (Peak {metrics['MaxDD_Peak']} -> Trough {metrics['MaxDD_Trough']})")
    lines.append(f"Avg Ret/day:  {pct(metrics['AvgDailyRet'])}")
    lines.append(f"Vol/day:      {pct(metrics['VolDaily'])}")
    lines.append(f"Turnover avg: {num(metrics['TurnoverAvg'])}")
    lines.append(f"Trades:       {int(metrics['NumTrades'])}")
    lines.append(f"Win rate*:    {pct(metrics.get('WinRate_active_days', 0.0))}  (*on active position days)")
    print("\n".join(lines))

def save_equity_csv(equity: pd.Series, path: str) -> None:
    equity.to_frame("equity").to_csv(path, index=True)

def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=str, help="Path to CSV with Date,Close (OHLC optional)")
    src.add_argument("--ticker", type=str, help="Ticker for yfinance download (requires internet)")
    ap.add_argument("--start", type=str, default="2016-01-01", help="Start date for yfinance")
    ap.add_argument("--strategy", type=str, choices=["mean_reversion", "momentum"], default="mean_reversion")
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--train", type=int, default=504)
    ap.add_argument("--test", type=int, default=126)
    ap.add_argument("--fee_bps", type=float, default=1.0)
    ap.add_argument("--slip_bps", type=float, default=2.0)
    ap.add_argument("--max_lev", type=float, default=1.0)
    ap.add_argument("--stop", type=float, default=0.05)
    ap.add_argument("--take", type=float, default=0.10)
    ap.add_argument("--out_equity", type=str, default="equity_curve.csv")
    args = ap.parse_args()

    if args.csv:
        df = load_from_csv(args.csv)
    else:
        df = load_from_yfinance(args.ticker, start=args.start)

    cfg = StrategyConfig(
        lookback=args.lookback,
        fee_bps=args.fee_bps,
        slippage_bps=args.slip_bps,
        max_leverage=args.max_lev,
        stop_loss=args.stop,
        take_profit=args.take,
        freq="daily",
    )

    res = walk_forward_backtest(df, cfg, strategy=args.strategy, train_size=args.train, test_size=args.test)
    print_metrics(res.metrics)
    save_equity_csv(res.equity, args.out_equity)
    print(f"\nSaved equity curve -> {args.out_equity}")

    try:
        import matplotlib.pyplot as plt
        plt.figure()
        res.equity.plot()
        plt.title(f"Equity Curve ({args.strategy})")
        plt.xlabel("Date")
        plt.ylabel("Equity (start=1.0)")
        plt.tight_layout()
        plt.show()
    except Exception:
        pass

if __name__ == "__main__":
    main()
