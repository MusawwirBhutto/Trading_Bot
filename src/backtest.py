"""Lookahead-safe backtest of the technical strategy on Binance history.

Rules: a decision at time T sees only candles closed before T; entry fills at the next
1h open; if stop and target fall in the same candle, the stop is assumed first.
The news and Fear & Greed gates are NOT simulated.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import config
from data_fetcher import INTERVAL_MS, BinanceData
from strategy import evaluate, size_position

SLIPPAGE = 0.0005


def load_history(symbol: str, days: int, end_ms: int, market=None) -> dict:
    market = market or BinanceData()
    frames = {}
    for tf, lookback in config.LOOKBACK.items():
        start = end_ms - days * 86_400_000 - (lookback + 2) * INTERVAL_MS[tf]
        frames[tf] = market.history(symbol, tf, start, end_ms)
        print(f"  {tf}: {len(frames[tf])} candles")
    return frames


def window(frames: dict, closes: dict, as_of: int) -> dict:
    """The exact view the live bot would have had at as_of."""
    out = {}
    for tf, df in frames.items():
        end = int(np.searchsorted(closes[tf], as_of, side="left"))
        out[tf] = df.iloc[max(0, end - config.LOOKBACK[tf]) : end]
    return out


def simulate(symbol: str, frames: dict, days: int, tp1_fraction: float = 1.0) -> dict:
    h1 = frames["1h"].reset_index(drop=True)
    closes = {tf: df["close_time"].to_numpy() for tf, df in frames.items()}
    start_time = int(h1["open_time"].iloc[-1]) - days * 86_400_000
    first = int(np.searchsorted(h1["open_time"].to_numpy(), start_time))
    opens, highs, lows, close = (h1[c].to_numpy() for c in ("open", "high", "low", "close"))
    times = h1["open_time"].to_numpy()
    cooldown = config.BUY_COOLDOWN_HOURS
    fee = config.FEE_RATE

    balance = config.ACCOUNT_BALANCE_USDT
    peak, max_dd, trades, i, next_allowed = balance, 0.0, [], first, 0
    while i < len(h1) - 1:
        if i < next_allowed:
            i += 1
            continue
        sig, _ = evaluate(symbol, window(frames, closes, int(times[i]) + INTERVAL_MS["1h"]))
        if not sig:
            i += 1
            continue
        fill = opens[i + 1] * (1 + SLIPPAGE)
        if fill <= sig.stop or fill > sig.entry + 0.25 * (sig.entry - sig.stop):
            i += 1
            continue
        risk_per_unit = fill - sig.stop
        sig.entry = fill
        if (sig.tp1 - fill) / risk_per_unit < config.TP1_R - 0.05:  # fill eroded the R:R
            sig.tp1 = fill + config.TP1_R * risk_per_unit
            sig.tp2 = max(sig.tp2, sig.tp1)
        plan, _ = size_position(sig, config.FILTERS[symbol], balance)
        if not plan:
            i += 1
            continue

        remaining, proceeds, reason, j = 1.0, 0.0, None, i + 1
        while j < len(h1):
            if lows[j] <= sig.stop:
                price = min(opens[j], sig.stop) * (1 - SLIPPAGE)
                proceeds, remaining, reason = proceeds + remaining * price, 0.0, "stop"
            elif remaining == 1.0 and highs[j] >= sig.tp1:
                part = tp1_fraction
                proceeds += part * max(opens[j], sig.tp1)
                remaining -= part
                if remaining <= 1e-9:
                    remaining, reason = 0.0, "tp1"
            if remaining and remaining < 1.0 and highs[j] >= sig.tp2:
                proceeds, remaining, reason = proceeds + remaining * sig.tp2, 0.0, "tp2"
            if remaining and j - i >= config.MAX_HOLD_HOURS:
                proceeds, remaining, reason = proceeds + remaining * close[j] * (1 - SLIPPAGE), 0.0, "time"
            if reason:
                break
            j += 1
        if not reason:  # data ended with the trade open
            j = len(h1) - 1
            proceeds, reason = proceeds + remaining * close[j], "open"

        pnl = plan.quantity * (proceeds * (1 - fee) ** 2 - fill)
        balance += pnl
        peak = max(peak, balance)
        max_dd = max(max_dd, (peak - balance) / peak)
        trades.append({"entry_time": pd.to_datetime(times[i + 1], unit="ms", utc=True),
                       "exit_time": pd.to_datetime(times[j], unit="ms", utc=True),
                       "entry": round(fill, 2), "stop": round(sig.stop, 2), "tp1": round(sig.tp1, 2),
                       "exit_reason": reason, "pnl_usdt": round(pnl, 4),
                       "r_multiple": round(pnl / (plan.quantity * risk_per_unit), 2),
                       "setup": sig.setup})
        next_allowed = j + 1 + cooldown
        i += 1

    table = pd.DataFrame(trades)
    wins = table[table["pnl_usdt"] > 0]["pnl_usdt"].sum() if trades else 0.0
    losses = -table[table["pnl_usdt"] <= 0]["pnl_usdt"].sum() if trades else 0.0
    return {
        "trades": table,
        "count": len(trades),
        "win_rate": float((table["pnl_usdt"] > 0).mean()) if trades else 0.0,
        "avg_r": float(table["r_multiple"].mean()) if trades else 0.0,
        "profit_factor": float(wins / losses) if losses else float("inf") if wins else 0.0,
        "final_balance": balance,
        "max_drawdown": max_dd,
        "buy_hold_return": float(close[-1] / opens[first] - 1),
    }


def report(symbol: str, days: int, result: dict) -> str:
    start = config.ACCOUNT_BALANCE_USDT
    lines = [
        f"## Backtest {symbol}, last {days} days",
        f"- Trades: {result['count']}",
        f"- Win rate: {result['win_rate']:.0%}",
        f"- Average R after fees: {result['avg_r']:+.2f}",
        f"- Profit factor: {result['profit_factor']:.2f}",
        f"- Balance: {start:.2f} -> {result['final_balance']:.2f} USDT ({result['final_balance'] / start - 1:+.1%})",
        f"- Max drawdown (closed trades): {result['max_drawdown']:.1%}",
        f"- Buy and hold, same window, full balance: {result['buy_hold_return']:+.1%}",
    ]
    if result["count"]:
        lines.append(f"- Exits: {result['trades']['exit_reason'].value_counts().to_dict()}")
    if result["count"] < 30:
        lines.append("- **Fewer than 30 trades: too small a sample to judge an edge.**")
    lines.append("- News and Fear & Greed gates are not simulated. Past results do not predict future ones.")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default=config.PRIMARY_SYMBOL, choices=list(config.FILTERS))
    p.add_argument("--days", type=int, default=180)
    p.add_argument("--tp1-fraction", type=float, default=1.0, help="share sold at TP1; rest runs to TP2")
    p.add_argument("--csv", help="write the trade list to this file")
    args = p.parse_args()
    print(f"Downloading {args.symbol} history...")
    frames = load_history(args.symbol, args.days, int(time.time() * 1000))
    result = simulate(args.symbol, frames, args.days, args.tp1_fraction)
    print(report(args.symbol, args.days, result))
    if args.csv:
        result["trades"].to_csv(args.csv, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
