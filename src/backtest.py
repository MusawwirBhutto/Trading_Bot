"""Lookahead-safe backtest of the winning 4H VWAP reclaim + 1H structure-shift rule.

A decision at the close of a 1H candle sees only candles closed before that moment;
the fill happens at the next 1H open. If the stop and target are both touched in
one candle, the stop is assumed first. The 0.20% round-trip fee and 0.05%
slippage per side are included. There is no time-based exit.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd

import config
from data_fetcher import INTERVAL_MS, BinanceData
from strategy import evaluate, reanchor, size_position

SLIPPAGE = 0.0005
DAY_MS = 86_400_000


def load_history(symbol: str, days: int, end_ms: int, market=None) -> dict:
    market = market or BinanceData()
    frames = {}
    for tf, lookback in config.LOOKBACK.items():
        start = end_ms - days * DAY_MS - (lookback + 2) * INTERVAL_MS[tf]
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


def simulate(symbol: str, frames: dict, days: int) -> dict:
    h1 = frames["1h"].reset_index(drop=True)
    closes = {tf: df["close_time"].to_numpy() for tf, df in frames.items()}
    start_time = int(h1["open_time"].iloc[-1]) - days * DAY_MS
    first = int(np.searchsorted(h1["open_time"].to_numpy(), start_time))
    opens, highs, lows, close = (h1[c].to_numpy() for c in ("open", "high", "low", "close"))
    times = h1["open_time"].to_numpy()
    bar_ms = INTERVAL_MS["1h"]
    cooldown = int(round(config.BUY_COOLDOWN_HOURS * 3_600_000 / bar_ms))
    fee = config.FEE_RATE

    balance = config.ACCOUNT_BALANCE_USDT
    peak, max_dd, trades, i, next_allowed = balance, 0.0, [], first, 0
    while i < len(h1) - 1:
        if i < next_allowed:
            i += 1
            continue
        sig, _ = evaluate(symbol, window(frames, closes, int(times[i]) + bar_ms))
        if not sig:
            i += 1
            continue
        fill = opens[i + 1] * (1 + SLIPPAGE)
        if fill <= sig.stop or fill > sig.entry + 0.25 * (sig.entry - sig.stop):
            i += 1
            continue
        reanchor(sig, fill)
        plan, _ = size_position(sig, config.FILTERS[symbol], balance)
        if not plan:
            i += 1
            continue

        reason, exit_price, j = None, None, i + 1
        while j < len(h1):
            if lows[j] <= sig.stop:
                exit_price, reason = min(opens[j], sig.stop) * (1 - SLIPPAGE), "stop"
            elif highs[j] >= sig.tp1:
                exit_price, reason = max(opens[j], sig.tp1) * (1 - SLIPPAGE), "target"
            if reason:
                break
            j += 1
        if not reason:  # data ended with the trade open
            j = len(h1) - 1
            exit_price, reason = close[j] * (1 - SLIPPAGE), "open"

        pnl = plan.quantity * (exit_price * (1 - fee) ** 2 - fill)
        balance += pnl
        peak = max(peak, balance)
        max_dd = max(max_dd, (peak - balance) / peak)
        trades.append({"entry_time": pd.to_datetime(times[i + 1], unit="ms", utc=True),
                       "exit_time": pd.to_datetime(times[j], unit="ms", utc=True),
                       "entry": round(fill, 6), "stop": round(sig.stop, 6),
                       "target": round(sig.tp1, 6), "exit_reason": reason,
                       "pnl_usdt": round(pnl, 4),
                       "r_multiple": round(pnl / (plan.quantity * (fill - sig.stop)), 2),
                       "setup": sig.setup})
        next_allowed = j + 1 + cooldown
        i = j + 1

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
    round_trip = 1 - (1 - config.FEE_RATE) ** 2
    lines = [
        f"## Backtest {symbol}, last {days} days (1H decisions, 4H trend)",
        "- Rules: 4H EMA20 > EMA50, recent close below the 48-bar 4H VWAP, then a 1H",
        "  close above the prior confirmed 1H swing high and back above that VWAP.",
        f"- Stop: {config.STOP_ATR_MULT:.1f}x 4H ATR(14); target: {config.TP_R:.1f}R; no time cap.",
        f"- Trades: {result['count']}",
        f"- Win rate: {result['win_rate']:.0%}",
        f"- Average R after fees: {result['avg_r']:+.2f}",
        f"- Profit factor: {result['profit_factor']:.2f}",
        f"- Max drawdown (closed trades): {result['max_drawdown']:.1%}",
        f"- Net return on {start:.2f} USDT after {round_trip:.2%} round-trip fees: "
        f"{result['final_balance'] - start:+.2f} USDT ({result['final_balance'] / start - 1:+.2%})",
        f"- Final balance: {result['final_balance']:.2f} USDT",
        f"- Buy and hold, same window, full balance: {result['buy_hold_return']:+.1%}",
    ]
    if result["count"]:
        lines.append(f"- Exits: {result['trades']['exit_reason'].value_counts().to_dict()}")
    if result["count"] < 30:
        lines.append("- **Fewer than 30 trades: too small a sample to judge an edge.**")
    lines.append("- Includes 0.05% slippage per side. News and Fear & Greed gates are not simulated. "
                 "Past results do not predict future ones.")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default=config.SYMBOLS[0], choices=list(config.FILTERS))
    p.add_argument("--days", type=int, default=180)
    p.add_argument("--csv", help="write the trade list to this file")
    args = p.parse_args()
    print(f"Downloading {args.symbol} 1H/4H history...")
    frames = load_history(args.symbol, args.days, int(time.time() * 1000))
    result = simulate(args.symbol, frames, args.days)
    print(report(args.symbol, args.days, result))
    if args.csv:
        result["trades"].to_csv(args.csv, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
