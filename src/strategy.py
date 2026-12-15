"""Winning walk-forward framework: 4H VWAP reclaim + 1H market-structure shift.

Long-only Spot swing. The 4H trend must be up (EMA20 > EMA50), price must have
dipped under the 48-bar 4H rolling VWAP within the last 12 4H bars, and a 1H
close must break above the prior confirmed 1H swing high while holding above
that VWAP. Stop is 2.0x 4H ATR(14); the single target is 2R.

Every function takes CLOSED candles only, so live scanning and the backtest
share exactly one code path.
"""
import math
from dataclasses import dataclass, field

import pandas as pd

import config
from indicators import atr, ema, pivots, rolling_vwap


@dataclass
class Signal:
    symbol: str
    entry: float
    stop: float
    tp1: float
    tp2: float
    bias: str
    setup: str
    trigger: str
    atr: float = 0.0
    score: float = 0.0
    levels: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


@dataclass
class Plan:
    quantity: float
    sell_quantity: float
    cost: float
    fees_tp1: float
    pnl_stop: float
    pnl_tp1: float
    pnl_tp2: float
    rr_gross: float
    rr_net: float


def prior_swing_high(h1: pd.DataFrame, lookback: int | None = None) -> float | None:
    """Most recent confirmed 1H pivot high (2 bars on each side by default)."""
    lookback = lookback or config.SWING_LOOKBACK_1H
    k = config.SWING_K
    if len(h1) < 2 * k + 3:
        return None
    highs = h1["high"].tail(lookback).tolist()
    found = pivots(highs, k, "high")
    return float(highs[found[-1]]) if found else None


def momentum_score(h4: pd.DataFrame) -> float:
    """7-day return on closed 4H candles, used to rank simultaneous signals."""
    bars = int(config.MINOR_MOMENTUM_DAYS * 6)
    if len(h4) < bars + 1:
        return 0.0
    return float(h4["close"].iloc[-1] / h4["close"].iloc[-(bars + 1)] - 1)


def evaluate(symbol: str, frames: dict) -> tuple[Signal | None, str]:
    """Return (signal, reason). The reason explains a rejection."""
    h1, h4 = frames["1h"], frames["4h"]
    if len(h1) < config.SWING_LOOKBACK_1H + 10 or len(h4) < config.VWAP_PERIOD + 20:
        return None, "not enough history"

    close4 = h4["close"]
    ema_fast = float(ema(close4, config.TREND_FAST).iloc[-1])
    ema_slow = float(ema(close4, config.TREND_SLOW).iloc[-1])
    if not (ema_fast > ema_slow):
        return None, "4H EMA20 is not above EMA50"

    vwap_series = rolling_vwap(h4, config.VWAP_PERIOD)
    vwap = float(vwap_series.iloc[-1])
    if not math.isfinite(vwap) or vwap <= 0:
        return None, "4H rolling VWAP is not ready"
    dipped = (close4 < vwap_series).tail(config.VWAP_DIP_LOOKBACK).fillna(False)
    if not bool(dipped.any()):
        return None, "no recent 4H close below the 48-bar VWAP"

    entry = float(h1["close"].iloc[-1])
    previous = float(h1["close"].iloc[-2])
    if entry <= vwap:
        return None, "1H close has not reclaimed the 4H VWAP"
    level = prior_swing_high(h1)
    if level is None:
        return None, "no confirmed 1H swing high"
    if not (entry > level and previous <= level):
        return None, "no 1H close above the prior swing high"

    atr4 = float(atr(h4, config.ATR_PERIOD).iloc[-1])
    if not math.isfinite(atr4) or atr4 <= 0:
        return None, "4H ATR is not ready"

    risk = config.STOP_ATR_MULT * atr4
    stop = entry - risk
    target = entry + config.TP_R * risk
    notes = [
        f"4H EMA20 {ema_fast:,.6g} > EMA50 {ema_slow:,.6g}",
        f"4H rolling VWAP {vwap:,.6g}; 1H close {entry:,.6g} reclaimed it",
        f"Prior confirmed 1H swing high {level:,.6g} broken",
        f"4H ATR(14) {atr4:,.6g}; stop {risk / entry:.2%} below entry; target 2R",
    ]
    return Signal(symbol, entry, stop, target, target,
                  "bullish VWAP reclaim / market-structure shift",
                  "4H uptrend + 48-bar VWAP dip-and-reclaim",
                  "1H close above the prior confirmed swing high",
                  atr=atr4, score=momentum_score(h4),
                  levels={"4H VWAP": vwap, "Prior swing high": level},
                  notes=notes), "signal"


def reanchor(signal: Signal, price: float) -> Signal:
    """Anchor the stop and 2R target to the actual entry price (same as the backtest)."""
    risk = config.STOP_ATR_MULT * signal.atr
    signal.entry = float(price)
    signal.stop = float(price) - risk
    signal.tp1 = float(price) + config.TP_R * risk
    signal.tp2 = signal.tp1
    return signal


def round_price(price: float, tick: float) -> float:
    """Round to a Binance tick size without losing low-priced coins to 2 decimals."""
    if not tick or tick <= 0:
        return float(price)
    decimals = max(0, int(round(-math.log10(tick))))
    return float(round(round(price / tick) * tick, decimals))


def floor_step(qty: float, step: float) -> float:
    return round(math.floor(qty / step + 1e-9) * step, 8)


def sellable_quantity(quantity: float, step: float) -> float:
    """What can actually be sold after a buy, given the fee and lot step."""
    received = quantity if config.PAY_FEES_WITH_BNB else quantity * (1 - config.FEE_RATE)
    return floor_step(received, step)


def net_pnl(quantity: float, entry: float, exit_price: float) -> float:
    """Profit after both fees. Unsold dust is valued at the exit price."""
    return quantity * exit_price * (1 - config.FEE_RATE) ** 2 - quantity * entry


def size_position(signal: Signal, filters: dict,
                  balance: float | None = None) -> tuple[Plan | None, str]:
    balance = config.ACCOUNT_BALANCE_USDT if balance is None else balance
    if signal.entry <= 0 or signal.stop <= 0 or signal.stop >= signal.entry:
        return None, "invalid stop-loss geometry"
    if signal.tp1 <= signal.entry:
        return None, "invalid take-profit geometry"

    ceiling = min(config.MAX_POSITION_USDT, balance)
    if ceiling < config.MIN_POSITION_USDT:
        return None, f"balance {balance:.2f} below {config.MIN_POSITION_USDT:.0f} USDT position floor"
    target = min(max(config.POSITION_USDT, config.MIN_POSITION_USDT), ceiling)
    step = filters["step"]
    qty = floor_step(target / signal.entry, step)
    if qty * signal.entry < config.MIN_POSITION_USDT:
        qty = round(qty + step, 8)
    cost = qty * signal.entry
    if qty <= 0 or cost > ceiling + 1e-9:
        return None, "lot step does not allow a 15-20 USDT position at this price"
    sell = sellable_quantity(qty, step)
    if cost < filters["min_notional"] or sell * signal.stop < filters["min_notional"]:
        return None, "entry or exit-at-stop is below Binance minimum notional"

    pnl_stop = net_pnl(qty, signal.entry, signal.stop)
    pnl_target = net_pnl(qty, signal.entry, signal.tp1)
    if pnl_stop >= 0:
        return None, "stop-loss is not below entry"
    return Plan(
        quantity=qty,
        sell_quantity=sell,
        cost=cost,
        fees_tp1=config.FEE_RATE * (cost + sell * signal.tp1),
        pnl_stop=pnl_stop,
        pnl_tp1=pnl_target,
        pnl_tp2=pnl_target,
        rr_gross=(signal.tp1 - signal.entry) / (signal.entry - signal.stop),
        rr_net=pnl_target / abs(pnl_stop),
    ), "ok"
