"""Market analyst (1W/1D), setup (4H/1D), trigger (1H) and risk gatekeeper.

Every function takes CLOSED candles only, so live and backtest share one code path.
"""
import math
from dataclasses import dataclass, field

import config
from indicators import atr, ema, pivots, rsi
from volume_profile import volume_profile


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


def macro_bias(weekly, daily) -> tuple[str, int, float]:
    """Return (bias, score 0..5, daily RSI)."""
    w20, w50 = ema(weekly["close"], 20).iloc[-1], ema(weekly["close"], 50).iloc[-1]
    d20, d50 = ema(daily["close"], 20).iloc[-1], ema(daily["close"], 50).iloc[-1]
    wc, dc = weekly["close"].iloc[-1], daily["close"].iloc[-1]
    daily_rsi = float(rsi(daily["close"]).iloc[-1])

    highs, lows = daily["high"].tolist()[-90:], daily["low"].tolist()[-90:]
    ph, pl = pivots(highs, config.PIVOT_BARS, "high"), pivots(lows, config.PIVOT_BARS, "low")
    structure = 0
    if len(ph) >= 2 and len(pl) >= 2:
        hh, hl = highs[ph[-1]] > highs[ph[-2]], lows[pl[-1]] > lows[pl[-2]]
        structure = 1 if hh and hl else -1 if (not hh and not hl) else 0

    score = int(wc > w20) + int(w20 > w50) + int(dc > d50) + int(d20 > d50) + int(structure == 1)
    score = max(0, score - int(structure == -1))
    weekly_downtrend = wc < w20 and w20 < w50
    if weekly_downtrend or score < config.MIN_BIAS_SCORE:
        bias = "bearish/unclear"
    else:
        bias = "bullish" if score >= 4 else "neutral-bullish"
    return bias, score, daily_rsi


def liquidity_sweep(h4) -> dict | None:
    """Most recent 4h candle that pierced a prior swing low and closed back above it."""
    lows, closes = h4["low"].tolist(), h4["close"].tolist()
    k, n = config.PIVOT_BARS, len(lows)
    for i in range(n - 1, max(n - 1 - config.SWEEP_RECENT_BARS, 0), -1):
        start = max(0, i - config.SWEEP_PRIOR_BARS)
        prior = lows[start:i]  # only information available before candle i
        for p in reversed(pivots(prior, k, "low")):
            level = prior[p]
            untouched = min(prior[p + 1 :]) >= level
            if untouched and lows[i] < level < closes[i]:
                swept_low = min(lows[i:])
                if closes[-1] > level and swept_low >= lows[i]:  # reclaim still holding
                    return {"level": level, "low": lows[i], "bars_ago": n - 1 - i}
    return None


def level_reaction(h1, levels: dict, atr4: float) -> str | None:
    """Price tagged VAL or POC in the last 12 hours and is holding above it."""
    close = h1["close"].iloc[-1]
    recent_low = h1["low"].tail(12).min()
    for name in ("val", "poc"):
        level = levels[name]
        touched = recent_low <= level + config.LEVEL_TOUCH_ATR * atr4
        held = recent_low >= level - atr4
        above = level < close <= level + config.LEVEL_MAX_DISTANCE_ATR * atr4
        if touched and held and above:
            return f"Reaction off 4H {name.upper()} {level:,.2f}"
    return None


def hourly_trigger(h1) -> str | None:
    r = rsi(h1["close"])
    volume_avg = h1["volume"].iloc[-21:-1].mean()
    ratio = h1["volume"].iloc[-1] / volume_avg if volume_avg > 0 else 0.0
    surge = ratio >= config.VOLUME_MULT
    green = h1["close"].iloc[-1] > h1["open"].iloc[-1]
    if not green:
        return None

    recovering = (
        r.iloc[-(config.RSI_RECOVERY_BARS + 1) : -1].min() < config.RSI_OVERSOLD
        and r.iloc[-1] >= config.RSI_OVERSOLD
        and r.iloc[-1] > r.iloc[-2]
    )
    if recovering and (surge or not config.VOLUME_REQUIRED_FOR_RSI):
        return f"1H RSI recovery from <{config.RSI_OVERSOLD:.0f} (now {r.iloc[-1]:.0f}), volume {ratio:.1f}x"

    highs = h1["high"].tolist()[-60:]
    ph = pivots(highs, config.PIVOT_BARS, "high")
    if ph and surge:
        level = highs[ph[-1]]
        if h1["close"].iloc[-1] > level >= h1["close"].iloc[-2]:
            return f"1H bullish structure break above {level:,.2f}, volume {ratio:.1f}x"
    return None


def evaluate(symbol: str, frames: dict) -> tuple[Signal | None, str]:
    """Return (signal, reason). reason explains a rejection."""
    weekly, daily, h4, h1 = (frames[tf] for tf in ("1w", "1d", "4h", "1h"))
    if len(weekly) < 60 or len(daily) < 100 or len(h4) < config.VP_CANDLES or len(h1) < 60:
        return None, "not enough history"

    # Cheapest and most selective check first
    trigger = hourly_trigger(h1)
    if not trigger:
        return None, "no 1H trigger"

    bias, score, daily_rsi = macro_bias(weekly, daily)
    if bias == "bearish/unclear":
        return None, f"macro bias {bias} (score {score}/5)"
    if daily_rsi > config.DAILY_RSI_MAX:
        return None, f"daily RSI {daily_rsi:.0f} > {config.DAILY_RSI_MAX:.0f}"

    entry = float(h1["close"].iloc[-1])
    atr4 = float(atr(h4).iloc[-1])
    profile_4h = volume_profile(h4, config.VP_CANDLES, config.VP_BINS, config.VALUE_AREA_PCT)
    profile_1d = volume_profile(daily, config.VP_CANDLES, config.VP_BINS, config.VALUE_AREA_PCT)

    sweep = liquidity_sweep(h4)
    if sweep and entry > sweep["level"]:
        setup = f"4H liquidity sweep reclaim of {sweep['level']:,.2f} ({sweep['bars_ago']} bars ago)"
        stop = sweep["low"] - config.SWEEP_STOP_BUFFER_ATR * atr4
    else:
        setup = level_reaction(h1, profile_4h, atr4)
        if not setup:
            return None, "no VAL/POC reaction or liquidity sweep"
        stop = entry - config.ATR_STOP_MULT * atr4

    stop = min(stop, entry * (1 - config.MIN_STOP_PCT))
    risk = entry - stop
    if risk / entry > config.MAX_STOP_PCT:
        return None, f"stop too wide ({risk / entry:.1%})"

    tp1, tp2, notes = entry + config.TP1_R * risk, entry + config.TP2_R * risk, []
    highs = h4["high"].tolist()[-120:]
    above = sorted(highs[i] for i in pivots(highs, config.PIVOT_BARS, "high") if highs[i] > entry)
    if above:
        nearest = above[0]
        if nearest < entry + config.MIN_RESISTANCE_R * risk:
            return None, f"4H resistance {nearest:,.2f} too close"
        if nearest < tp1:
            notes.append(f"4H resistance at {nearest:,.2f} sits below TP1")
        elif nearest < tp2:
            tp1 = nearest
    if tp1 < profile_4h["vah"] < tp2:
        tp2 = profile_4h["vah"]

    levels = {**{f"4H {k.upper()}": v for k, v in profile_4h.items()},
              **{f"1D {k.upper()}": v for k, v in profile_1d.items()}}
    notes.append(f"Daily RSI {daily_rsi:.0f}, macro score {score}/5")
    return Signal(symbol, entry, stop, tp1, tp2, bias, setup, trigger, levels, notes), "signal"


def floor_step(qty: float, step: float) -> float:
    return round(math.floor(qty / step + 1e-9) * step, 8)


def sellable_quantity(quantity: float, step: float) -> float:
    """What can actually be sold after a buy, given the fee and lot step."""
    received = quantity if config.PAY_FEES_WITH_BNB else quantity * (1 - config.FEE_RATE)
    return floor_step(received, step)


def net_pnl(quantity: float, entry: float, exit_price: float) -> float:
    """Profit after both fees. Unsold dust is valued at the exit price."""
    return quantity * exit_price * (1 - config.FEE_RATE) ** 2 - quantity * entry


def size_position(signal: Signal, filters: dict, balance: float | None = None) -> tuple[Plan | None, str]:
    balance = config.ACCOUNT_BALANCE_USDT if balance is None else balance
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
    if sell * signal.stop < filters["min_notional"] or cost < filters["min_notional"]:
        return None, "exit at stop would be below Binance minimum notional"

    pnl_stop = net_pnl(qty, signal.entry, signal.stop)
    pnl_tp1 = net_pnl(qty, signal.entry, signal.tp1)
    return Plan(
        quantity=qty,
        sell_quantity=sell,
        cost=cost,
        fees_tp1=config.FEE_RATE * (cost + sell * signal.tp1),
        pnl_stop=pnl_stop,
        pnl_tp1=pnl_tp1,
        pnl_tp2=net_pnl(qty, signal.entry, signal.tp2),
        rr_gross=(signal.tp1 - signal.entry) / (signal.entry - signal.stop),
        rr_net=pnl_tp1 / abs(pnl_stop),
    ), "ok"
