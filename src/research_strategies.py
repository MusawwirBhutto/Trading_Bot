"""Walk-forward search for an institutional Spot swing framework.

Data: 365 days of 4H and 1H closed candles for 8 halal, high-liquidity pairs,
downloaded from data-api.binance.vision (ccxt, no API key). The first 180 days
are in-sample (IS); the most recent ~180 days are out-of-sample (OOS).

Portfolio model: $20 start, one long position at a time across the watchlist,
0.10% fee per side (0.20% round trip) and 0.05% slippage per side. Signals are
evaluated on closed candles only and fills happen at the next candle open.
"""
import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import config
from data_fetcher import INTERVAL_MS, BinanceData
from indicators import adx, atr, bollinger, donchian, ema, pivots, rolling_vwap, rsi, sma
from strategy import floor_step

DAY_MS = 86_400_000
SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "LINK/USDT",
           "AVAX/USDT", "ADA/USDT", "NEAR/USDT", "SUI/USDT"]
FEE = 0.001                     # 0.10% per side
SLIPPAGE = 0.0005               # 0.05% per side
START_BALANCE = 20.0
MIN_TARGET = 15.0
MAX_TARGET = 20.0
MIN_NOTIONAL = 5.0
TRADING_DAYS = 365
IS_DAYS = 180
WARMUP_DAYS = 120
MIN_IS_TRADES = 10
CACHE_DIR = config.ROOT / "research_cache"

STEPS = {
    "BTC/USDT": 0.00001, "ETH/USDT": 0.0001, "SOL/USDT": 0.001,
    "LINK/USDT": 0.01, "AVAX/USDT": 0.01, "ADA/USDT": 0.1,
    "NEAR/USDT": 0.1, "SUI/USDT": 0.1,
}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def _cache_path(symbol: str, tf: str) -> Path:
    return CACHE_DIR / f"{symbol.replace('/', '')}_{tf}.csv"


def load_history(symbol: str, tf: str, start_ms: int, end_ms: int,
                 market: BinanceData, refresh: bool = False) -> pd.DataFrame:
    path = _cache_path(symbol, tf)
    if not refresh and path.exists():
        cached = pd.read_csv(path)
        if (len(cached) > 0
                and int(cached["open_time"].min()) <= start_ms + INTERVAL_MS[tf]
                and int(cached["open_time"].max()) >= end_ms - 2 * INTERVAL_MS[tf]):
            return cached
    df = market.history(symbol, tf, start_ms, end_ms)
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    return (df.sort_values("open_time").drop_duplicates("open_time")
            .reset_index(drop=True))


def load_data(end_ms: int, refresh: bool = False) -> dict:
    start_ms = end_ms - (TRADING_DAYS + WARMUP_DAYS) * DAY_MS
    market = BinanceData()
    data = {}
    for symbol in SYMBOLS:
        frames = {}
        for tf in ("4h", "1h"):
            frames[tf] = prepare(load_history(symbol, tf, start_ms, end_ms, market, refresh))
        frames["atr4"] = atr(frames["4h"], 14).to_numpy()
        frames["atr1"] = atr(frames["1h"], 14).to_numpy()
        data[symbol] = frames
        print(f"  {symbol:10s} 4h {len(frames['4h']):5d} bars  1h {len(frames['1h']):5d} bars")
    return data


# ---------------------------------------------------------------------------
# entries
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Entry:
    symbol: str
    decision_ms: int      # close_time of the signal candle
    entry_ms: int         # open_time of the next candle (fill)
    native: str           # timeframe of the entry trigger
    atr: float            # ATR(14) on the native signal candle
    atr4: float           # ATR(14) on the last closed 4H candle
    price: float          # signal close
    score: float          # higher = stronger setup
    tag: str = ""


@dataclass(frozen=True)
class Rule:
    kind: str             # "fixed" or "trail"
    stop_atr: float = 0.0
    rr: float = 0.0
    trail_atr: float = 0.0
    basis: str = "native"   # "native"/"1h" or "4h" ATR and trailing clock
    trail_on: str = "high"  # trail the highest high or the highest close

    def label(self) -> str:
        clock = "4H" if self.basis == "4h" else "1H"
        if self.kind == "trail":
            return f"trail {self.trail_atr:.1f}x {clock}ATR on {self.trail_on}"
        return f"stop {self.stop_atr:.1f}x {clock}ATR / TP {self.rr:.1f}R"


@dataclass(frozen=True)
class Combo:
    framework: int
    name: str
    params: dict
    rule: Rule

    @property
    def label(self) -> str:
        bits = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{bits}; {self.rule.label()}" if bits else self.rule.label()


def _entries_from_mask(symbol: str, h4: pd.DataFrame, mask: pd.Series,
                       atr_values: np.ndarray, score_values: np.ndarray,
                       tag: str) -> list[Entry]:
    mask = mask.fillna(False).to_numpy(dtype=bool)
    close_time = h4["close_time"].to_numpy()
    open_time = h4["open_time"].to_numpy()
    close = h4["close"].to_numpy()
    out = []
    for i in np.flatnonzero(mask):
        if i + 1 >= len(h4):
            break
        if not np.isfinite(atr_values[i]) or atr_values[i] <= 0:
            continue
        out.append(Entry(symbol, int(close_time[i]), int(open_time[i + 1]),
                         "4h", float(atr_values[i]), float(atr_values[i]),
                         float(close[i]), float(score_values[i]), tag))
    return out


def donchian_entries(bars: dict, n: int, symbol: str = "") -> list[Entry]:
    h4 = bars["4h"]
    close = h4["close"]
    upper = donchian(h4, n)["upper"]
    strength = adx(h4, 14)
    volume_ok = h4["volume"] > 1.3 * sma(h4["volume"], 20).shift(1)
    mask = (close > upper) & (strength > 22) & volume_ok & (close > ema(close, 100))
    return _entries_from_mask(symbol, h4, mask, bars["atr4"], strength.to_numpy(),
                              f"donchian{n}")


def squeeze_entries(bars: dict, symbol: str = "") -> list[Entry]:
    h4 = bars["4h"]
    close = h4["close"]
    bb = bollinger(close, 20, 2.0)
    width_low = bb["width"].rolling(30).min()
    squeeze = bb["width"] <= width_low * 1.10          # at/near a 30-bar contraction
    volume_ratio = h4["volume"] / sma(h4["volume"], 20).shift(1)
    mask = squeeze & (close > bb["upper"]) & (volume_ratio >= 1.5) & (close > ema(close, 50))
    return _entries_from_mask(symbol, h4, mask, bars["atr4"], volume_ratio.to_numpy(),
                              "squeeze")


def rs_pullback_entries(data: dict) -> dict[str, list[Entry]]:
    """Top 2 by 7-day return, above 4H EMA50, 1H EMA21 pullback + RSI reclaim."""
    prep = {}
    for symbol in SYMBOLS:
        h1, h4 = data[symbol]["1h"], data[symbol]["4h"]
        h4_close_time = h4["close_time"].to_numpy()
        h4_close = h4["close"].to_numpy()
        h4_ema50 = ema(h4["close"], 50).to_numpy()
        last4 = np.searchsorted(h4_close_time, h1["close_time"].to_numpy(), side="right") - 1
        ret7 = np.full(len(h1), np.nan)
        above = np.zeros(len(h1), dtype=bool)
        valid = last4 >= 42
        ret7[valid] = h4_close[last4[valid]] / h4_close[last4[valid] - 42] - 1
        above[valid] = h4_close[last4[valid]] > h4_ema50[last4[valid]]

        close, low, open_ = (h1[c].to_numpy() for c in ("close", "low", "open"))
        ema21 = ema(h1["close"], 21).to_numpy()
        r = rsi(h1["close"], 14).to_numpy()
        touched = (pd.Series(low <= ema21 * 1.002).rolling(3).max()
                   .fillna(0).to_numpy(dtype=bool))
        cross = np.zeros(len(h1), dtype=bool)
        cross[1:] = (r[1:] > 45) & (r[:-1] <= 45)
        volume_ok = h1["volume"].to_numpy() >= 1.2 * sma(h1["volume"], 20).shift(1).to_numpy()
        trigger = (touched & cross & (close > ema21) & (close > open_)
                   & np.nan_to_num(volume_ok, nan=False))
        prep[symbol] = {
            "open_time": h1["open_time"].to_numpy(), "close_time": h1["close_time"].to_numpy(),
            "ret7": ret7, "above": above, "trigger": trigger, "close": close,
            "atr1": data[symbol]["atr1"], "atr4": data[symbol]["atr4"], "last4": last4,
        }

    master = prep[SYMBOLS[0]]["close_time"]
    ret_df = pd.DataFrame({
        symbol: pd.Series(prep[symbol]["ret7"], index=prep[symbol]["close_time"]).reindex(master)
        for symbol in SYMBOLS
    })
    ranks = ret_df.rank(axis=1, ascending=False)
    entries = {symbol: [] for symbol in SYMBOLS}
    for position, stamp in enumerate(master):
        leaders = ranks.iloc[position]
        for symbol in SYMBOLS:
            if not (leaders.get(symbol, 99) <= 2):
                continue
            p = prep[symbol]
            i = int(np.searchsorted(p["close_time"], stamp))
            if i >= len(p["close_time"]) or p["close_time"][i] != stamp:
                continue
            if not p["above"][i] or not p["trigger"][i] or i + 1 >= len(p["close_time"]):
                continue
            atr_value = p["atr1"][i]
            atr4_value = p["atr4"][p["last4"][i]]
            if not (np.isfinite(atr_value) and np.isfinite(atr4_value)):
                continue
            if atr_value <= 0 or atr4_value <= 0:
                continue
            entries[symbol].append(Entry(
                symbol, int(stamp), int(p["open_time"][i + 1]), "1h",
                float(atr_value), float(atr4_value), float(p["close"][i]),
                float(p["ret7"][i]), "rs_pullback"))
    return entries


def vwap_reclaim_entries(data: dict) -> dict[str, list[Entry]]:
    """4H uptrend, dip under 48-bar rolling VWAP, 1H close above prior swing high."""
    entries = {symbol: [] for symbol in SYMBOLS}
    for symbol in SYMBOLS:
        h1, h4 = data[symbol]["1h"], data[symbol]["4h"]
        h4_close_time = h4["close_time"].to_numpy()
        h4_close = h4["close"].to_numpy()
        h4_ema20 = ema(h4["close"], 20).to_numpy()
        h4_ema50 = ema(h4["close"], 50).to_numpy()
        vwap = rolling_vwap(h4, 48).to_numpy()
        uptrend = h4_ema20 > h4_ema50
        below = pd.Series(h4_close < vwap).astype(float)
        dipped = below.rolling(12).max().fillna(0).to_numpy(dtype=bool)
        last4 = np.searchsorted(h4_close_time, h1["close_time"].to_numpy(), side="right") - 1
        h1_close = h1["close"].to_numpy()
        h1_open_time = h1["open_time"].to_numpy()

        highs = h1["high"].to_numpy()
        pivot_indexes = set(pivots(highs.tolist(), 2, "high"))
        last_pivot = np.full(len(h1), np.nan)
        last_pivot_index = np.full(len(h1), -10 ** 9)
        current_value, current_index = np.nan, -10 ** 9
        for i in range(len(h1)):
            confirmed = i - 2
            if confirmed in pivot_indexes:
                current_value, current_index = highs[confirmed], confirmed
            last_pivot[i], last_pivot_index[i] = current_value, current_index

        h4_close7 = h4_close
        for i in range(1, len(h1) - 1):
            k = int(last4[i])
            if k < 50 or not uptrend[k] or not dipped[k]:
                continue
            level = last_pivot[i]
            if not np.isfinite(level) or i - last_pivot_index[i] > 100:
                continue
            if not (h1_close[i] > level and h1_close[i - 1] <= level):
                continue
            if not (h1_close[i] > vwap[k]):
                continue
            atr_value = data[symbol]["atr1"][i]
            atr4_value = data[symbol]["atr4"][k]
            if not (np.isfinite(atr_value) and np.isfinite(atr4_value)):
                continue
            if atr_value <= 0 or atr4_value <= 0:
                continue
            ret7 = h4_close7[k] / h4_close7[k - 42] - 1
            entries[symbol].append(Entry(
                symbol, int(h1["close_time"].iloc[i]), int(h1_open_time[i + 1]), "1h",
                float(atr_value), float(atr4_value), float(h1_close[i]),
                float(ret7), "vwap_reclaim"))
    return entries


# ---------------------------------------------------------------------------
# exits and portfolio
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Outcome:
    price: float
    bar_open_ms: int
    reason: str


def _bar_open(bars: dict, tf: str, stamp: int) -> float | None:
    df = bars[tf]
    i = int(np.searchsorted(df["open_time"].to_numpy(), stamp))
    if i >= len(df) or int(df["open_time"].iloc[i]) != stamp:
        return None
    return float(df["open"].iloc[i])


def simulate_exit(entry: Entry, bars: dict, fill: float, rule: Rule, end_ms: int) -> Outcome | None:
    h1 = bars["1h"]
    open_time = h1["open_time"].to_numpy()
    open_, high, low, close = (h1[c].to_numpy() for c in ("open", "high", "low", "close"))
    j = int(np.searchsorted(open_time, entry.entry_ms))
    if j >= len(h1) or int(open_time[j]) != entry.entry_ms:
        return None

    use_4h = entry.native == "4h" or rule.basis == "4h"
    atr_rule = entry.atr4 if use_4h else entry.atr

    if rule.kind == "fixed":
        risk = rule.stop_atr * atr_rule
        stop = fill - risk
        target = fill + rule.rr * risk
    else:
        stop = fill - rule.trail_atr * atr_rule
        target = math.inf

    highest = fill
    h4 = bars["4h"]
    h4_close_time = h4["close_time"].to_numpy()
    h4_high = h4["high"].to_numpy()
    h4_close = h4["close"].to_numpy()
    h4_atr = bars["atr4"]
    next4 = int(np.searchsorted(h4_close_time, entry.entry_ms))
    atr1 = bars["atr1"]

    jj = j
    last = j - 1
    while jj < len(h1):
        if int(open_time[jj]) >= end_ms:
            break
        last = jj
        if rule.kind == "trail":
            if use_4h:
                while next4 < len(h4) and h4_close_time[next4] < open_time[jj]:
                    ref = float(h4_high[next4] if rule.trail_on == "high" else h4_close[next4])
                    highest = max(highest, ref)
                    stop = max(stop, highest - rule.trail_atr * float(h4_atr[next4]))
                    next4 += 1
            elif jj > j:
                ref = float(high[jj - 1] if rule.trail_on == "high" else close[jj - 1])
                highest = max(highest, ref)
                stop = max(stop, highest - rule.trail_atr * float(atr1[jj - 1]))

        if low[jj] <= stop:
            return Outcome(min(float(open_[jj]), stop) * (1 - SLIPPAGE),
                           int(open_time[jj]), "trail" if rule.kind == "trail" else "stop")
        if target < math.inf and high[jj] >= target:
            return Outcome(max(float(open_[jj]), target) * (1 - SLIPPAGE),
                           int(open_time[jj]), "target")
        jj += 1

    if last < j:
        return None
    return Outcome(float(close[last]) * (1 - SLIPPAGE), int(open_time[last]), "window end")


@dataclass
class Trade:
    symbol: str
    entry_ms: int
    exit_ms: int
    entry: float
    exit: float
    reason: str
    pnl: float
    r_multiple: float
    balance: float


@dataclass
class Stats:
    count: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    net_return: float = 0.0
    final_balance: float = START_BALANCE
    trades: list[Trade] = field(default_factory=list)

    def summary(self) -> str:
        pf = "inf" if math.isinf(self.profit_factor) else f"{self.profit_factor:.2f}"
        return (f"{self.count:3d} trades | WR {self.win_rate:5.1%} | PF {pf:>5s} | "
                f"DD {self.max_drawdown:5.1%} | net {self.net_return:+6.1%} "
                f"(${self.final_balance:.2f})")


def _stats(trades: list[Trade]) -> Stats:
    if not trades:
        return Stats()
    pnls = np.array([t.pnl for t in trades], dtype=float)
    wins = pnls[pnls > 0].sum()
    losses = -pnls[pnls <= 0].sum()
    pf = wins / losses if losses > 0 else (math.inf if wins > 0 else 0.0)
    equity = START_BALANCE + np.cumsum(pnls)
    curve = np.r_[START_BALANCE, equity]
    peak = np.maximum.accumulate(curve)
    max_dd = float(np.max((peak - curve) / peak))
    return Stats(count=len(trades), win_rate=float((pnls > 0).mean()),
                 profit_factor=float(pf), max_drawdown=max_dd,
                 net_return=float(equity[-1] / START_BALANCE - 1),
                 final_balance=float(equity[-1]), trades=trades)


def run_portfolio(entries_by_symbol: dict[str, list[Entry]], data: dict,
                  rule: Rule, start_ms: int, end_ms: int) -> Stats:
    entries = {symbol: sorted(items, key=lambda e: e.decision_ms)
               for symbol, items in entries_by_symbol.items()}
    pointers = {symbol: 0 for symbol in entries}
    cutoff = start_ms
    balance = START_BALANCE
    trades: list[Trade] = []

    while True:
        best = None
        for symbol, items in entries.items():
            i = pointers[symbol]
            while i < len(items) and items[i].decision_ms < cutoff:
                i += 1
            pointers[symbol] = i
            if i >= len(items):
                continue
            candidate = items[i]
            if candidate.entry_ms >= end_ms:
                continue
            if (best is None
                    or (candidate.entry_ms, -candidate.score) < (best.entry_ms, -best.score)):
                best = candidate
        if best is None:
            break

        bars = data[best.symbol]
        open_price = _bar_open(bars, best.native, best.entry_ms)
        if open_price is None or not np.isfinite(open_price) or open_price <= 0:
            pointers[best.symbol] += 1
            continue
        fill = open_price * (1 + SLIPPAGE)
        outcome = simulate_exit(best, bars, fill, rule, end_ms)
        if outcome is None:
            pointers[best.symbol] += 1
            continue

        ceiling = min(MAX_TARGET, balance)
        if ceiling < MIN_TARGET:
            print(f"    account halted at ${balance:.2f} (< ${MIN_TARGET:.0f} minimum)")
            break
        target = min(max(config.POSITION_USDT, MIN_TARGET), ceiling)
        quantity = floor_step(target / fill, STEPS[best.symbol])
        cost = quantity * fill
        if quantity <= 0 or cost < MIN_NOTIONAL:
            pointers[best.symbol] += 1
            continue

        pnl = quantity * (outcome.price * (1 - FEE) ** 2 - fill)
        atr_rule = best.atr4 if (best.native == "4h" or rule.basis == "4h") else best.atr
        risk = rule.stop_atr * atr_rule if rule.kind == "fixed" else rule.trail_atr * atr_rule
        balance += pnl
        trades.append(Trade(best.symbol, best.entry_ms, outcome.bar_open_ms, fill,
                            outcome.price, outcome.reason, pnl,
                            pnl / (quantity * risk) if risk > 0 else 0.0, balance))
        pointers[best.symbol] += 1
        cutoff = outcome.bar_open_ms

    return _stats(trades)


# ---------------------------------------------------------------------------
# grids and reporting
# ---------------------------------------------------------------------------
def combos() -> list[Combo]:
    out = []
    for n in (20, 30, 42):
        for trail in (2.0, 2.5, 3.0):
            for trail_on in ("high", "close"):
                out.append(Combo(1, "Donchian Turtle breakout", {"N": n},
                                 Rule("trail", trail_atr=trail, basis="4h",
                                      trail_on=trail_on)))
    for framework, name in ((2, "RS leader + EMA21 pullback"),
                            (4, "VWAP reclaim + structure shift")):
        for basis in ("1h", "4h"):
            for stop in (1.5, 2.0, 2.5):
                for rr in (2.0, 3.0):
                    out.append(Combo(framework, name, {},
                                     Rule("fixed", stop_atr=stop, rr=rr, basis=basis)))
            for trail in (2.0, 2.5, 3.0):
                for trail_on in ("high", "close"):
                    out.append(Combo(framework, name, {},
                                     Rule("trail", trail_atr=trail, basis=basis,
                                          trail_on=trail_on)))
    for stop in (1.5, 2.0, 2.5):
        for rr in (2.0, 3.0):
            out.append(Combo(3, "Bollinger squeeze breakout", {},
                             Rule("fixed", stop_atr=stop, rr=rr, basis="4h")))
    for trail in (2.0, 2.5, 3.0):
        for trail_on in ("high", "close"):
            out.append(Combo(3, "Bollinger squeeze breakout", {},
                             Rule("trail", trail_atr=trail, basis="4h", trail_on=trail_on)))
    return out


def generate_entries(combo: Combo, data: dict, cache: dict) -> dict[str, list[Entry]]:
    key = (combo.framework, combo.params.get("N"))
    if key not in cache:
        if combo.framework == 1:
            cache[key] = {s: donchian_entries(data[s], combo.params["N"], s) for s in SYMBOLS}
        elif combo.framework == 2:
            cache[key] = rs_pullback_entries(data)
        elif combo.framework == 3:
            cache[key] = {s: squeeze_entries(data[s], s) for s in SYMBOLS}
        else:
            cache[key] = vwap_reclaim_entries(data)
    return cache[key]


def _fmt_stamp(ms: int) -> str:
    return pd.to_datetime(ms, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="ignore the CSV cache")
    args = parser.parse_args()

    now_ms = int(time.time() * 1000)
    end_ms = now_ms // INTERVAL_MS["4h"] * INTERVAL_MS["4h"]
    start_ms = end_ms - TRADING_DAYS * DAY_MS
    # IS is the first 180 days; OOS is the remaining 185 days up to today.
    split_ms = start_ms + IS_DAYS * DAY_MS

    print("=" * 100)
    print("WALK-FORWARD INSTITUTIONAL STRATEGY SEARCH — Binance Spot, long only, one position")
    print(f"USD 20 start | fee {FEE:.2%}/side | slippage {SLIPPAGE:.2%}/side | max 18 USDT per trade")
    print(f"IS : {_fmt_stamp(start_ms)} -> {_fmt_stamp(split_ms)} UTC ({IS_DAYS}d)")
    print(f"OOS: {_fmt_stamp(split_ms)} -> {_fmt_stamp(end_ms)} UTC "
          f"({(TRADING_DAYS - IS_DAYS)}d, most recent half)")
    print("=" * 100)
    print("Downloading 4H/1H candles (365d + 120d indicator warmup)...")
    data = load_data(end_ms, args.refresh)

    cache: dict = {}
    rows = []
    for combo in combos():
        entries = generate_entries(combo, data, cache)
        is_stats = run_portfolio(entries, data, combo.rule, start_ms, split_ms)
        rows.append((combo, is_stats))
        print(f"IS  [{combo.framework}] {combo.name:34s} {combo.label:32s} {is_stats.summary()}")

    print("\n" + "=" * 100)
    print("IN-SAMPLE PARAMETER DISCOVERY (best profit factor per framework, min "
          f"{MIN_IS_TRADES} trades)")
    print("-" * 100)
    picks = []
    for framework in (1, 2, 3, 4):
        group = [(c, s) for c, s in rows if c.framework == framework]
        valid = [(c, s) for c, s in group if s.count >= MIN_IS_TRADES]
        pool = valid or group
        best_combo, best_stats = max(pool, key=lambda item: (item[1].profit_factor,
                                                             item[1].net_return))
        low_sample = not valid
        print(f"[{framework}] {best_combo.name:34s} {best_combo.label:32s} "
              f"{best_stats.summary()}{'  (LOW SAMPLE)' if low_sample else ''}")
        picks.append((best_combo, best_stats, low_sample))

    print("\n" + "=" * 100)
    print("OUT-OF-SAMPLE VALIDATION (parameters frozen from the in-sample half)")
    print("-" * 100)
    results = []
    for combo, is_stats, low_sample in picks:
        entries = generate_entries(combo, data, cache)
        oos_stats = run_portfolio(entries, data, combo.rule, split_ms, end_ms)
        passed = (not low_sample and is_stats.profit_factor > 1.25
                  and oos_stats.profit_factor > 1.25 and oos_stats.net_return > 0
                  and oos_stats.count > 0)
        results.append({"combo": combo, "is": is_stats, "oos": oos_stats,
                        "passed": passed, "low_sample": low_sample})
        print(f"[{combo.framework}] {combo.name:34s} {combo.label:32s}\n"
              f"    IS : {is_stats.summary()}\n"
              f"    OOS: {oos_stats.summary()}  -> {'PASS' if passed else 'FAIL'}")

    print("\n" + "=" * 100)
    print("FINAL COMPARISON — In-Sample vs Out-of-Sample (recent 185d)")
    print("-" * 100)
    header = (f"{'#':>1}  {'Framework':34s} {'Chosen parameters':32s} | "
              f"{'IS tr':>5s} {'IS WR':>6s} {'IS PF':>6s} {'IS DD':>6s} {'IS net':>7s} | "
              f"{'OOS tr':>6s} {'OOS WR':>6s} {'OOS PF':>6s} {'OOS DD':>6s} {'OOS net':>7s} | Pass")
    print(header)
    print("-" * len(header))
    for result in results:
        combo, is_stats, oos_stats = result["combo"], result["is"], result["oos"]
        def pf(stats):
            return "inf" if math.isinf(stats.profit_factor) else f"{stats.profit_factor:.2f}"
        print(f"{combo.framework:>1}  {combo.name:34s} {combo.label:32s} | "
              f"{is_stats.count:5d} {is_stats.win_rate:6.1%} {pf(is_stats):>6s} "
              f"{is_stats.max_drawdown:6.1%} {is_stats.net_return:+7.1%} | "
              f"{oos_stats.count:6d} {oos_stats.win_rate:6.1%} {pf(oos_stats):>6s} "
              f"{oos_stats.max_drawdown:6.1%} {oos_stats.net_return:+7.1%} | "
              f"{'YES' if result['passed'] else 'no'}")

    winners = [r for r in results if r["passed"]]
    print("\n" + "=" * 100)
    if winners:
        winner = max(winners, key=lambda r: (r["oos"].profit_factor, r["oos"].net_return))
        combo = winner["combo"]
        print(f"WINNER: [{combo.framework}] {combo.name} — {combo.label}")
        print(f"  IS : {winner['is'].summary()}")
        print(f"  OOS: {winner['oos'].summary()}")
        payload = {"framework": combo.framework, "name": combo.name,
                   "params": combo.params, "rule": combo.rule.__dict__,
                   "is": {k: v for k, v in winner["is"].__dict__.items() if k != "trades"},
                   "oos": {k: v for k, v in winner["oos"].__dict__.items() if k != "trades"}}
        CACHE_DIR.mkdir(exist_ok=True)
        (CACHE_DIR / "winner.json").write_text(json.dumps(payload, indent=2) + "\n")
        winner["oos"].trades and pd.DataFrame([t.__dict__ for t in winner["oos"].trades]).to_csv(
            CACHE_DIR / "winner_oos_trades.csv", index=False)
    else:
        print("NO STRATEGY PASSED the out-of-sample gate (PF > 1.25 and positive net return).")
        print("Do not deploy any of these frameworks with real money.")
    print("=" * 100)
    return 0 if winners else 1


if __name__ == "__main__":
    raise SystemExit(main())
