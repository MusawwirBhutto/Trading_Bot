"""One scan: watch the open position, or look for a new spot buy.

A delivered BUY alert opens the position in state.json; a delivered exit alert closes it.
"""
import argparse
import hashlib
import sys
import time

import config
import notifier
import sentiment
import state as store
from data_fetcher import BinanceData
from indicators import atr, ema, pivots
from strategy import evaluate, net_pnl, size_position


def structure_breakdown(frames: dict, entry_ts: float) -> str | None:
    """4H close under the last confirmed swing low, confirmed by 1H below its EMA20."""
    h4, h1 = frames["4h"], frames["1h"]
    if h4["close_time"].iloc[-1] / 1000 <= entry_ts:
        return None
    lows = h4["low"].tolist()[-60:-1]
    found = pivots(lows, config.PIVOT_BARS, "low")
    if not found:
        return None
    level = lows[found[-1]]
    if h4["close"].iloc[-1] < level and h1["close"].iloc[-1] < ema(h1["close"], 20).iloc[-1]:
        return f"4H closed below swing low {level:,.2f} with 1H under EMA20"
    return None


def sell_reasons(st: dict, frames: dict, price: float, raw_1h, cats: list) -> tuple[list, list]:
    """Return (reasons, high-severity catalysts published around or after entry)."""
    entry_ts = store.ts(st["entry_time"])
    reasons = []
    stop = st.get("stop_loss")
    if stop:
        since = raw_1h[raw_1h["open_time"] / 1000 >= entry_ts]  # excludes pre-entry wicks
        low = min([price] + since["low"].tolist())
        if price <= stop:
            reasons.append(f"Price {price:,.2f} is at/below stop-loss {stop:,.2f}")
        elif low <= stop:
            reasons.append(f"Stop-loss {stop:,.2f} was touched (low {low:,.2f}), price now {price:,.2f}")
    broke = structure_breakdown(frames, entry_ts)
    if broke:
        reasons.append(broke)
    high = [c for c in cats if c.severity == "HIGH" and c.headline.published >= entry_ts - 3600]
    if high:
        reasons.append(f"High-severity news: {high[0].category}")
    return reasons, high


def open_position(st: dict, symbol: str, price: float, quantity: float, sig, now: float) -> None:
    """Assume the BUY alert was taken and start watching it."""
    clear_position(st)
    st.update(status="IN_POSITION", symbol=symbol, entry_price=round(price, 2), quantity=quantity,
              entry_time=store.iso(now), stop_loss=round(sig.stop, 2), tp1=round(sig.tp1, 2),
              tp2=round(sig.tp2, 2), auto_entry=True)


def clear_position(st: dict) -> None:
    for key in ("stop_loss", "tp1", "tp2", "auto_entry", "error_alert", "news_warning"):
        st.pop(key, None)
    st.update(status="FLAT", symbol=None, entry_price=None, quantity=None, entry_time=None,
              last_alert_hash=None)


def close_position(st: dict, reason: str, price: float, now: float) -> None:
    """Back to FLAT. Call only after the exit alert was delivered."""
    digest = hashlib.sha256(f"{st['entry_time']}|{reason}".encode()).hexdigest()[:16]
    st["last_exit"] = {"symbol": st["symbol"], "reason": reason, "price": round(price, 2),
                       "time": store.iso(now)}
    clear_position(st)
    st.update(last_alert_hash=digest, last_exit_time=store.iso(now))  # starts the buy cooldown
    print(f"Position closed ({reason}); state is FLAT")


def watch_position(st: dict, market, cats: list, now: float) -> None:
    symbol, entry, qty = st["symbol"], st["entry_price"], st["quantity"]
    frames, price, raw_1h = market.market_snapshot(symbol)

    if not st.get("stop_loss"):  # manual entry without a recent signal
        risk = config.ATR_STOP_MULT * float(atr(frames["4h"]).iloc[-1])
        risk = min(max(risk, entry * config.MIN_STOP_PCT), entry * config.MAX_STOP_PCT)
        st.update(stop_loss=round(entry - risk, 2), tp1=round(entry + config.TP1_R * risk, 2),
                  tp2=round(entry + config.TP2_R * risk, 2))
        notifier.send(f"🛡️ Watchdog armed — {symbol}",
                      f"Stop {st['stop_loss']:,.2f} · TP1 {st['tp1']:,.2f} · TP2 {st['tp2']:,.2f}\n"
                      "Set these as an OCO order on Binance now.", notifier.BLUE)

    pnl = net_pnl(qty, entry, price)
    pnl_text = f"{pnl:+.2f} USDT ({pnl / (qty * entry):+.2%}, after fees)"
    held = (now - store.ts(st["entry_time"])) / 3600
    base_fields = [("Price", f"{price:,.2f}", True), ("Entry", f"{entry:,.2f}", True),
                   ("Unrealized P&L", pnl_text, True), ("Held", f"{held:.1f}h", True)]
    closing = "The bot has reset to FLAT and will not alert on this trade again."

    # Order matters: danger first, then profit, then the time limit.
    reasons, high = sell_reasons(st, frames, price, raw_1h, cats)
    if reasons:
        fields = base_fields + [("Reasons", "\n".join(reasons), False)]
        if high:
            fields.append(("Headlines", notifier.headline_lines(high), False))
        sent = notifier.send(
            f"🚨 SELL NOW — Negative Catalyst / Breakdown on Active [{symbol}] Position",
            "Check Binance: cancel any open OCO, then sell. If the OCO already filled, "
            f"there is nothing to do.\n**{closing}**", notifier.RED, fields, everyone=True)
        if not sent:
            raise RuntimeError("SELL NOW alert could not be delivered")
        close_position(st, "; ".join(reasons), price, now)
        return

    since = raw_1h[raw_1h["open_time"] / 1000 >= store.ts(st["entry_time"])]
    best = max([price] + since["high"].tolist())
    if st.get("tp1") and best >= st["tp1"]:
        if not notifier.send(f"🎯 TP1 reached — {symbol}",
                             f"If your OCO has not filled, take profit now.\n**{closing}**",
                             notifier.GREEN, base_fields):
            raise RuntimeError("TP1 alert could not be delivered")
        close_position(st, "TP1", price, now)
    elif held >= config.MAX_HOLD_HOURS:
        if not notifier.send(f"⏰ {config.MAX_HOLD_HOURS}h limit — exit {symbol}",
                             f"Cancel the OCO and sell.\n**{closing}**", notifier.ORANGE, base_fields):
            raise RuntimeError("time-limit alert could not be delivered")
        close_position(st, "time limit", price, now)
    else:
        print(f"Holding {symbol} @ {entry:,.2f}, price {price:,.2f}, {pnl_text}")


def look_for_buy(st: dict, market, cats: list, sources_ok: int, fng, now: float) -> None:
    if now - store.ts(st.get("last_exit_time")) < config.BUY_COOLDOWN_HOURS * 3600:
        print("Cooling down after last exit")
        return
    last = st.get("last_signal") or {}
    if now - store.ts(last.get("time")) < config.BUY_COOLDOWN_HOURS * 3600:
        print("Recent BUY alert already sent")
        return

    symbols = [config.PRIMARY_SYMBOL] + ([config.SECONDARY_SYMBOL] if config.ENABLE_ETH else [])
    for symbol in symbols:
        frames, price, _ = market.market_snapshot(symbol)
        sig, reason = evaluate(symbol, frames)
        if not sig:
            print(f"{symbol}: no trade ({reason})")
            continue
        if sources_ok == 0:
            print(f"{symbol}: signal blocked, no news source reachable")
            continue
        if cats:
            print(f"{symbol}: signal blocked by news: {cats[0].category}: {cats[0].headline.title}")
            continue
        if fng and fng[0] > config.FNG_BLOCK_ABOVE:
            print(f"{symbol}: signal blocked, Fear & Greed {fng[0]}")
            continue
        # price may have moved since the 1h close that produced the signal
        if price <= sig.stop or price > sig.entry + 0.25 * (sig.entry - sig.stop):
            print(f"{symbol}: price {price:,.2f} moved too far from signal {sig.entry:,.2f}")
            continue
        plan, why = size_position(sig, market.filters(symbol))
        if not plan:
            print(f"{symbol}: cannot size trade ({why})")
            continue
        if not notifier.buy_alert(sig, plan, fng):
            raise RuntimeError("BUY alert could not be delivered")
        st["last_signal"] = {"symbol": symbol, "time": store.iso(now), "entry": round(sig.entry, 2),
                             "stop": round(sig.stop, 2), "tp1": round(sig.tp1, 2), "tp2": round(sig.tp2, 2)}
        open_position(st, symbol, price, plan.quantity, sig, now)
        return


def run(market=None, now: float | None = None) -> int:
    now = now or time.time()
    market = market or BinanceData()
    st = store.load()
    before = dict(st)
    code = 0
    try:
        headlines, sources_ok = sentiment.fetch_news()
        cats = sentiment.catalysts(headlines, now)
        if st["status"] == "IN_POSITION":
            watch_position(st, market, cats, now)
            if st["status"] == "IN_POSITION" and not sources_ok and now - store.ts(st.get("news_warning")) >= 6 * 3600:
                if notifier.send("⚠️ News feeds unreachable",
                                 "Price stops are still checked, but news is not.", notifier.ORANGE):
                    st["news_warning"] = store.iso(now)
        else:
            look_for_buy(st, market, cats, sources_ok, sentiment.fear_greed(), now)
        st.pop("error_alert", None)  # this scan succeeded
    except Exception as exc:
        code = 1
        print(f"ERROR: {type(exc).__name__}: {exc}")
        if st["status"] == "IN_POSITION" and now - store.ts(st.get("error_alert")) >= 3600:
            if notifier.send("⚠️ Watchdog is blind — check your position manually",
                             f"A scan failed: {type(exc).__name__}: {str(exc)[:300]}",
                             notifier.ORANGE, everyone=True):
                st["error_alert"] = store.iso(now)
    # one commit a day keeps the repo active so GitHub does not disable the schedule
    st["heartbeat"] = store.iso(now)[:10]
    if st != before:
        store.save(st)
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-alert", action="store_true", help="send a test message and exit")
    args = parser.parse_args()
    if args.test_alert:
        sys.exit(0 if notifier.send("✅ Swing bot test", "Discord webhook works.") else 1)
    sys.exit(run())
