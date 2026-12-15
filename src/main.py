"""One scan: watch the open position, or rank new setups across the 8-pair watchlist.

A delivered BUY alert opens the position in state.json; a delivered exit alert closes it.
The live rules are the walk-forward winner: 4H VWAP reclaim + 1H structure shift.
"""
import argparse
import hashlib
import math
import sys
import time

import config
import notifier
import sentiment
import state as store
from data_fetcher import BinanceData
from indicators import atr
from strategy import evaluate, net_pnl, reanchor, round_price, size_position


def sell_reasons(st: dict, frames: dict, price: float, raw_1h, cats: list) -> tuple[list, list]:
    """Return (reasons, high-severity catalysts published around or after entry)."""
    entry_ts = store.ts(st["entry_time"])
    reasons = []
    stop = st.get("stop_loss")
    if stop:
        since = raw_1h[raw_1h["open_time"] / 1000 >= entry_ts]  # excludes pre-entry wicks
        low = min([price] + since["low"].tolist())
        if price <= stop:
            reasons.append(f"Price {notifier.fmt_price(price)} is at/below stop-loss "
                           f"{notifier.fmt_price(stop)}")
        elif low <= stop:
            reasons.append(f"Stop-loss {notifier.fmt_price(stop)} was touched "
                           f"(low {notifier.fmt_price(low)}), price now "
                           f"{notifier.fmt_price(price)}")
    high = [c for c in cats if c.severity == "HIGH" and c.headline.published >= entry_ts - 3600]
    if high:
        reasons.append(f"High-severity news: {high[0].category}")
    return reasons, high


def open_position(st: dict, symbol: str, price: float, quantity: float, sig, now: float,
                  filters: dict) -> None:
    """Assume the BUY alert was taken and start watching it."""
    clear_position(st)
    tick = filters["tick"]
    st.update(status="IN_POSITION", symbol=symbol,
              entry_price=round_price(price, tick), quantity=quantity,
              entry_time=store.iso(now),
              stop_loss=round_price(sig.stop, tick),
              tp1=round_price(sig.tp1, tick),
              tp2=round_price(sig.tp2, tick),
              auto_entry=True)


def clear_position(st: dict) -> None:
    for key in ("stop_loss", "tp1", "tp2", "auto_entry", "error_alert", "news_warning"):
        st.pop(key, None)
    st.update(status="FLAT", symbol=None, entry_price=None, quantity=None, entry_time=None,
              last_alert_hash=None)


def close_position(st: dict, reason: str, price: float, now: float) -> None:
    """Back to FLAT. Call only after the exit alert was delivered."""
    digest = hashlib.sha256(f"{st['entry_time']}|{reason}".encode()).hexdigest()[:16]
    st["last_exit"] = {"symbol": st["symbol"], "reason": reason,
                       "price": round(price, 6), "time": store.iso(now)}
    clear_position(st)
    st.update(last_alert_hash=digest, last_exit_time=store.iso(now))  # starts the buy cooldown
    print(f"Position closed ({reason}); state is FLAT")


def watch_position(st: dict, market, cats: list, now: float) -> None:
    symbol, entry, qty = st["symbol"], st["entry_price"], st["quantity"]
    frames, price, raw_1h = market.market_snapshot(symbol)
    filters = market.filters(symbol)

    if not st.get("stop_loss"):  # manual entry without a recent signal
        atr4 = float(atr(frames["4h"], config.ATR_PERIOD).iloc[-1])
        if not math.isfinite(atr4) or atr4 <= 0:
            atr4 = entry * 0.02 / config.STOP_ATR_MULT
        risk = max(config.STOP_ATR_MULT * atr4, entry * 0.01)
        st.update(stop_loss=round_price(entry - risk, filters["tick"]),
                  tp1=round_price(entry + config.TP_R * risk, filters["tick"]),
                  tp2=round_price(entry + config.TP_R * risk, filters["tick"]))
        notifier.send(f"🛡️ Watchdog armed — {symbol}",
                      f"Stop {notifier.fmt_price(st['stop_loss'])} · "
                      f"Target {notifier.fmt_price(st['tp1'])}\n"
                      "Set these as an OCO order on Binance now.", notifier.BLUE)

    pnl = net_pnl(qty, entry, price)
    pnl_text = f"{pnl:+.2f} USDT ({pnl / (qty * entry):+.2%}, after fees)"
    held = (now - store.ts(st["entry_time"])) / 3600
    base_fields = [("Price", notifier.fmt_price(price), True),
                   ("Entry", notifier.fmt_price(entry), True),
                   ("Unrealized P&L", pnl_text, True), ("Held", f"{held:.1f}h", True)]
    closing = "The bot has reset to FLAT and will not alert on this trade again."

    # Stop first, then the 2R target. There is no time-based exit in the validated rules.
    reasons, high = sell_reasons(st, frames, price, raw_1h, cats)
    if reasons:
        fields = base_fields + [("Reasons", "\n".join(reasons), False)]
        if high:
            fields.append(("Headlines", notifier.headline_lines(high), False))
        sent = notifier.send(
            f"🚨 SELL NOW — Stop / Negative Catalyst on Active [{symbol}] Position",
            "Check Binance: cancel any open OCO, then sell. If the OCO already filled, "
            f"there is nothing to do.\n**{closing}**", notifier.RED, fields, everyone=True)
        if not sent:
            raise RuntimeError("SELL NOW alert could not be delivered")
        close_position(st, "; ".join(reasons), price, now)
        return

    since = raw_1h[raw_1h["open_time"] / 1000 >= store.ts(st["entry_time"])]
    best = max([price] + since["high"].tolist())
    if st.get("tp1") and best >= st["tp1"]:
        if not notifier.send(f"🎯 2R target reached — {symbol}",
                             f"If your OCO has not filled, take profit now.\n**{closing}**",
                             notifier.GREEN, base_fields):
            raise RuntimeError("Target alert could not be delivered")
        close_position(st, "2R target", price, now)
    else:
        print(f"Holding {symbol} @ {notifier.fmt_price(entry)}, "
              f"price {notifier.fmt_price(price)}, {pnl_text}")


def _snapshot(market, symbol: str):
    try:
        return market.market_snapshot(symbol)
    except Exception as exc:
        print(f"{symbol}: data unavailable ({type(exc).__name__}: {str(exc)[:120]})")
        return None


def look_for_buy(st: dict, market, cats: list, sources_ok: int, fng, now: float) -> None:
    if now - store.ts(st.get("last_exit_time")) < config.BUY_COOLDOWN_HOURS * 3600:
        print("Cooling down after last exit")
        return
    last = st.get("last_signal") or {}
    if now - store.ts(last.get("time")) < config.BUY_COOLDOWN_HOURS * 3600:
        print("Recent BUY alert already sent")
        return

    candidates = []
    for symbol in config.SYMBOLS:
        snapshot = _snapshot(market, symbol)
        if snapshot is None:
            continue
        frames, price, _ = snapshot
        sig, reason = evaluate(symbol, frames)
        if sig:
            candidates.append((sig, price))
        else:
            print(f"{symbol}: no trade ({reason})")
    if not candidates:
        print("No setup on the 8-pair watchlist")
        return
    if sources_ok == 0:
        print("Signal blocked: no news source reachable")
        return
    if cats:
        print(f"Signal blocked by news: {cats[0].category}: {cats[0].headline.title}")
        return
    if fng and fng[0] > config.FNG_BLOCK_ABOVE:
        print(f"Signal blocked, Fear & Greed {fng[0]}")
        return

    candidates.sort(key=lambda item: item[0].score, reverse=True)
    for sig, price in candidates:
        if price <= sig.stop:
            print(f"{sig.symbol}: price {notifier.fmt_price(price)} is below the signal stop")
            continue
        if price > sig.entry + 0.25 * (sig.entry - sig.stop):
            print(f"{sig.symbol}: price {notifier.fmt_price(price)} moved too far above "
                  f"signal {notifier.fmt_price(sig.entry)}")
            continue
        try:
            filters = market.filters(sig.symbol)
        except Exception as exc:
            print(f"{sig.symbol}: filters unavailable ({type(exc).__name__})")
            continue
        reanchor(sig, price)  # risk is measured from the actual alert price
        plan, why = size_position(sig, filters)
        if not plan:
            print(f"{sig.symbol}: cannot size trade ({why})")
            continue
        if not notifier.buy_alert(sig, plan, fng):
            raise RuntimeError("BUY alert could not be delivered")
        st["last_signal"] = {"symbol": sig.symbol, "time": store.iso(now),
                             "entry": round_price(sig.entry, filters["tick"]),
                             "stop": round_price(sig.stop, filters["tick"]),
                             "tp1": round_price(sig.tp1, filters["tick"]),
                             "tp2": round_price(sig.tp2, filters["tick"])}
        open_position(st, sig.symbol, price, plan.quantity, sig, now, filters)
        return
    print("Signals found but none could be traded after price/filter checks")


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
