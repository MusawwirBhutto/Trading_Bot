"""Record a manual Binance fill (run by manage_trade.yml). Inputs come from env vars."""
import os
import sys
import time

import config
import notifier
import state as store
from strategy import net_pnl, sellable_quantity


class TradeError(ValueError):
    pass


def number(text: str, name: str) -> float:
    try:
        value = float(str(text).strip().replace(",", ""))
    except ValueError:
        raise TradeError(f"{name} must be a number, got {text!r}") from None
    if not 0 < value < float("inf"):
        raise TradeError(f"{name} must be positive")
    return value


def apply(st: dict, action: str, symbol: str, price: float, usdt: float | None,
          now: float, market_price: float | None = None) -> str:
    if symbol not in config.FILTERS:
        raise TradeError(f"unsupported symbol {symbol}")
    if market_price and abs(price / market_price - 1) > 0.20:
        raise TradeError(f"price {price:,.2f} is over 20% from market {market_price:,.2f}; typo?")

    if action == "ENTER_TRADE":
        if st["status"] == "IN_POSITION":
            raise TradeError(f"already in a {st['symbol']} position; log EXIT_TRADE first")
        if usdt is None:
            raise TradeError("usdt_amount is required for ENTER_TRADE")
        filters = config.FILTERS[symbol]
        quantity = round(int(usdt / price / filters["step"] + 1e-6) * filters["step"], 8)
        if quantity * price < filters["min_notional"]:
            raise TradeError(f"order is below the {filters['min_notional']} USDT minimum")
        sig = st.get("last_signal") or {}
        fresh = (sig.get("symbol") == symbol and now - store.ts(sig.get("time")) <= config.SIGNAL_VALID_HOURS * 3600
                 and sig.get("stop", price) < price < sig.get("tp1", price))
        for key in ("tp1_alerted", "time_alert", "last_alert_time", "error_alert", "news_warning"):
            st.pop(key, None)
        st.update(status="IN_POSITION", symbol=symbol, entry_price=price, quantity=quantity,
                  entry_time=store.iso(now), last_alert_hash=None,
                  stop_loss=sig["stop"] if fresh else None, tp1=sig["tp1"] if fresh else None,
                  tp2=sig["tp2"] if fresh else None)
        sellable = sellable_quantity(quantity, filters["step"])
        levels = (f"Stop {st['stop_loss']:,.2f} · TP1 {st['tp1']:,.2f} · TP2 {st['tp2']:,.2f}" if fresh
                  else "No recent signal: the next scan sets an ATR-based stop and targets.")
        return (f"Logged BUY {quantity:.5f} {symbol.split('/')[0]} @ {price:,.2f}. "
                f"Sellable about {sellable:.5f}.\n{levels}")

    if action == "EXIT_TRADE":
        if st["status"] != "IN_POSITION":
            raise TradeError("there is no open position")
        if st["symbol"] != symbol:
            raise TradeError(f"open position is {st['symbol']}, not {symbol}")
        pnl = net_pnl(st["quantity"], st["entry_price"], price)
        message = (f"Logged SELL {symbol} @ {price:,.2f}. Estimated net P&L {pnl:+.2f} USDT "
                   f"({pnl / (st['quantity'] * st['entry_price']):+.2%}).")
        for key in ("stop_loss", "tp1", "tp2", "tp1_alerted", "time_alert", "last_alert_time",
                    "error_alert", "news_warning", "last_signal"):
            st.pop(key, None)
        st.update(status="FLAT", symbol=None, entry_price=None, quantity=None, entry_time=None,
                  last_alert_hash=None, last_exit_time=store.iso(now))
        return message

    raise TradeError(f"unknown action {action}")


def main() -> int:
    try:
        action, symbol = os.environ["ACTION"], os.environ["SYMBOL"]
        price = number(os.environ["PRICE"], "price")
        usdt_text = os.getenv("USDT_AMOUNT", "").strip()
        usdt = number(usdt_text, "usdt_amount") if usdt_text and action == "ENTER_TRADE" else None
        market_price = None
        try:
            from data_fetcher import BinanceData
            market_price = float(BinanceData().klines(symbol, "1h", 1)["close"].iloc[-1])
        except Exception as exc:
            print(f"price sanity check skipped: {type(exc).__name__}")
        st = store.load()
        message = apply(st, action, symbol, price, usdt, time.time(), market_price)
        store.save(st)
    except TradeError as exc:
        print(f"::error::{exc}")
        notifier.send("❌ Trade not logged", str(exc), notifier.ORANGE)
        return 1
    print(message)
    notifier.send(f"📒 {action}", message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
