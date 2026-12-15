"""Discord webhook messages."""
import time

import requests

import config

GREEN, RED, ORANGE, BLUE = 0x2ECC71, 0xE74C3C, 0xE67E22, 0x3498DB


def fmt_price(price: float) -> str:
    """Adaptive precision so ADA/SUI alerts are not rounded to useless 2 decimals."""
    if price >= 1_000:
        return f"{price:,.2f}"
    if price >= 1:
        return f"{price:,.4f}"
    return f"{price:,.6f}"


def send(title: str, description: str = "", color: int = BLUE, fields=None, everyone: bool = False) -> bool:
    if not config.DISCORD_WEBHOOK_URL:
        print(f"[no webhook configured] {title}\n{description}")
        return False
    embed = {"title": title[:256], "description": description[:4000], "color": color,
             "fields": [{"name": n[:256], "value": str(v)[:1024], "inline": i} for n, v, i in (fields or [])][:25],
             "footer": {"text": "Signal only, not financial advice. You place every order."}}
    payload = {
        "content": f"@everyone {title}" if everyone else "",
        "embeds": [embed],
        # headlines are untrusted text: only our own @everyone may ping
        "allowed_mentions": {"parse": ["everyone"] if everyone else []},
    }
    for attempt in range(3):
        try:
            r = requests.post(config.DISCORD_WEBHOOK_URL, json=payload, timeout=config.HTTP_TIMEOUT)
            if r.status_code == 429:
                time.sleep(min(float(r.json().get("retry_after", 1)), 5))
                continue
            r.raise_for_status()
            return True
        except Exception as exc:  # never print the webhook URL
            print(f"Discord send failed (attempt {attempt + 1}): {type(exc).__name__}")
            time.sleep(1)
    return False


def headline_lines(cats, limit: int = 4) -> str:
    return "\n".join(
        f"• **{c.severity}** {c.category}: [{c.headline.title[:150].replace('[', '(').replace(']', ')')}]"
        f"({c.headline.link}) ({c.headline.source})" for c in cats[:limit]
    )


def buy_alert(sig, plan, fng) -> bool:
    coin = sig.symbol.split("/")[0]
    chase = sig.entry + 0.25 * (sig.entry - sig.stop)
    stop_limit = sig.stop * 0.998
    fields = [
        ("Entry (approx.)", fmt_price(sig.entry), True),
        ("Stop-Loss (2x 4H ATR)", f"{fmt_price(sig.stop)} ({sig.stop / sig.entry - 1:+.2%})", True),
        ("Take Profit (2R)", f"{fmt_price(sig.tp1)} ({sig.tp1 / sig.entry - 1:+.2%})", True),
        ("R:R", f"1:{plan.rr_gross:.2f} gross, 1:{plan.rr_net:.2f} after fees", True),
        ("Buy", f"**{plan.quantity:.8g} {coin}** (~{plan.cost:.2f} USDT)", True),
        ("Sell quantity", f"{plan.sell_quantity:.8g} {coin}", True),
        ("Est. fees (round trip)", f"{plan.fees_tp1:.3f} USDT", True),
        ("Net P&L", f"Stop {plan.pnl_stop:+.2f} · Target {plan.pnl_tp1:+.2f} USDT", False),
        ("Place this OCO sell right after buying",
         f"Qty `{plan.sell_quantity:.8g}` · Limit (2R) `{fmt_price(sig.tp1)}` · "
         f"Stop trigger `{fmt_price(sig.stop)}` · Stop limit `{fmt_price(stop_limit)}`", False),
        ("Why", f"{sig.setup}\n{sig.trigger}\n" + "\n".join(sig.notes), False),
        ("Levels", " · ".join(f"{k} {fmt_price(v)}" for k, v in sig.levels.items()), False),
        ("7-day momentum score", f"{sig.score:+.2%}", True),
        ("Hold", "Until stop-loss or the 2R target is hit (no time cap)", True),
        ("Fear & Greed", f"{fng[0]} ({fng[1]})" if fng else "unavailable", True),
    ]
    desc = (f"Bias: **{sig.bias}**. Skip it if price has already moved above "
            f"{fmt_price(chase)}.\nThen log it: Actions → Manage Trade → ENTER_TRADE.")
    return send(f"🟢 SPOT BUY — {sig.symbol}", desc, GREEN, fields)
