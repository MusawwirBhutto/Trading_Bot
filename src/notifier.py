"""Discord webhook messages."""
import time

import requests

import config

GREEN, RED, ORANGE, BLUE = 0x2ECC71, 0xE74C3C, 0xE67E22, 0x3498DB
BASE = {"BTC/USDT": "BTC", "ETH/USDT": "ETH"}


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
    coin = BASE[sig.symbol]
    stop_limit = sig.stop * 0.998
    fields = [
        ("Entry (approx.)", f"{sig.entry:,.2f}", True),
        ("Stop-Loss", f"{sig.stop:,.2f} ({sig.stop / sig.entry - 1:+.2%})", True),
        ("Max hold", f"{config.MAX_HOLD_HOURS}h", True),
        ("TP1", f"{sig.tp1:,.2f} ({sig.tp1 / sig.entry - 1:+.2%})", True),
        ("TP2", f"{sig.tp2:,.2f} ({sig.tp2 / sig.entry - 1:+.2%})", True),
        ("R:R to TP1", f"1:{plan.rr_gross:.2f} gross, 1:{plan.rr_net:.2f} after fees", True),
        ("Buy", f"**{plan.quantity:.5f} {coin}** (~{plan.cost:.2f} USDT)", True),
        ("Sell quantity", f"{plan.sell_quantity:.5f} {coin}", True),
        ("Est. fees (round trip)", f"{plan.fees_tp1:.3f} USDT", True),
        ("Net P&L", f"Stop {plan.pnl_stop:+.2f} · TP1 {plan.pnl_tp1:+.2f} · TP2 {plan.pnl_tp2:+.2f} USDT", False),
        ("Place this OCO sell right after buying",
         f"Qty `{plan.sell_quantity:.5f}` · Limit (TP1) `{sig.tp1:.2f}` · Stop trigger `{sig.stop:.2f}` · "
         f"Stop limit `{stop_limit:.2f}`", False),
        ("Why", f"{sig.setup}\n{sig.trigger}\n" + "\n".join(sig.notes), False),
        ("Levels", " · ".join(f"{k} {v:,.0f}" for k, v in sig.levels.items()), False),
        ("Fear & Greed", f"{fng[0]} ({fng[1]})" if fng else "unavailable", True),
    ]
    desc = (f"Bias: **{sig.bias}**. Skip it if price has already moved above "
            f"{sig.entry + 0.25 * (sig.entry - sig.stop):,.2f}.\nThen log it: Actions → Manage Trade → ENTER_TRADE.")
    return send(f"🟢 SPOT BUY — {sig.symbol}", desc, GREEN, fields)
