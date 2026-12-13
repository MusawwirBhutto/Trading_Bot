"""Sentiment analyst: Fear & Greed plus keyword classification of crypto headlines.

Keyword matching is deliberately simple. It will miss some events and flag some noise.
"""
import calendar
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import requests

import config


@dataclass
class Headline:
    title: str
    link: str
    source: str
    published: float  # unix seconds


@dataclass
class Catalyst:
    severity: str  # "HIGH" or "MEDIUM"
    category: str
    headline: Headline


def _rx(pattern: str):
    return re.compile(pattern, re.IGNORECASE)


NAMED_EXCHANGE = _rx(r"\b(binance|coinbase|kraken|okx|bybit|kucoin|bitfinex|gemini|upbit|bitget|htx|crypto\.com)\b")
ANY_EXCHANGE = _rx(r"\bexchange\b")
MAJOR_STABLE = _rx(r"\b(usdt|tether|usdc|circle)\b")
HACK = _rx(r"\b(hack(ed|s)?|exploit(ed|s)?|breach(ed)?|stolen|drain(ed|s)?)\b")
BIG_AMOUNT = _rx(r"\$\s?\d+(\.\d+)?\s?(billion|bn\b|b\b)|\$\s?([5-9]\d|\d{3})(\.\d+)?\s?(million|m\b)")
FREEZE = _rx(r"\b(halts?|halted|suspends?|suspended|pauses?|paused|freezes?|froze)\b.*\bwithdrawals?\b|\binsolven|\bfiles? for bankruptcy")
DEPEG = _rx(r"\bde-?peg(s|ged|ging)?\b|\b(loses?|lost|breaks?|broke)\b.{0,20}\bpeg\b")
AGENCY = _rx(r"\b(sec|cftc|doj|justice department|regulators?|treasury|ofac|government)\b")
ACTION = _rx(r"\b(sues?|sued|lawsuit|charges?|charged|indicts?|indicted|enforcement|crackdown|seizes?|seized|raids?|raided|sanctions)\b")
BAN = _rx(r"\b(bans?|banned|outlaws?)\b.*\b(crypto|bitcoin|cryptocurrenc)")
MACRO = _rx(r"\b(cpi|inflation|fomc|fed|federal reserve|powell)\b")
SHOCK = _rx(r"\bhotter[- ]than\b|\bsurprise\b|\bshock\b|\brate hike\b|\b(raises?|hikes?) (interest )?rates\b")
HAWKISH = _rx(r"\bhawkish\b|\b(spikes?|surges?|jumps?|accelerates?)\b|\babove (expectations|forecasts?)\b")
# Good news or retrospectives that reuse scary words
NOT_AN_EVENT = _rx(
    r"\b(dismiss(es|ed)?|drop(s|ped)? (the |its )?(case|lawsuit|charges|probe)|ends? (the |its )?(probe|investigation)|"
    r"recover(s|ed|y)|sentenced|anniversary|years? ago|how to|explained|no rate hike|rules out)\b"
)
SPECULATIVE = _rx(r"\b(could|may|might|rumou?rs?|warns?|fears?|expected to)\b")


def classify(h: Headline) -> Catalyst | None:
    t = h.title
    if NOT_AN_EVENT.search(t) or t.rstrip().endswith("?"):
        return None
    named = bool(NAMED_EXCHANGE.search(t))
    hit = None
    if HACK.search(t):
        if named:
            hit = ("HIGH", "exchange hack")
        elif ANY_EXCHANGE.search(t) or BIG_AMOUNT.search(t):
            hit = ("MEDIUM", "hack/exploit")
    if FREEZE.search(t):
        hit = ("HIGH" if named else "MEDIUM", "withdrawal freeze/insolvency")
    if DEPEG.search(t):
        hit = ("HIGH" if MAJOR_STABLE.search(t) else "MEDIUM", "stablecoin depeg")
    if BAN.search(t):
        hit = ("HIGH", "crypto ban")
    elif AGENCY.search(t) and ACTION.search(t):
        hit = hit or ("HIGH" if named or MAJOR_STABLE.search(t) else "MEDIUM", "regulatory enforcement")
    if MACRO.search(t):
        if SHOCK.search(t):
            hit = hit or ("HIGH", "CPI/FOMC shock")
        elif HAWKISH.search(t):
            hit = hit or ("MEDIUM", "hawkish macro")
    if not hit:
        return None
    severity, category = hit
    if severity == "HIGH" and SPECULATIVE.search(t):
        severity = "MEDIUM"
    return Catalyst(severity, category, h)


def _get(url: str, **params):
    r = requests.get(url, params=params or None, timeout=config.HTTP_TIMEOUT,
                     headers={"User-Agent": "Mozilla/5.0 (swingbot news reader)"})
    r.raise_for_status()
    return r


def _rss(source: str, url: str) -> list[Headline]:
    import feedparser

    feed = feedparser.parse(_get(url).content)
    out = []
    for e in feed.entries:
        stamp = e.get("published_parsed") or e.get("updated_parsed")
        if stamp:
            out.append(Headline(e.get("title", ""), e.get("link", ""), source, calendar.timegm(stamp)))
    if not out:
        raise ValueError("no dated entries")
    return out


def _cryptopanic() -> list[Headline]:
    from datetime import datetime

    data = _get(config.CRYPTOPANIC_URL, auth_token=config.CRYPTOPANIC_TOKEN, public="true").json()
    out = []
    for p in data.get("results", []):
        ts = datetime.fromisoformat(p["published_at"].replace("Z", "+00:00")).timestamp()
        out.append(Headline(p.get("title", ""), p.get("url") or p.get("original_url", ""), "CryptoPanic", ts))
    return out


def fetch_news() -> tuple[list[Headline], int]:
    """Return (headlines, number of sources that answered)."""
    jobs = {name: (lambda n=name, u=url: _rss(n, u)) for name, url in config.RSS_FEEDS.items()}
    if config.CRYPTOPANIC_TOKEN:
        jobs["CryptoPanic"] = _cryptopanic
    headlines, ok = [], 0
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        for name, future in futures.items():
            try:
                headlines += future.result()
                ok += 1
            except Exception as exc:  # message may contain a token, so print the type only
                print(f"news source {name} failed: {type(exc).__name__}")
    return headlines, ok


def catalysts(headlines: list[Headline], now: float | None = None, hours: float | None = None) -> list[Catalyst]:
    now = now or time.time()
    cutoff = now - (hours or config.NEWS_LOOKBACK_HOURS) * 3600
    found = [classify(h) for h in headlines if cutoff <= h.published <= now + 600]
    return sorted((c for c in found if c), key=lambda c: (c.severity != "HIGH", -c.headline.published))


def fear_greed() -> tuple[int, str] | None:
    try:
        d = _get(config.FNG_URL).json()["data"][0]
        return int(d["value"]), d["value_classification"]
    except Exception as exc:
        print(f"Fear & Greed unavailable: {type(exc).__name__}")
        return None
