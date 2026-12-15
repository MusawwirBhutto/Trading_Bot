"""All tunable settings. Secrets come from environment variables only."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "state.json"

# Watchlist: halal, high-liquidity Spot pairs with real utility. Long only, no leverage.
SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "LINK/USDT",
           "AVAX/USDT", "ADA/USDT", "NEAR/USDT", "SUI/USDT"]

# Account and market
ACCOUNT_BALANCE_USDT = 20.0
POSITION_USDT = 18.0            # clamped to [MIN_POSITION_USDT, MAX_POSITION_USDT]
MIN_POSITION_USDT = 15.0
MAX_POSITION_USDT = 20.0

# Binance Spot filters (re-checked against exchangeInfo when a signal fires).
# min_notional is never allowed below 5 USDT.
FILTERS = {
    "BTC/USDT": {"step": 0.00001, "min_notional": 5.0, "tick": 0.01},
    "ETH/USDT": {"step": 0.0001, "min_notional": 5.0, "tick": 0.01},
    "SOL/USDT": {"step": 0.001, "min_notional": 5.0, "tick": 0.01},
    "LINK/USDT": {"step": 0.01, "min_notional": 5.0, "tick": 0.001},
    "AVAX/USDT": {"step": 0.01, "min_notional": 5.0, "tick": 0.001},
    "ADA/USDT": {"step": 0.1, "min_notional": 5.0, "tick": 0.0001},
    "NEAR/USDT": {"step": 0.1, "min_notional": 5.0, "tick": 0.001},
    "SUI/USDT": {"step": 0.1, "min_notional": 5.0, "tick": 0.0001},
}
FEE_RATE = 0.001                # 0.1% per side -> 0.20% round trip
PAY_FEES_WITH_BNB = False       # False: the buy fee is deducted from the coin you receive

# Public market data. data-api.binance.vision works from GitHub's US-based runners;
# api.binance.com usually answers HTTP 451 there.
API_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]
LOOKBACK = {"1h": 300, "4h": 300}

# Winning walk-forward framework:
# 4H uptrend + dip under the 48-bar rolling VWAP, reclaimed by a 1H close above the
# prior confirmed 1H swing high (market-structure shift). Stop 2.0x 4H ATR(14), 2R target.
VWAP_PERIOD = 48                # 4H rolling VWAP (8 days)
VWAP_DIP_LOOKBACK = 12          # a 4H close below VWAP within the last 12 4H bars
TREND_FAST = 20                 # 4H EMA20 > EMA50 defines the uptrend
TREND_SLOW = 50
SWING_K = 2                     # bars on each side that confirm a 1H pivot high
SWING_LOOKBACK_1H = 100         # search window for the prior 1H swing high
ATR_PERIOD = 14
STOP_ATR_MULT = 2.0             # initial stop: 2.0x ATR(14) on the last closed 4H bar
TP_R = 2.0                      # single fixed target at 2R (no time stop)
MINOR_MOMENTUM_DAYS = 7         # score = 7-day return when several signals fire at once

# Alerts / trade logging
BUY_COOLDOWN_HOURS = 1
SELL_REALERT_MINUTES = 60
SIGNAL_VALID_HOURS = 1          # how long ENTER_TRADE can adopt a signal's stop/targets

# News and sentiment
RSS_FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "CoinTelegraph": "https://cointelegraph.com/rss",
    "Decrypt": "https://decrypt.co/feed",
}
NEWS_LOOKBACK_HOURS = 4
FNG_URL = "https://api.alternative.me/fng/?limit=1"
FNG_BLOCK_ABOVE = 85            # no buys in extreme greed
CRYPTOPANIC_URL = os.getenv("CRYPTOPANIC_URL", "https://cryptopanic.com/api/developer/v2/posts/")
CRYPTOPANIC_TOKEN = os.getenv("CRYPTOPANIC_TOKEN", "")   # optional
HTTP_TIMEOUT = 6

DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL", "")
