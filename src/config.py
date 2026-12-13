"""All tunable settings. Secrets come from environment variables only."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "state.json"

# Account and market
ACCOUNT_BALANCE_USDT = 20.0
POSITION_USDT = 18.0            # clamped to [MIN_POSITION_USDT, MAX_POSITION_USDT]
MIN_POSITION_USDT = 15.0
MAX_POSITION_USDT = 20.0
ENABLE_ETH = False
PRIMARY_SYMBOL = "BTC/USDT"
SECONDARY_SYMBOL = "ETH/USDT"

# Binance Spot filters (re-checked against exchangeInfo when a signal fires)
FILTERS = {
    "BTC/USDT": {"step": 0.00001, "min_notional": 5.0, "tick": 0.01},
    "ETH/USDT": {"step": 0.0001, "min_notional": 5.0, "tick": 0.01},
}
FEE_RATE = 0.001                # 0.1% per side
PAY_FEES_WITH_BNB = False       # False: the buy fee is deducted from the coin you receive

# Public market data. data-api.binance.vision works from GitHub's US-based runners;
# api.binance.com usually answers HTTP 451 there.
API_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]
LOOKBACK = {"1w": 150, "1d": 300, "4h": 300, "1h": 300}

# Strategy
MIN_BIAS_SCORE = 3              # out of 5: 3 = neutral-bullish, 4+ = bullish
DAILY_RSI_MAX = 72.0
VP_CANDLES = 150
VP_BINS = 50
VALUE_AREA_PCT = 0.70
PIVOT_BARS = 3                  # bars needed on each side to confirm a swing point
SWEEP_PRIOR_BARS = 40
SWEEP_RECENT_BARS = 6           # 4h candles (24h) in which a reclaim stays valid
LEVEL_TOUCH_ATR = 0.5
LEVEL_MAX_DISTANCE_ATR = 1.5
RSI_OVERSOLD = 40.0
RSI_RECOVERY_BARS = 8
VOLUME_MULT = 1.3
VOLUME_REQUIRED_FOR_RSI = True  # require the volume surge for both 1h triggers

# Risk and exits
ATR_STOP_MULT = 1.5
SWEEP_STOP_BUFFER_ATR = 0.1
MIN_STOP_PCT = 0.008            # tighter stops are widened; fees would dominate
MAX_STOP_PCT = 0.06             # wider stops are rejected
TP1_R = 2.0
TP2_R = 3.0
MIN_RESISTANCE_R = 1.0          # reject if 4h resistance is closer than this
MAX_HOLD_HOURS = 48

# Alerts
BUY_COOLDOWN_HOURS = 4
SELL_REALERT_MINUTES = 60
TIME_REALERT_HOURS = 6
SIGNAL_VALID_HOURS = 6          # how long ENTER_TRADE can adopt a signal's stop/targets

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
