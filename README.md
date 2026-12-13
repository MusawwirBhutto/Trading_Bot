# Binance Spot swing signal and news watchdog

Sends BUY and exit alerts to Discord. It never trades and needs no exchange API key.

## Before you rely on it
- **It is not a stop-loss.** GitHub often starts scheduled runs late and sometimes skips them.
  Right after buying, place the OCO sell shown in the alert, on Binance.
- **The strategy is unproven.** Run the Backtest workflow and read the result before using money.
  The backtest does not include the news or Fear & Greed gates.
- **Signals are rare by design.** Weeks with no alert are normal, especially in a downtrend.

## Setup
1. Create a GitHub repository and upload these files, including the `.github` folder
   (it is hidden in many file managers).
2. Choose visibility:
   - **Public**: Actions minutes are free. Your `state.json` (entry price, size) is visible to anyone.
   - **Private**: free accounts get 2,000 minutes a month and each run bills at least 1.
     Every 15 minutes is about 2,900 runs, so change the cron in `scanner.yml` to `7,37 * * * *`.
3. Discord: channel settings > Integrations > Webhooks > New Webhook, copy the URL.
   Anyone with this URL can post to your channel, so never put it in a file.
4. Repository Settings > Secrets and variables > Actions > New secret: `DISCORD_WEBHOOK_URL`.
   `CRYPTOPANIC_TOKEN` is optional; check that CryptoPanic still offers your plan.
5. Settings > Actions > General > Workflow permissions: **Read and write**.
6. Actions > Scanner > Run workflow, tick `test_alert`. You should see a Discord message.
7. Run Scanner again without the tick and open the log. It should end with `no trade (...)`
   or a signal, with no `news source ... failed` lines.
8. Actions > Backtest > Run workflow. The result appears on the run's summary page.

## Trading routine (from your phone)
1. A green **SPOT BUY** alert arrives. Buy on Binance Spot, then place the OCO sell.
2. Actions > **Manage Trade** > Run workflow: `ENTER_TRADE`, symbol, fill price, USDT spent.
3. After selling (by OCO or by hand): run it again with `EXIT_TRADE` and the sell price.
   **Until you do, no new buy signals are sent.**

Enter within 6 hours of the alert and the bot adopts the alert's stop and targets.
Otherwise it sets them from 4H ATR and tells you.

## Alerts
| Alert | Meaning |
|---|---|
| 🚨 SELL NOW (`@everyone`) | Stop hit, 4H/1H breakdown, or high-severity news. Repeats hourly until you log the exit |
| 🎯 TP1 reached | Take profit, or confirm the OCO filled |
| ⏰ 48h limit | Swing window over. Repeats every 6 hours |
| ⚠️ | The bot could not check your position or the news |

## How the rules were interpreted
- Bias: 5-point score from weekly EMA20/50, daily EMA20/50 and daily swing structure; 3+ needed.
- Both 1H triggers require 1.3x volume (`VOLUME_REQUIRED_FOR_RSI`).
- TP1 is 2R, or a 4H resistance between 2R and 3R. A resistance closer than 1R blocks the trade.
- TP2 is 3R, or the 4H VAH when it lies between TP1 and 3R.
- R:R of 1:2 is before fees. After 0.1% per side it is lower; each alert shows both.
- Volume Profile is approximated from candle ranges, not tick data.
- News filtering is keyword matching. It will miss things and sometimes over-react.
- Extreme greed (above 85) also blocks buys.

## Binance detail that matters at $20
The buy fee comes out of the coin you receive, and BTC sells in steps of 0.00001. So you can
usually sell one step less than you bought, leaving a little BTC behind. Paying fees in BNB
avoids this (then set `PAY_FEES_WITH_BNB = True` in `src/config.py`).

## Settings and tests
Everything tunable is in `src/config.py` (`ENABLE_ETH`, position size, thresholds).
Tests: `pip install -r requirements.txt pytest && python -m pytest -q`
Local backtest: `python src/backtest.py --days 180 --csv trades.csv`
