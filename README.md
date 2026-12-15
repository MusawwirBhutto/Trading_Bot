# Binance Spot swing signal and news watchdog

Sends BUY and exit alerts to Discord. It never trades and needs no exchange API key.

## Before you rely on it
- **It is not a stop-loss.** GitHub often starts scheduled runs late and sometimes skips them.
  Right after buying, place the OCO sell shown in the alert, on Binance.
- **The strategy is unproven.** A walk-forward search found one rule that survived its
  out-of-sample gate on the 8-pair watchlist (see below), but the sample is small. Run the
  Backtest workflow and read the result before using money. News and Fear & Greed are not
  simulated in the backtest.
- **Signals are rare.** The out-of-sample half produced about 1–2 trades a week across all
  8 pairs; weeks with no alert are normal.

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
7. Run Scanner again without the tick and open the log. It should end with
   `No setup on the 8-pair watchlist` or a signal, with no `news source ... failed` lines.
8. Actions > Backtest > Run workflow. The result appears on the run's summary page.

## Trading routine (from your phone)
1. A green **SPOT BUY** alert arrives. Buy on Binance Spot, then place the OCO sell.
2. Actions > **Manage Trade** > Run workflow: `ENTER_TRADE`, symbol, fill price, USDT spent.
3. After selling (by OCO or by hand): run it again with `EXIT_TRADE` and the sell price.
   **Until you do, no new buy signals are sent.**

Enter within 1 hour of the alert and the bot adopts the alert's stop and target.
Otherwise it sets them from 4H ATR (2x, at least 1% risk) and a 2R target, and tells you.

## Alerts
| Alert | Meaning |
|---|---|
| 🚨 SELL NOW (`@everyone`) | Stop touched, price at/below the stop, or high-severity news after entry. The bot resets to FLAT after delivery |
| 🎯 2R target reached | Take profit, or confirm the OCO filled. The bot resets to FLAT after delivery |
| ⚠️ | The bot could not check your position or the news |

There is no time-based exit: the validated rule holds until the stop or the 2R target.

## How the rules were interpreted
The live rule is the walk-forward winner from `src/research_strategies.py`:
- Watchlist: BTC, ETH, SOL, LINK, AVAX, ADA, NEAR and SUI against USDT (Spot, long only,
  one position at a time, no leverage).
- Trend: 4H EMA20 is above EMA50.
- Dip: at least one of the last 12 closed 4H candles closed below the 48-bar 4H rolling VWAP.
- Trigger: the latest closed 1H candle closes above the prior confirmed 1H swing high
  (2 bars on each side) and back above that 4H VWAP. The previous 1H close must be at or
  below the swing high.
- Stop: 2.0x ATR(14) on the last closed 4H candle below the actual alert price.
- Target: a single 2R target. No trailing stop, no time cap.
- Risk size: 18 USDT clamped to 15–20 USDT, floored to Binance's lot step, with the sellable
  quantity reduced for the buy fee.
- If price is already more than 0.25R above the signal close when the alert is sent, the
  entry is skipped rather than chased.
- When several pairs signal at the same close, the bot ranks them by 7-day return.
- News filtering is keyword matching over the last 4 hours. It will miss things and sometimes
  over-react. Extreme greed (Fear & Greed above 85) also blocks buys.

### Walk-forward result
The search used 365 days of 4H/1H candles from `data-api.binance.vision`, a 180-day in-sample
half to choose parameters and the most recent 185 days as out-of-sample, with 0.10% fees per
side and 0.05% slippage per side. The winner was the VWAP reclaim + 1H structure shift with a
2.0x 4H ATR stop and a 2R target:

| Window | Trades | Win rate | Profit factor | Max DD | Net on $20 |
|---|---|---|---|---|---|
| In-sample | 27 | 40.7% | 1.34 | 17.7% | +20.0% |
| Out-of-sample | 35 | 45.7% | 1.73 | 17.6% | +52.5% |

The portfolio model held one position at a time. The per-symbol `src/backtest.py` takes every
signal on that symbol, so its trade count and result will differ from the portfolio table.

## Binance detail that matters at $20
The buy fee comes out of the coin you receive, and BTC sells in steps of 0.00001. So you can
usually sell one step less than you bought, leaving a little BTC behind. Paying fees in BNB
avoids this (then set `PAY_FEES_WITH_BNB = True` in `src/config.py`).

## Settings and tests
Everything tunable is in `src/config.py` (`SYMBOLS`, position size, strategy parameters).
Tests: `pip install -r requirements.txt pytest && python -m pytest -q`
Local backtest: `python src/backtest.py --symbol BTC/USDT --days 180 --csv trades.csv`
Research rerun: `python src/research_strategies.py` (caches candles in `research_cache/`,
which is gitignored).
