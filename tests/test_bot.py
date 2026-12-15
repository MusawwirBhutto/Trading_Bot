"""Offline tests with synthetic candles. Run: python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import backtest
import config
import main
import notifier
import sentiment
import state as store
import strategy
import trade_log
from data_fetcher import INTERVAL_MS, BinanceData, closed_only
from indicators import bollinger, ema, rolling_vwap

END = 1_790_000_000_000 // INTERVAL_MS["1h"] * INTERVAL_MS["1h"]
NOW = END / 1000 + 100


def frame_from_closes(closes, tf="1h", end_ms=END, volumes=None):
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    step = INTERVAL_MS[tf]
    open_time = end_ms - np.arange(n, 0, -1) * step
    opens = np.r_[closes[0], closes[:-1]]
    highs = np.maximum(opens, closes) * 1.001
    lows = np.minimum(opens, closes) * 0.999
    return pd.DataFrame({
        "open_time": open_time, "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": volumes if volumes is not None else np.full(n, 1000.0),
        "close_time": open_time + step - 1,
    })


def flat_frames(price=100.0, n=80):
    return {"1h": frame_from_closes([price] * n, "1h"),
            "4h": frame_from_closes([price] * n, "4h", END // INTERVAL_MS["4h"] * INTERVAL_MS["4h"])}


def signal_frames():
    """4H uptrend with a VWAP dip; 1H reclaims a confirmed 180.5 swing high."""
    h4_closes = [100 + i for i in range(100)] + [190, 180, 165, 150]
    h4 = frame_from_closes(h4_closes, "4h", END // INTERVAL_MS["4h"] * INTERVAL_MS["4h"])

    closes = np.linspace(150, 175, 80).tolist()
    closes += [178, 180, 179, 177, 175, 172, 169, 166, 163, 160, 157, 154, 151, 150]
    highs = [c * 1.001 for c in closes]
    highs[81] = 180.5
    closes += [150.0] * (120 - len(closes) - 2) + [179.0, 181.0]
    highs += [150.15] * (120 - len(highs) - 2) + [179.179, 181.181]
    closes, highs = np.array(closes), np.array(highs)
    opens = np.r_[closes[0], closes[:-1]]
    lows = np.minimum(opens, closes) * 0.999
    h1 = pd.DataFrame({
        "open_time": END - np.arange(120, 0, -1) * INTERVAL_MS["1h"],
        "open": opens, "high": highs, "low": lows, "close": closes,
        "volume": np.full(120, 1000.0),
        "close_time": END - np.arange(120, 0, -1) * INTERVAL_MS["1h"] + INTERVAL_MS["1h"] - 1,
    })
    return {"1h": h1, "4h": h4}


def signal(price=100.0, score=0.1, symbol="BTC/USDT"):
    risk = price * 0.05
    return strategy.Signal(symbol, price, price - risk, price + 2 * risk, price + 2 * risk,
                           "bullish", "4H VWAP reclaim", "1H structure shift",
                           atr=risk / config.STOP_ATR_MULT, score=score)


def position(entry=60_000.0, age_h=2.0, **extra):
    st = {**store.DEFAULT, "status": "IN_POSITION", "symbol": "BTC/USDT", "entry_price": entry,
          "quantity": 0.0003, "entry_time": store.iso(NOW - age_h * 3600),
          "stop_loss": 58_500.0, "tp1": 63_000.0, "tp2": 63_000.0, **extra}
    store.save(st)


class FakeMarket:
    """Flat candles (so the real evaluator never signals) plus a configurable raw 1H."""

    def __init__(self, price=60_000.0, low=None, high=None, wick_before_entry=False):
        self.price = price
        self.low = low if low is not None else price
        self.high = high if high is not None else price
        self.wick_before_entry = wick_before_entry
        self.frames = flat_frames(price)
        for df in self.frames.values():
            for col in ("open", "high", "low", "close"):
                df[col] = price

    def market_snapshot(self, symbol):
        t_pre = int((NOW - 3 * 3600) * 1000)
        t_post = int((NOW - 0.5 * 3600) * 1000)
        low_pre = 50_000.0 if self.wick_before_entry else self.price
        low_post = self.low if not self.wick_before_entry else self.price
        raw = pd.DataFrame({
            "open_time": [t_pre, t_post],
            "open": [self.price, self.price],
            "high": [self.price, self.high],
            "low": [low_pre, low_post],
            "close": [self.price, self.price],
            "volume": [1000.0, 1000.0],
            "close_time": [t_pre + INTERVAL_MS["1h"] - 1, t_post + INTERVAL_MS["1h"] - 1],
        })
        return self.frames, self.price, raw

    def filters(self, symbol):
        return dict(config.FILTERS[symbol])


@pytest.fixture
def env(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(config, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(notifier, "send", lambda title, *a, **k: sent.append((title, a, k)) or True)
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([], 3))
    monkeypatch.setattr(sentiment, "fear_greed", lambda: (50, "Neutral"))
    return sent


def test_closed_only_hides_forming_candle():
    df = flat_frames()["1h"]
    as_of = int(df["open_time"].iloc[-1]) + 1000
    assert closed_only(df, as_of)["close_time"].max() < as_of
    assert len(closed_only(df, as_of)) == len(df) - 1


def test_backtest_window_ignores_the_future():
    frames = signal_frames()
    closes = {tf: df["close_time"].to_numpy() for tf, df in frames.items()}
    as_of = int(frames["1h"]["open_time"].iloc[-20])
    view = backtest.window(frames, closes, as_of)
    poisoned = {tf: df.copy() for tf, df in frames.items()}
    for df in poisoned.values():
        df.loc[df["close_time"] >= as_of, ["open", "high", "low", "close"]] = 1.0
    other = backtest.window(poisoned, closes, as_of)
    for tf in view:
        pd.testing.assert_frame_equal(view[tf], other[tf])
        assert view[tf]["close_time"].max() < as_of


def test_rolling_vwap_weights_by_volume():
    df = pd.DataFrame({"high": [10, 20, 30], "low": [10, 20, 30], "close": [10, 20, 30],
                       "volume": [1, 3, 1]})
    assert rolling_vwap(df, 3).iloc[-1] == pytest.approx((10 * 1 + 20 * 3 + 30 * 1) / 5)


def test_bollinger_bands_helper():
    bb = bollinger(pd.Series([100.0] * 19 + [101.0]), period=20, mult=2.0)
    row = bb.iloc[-1]
    assert pd.isna(bb["mid"].iloc[18])
    assert row["lower"] < row["mid"] < row["upper"]
    assert row["width"] == pytest.approx((row["upper"] - row["lower"]) / row["mid"])


def test_strategy_config_matches_the_winner():
    assert config.SYMBOLS == ["BTC/USDT", "ETH/USDT", "SOL/USDT", "LINK/USDT",
                              "AVAX/USDT", "ADA/USDT", "NEAR/USDT", "SUI/USDT"]
    assert config.LOOKBACK == {"1h": 300, "4h": 300}
    assert config.VWAP_PERIOD == 48
    assert config.VWAP_DIP_LOOKBACK == 12
    assert config.TREND_FAST == 20 and config.TREND_SLOW == 50
    assert config.STOP_ATR_MULT == pytest.approx(2.0)
    assert config.TP_R == pytest.approx(2.0)
    assert config.SWING_K == 2
    for symbol in config.SYMBOLS:
        f = config.FILTERS[symbol]
        assert f["step"] > 0 and f["tick"] > 0 and f["min_notional"] >= 5.0


def test_evaluate_produces_the_vwap_reclaim_signal():
    sig, reason = strategy.evaluate("BTC/USDT", signal_frames())
    assert reason == "signal" and sig is not None
    assert "VWAP" in sig.setup
    assert sig.entry == pytest.approx(181.0)
    risk = sig.entry - sig.stop
    assert risk == pytest.approx(config.STOP_ATR_MULT * sig.atr)
    assert sig.tp1 == pytest.approx(sig.entry + config.TP_R * risk)
    assert sig.tp2 == pytest.approx(sig.tp1)
    assert sig.levels["Prior swing high"] == pytest.approx(180.5)
    assert np.isfinite(sig.score)


def test_evaluate_rejects_a_downtrend():
    frames = signal_frames()
    frames["4h"] = frame_from_closes([200 - i for i in range(104)], "4h",
                                     END // INTERVAL_MS["4h"] * INTERVAL_MS["4h"])
    sig, reason = strategy.evaluate("BTC/USDT", frames)
    assert sig is None and "EMA20" in reason


def test_evaluate_rejects_no_vwap_dip():
    frames = signal_frames()
    closes = [100 + i for i in range(100)] + [200, 202, 204, 206]
    frames["4h"] = frame_from_closes(closes, "4h", END // INTERVAL_MS["4h"] * INTERVAL_MS["4h"])
    sig, reason = strategy.evaluate("BTC/USDT", frames)
    assert sig is None and "below the 48-bar VWAP" in reason


def test_evaluate_rejects_no_structure_shift():
    frames = signal_frames()
    frames["1h"].loc[frames["1h"].index[-1], "close"] = 179.0
    sig, reason = strategy.evaluate("BTC/USDT", frames)
    assert sig is None and "swing high" in reason


def test_evaluate_rejects_a_close_below_vwap():
    frames = signal_frames()
    frames["1h"].loc[frames["1h"].index[-1], "close"] = 176.0
    sig, reason = strategy.evaluate("BTC/USDT", frames)
    assert sig is None and "reclaimed the 4H VWAP" in reason


def test_prior_swing_high_uses_confirmed_pivots_only():
    h1 = signal_frames()["1h"]
    assert strategy.prior_swing_high(h1) == pytest.approx(180.5)
    h1.loc[h1.index[-1], "high"] = 500.0  # last bar cannot be a confirmed pivot yet
    assert strategy.prior_swing_high(h1) == pytest.approx(180.5)


def test_momentum_score_is_seven_day_return():
    h4 = frame_from_closes([100.0] * 42 + [110.0], "4h")
    assert strategy.momentum_score(h4) == pytest.approx(0.10)


def test_round_price_respects_binance_ticks():
    assert strategy.round_price(0.17234, 0.0001) == pytest.approx(0.1723)
    assert strategy.round_price(123.456, 0.01) == pytest.approx(123.46)
    assert strategy.round_price(0.1723, 0.001) == pytest.approx(0.172)


@pytest.mark.parametrize("symbol,price", [
    ("BTC/USDT", 100_000.0), ("ETH/USDT", 3_000.0), ("SOL/USDT", 150.0),
    ("LINK/USDT", 15.0), ("AVAX/USDT", 20.0), ("ADA/USDT", 0.17),
    ("NEAR/USDT", 3.0), ("SUI/USDT", 1.2),
])
def test_sizing_respects_all_eight_pairs(symbol, price):
    plan, why = strategy.size_position(signal(price, symbol=symbol), config.FILTERS[symbol])
    assert plan is not None, why
    assert 15 <= plan.cost <= 20
    assert plan.sell_quantity <= plan.quantity * 0.999
    assert plan.sell_quantity * (price * 0.95) >= 5
    assert plan.rr_gross == pytest.approx(2.0)
    assert plan.rr_net < plan.rr_gross


def test_small_balance_is_refused():
    assert strategy.size_position(signal(), config.FILTERS["BTC/USDT"], balance=14)[0] is None


def test_bad_stop_geometry_is_refused():
    sig = signal()
    sig.stop = sig.entry
    assert strategy.size_position(sig, config.FILTERS["BTC/USDT"])[0] is None


def test_notifier_buy_alert_uses_adaptive_prices(monkeypatch):
    sent = []
    monkeypatch.setattr(notifier, "send", lambda title, *a, **k: sent.append((title, a, k)) or True)
    sig = signal(0.1723, symbol="ADA/USDT")
    plan, _ = strategy.size_position(sig, config.FILTERS["ADA/USDT"])
    assert notifier.buy_alert(sig, plan, (50, "Neutral"))
    title, args, _ = sent[0]
    assert title == "🟢 SPOT BUY — ADA/USDT"
    text = str(args)
    assert "Take Profit (2R)" in text and "TP2" not in text


@pytest.mark.parametrize("title,severity", [
    ("Binance hacked, $40M drained from hot wallet", "HIGH"),
    ("USDC loses its peg as reserves questioned", "HIGH"),
    ("SEC sues Coinbase over staking", "HIGH"),
    ("US CPI comes in hotter than expected", "HIGH"),
    ("Fed could deliver surprise rate hike, analyst says", "MEDIUM"),
    ("DeFi bridge exploited for $120 million", "MEDIUM"),
    ("SEC drops lawsuit against Coinbase", None),
    ("How to avoid exchange hacks", None),
    ("Will the Fed surprise markets?", None),
    ("Bitcoin price holds steady as traders wait", None),
])
def test_headline_classification(title, severity):
    hit = sentiment.classify(sentiment.Headline(title, "u", "x", NOW))
    assert (hit.severity if hit else None) == severity


def test_old_news_is_ignored():
    old = sentiment.Headline("Binance hacked", "u", "x", NOW - 5 * 3600)
    assert sentiment.catalysts([old], NOW) == []


def test_stop_breach_sends_sell_now_and_resets_flat(env):
    position(age_h=2)
    market = FakeMarket(price=58_000)
    for offset in (0, 900, 1800, 3700):
        assert main.run(market, NOW + offset) == 0
    titles = [t for t, _, _ in env]
    assert len(titles) == 1 and titles[0].startswith("🚨 SELL NOW")
    assert env[0][2]["everyone"] is True
    st = store.load()
    assert st["status"] == "FLAT" and "stop-loss" in st["last_exit"]["reason"]


def test_news_triggers_sell_now(env, monkeypatch):
    position(age_h=2)
    bad = sentiment.Headline("Binance hacked for $500M", "u", "CoinDesk", NOW - 60)
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([bad], 3))
    main.run(FakeMarket(price=60_100), NOW)
    assert env and env[0][0].startswith("🚨 SELL NOW")


def test_wick_before_entry_does_not_count(env):
    position(age_h=0.05)
    main.run(FakeMarket(price=60_100, wick_before_entry=True), NOW)
    assert env == []


def test_target_closes_position(env):
    position(age_h=2)
    main.run(FakeMarket(price=63_100, high=63_100), NOW)
    assert [t[0][0] for t in env] == ["🎯"]
    st = store.load()
    assert st["status"] == "FLAT" and st["last_exit"]["reason"] == "2R target"


def test_no_time_limit_exit(env):
    position(age_h=200)
    main.run(FakeMarket(price=60_100), NOW)
    assert env == []
    assert store.load()["status"] == "IN_POSITION"


def test_failed_scan_warns_when_in_position(env):
    position(age_h=2)

    class Broken:
        def market_snapshot(self, symbol):
            raise RuntimeError("451")

    assert main.run(Broken(), NOW) == 1
    assert env[0][0].startswith("⚠️")


def test_buy_alert_flow_and_news_block(env, monkeypatch):
    monkeypatch.setattr(main, "evaluate", lambda s, f: (signal(60_000.0, symbol=s), "signal"))
    bad = sentiment.Headline("USDT depegs", "u", "x", NOW - 60)
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([bad], 3))
    main.run(FakeMarket(), NOW)
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([], 0))
    main.run(FakeMarket(), NOW)
    assert env == []  # blocked by news, then by having no news at all
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([], 3))
    main.run(FakeMarket(), NOW)
    main.run(FakeMarket(), NOW + 900)
    assert [t for t, _, _ in env] == ["🟢 SPOT BUY — BTC/USDT"]
    assert store.load()["last_signal"]["stop"] == 57_000.0


def test_buy_scanner_scans_all_eight_pairs(env, monkeypatch):
    seen = []

    def fake_evaluate(symbol, frames):
        seen.append(symbol)
        return None, "no setup"

    monkeypatch.setattr(main, "evaluate", fake_evaluate)
    main.run(FakeMarket(), NOW)
    assert seen == config.SYMBOLS


def test_buy_scanner_picks_the_highest_score(env, monkeypatch):
    def fake_evaluate(symbol, frames):
        if symbol == "BTC/USDT":
            return signal(60_000.0, score=0.01, symbol=symbol), "signal"
        if symbol == "ETH/USDT":
            return signal(60_000.0, score=0.09, symbol=symbol), "signal"
        return None, "no setup"

    monkeypatch.setattr(main, "evaluate", fake_evaluate)
    main.run(FakeMarket(), NOW)
    assert [t for t, _, _ in env] == ["🟢 SPOT BUY — ETH/USDT"]
    assert store.load()["symbol"] == "ETH/USDT"


def test_buy_is_skipped_when_price_chased_too_far(env, monkeypatch):
    monkeypatch.setattr(main, "evaluate",
                        lambda s, f: (signal(50_000.0, symbol=s), "signal"))
    main.run(FakeMarket(price=60_000), NOW)  # > entry + 0.25R
    assert env == []


def test_enter_then_exit():
    st = dict(store.DEFAULT)
    st["last_signal"] = {"symbol": "BTC/USDT", "time": store.iso(NOW - 60),
                         "stop": 58_800, "tp1": 62_400, "tp2": 62_400}
    trade_log.apply(st, "ENTER_TRADE", "BTC/USDT", 60_000, 18, NOW, 60_000)
    assert st["status"] == "IN_POSITION" and st["quantity"] == 0.0003 and st["stop_loss"] == 58_800
    with pytest.raises(trade_log.TradeError):
        trade_log.apply(st, "ENTER_TRADE", "BTC/USDT", 60_000, 18, NOW)
    with pytest.raises(trade_log.TradeError):
        trade_log.apply(st, "EXIT_TRADE", "ETH/USDT", 3_000, None, NOW)
    assert "+" in trade_log.apply(st, "EXIT_TRADE", "BTC/USDT", 62_400, None, NOW)
    assert st["status"] == "FLAT" and st["entry_price"] is None


def test_enter_trade_on_low_priced_pair():
    st = dict(store.DEFAULT)
    st["last_signal"] = {"symbol": "ADA/USDT", "time": store.iso(NOW - 60),
                         "stop": 0.16, "tp1": 0.19, "tp2": 0.19}
    trade_log.apply(st, "ENTER_TRADE", "ADA/USDT", 0.17, 18, NOW, 0.17)
    assert st["status"] == "IN_POSITION" and st["quantity"] == pytest.approx(105.8)


@pytest.mark.parametrize("bad", ["", "abc", "-5", "0", "nan", "inf"])
def test_bad_numbers_rejected(bad):
    with pytest.raises(trade_log.TradeError):
        trade_log.number(bad, "price")


def test_typo_price_rejected():
    with pytest.raises(trade_log.TradeError):
        trade_log.apply(dict(store.DEFAULT), "ENTER_TRADE", "BTC/USDT", 6_000, 18, NOW, 60_000)


def test_corrupt_state_fails_loudly(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{oops")
    with pytest.raises(json.JSONDecodeError):
        store.load(path)


def test_kline_parsing(monkeypatch):
    row = [1000, "1", "2", "0.5", "1.5", "10", 1999, "0", 1, "0", "0", "0"]
    market = BinanceData()
    monkeypatch.setattr(market, "_call", lambda method, params: [row])
    df = market.klines("BTC/USDT", "1h")
    assert df["close"].iloc[0] == 1.5 and df["close_time"].iloc[0] == 1999


def _engine_frames(exit_at_target=True):
    closes = [100.0] * 41 + ([105.0, 112.0] if exit_at_target else [101.0, 90.0]) + [112.0] * 18
    h1 = frame_from_closes(closes, "1h")
    h4 = frame_from_closes([100.0] * 80, "4h", END // INTERVAL_MS["4h"] * INTERVAL_MS["4h"])
    return {"1h": h1, "4h": h4}


def test_backtest_engine_accounts_for_target(monkeypatch):
    frames = _engine_frames(exit_at_target=True)
    trigger = int(frames["1h"]["close_time"].iloc[40])

    def fake_evaluate(symbol, view):
        if int(view["1h"]["close_time"].iloc[-1]) == trigger:
            return signal(100.0, symbol=symbol), "signal"
        return None, "no setup"

    monkeypatch.setattr(backtest, "evaluate", fake_evaluate)
    result = backtest.simulate("BTC/USDT", frames, days=3)
    assert result["count"] == 1
    assert result["trades"]["exit_reason"].iloc[0] == "target"
    assert result["final_balance"] == pytest.approx(20 + result["trades"]["pnl_usdt"].sum(), abs=0.01)
    assert result["trades"]["entry_time"].iloc[0] < result["trades"]["exit_time"].iloc[0]
    assert "Backtest BTC/USDT" in backtest.report("BTC/USDT", 3, result)


def test_backtest_engine_accounts_for_stop(monkeypatch):
    frames = _engine_frames(exit_at_target=False)
    trigger = int(frames["1h"]["close_time"].iloc[40])

    def fake_evaluate(symbol, view):
        if int(view["1h"]["close_time"].iloc[-1]) == trigger:
            return signal(100.0, symbol=symbol), "signal"
        return None, "no setup"

    monkeypatch.setattr(backtest, "evaluate", fake_evaluate)
    result = backtest.simulate("BTC/USDT", frames, days=3)
    assert result["count"] == 1
    assert result["trades"]["exit_reason"].iloc[0] == "stop"
    assert result["final_balance"] < 20


def test_no_news_sources_warns_holder(env, monkeypatch):
    position(age_h=2)
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([], 0))
    main.run(FakeMarket(price=60_100), NOW)
    main.run(FakeMarket(price=60_100), NOW + 900)
    assert [t[0][0] for t in env] == ["⚠"]
