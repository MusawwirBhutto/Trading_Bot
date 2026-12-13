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
from volume_profile import volume_profile

END = 1_790_000_000_000 // INTERVAL_MS["1w"] * INTERVAL_MS["1w"]


def synthetic(days=60, seed=1, drift=0.00015):
    """Hourly random walk, resampled into the higher timeframes."""
    rng = np.random.default_rng(seed)
    n = (150 * 7 + days + 14) * 24
    close = 60_000 * np.exp(np.cumsum(rng.normal(drift, 0.004, n)) - drift * (n - days * 24))
    opens = np.r_[close[0], close[:-1]]
    wick = np.abs(rng.normal(0, 0.002, (2, n)))
    t = END - np.arange(n, 0, -1) * INTERVAL_MS["1h"]
    h1 = pd.DataFrame({
        "open_time": t, "open": opens, "high": np.maximum(opens, close) * (1 + wick[0]),
        "low": np.minimum(opens, close) * (1 - wick[1]), "close": close,
        "volume": rng.lognormal(3, 0.6, n), "close_time": t + INTERVAL_MS["1h"] - 1,
    })
    frames = {"1h": h1}
    for tf in ("4h", "1d", "1w"):
        step = INTERVAL_MS[tf]
        g = h1.groupby(h1["open_time"] // step * step)
        df = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                   close=("close", "last"), volume=("volume", "sum")).reset_index()
        df["close_time"] = df["open_time"] + step - 1
        frames[tf] = df
    return frames


class FakeMarket:
    def __init__(self, price=60_000.0, low=None):
        self.price, self.low = price, low or price
        frames = synthetic(5)
        self.frames = {tf: df.tail(config.LOOKBACK[tf]).reset_index(drop=True) for tf, df in frames.items()}
        for df in self.frames.values():
            df[["open", "high", "low", "close"]] = price

    def market_snapshot(self, symbol):
        raw = self.frames["1h"].copy()
        raw.loc[raw.index[-1], "low"] = self.low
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


NOW = END / 1000 + 100


def position(entry=60_000.0, age_h=1.0, **extra):
    st = {**store.DEFAULT, "status": "IN_POSITION", "symbol": "BTC/USDT", "entry_price": entry,
          "quantity": 0.0003, "entry_time": store.iso(NOW - age_h * 3600),
          "stop_loss": 58_500.0, "tp1": 63_000.0, "tp2": 64_500.0, **extra}
    store.save(st)


def test_closed_only_hides_forming_candle():
    h1 = synthetic(5)["1h"]
    as_of = int(h1["open_time"].iloc[-1]) + 1000
    assert closed_only(h1, as_of)["close_time"].max() < as_of
    assert len(closed_only(h1, as_of)) == len(h1) - 1


def test_backtest_window_ignores_the_future():
    frames = synthetic(30)
    closes = {tf: df["close_time"].to_numpy() for tf, df in frames.items()}
    as_of = int(frames["1h"]["open_time"].iloc[-200])
    view = backtest.window(frames, closes, as_of)
    poisoned = {tf: df.copy() for tf, df in frames.items()}
    for df in poisoned.values():
        df.loc[df["close_time"] >= as_of, ["open", "high", "low", "close"]] = 1.0
    other = backtest.window(poisoned, closes, as_of)
    for tf in view:
        pd.testing.assert_frame_equal(view[tf], other[tf])
        assert view[tf]["close_time"].max() < as_of


def test_volume_profile_concentrates_at_heavy_price():
    df = pd.DataFrame({"low": [90, 99, 100, 109.0], "high": [91, 101, 101, 110.0],
                       "close": [90, 100, 100, 110.0], "volume": [1, 100, 100, 1.0]})
    p = volume_profile(df, bins=40)
    assert 99 <= p["poc"] <= 101 and p["val"] <= p["poc"] <= p["vah"] < 105


def signal(price=100_000.0):
    return strategy.Signal("BTC/USDT", price, price * 0.98, price * 1.04, price * 1.06, "bullish", "s", "t")


@pytest.mark.parametrize("price", [40_000, 63_123, 90_000, 100_000, 150_000, 300_000])
def test_sizing_respects_binance_rules(price):
    plan, why = strategy.size_position(signal(price), config.FILTERS["BTC/USDT"])
    if plan is None:
        assert price >= 300_000, why
        return
    assert 15 <= plan.cost <= 20
    assert plan.sell_quantity <= plan.quantity * 0.999
    assert plan.sell_quantity * price * 0.98 >= 5
    assert plan.rr_gross == pytest.approx(2.0)
    assert plan.rr_net < plan.rr_gross


def test_small_balance_is_refused():
    assert strategy.size_position(signal(), config.FILTERS["BTC/USDT"], balance=14)[0] is None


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


def test_stop_breach_sends_sell_now_once_per_hour(env):
    position()
    market = FakeMarket(price=58_000)
    for offset in (0, 900, 1800, 3700):
        assert main.run(market, NOW + offset) == 0
    titles = [t for t, _, _ in env]
    assert len(titles) == 2 and all(t.startswith("🚨 SELL NOW") for t in titles)
    assert env[0][2]["everyone"] is True


def test_news_triggers_sell_now(env, monkeypatch):
    position()
    bad = sentiment.Headline("Binance hacked for $500M", "u", "CoinDesk", NOW - 60)
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([bad], 3))
    main.run(FakeMarket(price=60_100), NOW)
    assert env and env[0][0].startswith("🚨 SELL NOW")


def test_wick_before_entry_does_not_count(env):
    position(age_h=0.1)
    main.run(FakeMarket(price=60_100, low=50_000), NOW)
    assert env == []


def test_time_limit_and_tp1(env):
    position(age_h=49)
    main.run(FakeMarket(price=63_100), NOW)
    assert [t[0][0] for t in env] == ["🎯", "⏰"]


def test_failed_scan_warns_when_in_position(env):
    position()

    class Broken:
        def market_snapshot(self, symbol):
            raise RuntimeError("451")

    assert main.run(Broken(), NOW) == 1
    assert env[0][0].startswith("⚠️")


def test_buy_alert_flow_and_news_block(env, monkeypatch):
    monkeypatch.setattr(main, "evaluate", lambda s, f: (signal(60_000.0), "signal"))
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
    assert store.load()["last_signal"]["stop"] == 58_800.0


def test_enter_then_exit():
    st = dict(store.DEFAULT)
    st["last_signal"] = {"symbol": "BTC/USDT", "time": store.iso(NOW - 60), "stop": 58_800, "tp1": 62_400, "tp2": 63_600}
    trade_log.apply(st, "ENTER_TRADE", "BTC/USDT", 60_000, 18, NOW, 60_000)
    assert st["status"] == "IN_POSITION" and st["quantity"] == 0.0003 and st["stop_loss"] == 58_800
    with pytest.raises(trade_log.TradeError):
        trade_log.apply(st, "ENTER_TRADE", "BTC/USDT", 60_000, 18, NOW)
    with pytest.raises(trade_log.TradeError):
        trade_log.apply(st, "EXIT_TRADE", "ETH/USDT", 3_000, None, NOW)
    assert "+" in trade_log.apply(st, "EXIT_TRADE", "BTC/USDT", 62_400, None, NOW)
    assert st["status"] == "FLAT" and st["entry_price"] is None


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


def test_backtest_end_to_end():
    result = backtest.simulate("BTC/USDT", synthetic(days=60, seed=3, drift=0.0003), days=60)
    print(backtest.report("BTC/USDT", 60, result))
    t = result["trades"]
    assert result["count"] == len(t)
    if len(t):
        assert (t["exit_time"] >= t["entry_time"]).all()
        assert ((t["exit_time"] - t["entry_time"]).dt.total_seconds() <= 48 * 3600).all()
        assert result["final_balance"] == pytest.approx(20 + t["pnl_usdt"].sum(), abs=0.01)


def test_partial_exit_backtest_runs():
    r = backtest.simulate("BTC/USDT", synthetic(days=60, seed=3, drift=0.0003), days=60, tp1_fraction=0.5)
    assert r["final_balance"] == pytest.approx(20 + r["trades"]["pnl_usdt"].sum(), abs=0.01)


def test_no_news_sources_warns_holder(env, monkeypatch):
    position()
    monkeypatch.setattr(sentiment, "fetch_news", lambda: ([], 0))
    main.run(FakeMarket(price=60_100), NOW)
    main.run(FakeMarket(price=60_100), NOW + 900)
    assert [t[0][0] for t in env] == ["⚠"]
