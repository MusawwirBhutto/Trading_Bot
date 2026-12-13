"""Public Binance Spot klines through ccxt (no API keys)."""
import time

import pandas as pd

import config

INTERVAL_MS = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000, "1w": 604_800_000}
COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]


def _exchange(base: str):
    import ccxt  # imported late: it is the slowest import

    ex = ccxt.binance({"enableRateLimit": True, "timeout": config.HTTP_TIMEOUT * 1000})
    # Raw endpoints only. load_markets() would also call futures hosts, which are geo-blocked.
    ex.urls["api"]["public"] = base + "/api/v3"
    return ex


class BinanceData:
    def __init__(self):
        self._clients = {}

    def _call(self, method: str, params: dict):
        errors = []
        for base in config.API_BASES:
            try:
                client = self._clients.setdefault(base, _exchange(base))
                return getattr(client, method)(params)
            except Exception as exc:  # try the next host
                errors.append(f"{base}: {type(exc).__name__}: {str(exc)[:150]}")
        raise RuntimeError("Binance data unavailable -> " + " | ".join(errors))

    def klines(self, symbol: str, interval: str, limit: int = 500, start_ms: int | None = None) -> pd.DataFrame:
        params = {"symbol": symbol.replace("/", ""), "interval": interval, "limit": limit}
        if start_ms is not None:
            params["startTime"] = int(start_ms)
        rows = self._call("publicGetKlines", params)
        df = pd.DataFrame([r[:7] for r in rows], columns=COLUMNS)
        return df.astype({c: "int64" if c.endswith("time") else "float64" for c in COLUMNS})

    def history(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        frames, cursor = [], start_ms
        while cursor < end_ms:
            df = self.klines(symbol, interval, 1000, cursor)
            if df.empty:
                break
            frames.append(df)
            cursor = int(df["open_time"].iloc[-1]) + INTERVAL_MS[interval]
            if len(df) < 1000:
                break
        if not frames:
            raise RuntimeError(f"No {interval} history for {symbol}")
        out = pd.concat(frames, ignore_index=True)
        return closed_only(out, end_ms)

    def market_snapshot(self, symbol: str, now_ms: int | None = None):
        """Return (closed candles per timeframe, latest traded price, raw 1h incl. forming)."""
        now_ms = now_ms or int(time.time() * 1000)
        frames, price, raw_1h = {}, None, None
        for tf, n in config.LOOKBACK.items():
            df = self.klines(symbol, tf, n + 1)
            if df.empty:
                raise RuntimeError(f"Empty {tf} data for {symbol}")
            if tf == "1h":
                raw_1h, price = df, float(df["close"].iloc[-1])
                if now_ms - int(df["close_time"].iloc[-1]) > 2 * INTERVAL_MS["1h"]:
                    raise RuntimeError(f"Stale 1h data for {symbol}")
            frames[tf] = closed_only(df, now_ms).tail(n).reset_index(drop=True)
        return frames, price, raw_1h

    def filters(self, symbol: str) -> dict:
        """Live exchange filters, falling back to the configured values."""
        out = dict(config.FILTERS[symbol])
        try:
            info = self._call("publicGetExchangeInfo", {"symbol": symbol.replace("/", "")})
            for f in info["symbols"][0]["filters"]:
                if f["filterType"] == "LOT_SIZE":
                    out["step"] = float(f["stepSize"])
                elif f["filterType"] in ("NOTIONAL", "MIN_NOTIONAL"):
                    out["min_notional"] = max(5.0, float(f["minNotional"]))
                elif f["filterType"] == "PRICE_FILTER":
                    out["tick"] = float(f["tickSize"])
        except Exception as exc:
            print(f"exchangeInfo unavailable, using configured filters: {exc}")
        return out


def closed_only(df: pd.DataFrame, as_of_ms: int) -> pd.DataFrame:
    """Keep candles fully closed at as_of_ms. This is the lookahead guard."""
    return df[df["close_time"] < as_of_ms].reset_index(drop=True)
