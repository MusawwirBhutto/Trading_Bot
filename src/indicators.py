"""Plain pandas indicators. Each value depends only on current and earlier rows."""
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    out = 100 - 100 / (1 + gain / loss.where(loss != 0))
    return out.where(loss != 0, 100.0).where((gain != 0) | (loss != 0), 50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def pivots(values, k: int, kind: str) -> list[int]:
    """Indexes of swing lows/highs confirmed by k bars on BOTH sides.

    The last k bars can never be pivots, so nothing here looks ahead.
    """
    pick = min if kind == "low" else max
    found = []
    for i in range(k, len(values) - k):
        window = values[i - k : i + k + 1]
        if values[i] == pick(window) and values[i] not in values[i - k : i]:
            found.append(i)
    return found
