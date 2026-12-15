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


def bollinger(close: pd.Series, period: int = 20, mult: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    upper = mid + mult * std
    lower = mid - mult * std
    return pd.DataFrame({
        "mid": mid,
        "upper": upper,
        "lower": lower,
        "width": (upper - lower) / mid,
    })


bollinger_bands = bollinger


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's Average Directional Index."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    prev = df["close"].shift()
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    smooth = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / smooth
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / smooth
    total = plus_di + minus_di
    dx = (plus_di - minus_di).abs() / total.where(total != 0) * 100
    return dx.ewm(alpha=1 / period, adjust=False).mean()


def donchian(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Prior-N-bar channel; the current bar is excluded so a breakout is measurable."""
    upper = df["high"].rolling(period).max().shift(1)
    lower = df["low"].rolling(period).min().shift(1)
    return pd.DataFrame({"upper": upper, "lower": lower})


def rolling_vwap(df: pd.DataFrame, period: int = 48) -> pd.Series:
    """Volume-weighted average of the typical price over the trailing `period` bars."""
    typical = (df["high"] + df["low"] + df["close"]) / 3
    pv = (typical * df["volume"]).rolling(period).sum()
    volume = df["volume"].rolling(period).sum()
    return pv / volume.where(volume != 0)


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
