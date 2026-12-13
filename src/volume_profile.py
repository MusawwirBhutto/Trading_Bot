"""Volume Profile approximated from OHLCV: each candle's volume is spread evenly over its range."""
import numpy as np
import pandas as pd


def volume_profile(df: pd.DataFrame, candles: int = 150, bins: int = 50, value_area: float = 0.70) -> dict:
    data = df.tail(candles)
    low = data["low"].to_numpy(float)
    high = data["high"].to_numpy(float)
    vol = data["volume"].to_numpy(float)
    lo, hi = low.min(), high.max()
    if not hi > lo or vol.sum() <= 0:
        price = float(data["close"].iloc[-1])
        return {"poc": price, "vah": price, "val": price}

    edges = np.linspace(lo, hi, bins + 1)
    # overlap of every candle with every bin
    overlap = np.clip(
        np.minimum(high[:, None], edges[None, 1:]) - np.maximum(low[:, None], edges[None, :-1]), 0, None
    )
    span = high - low
    flat = span <= 0
    share = overlap / np.where(flat, 1.0, span)[:, None]
    if flat.any():
        idx = np.clip(np.searchsorted(edges, low[flat], side="right") - 1, 0, bins - 1)
        share[np.where(flat)[0], idx] = 1.0
    profile = (share * vol[:, None]).sum(axis=0)

    poc = int(profile.argmax())
    left = right = poc
    covered, total = profile[poc], profile.sum()
    while covered < value_area * total and (left > 0 or right < bins - 1):
        below = profile[left - 1] if left > 0 else -1.0
        above = profile[right + 1] if right < bins - 1 else -1.0
        if above >= below:
            right += 1
            covered += above
        else:
            left -= 1
            covered += below
    return {
        "poc": float((edges[poc] + edges[poc + 1]) / 2),
        "vah": float(edges[right + 1]),
        "val": float(edges[left]),
    }
