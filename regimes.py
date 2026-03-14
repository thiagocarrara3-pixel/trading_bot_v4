import math

from .config import REGIME_TREND_THRESHOLD, REGIME_VOL_THRESHOLD

REGIMES = ["uptrend", "downtrend", "range", "high_vol"]


def detect_regime(row) -> str:
    ema_diff = float(row.get("ema_diff", 0.0) or 0.0)
    vol = float(row.get("volatility_30", 0.0) or 0.0)

    if math.isnan(vol):
        vol = 0.0
    if math.isnan(ema_diff):
        ema_diff = 0.0

    if vol >= REGIME_VOL_THRESHOLD:
        return "high_vol"
    if ema_diff >= REGIME_TREND_THRESHOLD:
        return "uptrend"
    if ema_diff <= -REGIME_TREND_THRESHOLD:
        return "downtrend"
    return "range"


def regime_features(regime: str) -> dict[str, float]:
    return {f"regime_{name}": 1.0 if name == regime else 0.0 for name in REGIMES}
