import numpy as np
import pandas as pd

from .nlp_finbert import finbert_scores
from .regimes import detect_regime, regime_features


def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ret_1"] = out["close"].pct_change(1)
    out["ret_3"] = out["close"].pct_change(3)
    out["ret_5"] = out["close"].pct_change(5)
    out["ret_15"] = out["close"].pct_change(15)

    out["sma_5"] = out["close"].rolling(5).mean()
    out["sma_20"] = out["close"].rolling(20).mean()

    out["ema_8"] = out["close"].ewm(span=8, adjust=False).mean()
    out["ema_21"] = out["close"].ewm(span=21, adjust=False).mean()

    out["sma_diff"] = (out["sma_5"] / out["sma_20"]) - 1
    out["ema_diff"] = (out["ema_8"] / out["ema_21"]) - 1

    out["volatility_10"] = out["ret_1"].rolling(10).std()
    out["volatility_30"] = out["ret_1"].rolling(30).std()

    out["range_pct"] = (out["high"] - out["low"]) / out["close"]
    out["body_pct"] = (out["close"] - out["open"]) / out["open"]

    out["volume_ma_20"] = out["volume"].rolling(20).mean()
    out["volume_ma_5"] = out["volume"].rolling(5).mean()

    out["volume_ratio"] = out["volume"] / out["volume_ma_20"]
    out["vol_ratio_short"] = out["volume"] / out["volume_ma_5"]

    out["momentum_10"] = (out["close"] / out["close"].shift(10)) - 1
    out["momentum_20"] = (out["close"] / out["close"].shift(20)) - 1

    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    out["trend_strength"] = (out["ema_8"] - out["ema_21"]).abs() / out["close"]

    ts = pd.to_datetime(out["time"], utc=True)
    out["hour_utc"] = ts.dt.hour.astype(float)
    out["minute_utc"] = ts.dt.minute.astype(float)

    out["target_up_next_bar"] = (out["close"].shift(-1) > out["close"]).astype(int)

    return out


def build_news_snapshot(news_items: list[dict], bar_time: pd.Timestamp, lookback_hours: int = 12) -> dict:

    bar_time = pd.to_datetime(bar_time, utc=True)
    start_time = bar_time - pd.Timedelta(hours=lookback_hours)

    relevant = []

    for item in news_items:

        if not isinstance(item, dict):
            continue

        published = pd.to_datetime(item.get("published_at"), utc=True, errors="coerce")

        if pd.isna(published):
            continue

        if start_time <= published <= bar_time:
            relevant.append(item)

    if not relevant:

        return {
            "news_count": 0.0,
            "news_finbert_pos_mean": 0.0,
            "news_finbert_neg_mean": 0.0,
            "news_finbert_neu_mean": 1.0,
            "news_finbert_net_mean": 0.0,
            "news_finbert_net_std": 0.0,
            "news_recent_minutes": float(lookback_hours * 60),
        }

    scores = []
    minutes_ago = []

    for item in relevant:

        headline = str(item.get("headline", "") or "")
        summary = str(item.get("summary", "") or "")
        text = f"{headline}. {summary}".strip()

        score = finbert_scores(text)

        if not isinstance(score, dict):
            continue

        scores.append(score)

        minutes_ago.append(
            (bar_time - pd.to_datetime(item["published_at"], utc=True)).total_seconds() / 60.0
        )

    if not scores:

        return {
            "news_count": 0.0,
            "news_finbert_pos_mean": 0.0,
            "news_finbert_neg_mean": 0.0,
            "news_finbert_neu_mean": 1.0,
            "news_finbert_net_mean": 0.0,
            "news_finbert_net_std": 0.0,
            "news_recent_minutes": float(lookback_hours * 60),
        }

    pos = np.mean([x.get("positive", 0.0) for x in scores])
    neg = np.mean([x.get("negative", 0.0) for x in scores])
    neu = np.mean([x.get("neutral", 0.0) for x in scores])

    net_values = np.array([x.get("positive", 0.0) - x.get("negative", 0.0) for x in scores])

    return {
        "news_count": float(len(scores)),
        "news_finbert_pos_mean": float(pos),
        "news_finbert_neg_mean": float(neg),
        "news_finbert_neu_mean": float(neu),
        "news_finbert_net_mean": float(np.mean(net_values)),
        "news_finbert_net_std": float(np.std(net_values)) if len(net_values) > 1 else 0.0,
        "news_recent_minutes": float(min(minutes_ago)),
    }


def combine_features(row: pd.Series, news_features: dict) -> dict:

    base_cols = [
    "ret_1", "ret_3", "ret_5", "ret_15",
    "sma_diff", "ema_diff",
    "volatility_10", "volatility_30",
    "range_pct", "body_pct",
    "volume_ratio", "vol_ratio_short",
    "momentum_10", "momentum_20",
    "rsi_14", "trend_strength",
    "hour_utc", "minute_utc",
]

    x = {}

    for col in base_cols:

        val = row.get(col)

        if pd.isna(val) or np.isinf(val):
            return {}

        x[col] = float(val)

    regime = detect_regime(row)

    x.update(regime_features(regime))

    for key, value in news_features.items():

        if pd.isna(value) or np.isinf(value):
            return {}

        x[key] = float(value)

    return x
