import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest
from alpaca.data.enums import DataFeed
from .config import ALPACA_API_KEY, ALPACA_API_SECRET, NEWS_LIMIT

trading_client = TradingClient(ALPACA_API_KEY, ALPACA_API_SECRET, paper=True)
data_client = StockHistoricalDataClient(ALPACA_API_KEY, ALPACA_API_SECRET)
NEWS_URL = "https://data.alpaca.markets/v1beta1/news"


def safe_api_call(fn, *args, retries: int = 3, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - network dependent
            last_err = exc
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    raise last_err


def validate_bars(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("No se recibieron bars.")
    if "time" not in df.columns:
        raise ValueError("Falta columna 'time'.")

    out = df.copy()
    out["time"] = pd.to_datetime(out["time"], utc=True, errors="coerce")
    out = out.dropna(subset=["time"]).copy()
    out = out.drop_duplicates(subset=["time"]).copy()
    out = out.sort_values("time").reset_index(drop=True)

    needed = {"open", "high", "low", "close", "volume"}
    missing = needed - set(out.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    return out


def get_historical_bars(symbol: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=start_dt,
        end=end_dt,
        feed=DataFeed.IEX,
    )
    bars = safe_api_call(data_client.get_stock_bars, request)

    df = bars.df
    if df.empty:
        return pd.DataFrame()

    df = df.reset_index()

    if "symbol" in df.columns:
        df = df[df["symbol"] == symbol].copy()

    df = df.rename(columns={"timestamp": "time"})

    return validate_bars(df)


def get_recent_bars(symbol: str, minutes: int = 3000) -> pd.DataFrame:
    end = datetime.now(timezone.utc)
    start = end - timedelta(minutes=minutes)
    return get_historical_bars(symbol, start, end)


def _request_news_page(params: dict[str, Any]) -> dict[str, Any]:
    headers = {
        "APCA-API-KEY-ID": ALPACA_API_KEY,
        "APCA-API-SECRET-KEY": ALPACA_API_SECRET,
    }
    response = requests.get(NEWS_URL, headers=headers, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_historical_news(symbol: str, start_dt: datetime, end_dt: datetime, limit: int = NEWS_LIMIT) -> list[dict]:
    params = {
        "symbols": symbol,
        "start": pd.Timestamp(start_dt).tz_convert("UTC").isoformat(),
        "end": pd.Timestamp(end_dt).tz_convert("UTC").isoformat(),
        "limit": min(limit, 50),
        "sort": "asc",
    }
    items: list[dict] = []
    while True:
        payload = _request_news_page(params)
        page_news = payload.get("news", [])
        for item in page_news:
            row = dict(item)
            published = row.get("created_at") or row.get("updated_at") or row.get("published_at")
            row["published_at"] = pd.to_datetime(published, utc=True, errors="coerce")
            if pd.notna(row["published_at"]):
                items.append(row)
        next_page_token = payload.get("next_page_token")
        if not next_page_token:
            break
        params["page_token"] = next_page_token
    items.sort(key=lambda x: x["published_at"])
    return items



def fetch_recent_news(symbol: str, hours_back: int = 12, limit: int = NEWS_LIMIT) -> list[dict]:
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=hours_back)
    return fetch_historical_news(symbol, start, end, limit=limit)


def get_clock():
    return safe_api_call(trading_client.get_clock)


def get_open_orders(symbol: str | None = None):
    req = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol] if symbol else None)
    return safe_api_call(trading_client.get_orders, filter=req)


def has_open_order(symbol: str, side: str | None = None) -> bool:
    orders = get_open_orders(symbol)
    for order in orders:
        if side is None:
            return True
        if side.lower() in str(order.side).lower():
            return True
    return False
