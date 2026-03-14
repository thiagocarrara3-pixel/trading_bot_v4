import os
from pathlib import Path
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().with_name(".env")
load_dotenv(dotenv_path=ENV_PATH)


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except Exception:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except Exception:
        return default


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

ALPACA_API_KEY = os.getenv("ALPACA_API_KEY")
ALPACA_API_SECRET = os.getenv("ALPACA_API_SECRET")
BASE_URL = "https://paper-api.alpaca.markets"

SYMBOLS = [s.strip().upper() for s in os.getenv("SYMBOLS", "AAPL,MSFT,NVDA,AMZN").split(",") if s.strip()]
QTY = _get_int("QTY", 1)

CHECK_EVERY_SECONDS = _get_int("CHECK_EVERY_SECONDS", 5)

BUY_THRESHOLD = _get_float("BUY_THRESHOLD", 0.56)
SELL_THRESHOLD = _get_float("SELL_THRESHOLD", 0.44)

NEWS_LOOKBACK_HOURS = _get_int("NEWS_LOOKBACK_HOURS", 24)
NEWS_LIMIT = _get_int("NEWS_LIMIT", 50)

FINBERT_MODEL = os.getenv("FINBERT_MODEL", "ProsusAI/finbert")
USE_FINBERT = os.getenv("USE_FINBERT", "true").strip().lower() in {"1", "true", "yes", "si", "sí"}

REGIME_TREND_THRESHOLD = _get_float("REGIME_TREND_THRESHOLD", 0.002)
REGIME_VOL_THRESHOLD = _get_float("REGIME_VOL_THRESHOLD", 0.01)

STOP_LOSS_PCT = _get_float("STOP_LOSS_PCT", 0.02)
TAKE_PROFIT_PCT = _get_float("TAKE_PROFIT_PCT", 0.03)
TRAILING_STOP_PCT = _get_float("TRAILING_STOP_PCT", 0.015)

COOLDOWN_MINUTES = _get_int("COOLDOWN_MINUTES", 15)
MAX_DAILY_LOSS = _get_float("MAX_DAILY_LOSS", -50.0)

STATE_PATH = str(BASE_DIR / "state_live_v4.json")
LOG_PATH = str(BASE_DIR / "trading_log_v4.csv")

UNIVERSO_EMPRESAS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META",
    "GOOGL", "TSLA", "AMD", "NFLX", "JPM",
    "XOM", "KO", "DIS", "WMT", "BAC",
    "PFE", "NKE", "INTC", "QCOM", "CRM"
]
