from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .config import (
    COOLDOWN_MINUTES,
    MAX_DAILY_LOSS_USD,
    SESSION_END,
    SESSION_START,
    STOP_LOSS_PCT,
    TAKE_PROFIT_PCT,
    TRAILING_STOP_PCT,
)

UTC = ZoneInfo("UTC")
NY = ZoneInfo("America/New_York")


def parse_hhmm(text: str):
    hh, mm = text.split(":")
    return int(hh), int(mm)


def market_today_str() -> str:
    return datetime.now(NY).date().isoformat()


def is_within_user_session(now_et: datetime) -> bool:
    sh, sm = parse_hhmm(SESSION_START)
    eh, em = parse_hhmm(SESSION_END)
    start_dt = now_et.replace(hour=sh, minute=sm, second=0, microsecond=0)
    end_dt = now_et.replace(hour=eh, minute=em, second=0, microsecond=0)
    return start_dt <= now_et <= end_dt


def market_allows_trading(clock) -> bool:
    now_et = clock.timestamp.astimezone(NY)
    return bool(clock.is_open) and is_within_user_session(now_et)


def is_in_cooldown(last_order_ts_iso: str | None) -> bool:
    if not last_order_ts_iso:
        return False
    last_dt = datetime.fromisoformat(last_order_ts_iso)
    return datetime.now(UTC) < last_dt + timedelta(minutes=COOLDOWN_MINUTES)


def risk_allows_new_trade(daily_realized_pnl: float) -> bool:
    return daily_realized_pnl > -MAX_DAILY_LOSS_USD


def should_exit_fixed(entry_price: float | None, current_price: float):
    if entry_price is None:
        return False, None
    change = current_price / entry_price - 1
    if change <= -STOP_LOSS_PCT:
        return True, "stop_loss"
    if change >= TAKE_PROFIT_PCT:
        return True, "take_profit"
    return False, None


def update_trailing_high(state: dict, current_price: float):
    hp = state.get("highest_price_since_entry")
    if hp is None or current_price > hp:
        state["highest_price_since_entry"] = current_price
    return state


def should_exit_trailing(state: dict, current_price: float):
    highest = state.get("highest_price_since_entry")
    if highest is None:
        return False, None
    if current_price <= highest * (1 - TRAILING_STOP_PCT):
        return True, "trailing_stop"
    return False, None
