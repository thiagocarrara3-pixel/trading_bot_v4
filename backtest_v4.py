from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .config import (
    BUY_THRESHOLD,
    COMMISSION_PER_SHARE,
    MIN_COMMISSION_PER_ORDER,
    NEWS_LOOKBACK_HOURS,
    QTY,
    SELL_THRESHOLD,
    SLIPPAGE_BPS,
    STOP_LOSS_PCT,
    SYMBOLS,
    TAKE_PROFIT_PCT,
    TRAILING_STOP_PCT,
)
from .data_sources import fetch_historical_news, get_historical_bars
from .features import build_market_features, build_news_snapshot, combine_features
from .metrics_tracker import fresh_metrics, save_metrics, summarize_metrics, update_prediction_metrics, update_trade_metrics
from .model_store import create_model
from .regimes import detect_regime
from .strategy import decide_action


@dataclass
class FoldResult:
    symbol: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    summary: dict


def apply_execution_costs(price: float, side: str, qty: int) -> tuple[float, float]:
    slip = price * (SLIPPAGE_BPS / 10000.0)
    exec_price = price + slip if side == "buy" else price - slip
    commission = max(MIN_COMMISSION_PER_ORDER, COMMISSION_PER_SHARE * qty)
    return exec_price, commission


def run_symbol_fold(symbol: str, train_start, train_end, test_start, test_end) -> FoldResult:
    train_bars = get_historical_bars(symbol, train_start, train_end)
    test_bars = get_historical_bars(symbol, test_start, test_end)
    if train_bars.empty or test_bars.empty:
        return FoldResult(symbol, str(train_start), str(train_end), str(test_start), str(test_end), {"error": "sin_datos"})

    all_news = fetch_historical_news(symbol, train_start, test_end)
    train_df = build_market_features(train_bars).dropna().reset_index(drop=True)
    test_df = build_market_features(test_bars).dropna().reset_index(drop=True)

    model = create_model()
    metrics = fresh_metrics()

    for i in range(len(train_df) - 1):
        row = train_df.iloc[i]
        news_features = build_news_snapshot(all_news, row["time"], lookback_hours=NEWS_LOOKBACK_HOURS)
        x = combine_features(row, news_features)
        if not x:
            continue
        model.learn_one(x, bool(int(row["target_up_next_bar"])))

    position_qty = 0
    entry_price = None
    highest_price = None

    for i in range(len(test_df) - 1):
        row = test_df.iloc[i]
        news_features = build_news_snapshot(all_news, row["time"], lookback_hours=NEWS_LOOKBACK_HOURS)
        x = combine_features(row, news_features)
        if not x:
            continue

        prob_up = float(model.predict_proba_one(x).get(True, 0.5))
        y_true = bool(int(row["target_up_next_bar"]))
        metrics = update_prediction_metrics(metrics, prob_up, y_true)

        current_price = float(row["close"])
        regime = detect_regime(row)

        if position_qty > 0:
            highest_price = current_price if highest_price is None else max(highest_price, current_price)
            stop_price = entry_price * (1 - STOP_LOSS_PCT)
            take_price = entry_price * (1 + TAKE_PROFIT_PCT)
            trailing_price = highest_price * (1 - TRAILING_STOP_PCT)
            if current_price <= stop_price or current_price >= take_price or current_price <= trailing_price:
                exit_exec, exit_comm = apply_execution_costs(current_price, "sell", position_qty)
                gross = (exit_exec - entry_price) * position_qty
                net = gross - exit_comm
                metrics = update_trade_metrics(metrics, net, symbol=symbol)
                position_qty = 0
                entry_price = None
                highest_price = None

        action, _ = decide_action(prob_up, position_qty, regime, BUY_THRESHOLD, SELL_THRESHOLD)
        if action == "buy" and position_qty == 0:
            buy_exec, buy_comm = apply_execution_costs(current_price, "buy", QTY)
            entry_price = buy_exec + (buy_comm / QTY)
            position_qty = QTY
            highest_price = current_price
        elif action == "sell" and position_qty > 0:
            exit_exec, exit_comm = apply_execution_costs(current_price, "sell", position_qty)
            gross = (exit_exec - entry_price) * position_qty
            net = gross - exit_comm
            metrics = update_trade_metrics(metrics, net, symbol=symbol)
            position_qty = 0
            entry_price = None
            highest_price = None

        model.learn_one(x, y_true)

    return FoldResult(symbol, str(train_start), str(train_end), str(test_start), str(test_end), summarize_metrics(metrics))


def walk_forward_backtest(days_total: int = 60, train_days: int = 20, test_days: int = 5):
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_total)
    overall = fresh_metrics()
    folds: list[FoldResult] = []

    for symbol in SYMBOLS:
        fold_train_start = start_dt
        while True:
            fold_train_end = fold_train_start + timedelta(days=train_days)
            fold_test_end = fold_train_end + timedelta(days=test_days)
            if fold_test_end > end_dt:
                break
            fold = run_symbol_fold(symbol, fold_train_start, fold_train_end, fold_train_end, fold_test_end)
            folds.append(fold)
            summary = fold.summary
            if "equity" in summary:
                overall["folds"].append({
                    "symbol": fold.symbol,
                    "train_start": fold.train_start,
                    "train_end": fold.train_end,
                    "test_start": fold.test_start,
                    "test_end": fold.test_end,
                    "summary": summary,
                })
            fold_train_start = fold_train_start + timedelta(days=test_days)

    save_metrics(overall, "backtest")
    return folds


if __name__ == "__main__":
    results = walk_forward_backtest(days_total=60, train_days=20, test_days=5)
    for fold in results:
        print(fold)
