import json
import os


def _default_metrics():
    return {
        "pred_total": 0,
        "pred_correct": 0,
        "wins": 0,
        "losses": 0,
        "closed_trades": 0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "equity": 0.0,
        "peak_equity": 0.0,
        "max_drawdown": 0.0,
    }


def _metrics_path(mode: str) -> str:
    if mode == "live":
        return "metrics_live_v4.json"
    return "metrics_backtest_v4.json"


def load_metrics(mode: str) -> dict:
    path = _metrics_path(mode)
    if not os.path.exists(path):
        return _default_metrics()

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return _default_metrics()

    metrics = _default_metrics()
    metrics.update(data)
    return metrics


def save_metrics(metrics: dict, mode: str):
    path = _metrics_path(mode)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def update_prediction_metrics(metrics: dict, prob_up: float, actual_up: bool) -> dict:
    metrics["pred_total"] = int(metrics.get("pred_total", 0)) + 1

    predicted_up = float(prob_up) >= 0.5
    if predicted_up == bool(actual_up):
        metrics["pred_correct"] = int(metrics.get("pred_correct", 0)) + 1

    return metrics


def update_trade_metrics(metrics: dict, pnl: float, symbol: str | None = None) -> dict:
    pnl = float(pnl)

    metrics["closed_trades"] = int(metrics.get("closed_trades", 0)) + 1
    metrics["equity"] = float(metrics.get("equity", 0.0)) + pnl

    if pnl >= 0:
        metrics["wins"] = int(metrics.get("wins", 0)) + 1
        metrics["gross_profit"] = float(metrics.get("gross_profit", 0.0)) + pnl
    else:
        metrics["losses"] = int(metrics.get("losses", 0)) + 1
        metrics["gross_loss"] = float(metrics.get("gross_loss", 0.0)) + abs(pnl)

    equity = float(metrics.get("equity", 0.0))
    peak_equity = float(metrics.get("peak_equity", 0.0))

    if equity > peak_equity:
        peak_equity = equity
        metrics["peak_equity"] = peak_equity

    drawdown = peak_equity - equity
    metrics["max_drawdown"] = max(float(metrics.get("max_drawdown", 0.0)), drawdown)

    return metrics


def summarize_metrics(metrics: dict) -> dict:
    pred_total = int(metrics.get("pred_total", 0))
    pred_correct = int(metrics.get("pred_correct", 0))
    wins = int(metrics.get("wins", 0))
    losses = int(metrics.get("losses", 0))
    closed_trades = int(metrics.get("closed_trades", 0))
    gross_profit = float(metrics.get("gross_profit", 0.0))
    gross_loss = float(metrics.get("gross_loss", 0.0))
    equity = float(metrics.get("equity", 0.0))
    max_drawdown = float(metrics.get("max_drawdown", 0.0))

    accuracy = (pred_correct / pred_total) if pred_total > 0 else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None
    win_rate = (wins / closed_trades * 100.0) if closed_trades > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "profit_factor": round(profit_factor, 4) if profit_factor is not None else None,
        "equity": round(equity, 2),
        "max_drawdown": round(max_drawdown, 2),
        "closed_trades": closed_trades,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 2),
    }