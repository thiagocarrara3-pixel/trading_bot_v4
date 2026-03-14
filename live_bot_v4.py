import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from .config import (
    BUY_THRESHOLD,
    CHECK_EVERY_SECONDS,
    QTY,
    SELL_THRESHOLD,
    STATE_PATH,
    SYMBOLS,
    LOG_PATH,
    NEWS_LOOKBACK_HOURS,
)
from .data_sources import (
    fetch_recent_news,
    get_clock,
    get_recent_bars,
    has_open_order,
    safe_api_call,
    trading_client,
)
from .features import build_market_features, build_news_snapshot, combine_features
from .metrics_tracker import (
    load_metrics,
    save_metrics,
    summarize_metrics,
    update_prediction_metrics,
    update_trade_metrics,
)
from .model_store import load_model, save_model
from .regimes import detect_regime
from .risk import (
    is_in_cooldown,
    market_allows_trading,
    market_today_str,
    risk_allows_new_trade,
    should_exit_fixed,
    should_exit_trailing,
    update_trailing_high,
)
from .strategy import decide_action

UTC = ZoneInfo("UTC")


def cargar_estado():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    return {
        "daily_date": market_today_str(),
        "symbols": {
            symbol: {
                "entry_price": None,
                "daily_realized_pnl": 0.0,
                "last_learn_timestamp": None,
                "last_order_timestamp": None,
                "highest_price_since_entry": None,
                "pending_prediction": None,
            }
            for symbol in SYMBOLS
        },
    }


def guardar_estado(state: dict):
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def resetear_dia(state: dict) -> dict:
    hoy = market_today_str()

    if state["daily_date"] != hoy:
        state["daily_date"] = hoy
        for estado_simbolo in state["symbols"].values():
            estado_simbolo["daily_realized_pnl"] = 0.0

    return state


def guardar_log(row: dict):
    df = pd.DataFrame([row])
    existe = os.path.exists(LOG_PATH)
    df.to_csv(LOG_PATH, mode="a", header=not existe, index=False, encoding="utf-8")


def obtener_posicion(symbol: str):
    posiciones = safe_api_call(trading_client.get_all_positions)

    for p in posiciones:
        if p.symbol == symbol:
            return {
                "qty": float(p.qty),
                "avg_entry_price": float(p.avg_entry_price),
            }

    return {"qty": 0.0, "avg_entry_price": None}


def reconciliar_estado_simbolo(estado_simbolo: dict, symbol: str):
    pos = obtener_posicion(symbol)
    qty = pos["qty"]
    avg = pos["avg_entry_price"]

    if qty > 0:
        estado_simbolo["entry_price"] = avg
        if estado_simbolo.get("highest_price_since_entry") is None:
            estado_simbolo["highest_price_since_entry"] = avg
    else:
        estado_simbolo["entry_price"] = None
        estado_simbolo["highest_price_since_entry"] = None

    return estado_simbolo


def enviar_compra(symbol: str, qty: int):
    req = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
    )
    return safe_api_call(trading_client.submit_order, order_data=req)


def enviar_venta(symbol: str, qty: int):
    req = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.DAY,
    )
    return safe_api_call(trading_client.submit_order, order_data=req)


def entrenamiento_inicial(symbol: str, model, feat_df: pd.DataFrame, news_items: list[dict]):
    limpio = feat_df.dropna().copy()

    if len(limpio) < 120:
        return model

    for i in range(len(limpio) - 1):
        row = limpio.iloc[i]

        news_features = build_news_snapshot(
            news_items,
            row["time"],
            lookback_hours=NEWS_LOOKBACK_HOURS,
        )

        x = combine_features(row, news_features)

        if not x:
            continue

        y = bool(int(row["target_up_next_bar"]))
        model.learn_one(x, y)

    save_model(symbol, model)
    return model


def mostrar_estado_ia(symbol: str, precio: float, prob_up: float, regime: str):
    print(f"\n[{symbol}]")
    print(f"Precio actual: {precio:.2f} USD")
    print(f"Probabilidad de suba: {prob_up:.3f}")
    print(f"Régimen de mercado: {regime}")


def mostrar_decision_ia(symbol: str, accion: str, motivo: str):
    traduccion = {
        "buy": "COMPRAR",
        "sell": "VENDER",
        "hold": "MANTENER",
    }

    accion_es = traduccion.get(accion, accion.upper())

    print(f"Decisión IA: {accion_es}")
    print(f"Motivo: {motivo}")


def mostrar_operacion(
    tipo: str,
    symbol: str,
    qty: float,
    precio: float,
    pnl: float | None = None,
    motivo: str | None = None,
):
    print("\n==============================")
    print(f"OPERACIÓN: {tipo}")
    print(f"Símbolo: {symbol}")
    print(f"Cantidad: {qty}")
    print(f"Precio: {precio:.2f} USD")
    if pnl is not None:
        print(f"Resultado: {pnl:.2f} USD")
    if motivo:
        print(f"Motivo: {motivo}")
    print("==============================")


def mostrar_resumen(metrics: dict):
    wins = int(metrics.get("wins", 0) or 0)
    losses = int(metrics.get("losses", 0) or 0)
    win_rate = float(metrics.get("win_rate", 0.0) or 0.0)
    equity = float(metrics.get("equity", 0.0) or 0.0)
    closed = int(metrics.get("closed_trades", 0) or 0)

    print("\n===== RESUMEN DEL BOT =====")
    print(f"Operaciones cerradas: {closed}")
    print(f"Ganadas: {wins}")
    print(f"Perdidas: {losses}")
    print(f"Porcentaje de acierto: {win_rate:.2f}%")
    print(f"Ganancia total: {equity:.2f} USD")
    print("===========================\n")


def mostrar_resumen_diario(state: dict):
    total_diario = 0.0

    for estado_simbolo in state["symbols"].values():
        total_diario += float(estado_simbolo.get("daily_realized_pnl", 0.0) or 0.0)

    print("===== RESUMEN DIARIO =====")
    if total_diario > 0:
        print(f"HOY VAS GANANDO: +{total_diario:.2f} USD")
    elif total_diario < 0:
        print(f"HOY VAS PERDIENDO: {total_diario:.2f} USD")
    else:
        print("HOY ESTÁS EN 0.00 USD")
    print("==========================\n")


def run():
    state = cargar_estado()
    metrics = load_metrics("live")
    models = {symbol: load_model(symbol) for symbol in SYMBOLS}

    print("Iniciando bot...\n")

    for symbol in SYMBOLS:
        state["symbols"].setdefault(
            symbol,
            {
                "entry_price": None,
                "daily_realized_pnl": 0.0,
                "last_learn_timestamp": None,
                "last_order_timestamp": None,
                "highest_price_since_entry": None,
                "pending_prediction": None,
            },
        )

        state["symbols"][symbol] = reconciliar_estado_simbolo(
            state["symbols"][symbol],
            symbol,
        )

        try:
            bars = get_recent_bars(symbol)
            feats = build_market_features(bars)
            news = fetch_recent_news(symbol, hours_back=NEWS_LOOKBACK_HOURS)

            models[symbol] = entrenamiento_inicial(
                symbol,
                models[symbol],
                feats,
                news,
            )

            print(f"Inicialización correcta para {symbol} | barras: {len(feats)}")

        except Exception as exc:
            import traceback
            print(f"Error al iniciar {symbol}: {exc}")
            traceback.print_exc()

    while True:
        try:
            clock = get_clock()

            if not market_allows_trading(clock):
                print("Mercado fuera del horario configurado.")
                time.sleep(CHECK_EVERY_SECONDS)
                continue

            state = resetear_dia(state)

            for symbol in SYMBOLS:
                estado_simbolo = state["symbols"][symbol]

                try:
                    bars = get_recent_bars(symbol)
                    feats = build_market_features(bars)
                    news = fetch_recent_news(symbol, hours_back=NEWS_LOOKBACK_HOURS)

                    limpio = feats.dropna().copy()

                    if len(limpio) < 3:
                        continue

                    learn_row = limpio.iloc[-2]
                    learn_row_time = str(learn_row["time"])

                    if estado_simbolo["last_learn_timestamp"] != learn_row_time:
                        pending = estado_simbolo.get("pending_prediction")

                        if pending and str(pending["bar_time"]) == str(learn_row["time"]):
                            metrics = update_prediction_metrics(
                                metrics,
                                float(pending["prob_up"]),
                                bool(int(learn_row["target_up_next_bar"])),
                            )
                            estado_simbolo["pending_prediction"] = None

                        news_features = build_news_snapshot(
                            news,
                            learn_row["time"],
                            lookback_hours=NEWS_LOOKBACK_HOURS,
                        )

                        x = combine_features(learn_row, news_features)

                        if x:
                            target = bool(int(learn_row["target_up_next_bar"]))
                            models[symbol].learn_one(x, target)
                            estado_simbolo["last_learn_timestamp"] = learn_row_time
                            save_model(symbol, models[symbol])

                    row = limpio.iloc[-1]

                    news_features = build_news_snapshot(
                        news,
                        row["time"],
                        lookback_hours=NEWS_LOOKBACK_HOURS,
                    )

                    x_now = combine_features(row, news_features)

                    if not x_now:
                        continue

                    current_price = float(row["close"])
                    regime = detect_regime(row)

                    proba = models[symbol].predict_proba_one(x_now)
                    prob_up = float(proba.get(True, 0.5)) if isinstance(proba, dict) else 0.5

                    mostrar_estado_ia(symbol, current_price, prob_up, regime)

                    estado_simbolo["pending_prediction"] = {
                        "bar_time": str(row["time"]),
                        "prob_up": prob_up,
                    }

                    pos = obtener_posicion(symbol)
                    qty = pos["qty"]
                    avg = pos["avg_entry_price"]

                    if qty > 0:
                        update_trailing_high(estado_simbolo, current_price)

                    action, reason = "hold", "no_signal"

                    if qty > 0 and not has_open_order(symbol):
                        fixed_exit, fixed_reason = should_exit_fixed(avg, current_price)
                        trail_exit, trail_reason = should_exit_trailing(estado_simbolo, current_price)

                        if fixed_exit or trail_exit:
                            enviar_venta(symbol, int(qty))

                            pnl = (current_price - avg) * qty
                            metrics = update_trade_metrics(metrics, pnl, symbol=symbol)

                            estado_simbolo["daily_realized_pnl"] += pnl
                            estado_simbolo["entry_price"] = None
                            estado_simbolo["highest_price_since_entry"] = None
                            estado_simbolo["last_order_timestamp"] = datetime.now(UTC).isoformat()

                            action, reason = "sell", fixed_reason or trail_reason

                            mostrar_operacion(
                                tipo="VENTA",
                                symbol=symbol,
                                qty=qty,
                                precio=current_price,
                                pnl=pnl,
                                motivo=reason,
                            )

                    if action == "hold":
                        if has_open_order(symbol):
                            reason = "open_order_exists"

                        elif is_in_cooldown(estado_simbolo.get("last_order_timestamp")):
                            reason = "cooldown"

                        else:
                            next_action, next_reason = decide_action(
                                prob_up,
                                qty,
                                regime,
                                BUY_THRESHOLD,
                                SELL_THRESHOLD,
                            )

                            mostrar_decision_ia(symbol, next_action, next_reason)

                            if next_action == "buy" and risk_allows_new_trade(estado_simbolo["daily_realized_pnl"]):
                                enviar_compra(symbol, QTY)

                                estado_simbolo["entry_price"] = current_price
                                estado_simbolo["highest_price_since_entry"] = current_price
                                estado_simbolo["last_order_timestamp"] = datetime.now(UTC).isoformat()

                                action, reason = "buy", next_reason

                                mostrar_operacion(
                                    tipo="COMPRA",
                                    symbol=symbol,
                                    qty=QTY,
                                    precio=current_price,
                                    motivo=next_reason,
                                )

                            elif next_action == "sell" and qty > 0:
                                enviar_venta(symbol, int(qty))

                                pnl = (current_price - avg) * qty
                                metrics = update_trade_metrics(metrics, pnl, symbol=symbol)

                                estado_simbolo["daily_realized_pnl"] += pnl
                                estado_simbolo["entry_price"] = None
                                estado_simbolo["highest_price_since_entry"] = None
                                estado_simbolo["last_order_timestamp"] = datetime.now(UTC).isoformat()

                                action, reason = "sell", next_reason

                                mostrar_operacion(
                                    tipo="VENTA",
                                    symbol=symbol,
                                    qty=qty,
                                    precio=current_price,
                                    pnl=pnl,
                                    motivo=reason,
                                )

                    guardar_log(
                        {
                            "timestamp": datetime.now(UTC).isoformat(),
                            "symbol": symbol,
                            "bar_time": str(row["time"]),
                            "close": current_price,
                            "prob_up": prob_up,
                            "regime": regime,
                            "position_qty": qty,
                            "action": action,
                            "reason": reason,
                            "metrics": summarize_metrics(metrics),
                        }
                    )

                except Exception as exc:
                    import traceback
                    print(f"Error en el ciclo de {symbol}: {exc}")
                    traceback.print_exc()

            save_metrics(metrics, "live")
            guardar_estado(state)

            resumen = summarize_metrics(metrics)
            print("MÉTRICAS →", resumen)
            mostrar_resumen(resumen)
            mostrar_resumen_diario(state)

        except Exception as exc:
            import traceback
            print(f"Error en el ciclo principal: {exc}")
            traceback.print_exc()

        time.sleep(CHECK_EVERY_SECONDS)


if __name__ == "__main__":
    run()
