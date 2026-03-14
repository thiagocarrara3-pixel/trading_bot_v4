def decide_action(prob_up: float, position_qty: float, regime: str, buy_threshold: float, sell_threshold: float):
    # Si ya tengo posición abierta
    if position_qty > 0:
        # Si la probabilidad cae mucho, vendo
        if prob_up <= sell_threshold:
            return "sell", f"salida_probabilidad_baja_{regime}"

        # En mercado bajista, salir antes
        if regime == "downtrend" and prob_up < 0.50:
            return "sell", "salida_por_tendencia_bajista"

        # En alta volatilidad, salir si no hay suficiente confirmación
        if regime == "high_vol" and prob_up < (sell_threshold + 0.03):
            return "sell", "salida_por_volatilidad_alta"

        return "hold", f"mantener_posicion_{regime}"

    # Si no tengo posición abierta
    if regime == "downtrend":
        return "hold", "sin_entrada_mercado_bajista"

    if regime == "range":
        # En rango pido señal un poco más fuerte
        if prob_up >= buy_threshold + 0.03:
            return "buy", "entrada_fuerte_en_rango"
        return "hold", "sin_senal_en_rango"

    if regime == "high_vol":
        # En volatilidad alta, compro solo con señal más clara
        if prob_up >= buy_threshold + 0.05:
            return "buy", "entrada_con_confirmacion_en_volatilidad_alta"
        return "hold", "sin_confirmacion_en_volatilidad_alta"

    if regime == "uptrend":
        # En tendencia alcista, permito entradas un poco más rápido
        if prob_up >= buy_threshold:
            return "buy", "entrada_en_tendencia_alcista"
        return "hold", "sin_confirmacion_alcista"

    # Caso general por si aparece otro régimen
    if prob_up >= buy_threshold:
        return "buy", "entrada_general"
    if prob_up <= sell_threshold and position_qty > 0:
        return "sell", "salida_general"

    return "hold", "sin_senal"
