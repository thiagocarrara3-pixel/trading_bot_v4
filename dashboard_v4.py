import json
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "metrics_live_v4.json"
STATE_PATH = BASE_DIR / "state_live_v4.json"
LOG_PATH = BASE_DIR / "trading_log_v4.csv"

st.set_page_config(page_title="Panel del Bot de Trading", layout="wide")

segundos = st.sidebar.slider("Actualizar cada (segundos)", min_value=3, max_value=60, value=5, step=1)
st.sidebar.caption("Este panel se vuelve a cargar automáticamente.")
st.markdown(
    f"""
    <script>
    setTimeout(function() {{ window.location.reload(); }}, {segundos * 1000});
    </script>
    """,
    unsafe_allow_html=True,
)

st.title("📈 Panel del Bot de Trading")
st.caption("Vista simple, ordenada y en español para seguir el estado del bot, las inversiones y los resultados.")


def cargar_json(path: Path, default: dict | None = None):
    if default is None:
        default = {}
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def cargar_logs(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        return df
    except Exception:
        return pd.DataFrame()


def resultado_diario(state: dict) -> float:
    total = 0.0
    for _, info in state.get("symbols", {}).items():
        total += float(info.get("daily_realized_pnl", 0.0) or 0.0)
    return total


def ultima_accion(logs: pd.DataFrame) -> str:
    if logs.empty or "action" not in logs.columns:
        return "Sin datos"
    ordenado = logs.sort_values("timestamp", ascending=False)
    val = str(ordenado.iloc[0]["action"]).lower()
    return {
        "buy": "🟢 COMPRA",
        "sell": "🔴 VENTA",
        "hold": "🟡 MANTENER",
    }.get(val, val.upper())


def ultima_probabilidad(logs: pd.DataFrame) -> float:
    if logs.empty or "prob_up" not in logs.columns:
        return 0.0
    try:
        return float(logs.sort_values("timestamp", ascending=False).iloc[0]["prob_up"])
    except Exception:
        return 0.0


def ultimo_regimen(logs: pd.DataFrame) -> str:
    if logs.empty or "regime" not in logs.columns:
        return "Sin datos"
    try:
        return str(logs.sort_values("timestamp", ascending=False).iloc[0]["regime"])
    except Exception:
        return "Sin datos"


def ultimo_precio_por_simbolo(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty or not {"symbol", "close", "timestamp"}.issubset(set(logs.columns)):
        return pd.DataFrame()
    df = logs.sort_values("timestamp").groupby("symbol", as_index=False).tail(1)
    return df[["symbol", "close", "timestamp"]].rename(
        columns={"symbol": "Símbolo", "close": "Último precio", "timestamp": "Actualizado"}
    )


def posiciones_abiertas_desde_estado(state: dict) -> pd.DataFrame:
    symbols_state = state.get("symbols", {})
    filas = []
    for symbol, info in symbols_state.items():
        entry = info.get("entry_price")
        filas.append(
            {
                "Símbolo": symbol,
                "Precio de entrada": entry,
                "PnL diario": info.get("daily_realized_pnl"),
                "Última orden": info.get("last_order_timestamp"),
                "Último aprendizaje": info.get("last_learn_timestamp"),
                "Posición abierta": "Sí" if entry not in (None, "", 0) else "No",
            }
        )
    return pd.DataFrame(filas)


def curva_ganancia(logs: pd.DataFrame, ganancia_total: float) -> pd.DataFrame:
    if logs.empty or "timestamp" not in logs.columns:
        return pd.DataFrame()
    df = logs.sort_values("timestamp").copy()
    if "action" in df.columns:
        df["evento"] = df["action"].map({"buy": 0, "sell": 1}).fillna(0)
        acumulados = []
        ventas = int(df["evento"].sum())
        if ventas <= 0:
            df["ganancia_visual"] = 0.0
        else:
            paso = ganancia_total / ventas if ventas else 0.0
            total = 0.0
            for ev in df["evento"]:
                if ev == 1:
                    total += paso
                acumulados.append(total)
            if len(acumulados) < len(df):
                acumulados += [total] * (len(df) - len(acumulados))
            df["ganancia_visual"] = acumulados[: len(df)]
        return df[["timestamp", "ganancia_visual"]].set_index("timestamp")
    return pd.DataFrame()


def historial_operaciones(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty or "action" not in logs.columns:
        return pd.DataFrame()
    ops = logs[logs["action"].isin(["buy", "sell"])].copy()
    if ops.empty:
        return pd.DataFrame()
    columnas = [c for c in ["timestamp", "symbol", "close", "action", "reason", "prob_up", "regime"] if c in ops.columns]
    ops = ops[columnas].sort_values("timestamp", ascending=False)
    return ops.rename(
        columns={
            "timestamp": "Fecha y hora",
            "symbol": "Símbolo",
            "close": "Precio",
            "action": "Acción",
            "reason": "Motivo",
            "prob_up": "Probabilidad",
            "regime": "Régimen",
        }
    )


def construir_paneles_por_inversion(logs: pd.DataFrame, state: dict) -> list[dict]:
    symbols_state = state.get("symbols", {})
    simbolos = set(symbols_state.keys())
    if not logs.empty and "symbol" in logs.columns:
        simbolos.update(logs["symbol"].dropna().astype(str).unique().tolist())

    paneles = []
    for simbolo in sorted(simbolos):
        df = logs[logs["symbol"] == simbolo].copy() if (not logs.empty and "symbol" in logs.columns) else pd.DataFrame()
        info = symbols_state.get(simbolo, {})

        ultimo_precio = None
        ultima_prob = None
        ultimo_reg = "Sin datos"
        ultima_acc = "Sin datos"
        ultima_hora = None

        if not df.empty:
            df = df.sort_values("timestamp")
            ultimo = df.iloc[-1]
            ultimo_precio = float(ultimo["close"]) if "close" in df.columns else None
            ultima_prob = float(ultimo["prob_up"]) if "prob_up" in df.columns else None
            ultimo_reg = str(ultimo["regime"]) if "regime" in df.columns else "Sin datos"
            ultima_acc = str(ultimo["action"]) if "action" in df.columns else "Sin datos"
            ultima_hora = ultimo["timestamp"] if "timestamp" in df.columns else None

        compras = int((df["action"] == "buy").sum()) if (not df.empty and "action" in df.columns) else 0
        ventas = int((df["action"] == "sell").sum()) if (not df.empty and "action" in df.columns) else 0
        decisiones = len(df)

        precio_entrada = info.get("entry_price")
        pnl_diario = float(info.get("daily_realized_pnl", 0.0) or 0.0)
        posicion_abierta = precio_entrada not in (None, "", 0)

        paneles.append(
            {
                "simbolo": simbolo,
                "df": df,
                "ultimo_precio": ultimo_precio,
                "ultima_prob": ultima_prob,
                "ultimo_reg": ultimo_reg,
                "ultima_acc": ultima_acc,
                "ultima_hora": ultima_hora,
                "compras": compras,
                "ventas": ventas,
                "decisiones": decisiones,
                "precio_entrada": precio_entrada,
                "pnl_diario": pnl_diario,
                "posicion_abierta": posicion_abierta,
                "ultima_orden": info.get("last_order_timestamp"),
                "ultimo_aprendizaje": info.get("last_learn_timestamp"),
            }
        )
    return paneles


def texto_accion(accion: str) -> str:
    mapa = {
        "buy": "🟢 COMPRA",
        "sell": "🔴 VENTA",
        "hold": "🟡 MANTENER",
    }
    return mapa.get(str(accion).lower(), str(accion))


def clasificar_oportunidad(prob: float | None, regimen: str) -> tuple[str, str]:
    if prob is None:
        return "Sin dato", "No se puede evaluar todavía"

    if prob >= 0.62 and regimen == "uptrend":
        return "🟢 Invertir", "Probabilidad alta y tendencia alcista"

    if prob >= 0.55 and regimen in ["uptrend", "range"]:
        return "🟡 Vigilar", "Hay señal interesante pero no totalmente confirmada"

    if prob <= 0.45 or regimen == "downtrend":
        return "🔴 No invertir", "Señal débil o tendencia bajista"

    if regimen == "high_vol":
        return "🟠 Cautela", "Alta volatilidad, conviene confirmar mejor"

    return "🟡 Vigilar", "Situación intermedia"


def construir_selector_inversion(paneles: list[dict]) -> pd.DataFrame:
    filas = []

    for panel in paneles:
        recomendacion, motivo = clasificar_oportunidad(
            panel["ultima_prob"],
            panel["ultimo_reg"]
        )

        filas.append(
            {
                "Símbolo": panel["simbolo"],
                "Último precio": panel["ultimo_precio"],
                "Probabilidad": panel["ultima_prob"],
                "Régimen": panel["ultimo_reg"],
                "PnL diario": panel["pnl_diario"],
                "Recomendación": recomendacion,
                "Motivo": motivo,
            }
        )

    return pd.DataFrame(filas)


def construir_ranking_inversiones(paneles: list[dict]) -> pd.DataFrame:
    filas = []

    for panel in paneles:
        prob = panel["ultima_prob"]
        regimen = panel["ultimo_reg"]

        if prob is None:
            semaforo = "Sin dato"
        elif prob >= 0.60 and regimen == "uptrend":
            semaforo = "🟢 Interesante"
        elif prob <= 0.40 or regimen == "downtrend":
            semaforo = "🔴 Débil"
        else:
            semaforo = "🟡 Neutral"

        filas.append(
            {
                "Símbolo": panel["simbolo"],
                "Último precio": panel["ultimo_precio"],
                "Probabilidad": panel["ultima_prob"],
                "Régimen": panel["ultimo_reg"],
                "PnL diario": panel["pnl_diario"],
                "Compras": panel["compras"],
                "Ventas": panel["ventas"],
                "Posición abierta": "Sí" if panel["posicion_abierta"] else "No",
                "Señal": semaforo,
            }
        )

    return pd.DataFrame(filas)


def generar_analisis_automatico(ranking: pd.DataFrame) -> list[str]:
    mensajes = []

    if ranking.empty:
        return ["Todavía no hay suficientes datos para generar un análisis automático."]

    ranking_ordenado = ranking.sort_values("PnL diario", ascending=False).reset_index(drop=True)

    mejor = ranking_ordenado.iloc[0]
    peor = ranking_ordenado.iloc[-1]

    mensajes.append(
        f"La inversión más fuerte del momento es {mejor['Símbolo']} con un PnL diario de {float(mejor['PnL diario']):.2f} USD."
    )

    mensajes.append(
        f"La inversión más débil del momento es {peor['Símbolo']} con un PnL diario de {float(peor['PnL diario']):.2f} USD."
    )

    interesantes = ranking_ordenado[ranking_ordenado["Señal"] == "🟢 Interesante"]
    debiles = ranking_ordenado[ranking_ordenado["Señal"] == "🔴 Débil"]
    abiertas = ranking_ordenado[ranking_ordenado["Posición abierta"] == "Sí"]

    if not interesantes.empty:
        lista = ", ".join(interesantes["Símbolo"].astype(str).tolist())
        mensajes.append(f"Las inversiones que hoy muestran una señal más interesante son: {lista}.")

    if not debiles.empty:
        lista = ", ".join(debiles["Símbolo"].astype(str).tolist())
        mensajes.append(f"Las inversiones que conviene mirar con más cuidado porque están débiles son: {lista}.")

    if not abiertas.empty:
        lista = ", ".join(abiertas["Símbolo"].astype(str).tolist())
        mensajes.append(f"Actualmente hay posición abierta en: {lista}.")
    else:
        mensajes.append("Actualmente no hay posiciones abiertas registradas.")

    prob_validas = ranking_ordenado.dropna(subset=["Probabilidad"])
    if not prob_validas.empty:
        top_prob = prob_validas.sort_values("Probabilidad", ascending=False).iloc[0]
        mensajes.append(
            f"La mayor probabilidad reciente de suba la tiene {top_prob['Símbolo']} con {float(top_prob['Probabilidad']):.3f}."
        )

    return mensajes


def generar_recomendacion_destacada(ranking: pd.DataFrame) -> dict:
    if ranking.empty:
        return {
            "titulo": "Todavía no hay recomendación disponible",
            "detalle": "No hay suficientes datos para elegir una inversión destacada.",
            "tipo": "info",
        }

    candidatos = ranking.dropna(subset=["Probabilidad"]).copy()

    if candidatos.empty:
        return {
            "titulo": "Todavía no hay recomendación disponible",
            "detalle": "Faltan probabilidades recientes para construir una recomendación.",
            "tipo": "info",
        }

    candidatos = candidatos.sort_values(
        by=["Probabilidad", "PnL diario"],
        ascending=[False, False],
    ).reset_index(drop=True)

    mejor = candidatos.iloc[0]

    simbolo = str(mejor["Símbolo"])
    prob = float(mejor["Probabilidad"])
    pnl = float(mejor["PnL diario"])
    regimen = str(mejor["Régimen"])
    senal = str(mejor["Señal"])

    if senal == "🟢 Interesante":
        return {
            "titulo": f"Inversión destacada: {simbolo}",
            "detalle": (
                f"Es la mejor candidata para mirar ahora mismo. "
                f"Tiene probabilidad reciente de suba de {prob:.3f}, "
                f"régimen {regimen} y PnL diario de {pnl:.2f} USD."
            ),
            "tipo": "success",
        }

    if senal == "🔴 Débil":
        return {
            "titulo": f"Señal débil: {simbolo}",
            "detalle": (
                f"Ahora mismo no parece una inversión atractiva. "
                f"Tiene probabilidad reciente de {prob:.3f}, "
                f"régimen {regimen} y PnL diario de {pnl:.2f} USD."
            ),
            "tipo": "error",
        }

    return {
        "titulo": f"Inversión a vigilar: {simbolo}",
        "detalle": (
            f"Todavía no es una señal fuerte, pero conviene seguirla. "
            f"Probabilidad reciente de suba: {prob:.3f}, "
            f"régimen {regimen}, PnL diario: {pnl:.2f} USD."
        ),
        "tipo": "warning",
    }


metrics = cargar_json(METRICS_PATH, {})
state = cargar_json(STATE_PATH, {"symbols": {}})
logs = cargar_logs(LOG_PATH)
paneles = construir_paneles_por_inversion(logs, state)

opciones_simbolos = ["Todos"]
if not logs.empty and "symbol" in logs.columns:
    opciones_simbolos += sorted(logs["symbol"].dropna().astype(str).unique().tolist())
simbolo_elegido = st.sidebar.selectbox("Filtrar por símbolo", options=opciones_simbolos)

if simbolo_elegido != "Todos" and not logs.empty and "symbol" in logs.columns:
    logs_vista = logs[logs["symbol"] == simbolo_elegido].copy()
else:
    logs_vista = logs.copy()

ganadas = int(metrics.get("wins", 0) or 0)
perdidas = int(metrics.get("losses", 0) or 0)
win_rate = float(metrics.get("win_rate", 0.0) or 0.0)
ganancia_total = float(metrics.get("equity", 0.0) or 0.0)
trades_cerrados = int(metrics.get("closed_trades", 0) or 0)
profit_factor = metrics.get("profit_factor", None)
resultado_hoy = resultado_diario(state)
max_drawdown = float(metrics.get("max_drawdown", 0.0) or 0.0)
accion_actual = ultima_accion(logs_vista)
prob_actual = ultima_probabilidad(logs_vista)
regimen_actual = ultimo_regimen(logs_vista)

ranking = construir_ranking_inversiones(paneles)
recomendacion = generar_recomendacion_destacada(ranking)
selector_df = construir_selector_inversion(paneles)

st.subheader("Recomendación automática")

if recomendacion["tipo"] == "success":
    st.success(f"**{recomendacion['titulo']}**\n\n{recomendacion['detalle']}")
elif recomendacion["tipo"] == "error":
    st.error(f"**{recomendacion['titulo']}**\n\n{recomendacion['detalle']}")
elif recomendacion["tipo"] == "warning":
    st.warning(f"**{recomendacion['titulo']}**\n\n{recomendacion['detalle']}")
else:
    st.info(f"**{recomendacion['titulo']}**\n\n{recomendacion['detalle']}")

st.divider()

st.subheader("Selector de inversión")

if not selector_df.empty:
    selector_df = selector_df.sort_values(
        by=["Probabilidad", "PnL diario"],
        ascending=[False, False]
    )

    st.dataframe(selector_df, use_container_width=True)

    mejores = selector_df[selector_df["Recomendación"] == "🟢 Invertir"]
    if not mejores.empty:
        top = mejores.iloc[0]
        st.success(
            f"Mejor candidata para invertir ahora: {top['Símbolo']} | "
            f"Probabilidad {float(top['Probabilidad']):.3f} | "
            f"Régimen {top['Régimen']}"
        )
    else:
        st.warning("Por ahora no hay una inversión con señal fuerte de entrada.")
else:
    st.info("Todavía no hay datos suficientes para construir el selector de inversión.")

st.divider()

st.subheader("Resumen general")
a1, a2, a3, a4, a5, a6 = st.columns(6)
a1.metric("Ganadas", ganadas)
a2.metric("Perdidas", perdidas)
a3.metric("Win rate", f"{win_rate:.2f}%")
a4.metric("Ganancia total", f"{ganancia_total:.2f} USD")
a5.metric("Resultado de hoy", f"{resultado_hoy:.2f} USD")
a6.metric("Operaciones cerradas", trades_cerrados)

b1, b2, b3, b4 = st.columns(4)
b1.metric("Profit factor", "-" if profit_factor is None else f"{profit_factor}")
b2.metric("Máximo drawdown", f"{max_drawdown:.2f} USD")
b3.metric("Última acción", accion_actual)
b4.metric("Probabilidad actual", f"{prob_actual:.3f}" if prob_actual else "Sin dato")

st.divider()

col_izq, col_der = st.columns([1.2, 1])

with col_izq:
    st.subheader("Comparación entre inversiones")
    if not ranking.empty:
        ranking_ordenado = ranking.sort_values("PnL diario", ascending=False)
        st.dataframe(ranking_ordenado, use_container_width=True)

        mejor = ranking_ordenado.iloc[0]
        peor = ranking_ordenado.iloc[-1]

        c1, c2 = st.columns(2)
        with c1:
            st.success(f"Mejor inversión del día: {mejor['Símbolo']} | {float(mejor['PnL diario']):.2f} USD")
        with c2:
            st.error(f"Peor inversión del día: {peor['Símbolo']} | {float(peor['PnL diario']):.2f} USD")
    else:
        st.info("Todavía no hay suficientes datos para comparar inversiones.")

with col_der:
    st.subheader("Lectura rápida")
    if prob_actual > 0:
        st.write(f"**Probabilidad de suba más reciente:** {prob_actual:.3f}")
    else:
        st.write("**Probabilidad de suba más reciente:** sin dato")

    st.write(f"**Régimen actual:** {regimen_actual}")

    if trades_cerrados == 0:
        st.warning("Todavía no hay operaciones cerradas. El bot puede analizar mercado, pero aún no acumuló historial suficiente.")
    else:
        if resultado_hoy > 0:
            st.success(f"Hoy vas ganando {resultado_hoy:.2f} USD")
        elif resultado_hoy < 0:
            st.error(f"Hoy vas perdiendo {resultado_hoy:.2f} USD")
        else:
            st.info("Hoy estás en 0.00 USD")

        if ganancia_total > 0:
            st.success(f"Ganancia total acumulada: {ganancia_total:.2f} USD")
        elif ganancia_total < 0:
            st.error(f"Ganancia total acumulada: {ganancia_total:.2f} USD")
        else:
            st.info("Ganancia total acumulada: 0.00 USD")

    st.subheader("Semáforo de decisión")
    if "COMPRA" in accion_actual:
        st.success(accion_actual)
    elif "VENTA" in accion_actual:
        st.error(accion_actual)
    elif "MANTENER" in accion_actual:
        st.warning(accion_actual)
    else:
        st.info(accion_actual)

st.divider()

st.subheader("Gráfico de ganancia acumulada")
df_grafico = curva_ganancia(logs_vista, ganancia_total)
if not df_grafico.empty:
    st.line_chart(df_grafico)
else:
    st.info("Todavía no hay suficientes datos para graficar la ganancia acumulada.")

if not ranking.empty:
    st.subheader("PnL diario por inversión")
    grafico_pnl = ranking[["Símbolo", "PnL diario"]].copy().set_index("Símbolo")
    st.bar_chart(grafico_pnl)

    st.subheader("Análisis automático")
    for mensaje in generar_analisis_automatico(ranking.sort_values("PnL diario", ascending=False)):
        st.write(f"- {mensaje}")

st.divider()

col2_izq, col2_der = st.columns([1.2, 1])

with col2_izq:
    st.subheader("Último precio por símbolo")
    df_precios = ultimo_precio_por_simbolo(logs)
    if not df_precios.empty:
        st.dataframe(df_precios, use_container_width=True)
    else:
        st.info("Todavía no hay precios recientes guardados.")

    st.subheader("Posiciones abiertas")
    df_pos = posiciones_abiertas_desde_estado(state)
    if not df_pos.empty:
        st.dataframe(df_pos, use_container_width=True)
    else:
        st.info("Todavía no hay estado guardado por símbolo.")

with col2_der:
    st.subheader("Últimas decisiones del bot")
    if not logs_vista.empty:
        columnas = [c for c in ["timestamp", "symbol", "close", "prob_up", "regime", "action", "reason"] if c in logs_vista.columns]
        vista = logs_vista[columnas].sort_values("timestamp", ascending=False).head(20).rename(
            columns={
                "timestamp": "Fecha y hora",
                "symbol": "Símbolo",
                "close": "Precio",
                "prob_up": "Probabilidad de suba",
                "regime": "Régimen",
                "action": "Acción",
                "reason": "Motivo",
            }
        )
        st.dataframe(vista, use_container_width=True)
    else:
        st.info("Todavía no hay decisiones guardadas en los logs.")

st.divider()

st.subheader("Historial reciente de operaciones")
df_ops = historial_operaciones(logs_vista)
if not df_ops.empty:
    st.dataframe(df_ops.head(30), use_container_width=True)
else:
    st.info("Todavía no hubo compras o ventas para mostrar.")

st.divider()

st.subheader("Panel por cada inversión")
if paneles:
    for panel in paneles:
        titulo = f"{panel['simbolo']}"
        if panel["posicion_abierta"]:
            titulo += " · Posición abierta"

        with st.expander(titulo, expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Último precio", "Sin dato" if panel["ultimo_precio"] is None else f"{panel['ultimo_precio']:.2f} USD")
            c2.metric("Probabilidad actual", "Sin dato" if panel["ultima_prob"] is None else f"{panel['ultima_prob']:.3f}")
            c3.metric("Régimen actual", panel["ultimo_reg"])
            c4.metric("Última acción", texto_accion(panel["ultima_acc"]))

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Compras registradas", panel["compras"])
            d2.metric("Ventas registradas", panel["ventas"])
            d3.metric("Decisiones totales", panel["decisiones"])
            d4.metric("PnL diario", f"{panel['pnl_diario']:.2f} USD")

            st.write("**Estado de la inversión**")
            st.write(f"- Posición abierta: {'Sí' if panel['posicion_abierta'] else 'No'}")
            st.write(f"- Precio de entrada: {panel['precio_entrada'] if panel['precio_entrada'] not in (None, '') else 'Sin posición'}")
            st.write(f"- Última orden: {panel['ultima_orden'] if panel['ultima_orden'] else 'Sin dato'}")
            st.write(f"- Último aprendizaje: {panel['ultimo_aprendizaje'] if panel['ultimo_aprendizaje'] else 'Sin dato'}")
            st.write(f"- Última actualización en logs: {panel['ultima_hora'] if panel['ultima_hora'] is not None else 'Sin dato'}")

            st.write("**Análisis rápido**")
            if panel["ultima_prob"] is not None:
                if panel["ultima_prob"] >= 0.60:
                    st.success("Señal alcista relativamente fuerte.")
                elif panel["ultima_prob"] <= 0.40:
                    st.error("Señal débil o bajista.")
                else:
                    st.warning("Zona intermedia, sin ventaja clara.")
            else:
                st.info("Todavía no hay probabilidad suficiente para analizar.")

            if not panel["df"].empty and {"timestamp", "close"}.issubset(set(panel["df"].columns)):
                st.write("**Gráfico de precio de esta inversión**")
                graf = panel["df"][["timestamp", "close"]].copy().sort_values("timestamp").set_index("timestamp")
                graf = graf.rename(columns={"close": "Precio"})
                st.line_chart(graf)
            else:
                st.info("Todavía no hay suficientes datos para graficar el precio de esta inversión.")

            hist = historial_operaciones(panel["df"])
            st.write("**Historial de operaciones de esta inversión**")
            if not hist.empty:
                st.dataframe(hist.head(20), use_container_width=True)
            else:
                st.info("Todavía no hay compras o ventas registradas para esta inversión.")

st.divider()

with st.expander("Cómo usar este panel"):
    st.markdown(
        """
        1. Dejá corriendo el bot principal.
        2. Abrí este panel con `streamlit run dashboard_v4.py`.
        3. Acá vas a ver la recomendación automática, el selector de inversión, el resumen general, la comparación entre símbolos, el historial y el análisis individual de cada inversión.
        """
    )
