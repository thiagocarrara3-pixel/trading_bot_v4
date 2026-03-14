# Trading Bot V4

Esta versión agrega:
- noticias históricas reales en backtest
- FinBERT para sentimiento financiero
- detector de régimen
- walk-forward backtesting
- multi-símbolo

## Archivos principales
- `live_bot_v4.py`: bot live en paper trading para varios símbolos.
- `backtest_v4.py`: backtest walk-forward multi-símbolo.
- `nlp_finbert.py`: scoring con FinBERT.
- `regimes.py`: detector de régimen.

## Uso rápido
1. Copiá `.env.example` a `.env` y cargá tus credenciales.
2. Instalá dependencias:
   `pip install -r requirements.txt`
3. Corré backtest:
   `python backtest_v4.py`
4. Corré live paper:
   `python live_bot_v4.py`

## Notas
- La primera corrida con FinBERT puede descargar el modelo y tardar bastante.
- El live usa un modelo por símbolo, guardado en `models/`.
- El backtest aplica slippage y comisión simples.
- No está probado acá contra una cuenta real de Alpaca; revisá logs y hacé paper trading primero.
