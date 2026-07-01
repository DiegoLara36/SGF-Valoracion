"""
ml_engine.py — Motor de Machine Learning para Valorización Financiera
═══════════════════════════════════════════════════════════════════════
Módulos:
  1. Gradient Boosting → Predicción de ingresos trimestrales/anuales
  2. LSTM (PyTorch)   → Predicción de precio de acción
  3. Monte Carlo      → DCF probabilístico con distribuciones
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import warnings
import datetime

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════════════
# MÓDULO 1: PREDICCIÓN DE INGRESOS CON GRADIENT BOOSTING
# ════════════════════════════════════════════════════════════════════════════════

def predecir_ingresos_ml(ticker_str, n_anios_forecast=5):
    """
    Entrena un Gradient Boosting Regressor con datos trimestrales de ingresos
    para proyectar ventas futuras con intervalos de confianza (P10, P50, P90).
    
    Returns: dict con ventas predichas, intervalos, R², y metadata.
    """
    try:
        empresa = yf.Ticker(ticker_str)
        qf = empresa.quarterly_financials

        if qf is None or qf.empty:
            return {"exito": False, "mensaje": "No hay datos financieros trimestrales disponibles."}

        # Buscar partida de ingresos
        revenue_key = None
        for key in ["Total Revenue", "Operating Revenue"]:
            if key in qf.index:
                revenue_key = key
                break

        if revenue_key is None:
            return {"exito": False, "mensaje": "No se encontró la partida de ingresos en los datos trimestrales."}

        # Extraer y ordenar cronológicamente
        revenue_series = qf.loc[revenue_key].dropna().sort_index()

        if len(revenue_series) < 8:
            return {
                "exito": False,
                "mensaje": f"Datos insuficientes: solo {len(revenue_series)} trimestres (mínimo 8)."
            }

        n = len(revenue_series)
        values = revenue_series.values.astype(float)
        dates = revenue_series.index

        # ── Feature Engineering ──────────────────────────────────────────────
        X, y = [], []
        for i in range(4, n):
            dt = dates[i]
            quarter = dt.quarter if hasattr(dt, 'quarter') else ((dt.month - 1) // 3 + 1)
            lag1 = values[i - 1]
            lag4 = values[i - 4]
            rolling_mean = np.mean(values[max(0, i - 4):i])
            momentum = (values[i - 1] - values[i - 2]) / max(abs(values[i - 2]), 1) if i >= 2 else 0

            features = [
                float(i),                                    # Tendencia temporal
                np.sin(2 * np.pi * quarter / 4),             # Estacionalidad sin
                np.cos(2 * np.pi * quarter / 4),             # Estacionalidad cos
                lag1,                                        # Ingreso trimestre anterior
                lag4,                                        # Mismo trimestre año pasado
                rolling_mean,                                # Media móvil 4 trimestres
                momentum,                                    # Variación % t vs t-1
            ]
            X.append(features)
            y.append(values[i])

        X = np.array(X)
        y = np.array(y)

        if len(X) < 4:
            return {"exito": False, "mensaje": "Datos insuficientes después de crear features."}

        # ── Entrenar 3 modelos: Cuantiles P10, P50, P90 ─────────────────────
        modelos = {}
        for alpha, nombre in [(0.1, "bajo"), (0.5, "medio"), (0.9, "alto")]:
            modelo = GradientBoostingRegressor(
                n_estimators=100, max_depth=3, learning_rate=0.1,
                loss='quantile', alpha=alpha, random_state=42
            )
            modelo.fit(X, y)
            modelos[nombre] = modelo

        # Modelo de media para R²
        modelo_mean = GradientBoostingRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            loss='squared_error', random_state=42
        )
        modelo_mean.fit(X, y)
        r2 = modelo_mean.score(X, y)

        # ── Predicción iterativa de trimestres futuros ───────────────────────
        n_quarters = n_anios_forecast * 4
        future_med = list(values.copy())
        future_low = list(values.copy())
        future_high = list(values.copy())

        last_date = dates[-1]
        last_quarter = last_date.quarter if hasattr(last_date, 'quarter') else 4

        for q in range(n_quarters):
            idx = n + q
            current_quarter = ((last_quarter + q) % 4) + 1

            def _make_features(vals, idx, cq):
                return [
                    float(idx),
                    np.sin(2 * np.pi * cq / 4),
                    np.cos(2 * np.pi * cq / 4),
                    vals[-1],
                    vals[-4] if len(vals) >= 4 else vals[-1],
                    np.mean(vals[-4:]) if len(vals) >= 4 else np.mean(vals),
                    (vals[-1] - vals[-2]) / max(abs(vals[-2]), 1) if len(vals) >= 2 else 0,
                ]

            feat_med = _make_features(future_med, idx, current_quarter)
            pred_med = float(modelos["medio"].predict([feat_med])[0])
            pred_low = float(modelos["bajo"].predict([_make_features(future_low, idx, current_quarter)])[0])
            pred_high = float(modelos["alto"].predict([_make_features(future_high, idx, current_quarter)])[0])

            future_med.append(max(0, pred_med))
            future_low.append(max(0, pred_low))
            future_high.append(max(0, pred_high))

        # ── Agregar a anual ──────────────────────────────────────────────────
        pred_q_med = np.array(future_med[n:])
        pred_q_low = np.array(future_low[n:])
        pred_q_high = np.array(future_high[n:])

        ventas_anuales, ventas_bajo, ventas_alto, anios_pred = [], [], [], []
        base_year = last_date.year if hasattr(last_date, 'year') else datetime.datetime.now().year

        for a in range(n_anios_forecast):
            s, e = a * 4, (a + 1) * 4
            ventas_anuales.append(float(np.sum(pred_q_med[s:e])))
            ventas_bajo.append(float(np.sum(pred_q_low[s:e])))
            ventas_alto.append(float(np.sum(pred_q_high[s:e])))
            anios_pred.append(base_year + a + 1)

        # Tasa de crecimiento implícita
        last_annual = float(np.sum(values[-4:])) if len(values) >= 4 else float(values[-1]) * 4
        crec_ml = (ventas_anuales[0] / last_annual) - 1 if last_annual > 0 else 0.0

        return {
            "ventas_predichas": np.array(ventas_anuales),
            "anios_prediccion": anios_pred,
            "intervalo_bajo": np.array(ventas_bajo),
            "intervalo_alto": np.array(ventas_alto),
            "ventas_hist_trim": values,
            "fechas_hist": [str(d.date()) if hasattr(d, 'date') else str(d) for d in dates],
            "prediccion_trimestral": pred_q_med,
            "score_r2": r2,
            "crecimiento_ml": crec_ml,
            "n_trimestres_usados": len(X),
            "exito": True,
            "mensaje": f"Modelo entrenado con {len(X)} trimestres. R² = {r2:.3f}. Crecimiento implícito: {crec_ml*100:.1f}%"
        }

    except Exception as e:
        return {"exito": False, "mensaje": f"Error en predicción ML de ingresos: {str(e)}"}


# ════════════════════════════════════════════════════════════════════════════════
# MÓDULO 2: PREDICCIÓN DE PRECIO CON LSTM (PyTorch)
# ════════════════════════════════════════════════════════════════════════════════

class _LSTMPrecio(nn.Module):
    """Red LSTM para predicción de series de precios."""
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


def _calcular_rsi(prices, period=14):
    """Calcula el Relative Strength Index."""
    delta = np.diff(prices)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)

    avg_gain = np.zeros(len(delta))
    avg_loss = np.zeros(len(delta))

    if len(gain) < period:
        return np.full(len(prices), 50.0)

    avg_gain[period - 1] = np.mean(gain[:period])
    avg_loss[period - 1] = np.mean(loss[:period])

    for i in range(period, len(delta)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain[i]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss[i]) / period

    rs = np.where(avg_loss > 0, avg_gain / avg_loss, 100)
    rsi = 100 - (100 / (1 + rs))

    # Pad al inicio para que tenga la misma longitud
    rsi_full = np.concatenate([[50.0], rsi])
    return rsi_full


def predecir_precio_lstm(ticker_str, dias_prediccion=30, epochs=50, seq_length=60):
    """
    Entrena una red LSTM con precios diarios y predice los próximos N días.
    
    Features: Close normalizado, Volume normalizado, SMA20/precio, SMA50/precio, RSI.
    
    Returns: dict con predicciones, bandas de confianza, y metadata.
    """
    try:
        empresa = yf.Ticker(ticker_str)
        df = empresa.history(period="2y")

        if df is None or df.empty or len(df) < 200:
            return {"exito": False, "mensaje": f"Datos diarios insuficientes ({len(df) if df is not None else 0} días). Se necesitan al menos 200."}

        # Preparar datos
        close = df['Close'].values.astype(float)
        volume = df['Volume'].values.astype(float)
        dates = df.index

        # Indicadores técnicos
        sma20 = pd.Series(close).rolling(20).mean().bfill().values
        sma50 = pd.Series(close).rolling(50).mean().bfill().values
        rsi = _calcular_rsi(close)

        # Crear matriz de features
        features_raw = np.column_stack([
            close,
            volume,
            close / np.where(sma20 == 0, 1, sma20),   # Ratio precio/SMA20
            close / np.where(sma50 == 0, 1, sma50),   # Ratio precio/SMA50
            rsi
        ])

        n_features = features_raw.shape[1]

        # Normalizar
        scaler = MinMaxScaler()
        features_scaled = scaler.fit_transform(features_raw)

        # Normalización separada para el precio (para invertir después)
        price_scaler = MinMaxScaler()
        close_scaled = price_scaler.fit_transform(close.reshape(-1, 1)).flatten()

        # Crear secuencias
        X_seq, y_seq = [], []
        for i in range(seq_length, len(features_scaled)):
            X_seq.append(features_scaled[i - seq_length:i])
            y_seq.append(close_scaled[i])

        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)

        if len(X_seq) < 50:
            return {"exito": False, "mensaje": "Datos insuficientes para crear secuencias de entrenamiento."}

        # Split train/test
        split = int(len(X_seq) * 0.85)
        X_train, X_test = X_seq[:split], X_seq[split:]
        y_train, y_test = y_seq[:split], y_seq[split:]

        # Convertir a tensores PyTorch
        device = torch.device('cpu')
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
        X_test_t = torch.FloatTensor(X_test).to(device)
        y_test_t = torch.FloatTensor(y_test).unsqueeze(1).to(device)

        # Crear modelo
        modelo = _LSTMPrecio(input_size=n_features, hidden_size=64, num_layers=2).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(modelo.parameters(), lr=0.001)

        # Entrenar
        modelo.train()
        for epoch in range(epochs):
            # Mini-batch simple
            batch_size = min(32, len(X_train_t))
            indices = torch.randperm(len(X_train_t))[:batch_size]
            batch_X = X_train_t[indices]
            batch_y = y_train_t[indices]

            output = modelo(batch_X)
            loss = criterion(output, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Evaluar en test
        modelo.eval()
        with torch.no_grad():
            test_pred = modelo(X_test_t).squeeze().numpy()
            test_real = y_test

        # RMSE en escala normalizada para bandas de confianza
        rmse_norm = float(np.sqrt(np.mean((test_pred - test_real) ** 2)))

        # ── Predicción iterativa del futuro ──────────────────────────────────
        last_sequence = features_scaled[-seq_length:].copy()
        predicciones_norm = []

        modelo.eval()
        with torch.no_grad():
            current_seq = last_sequence.copy()
            for _ in range(dias_prediccion):
                input_tensor = torch.FloatTensor(current_seq).unsqueeze(0).to(device)
                pred = modelo(input_tensor).item()
                predicciones_norm.append(pred)

                # Crear nueva fila de features (usar predicción como close, mantener otros)
                new_row = current_seq[-1].copy()
                new_row[0] = pred  # close normalizado
                current_seq = np.vstack([current_seq[1:], new_row])

        predicciones_norm = np.array(predicciones_norm)

        # Invertir normalización
        precios_predichos = price_scaler.inverse_transform(
            predicciones_norm.reshape(-1, 1)
        ).flatten()

        # Bandas de confianza
        rmse_real = float(np.std(
            price_scaler.inverse_transform(test_pred.reshape(-1, 1)).flatten() -
            price_scaler.inverse_transform(test_real.reshape(-1, 1)).flatten()
        ))

        banda_sup = precios_predichos + 1.96 * rmse_real
        banda_inf = precios_predichos - 1.96 * rmse_real
        banda_inf = np.maximum(banda_inf, 0)  # No negativos

        # Fechas futuras
        last_date = dates[-1]
        fechas_futuras = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=dias_prediccion)

        precio_actual = float(close[-1])
        precio_final = float(precios_predichos[-1])
        cambio_pct = ((precio_final - precio_actual) / precio_actual) * 100

        return {
            "precios_historicos": pd.Series(close[-120:], index=dates[-120:]),
            "precios_predichos": precios_predichos,
            "fechas_prediccion": fechas_futuras,
            "banda_superior": banda_sup,
            "banda_inferior": banda_inf,
            "precio_actual": precio_actual,
            "precio_predicho_final": precio_final,
            "cambio_pct": cambio_pct,
            "rmse": rmse_real,
            "dias_prediccion": dias_prediccion,
            "epochs": epochs,
            "exito": True,
            "mensaje": f"LSTM entrenado ({epochs} epochs). RMSE: ${rmse_real:.2f}. Predicción {dias_prediccion} días: ${precio_final:.2f} ({cambio_pct:+.1f}%)"
        }

    except Exception as e:
        return {"exito": False, "mensaje": f"Error en predicción LSTM: {str(e)}"}


# ════════════════════════════════════════════════════════════════════════════════
# MÓDULO 3: SIMULACIÓN MONTE CARLO PARA DCF PROBABILÍSTICO
# ════════════════════════════════════════════════════════════════════════════════

def simulacion_montecarlo_dcf(hist, drivers, wacc_base, g_base,
                               n_anios=5, n_simulaciones=10000,
                               usar_deuda_ajustada=False):
    """
    Ejecuta N simulaciones del modelo DCF variando parámetros clave
    con distribuciones estadísticas. Retorna distribución de precios intrínsecos.
    
    Parámetros simulados:
      - Crecimiento de ventas  → Normal(μ=driver, σ=vol_histórica)
      - Margen EBIT            → Normal(μ=promedio, σ=desv_estándar)
      - WACC                   → Triangular(80%×base, base, 120%×base)
      - Crecimiento perpetuidad → Uniforme(1.5%, 3.5%)
    """
    try:
        er = hist["ER"]
        bg = hist["BG"]
        shares = hist["mercado"]["shares"]
        precio_mercado = hist["mercado"]["precio"]

        ventas = er["ventas"]
        ventas_safe = np.where(ventas == 0, 1, ventas)
        last_revenue = float(ventas[-1])

        # ── Calcular volatilidades históricas ────────────────────────────────
        # Crecimiento de ventas
        crec_hist = np.diff(ventas) / ventas_safe[:-1]
        mean_crec = float(drivers["crecimiento_ventas_def"])
        std_crec = float(np.std(crec_hist)) if len(crec_hist) > 1 else abs(mean_crec) * 0.3
        std_crec = max(std_crec, 0.01)  # Mínimo 1% de desv. estándar

        # Margen EBIT
        ebit_margin_hist = er["ebit"] / ventas_safe
        mean_margin = float(np.mean(ebit_margin_hist))
        std_margin = float(np.std(ebit_margin_hist)) if len(ebit_margin_hist) > 1 else abs(mean_margin) * 0.1
        std_margin = max(std_margin, 0.005)

        # Ratios fijos
        tax = float(drivers["tax_efectivo_def"])
        dep_ratio = float(drivers["depreciacion_ventas_def"])
        capex_ratio = float(drivers.get("capex_sobre_ventas_def", 0.0))
        if capex_ratio <= 0:
            # Usar variación AFB como proxy
            afb = bg["af_bruto"]
            afb_safe = np.where(afb == 0, 1, afb)
            capex_ratio = float(np.mean(np.abs(np.diff(afb)) / ventas_safe[1:])) if len(afb) > 1 else 0.05
            capex_ratio = max(capex_ratio, 0.01)

        # NWC ratio simplificado
        nwc_hist = (bg["cxc"] + bg["inventarios"] - bg["proveedores"]) / ventas_safe
        nwc_ratio = float(np.mean(nwc_hist))

        # Deuda neta
        if usar_deuda_ajustada:
            leases = float(bg.get("leases", np.zeros(3))[-1])
            pensiones = float(bg.get("pensiones", np.zeros(3))[-1])
            inv_lp = float(bg.get("inversiones_lp", np.zeros(3))[-1])
            deuda_neta = float(bg["creditos_cp"][-1] + bg["deuda_lp"][-1]
                               + leases + pensiones
                               - bg["caja"][-1] - inv_lp)
        else:
            deuda_neta = float(bg["creditos_cp"][-1] + bg["deuda_lp"][-1] - bg["caja"][-1])

        # ── Generar muestras aleatorias (vectorizado) ────────────────────────
        np.random.seed(42)
        crec_samples = np.random.normal(mean_crec, std_crec, n_simulaciones)
        margin_samples = np.random.normal(mean_margin, std_margin, n_simulaciones)
        margin_samples = np.clip(margin_samples, 0.01, 0.99)  # Acotado

        wacc_min = max(wacc_base * 0.75, 0.03)
        wacc_max = wacc_base * 1.25
        wacc_samples = np.random.triangular(wacc_min, wacc_base, wacc_max, n_simulaciones)

        g_samples = np.random.uniform(0.015, 0.035, n_simulaciones)

        # ── DCF vectorizado ──────────────────────────────────────────────────
        # Proyectar ingresos: revenue_t = last_revenue × (1+g)^t
        t_range = np.arange(1, n_anios + 1).reshape(1, -1)  # (1, n_anios)
        crec_matrix = (1 + crec_samples.reshape(-1, 1)) ** t_range  # (n_sims, n_anios)
        revenues = last_revenue * crec_matrix  # (n_sims, n_anios)

        # EBIT
        ebit = revenues * margin_samples.reshape(-1, 1)

        # NOPAT
        nopat = ebit * (1 - tax)

        # Depreciación y CAPEX
        dep = revenues * dep_ratio
        capex = revenues * capex_ratio

        # Cambio en NWC (simplificado)
        nwc = revenues * nwc_ratio
        nwc_prev = np.column_stack([np.full(n_simulaciones, last_revenue * nwc_ratio), nwc[:, :-1]])
        delta_nwc = nwc - nwc_prev

        # FCF
        fcf = nopat + dep - capex - delta_nwc

        # Factores de descuento
        discount_factors = (1 + wacc_samples.reshape(-1, 1)) ** t_range
        pv_fcf = fcf / discount_factors
        sum_pv = pv_fcf.sum(axis=1)

        # Valor terminal
        last_fcf = fcf[:, -1]
        spread = wacc_samples - g_samples
        valid_spread = spread > 0.005  # Evitar divisiones por ~0

        terminal_value = np.where(
            valid_spread,
            last_fcf * (1 + g_samples) / spread,
            0
        )
        pv_terminal = terminal_value / ((1 + wacc_samples) ** n_anios)

        # Enterprise Value → Equity → Precio
        ev = sum_pv + pv_terminal
        equity = ev - deuda_neta
        precios = equity / shares

        # Filtrar valores extremos (cap a ±5x precio de mercado)
        if precio_mercado > 0:
            precios = precios[(precios > 0) & (precios < precio_mercado * 5)]
        else:
            precios = precios[precios > 0]

        if len(precios) < 100:
            return {"exito": False, "mensaje": "Simulación produjo resultados inválidos. Revise los parámetros."}

        # ── Estadísticas ─────────────────────────────────────────────────────
        percentiles = {
            "P5": float(np.percentile(precios, 5)),
            "P10": float(np.percentile(precios, 10)),
            "P25": float(np.percentile(precios, 25)),
            "P50": float(np.percentile(precios, 50)),
            "P75": float(np.percentile(precios, 75)),
            "P90": float(np.percentile(precios, 90)),
            "P95": float(np.percentile(precios, 95)),
        }

        prob_subvalorada = float(np.mean(precios > precio_mercado)) * 100 if precio_mercado > 0 else 0

        # Histograma pre-calculado
        hist_counts, hist_edges = np.histogram(precios, bins=80)

        return {
            "precios_simulados": precios,
            "percentiles": percentiles,
            "probabilidad_subvalorada": prob_subvalorada,
            "precio_medio": float(np.mean(precios)),
            "precio_mediano": float(np.median(precios)),
            "desv_estandar": float(np.std(precios)),
            "n_simulaciones_validas": len(precios),
            "hist_counts": hist_counts,
            "hist_edges": hist_edges,
            "parametros_simulacion": {
                "mean_crec": mean_crec, "std_crec": std_crec,
                "mean_margin": mean_margin, "std_margin": std_margin,
                "wacc_base": wacc_base, "wacc_min": wacc_min, "wacc_max": wacc_max,
                "g_min": 0.015, "g_max": 0.035,
            },
            "exito": True,
            "mensaje": (
                f"Simulación completada: {len(precios):,} escenarios válidos. "
                f"Precio mediano: ${percentiles['P50']:,.2f}. "
                f"Rango P25-P75: ${percentiles['P25']:,.2f} – ${percentiles['P75']:,.2f}. "
                f"Probabilidad subvalorada: {prob_subvalorada:.1f}%."
            )
        }

    except Exception as e:
        return {"exito": False, "mensaje": f"Error en simulación Monte Carlo: {str(e)}"}
