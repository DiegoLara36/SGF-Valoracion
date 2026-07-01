import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import io
import warnings
import datetime
import sys
import os

# Agregar directorio actual al path para importar ml_engine
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ml_engine import predecir_ingresos_ml, predecir_precio_lstm, simulacion_montecarlo_dcf

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Modelo de Valoración DCF Pro", page_icon="📈", layout="wide")

# ── 1. FUNCIONES DEL BACKEND ───────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def extraer_datos_financieros(ticker_str):
    empresa = yf.Ticker(ticker_str)
    
    is_df_anual = empresa.financials  
    bs_df_anual = empresa.balance_sheet  
    is_df_trim = empresa.quarterly_financials
    bs_df_trim = empresa.quarterly_balance_sheet
    
    if is_df_anual.empty or bs_df_anual.empty:
        raise ValueError(f"No se pudieron recuperar estados financieros para {ticker_str}")

    is_df = is_df_anual.copy()
    bs_df = bs_df_anual.copy()
    fuentes_usadas = []

    # Construcción matemática del TTM usando bloques trimestrales
    if not is_df_trim.empty and is_df_trim.shape[1] >= 4:
        fuentes_usadas.append("✅ ÉXITO: Se construyó el TTM matemáticamente sumando los últimos 4 trimestres (Últimos 12 meses exactos).")
        is_ttm_calculado = is_df_trim.iloc[:, :4].sum(axis=1)
        bs_ttm_calculado = bs_df_trim.iloc[:, 0]
        
        is_df.insert(0, "TTM_Manual", is_ttm_calculado)
        bs_df.insert(0, "TTM_Manual", bs_ttm_calculado)
    else:
        fuentes_usadas.append("⚠️ No se encontraron suficientes trimestres para construir el TTM. Se usaron cierres anuales.")

    columnas_fecha = list(is_df.columns)[:3]
    
    anios_historicos = []
    for dt in columnas_fecha:
        if str(dt) == "TTM_Manual" or str(dt).lower() == "ttm":
            anios_historicos.append("TTM (Ultimos 12m)")
        elif hasattr(dt, 'year'):
            anios_historicos.append(str(dt.year))
        else:
            anios_historicos.append("Historico")
            
    anios_historicos = anios_historicos[::-1]

    def buscar_partida(df, llaves):
        for llave in llaves:
            if llave in df.index:
                valores = pd.Series(df.loc[llave].values[:3]).fillna(0.0).values
                if len(valores) < 3:
                    valores = np.pad(valores, (0, 3 - len(valores)), 'constant')
                return valores[::-1]
        return np.zeros(3)

    ventas = buscar_partida(is_df, ["Total Revenue", "Operating Revenue"])
    costo_ventas = buscar_partida(is_df, ["Cost Of Revenue"])
    gastos_personal = buscar_partida(is_df, ["Salaries And Wages"])
    sga_total = buscar_partida(is_df, ["Selling General And Administrative"])
    rnd = buscar_partida(is_df, ["Research And Development"])
    depreciacion_er = buscar_partida(is_df, ["Depreciation And Amortization", "Depreciation", "Reconciled Depreciation"])
    dep_conciliada = buscar_partida(is_df, ["Reconciled Depreciation"])

    # Si Yahoo Finance no reporta Salaries And Wages, se calcula como: Depreciación Conciliada - SGA
    if np.sum(gastos_personal) == 0:
        gastos_personal = dep_conciliada - sga_total

    otros_gastos = (sga_total - gastos_personal) + rnd
    ebit = buscar_partida(is_df, ["EBIT", "Operating Income"])
    intereses = buscar_partida(is_df, ["Interest Expense", "Net Interest Income", "Interest Expense Non Operating"])
    impuestos = buscar_partida(is_df, ["Tax Provision", "Income Tax Expense"])
    utilidad_neta = buscar_partida(is_df, ["Net Income", "Net Income Common Stockholders"])

    # CORRECCIÓN DE PRIORIDAD DE CAJA: Cuenta madre de efectivo + inversiones cp primero
    caja = buscar_partida(bs_df, ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"])
    cxc = buscar_partida(bs_df, ["Accounts Receivable", "Net Receivables"])
    inventarios = buscar_partida(bs_df, ["Inventory", "Inventories"])
    af_bruto = buscar_partida(bs_df, ["Gross PPE", "Properties PPE", "Total PPE Gross"])
    if np.sum(af_bruto) == 0:
        af_neto_fallback = buscar_partida(bs_df, ["Net PPE", "Properties"])
        af_bruto = af_neto_fallback * 1.3

    dep_acum = buscar_partida(bs_df, ["Accumulated Depreciation"])
    if np.sum(dep_acum) == 0: dep_acum = -(af_bruto * 0.3)

    proveedores = buscar_partida(bs_df, ["Accounts Payable"])
    gastos_x_pagar = buscar_partida(bs_df, ["Accrued Liabilities", "Other Current Liabilities"])
    impuestos_x_pagar = buscar_partida(bs_df, ["Taxes Payable", "Tax Payable"])
    creditos_cp = buscar_partida(bs_df, ["Current Debt", "Short Term Debt"])
    deuda_lp = buscar_partida(bs_df, ["Long Term Debt", "Total Debt"])
    capital_social = buscar_partida(bs_df, ["Capital Stock", "Common Stock", "Share Capital"])
    util_acumulada = buscar_partida(bs_df, ["Retained Earnings"])

    # ── MEJORA 2: CAPEX real desde Estado de Flujos de Efectivo ──────────────
    capex_real = np.zeros(3)
    avisos = []
    try:
        cf_df = empresa.cashflow
        if cf_df is not None and not cf_df.empty:
            cf_cols = list(cf_df.columns)[:3]
            for llave in ["Capital Expenditure", "Purchase Of PPE", "Capital Expenditures"]:
                if llave in cf_df.index:
                    vals = pd.Series(cf_df.loc[llave].values[:3]).fillna(0.0).values
                    if len(vals) < 3:
                        vals = np.pad(vals, (0, 3 - len(vals)), 'constant')
                    capex_real = np.abs(vals[::-1])
                    break
            if np.sum(capex_real) == 0:
                avisos.append("⚠️ CAPEX: No se encontró la partida de Capital Expenditure en el Estado de Flujos. Se usará variación de AFB.")
        else:
            avisos.append("⚠️ CAPEX: No se pudo acceder al Estado de Flujos de Efectivo.")
    except Exception:
        avisos.append("⚠️ CAPEX: Error al extraer el Estado de Flujos de Efectivo.")

    # ── MEJORA 3: Datos adicionales para Deuda Neta Ajustada ────────────────
    leases = buscar_partida(bs_df, ["Operating Lease Liability", "Finance Lease Liability", "Capital Lease Obligations"])
    if np.sum(leases) == 0:
        avisos.append("⚠️ Deuda Ajustada: No se encontraron pasivos por arrendamientos (leases). Se asume $0.")

    pensiones = buscar_partida(bs_df, ["Pension And Other Post Retirement Benefit Plans Current", "Employee Benefits"])
    if np.sum(pensiones) == 0:
        avisos.append("⚠️ Deuda Ajustada: No se encontraron pasivos por pensiones. Se asume $0.")

    inversiones_lp = buscar_partida(bs_df, ["Long Term Investments", "Available For Sale Securities", "Investments And Advances"])
    if np.sum(inversiones_lp) == 0:
        avisos.append("⚠️ Deuda Ajustada: No se encontraron inversiones de largo plazo. Se asume $0.")

    # ── MEJORA 1: Datos para WACC automático (CAPM) ─────────────────────────
    info = empresa.info
    shares_outstanding = info.get("sharesOutstanding", 1.0)
    precio_mercado = info.get("currentPrice", 0.0)
    beta = info.get("beta", None)
    if beta is None:
        beta = 1.0
        avisos.append("⚠️ WACC: No se encontró Beta en Yahoo Finance. Se asume Beta = 1.0.")

    return {
        "anios": anios_historicos, "fuentes": fuentes_usadas + avisos,
        "ER": {"ventas": ventas, "costo_ventas": costo_ventas, "gastos_personal": gastos_personal, "depreciacion": depreciacion_er, "otros_gastos": otros_gastos, "ebit": ebit, "intereses": intereses, "impuestos": impuestos, "utilidad_neta": utilidad_neta},
        "BG": {"caja": caja, "cxc": cxc, "inventarios": inventarios, "af_bruto": af_bruto, "dep_acum": dep_acum, "proveedores": proveedores, "gastos_x_pagar": gastos_x_pagar, "impuestos_x_pagar": impuestos_x_pagar, "creditos_cp": creditos_cp, "deuda_lp": deuda_lp, "capital_social": capital_social, "util_acumulada": util_acumulada,
               "leases": leases, "pensiones": pensiones, "inversiones_lp": inversiones_lp},
        "mercado": {"shares": shares_outstanding if shares_outstanding else 1, "precio": precio_mercado, "beta": beta},
        "capex_real": capex_real,
    }

def calcular_analisis_financiero(hist):
    er = hist["ER"]; bg = hist["BG"]; anios = hist["anios"]
    n = len(anios)

    ventas_safe = np.where(er["ventas"] == 0, 1, er["ventas"])
    cogs_safe = np.where(er["costo_ventas"] == 0, 1, er["costo_ventas"])
    afb_safe = np.where(bg["af_bruto"] == 0, 1, bg["af_bruto"])
    
    df_vertical = pd.DataFrame(index=[str(a) for a in anios])
    df_vertical["%_costo_ventas"] = er["costo_ventas"] / ventas_safe
    df_vertical["%_gastos_personal"] = er["gastos_personal"] / ventas_safe
    df_vertical["%_depreciacion_ventas"] = er["depreciacion"] / ventas_safe
    df_vertical["%_Investigación_y_desarrollo_(Otros_Gastos)"] = er["otros_gastos"] / ventas_safe
    
    ebt = er["ebit"] - er["intereses"]
    df_vertical["%_impuesto_efectivo"] = np.where(ebt > 0, er["impuestos"] / np.where(ebt <= 0, 1, ebt), 0.21) 
    
    df_vertical["dias_cobro"] = (bg["cxc"] / ventas_safe) * 365
    df_vertical["dias_inventario"] = (bg["inventarios"] / cogs_safe) * 365
    
    compras = np.zeros(n)
    compras[0] = er["costo_ventas"][0] 
    for i in range(1, n): compras[i] = bg["inventarios"][i] - bg["inventarios"][i-1] + er["costo_ventas"][i]
    
    df_vertical["dias_pago"] = (bg["proveedores"] / np.where(compras == 0, 1, compras)) * 365
    df_vertical["%_depreciacion_afb"] = er["depreciacion"] / afb_safe
    df_vertical["%_gastos_x_pagar"] = bg["gastos_x_pagar"] / ventas_safe
    df_vertical["%_impuestos_x_pagar"] = bg["impuestos_x_pagar"] / np.where(er["impuestos"] == 0, 1, er["impuestos"])

    df_vertical.loc['Promedio'] = df_vertical.mean()

    anios_str = [str(a) for a in anios]
    df_horizontal = pd.DataFrame(index=anios_str[1:])
    df_horizontal["Crecimiento Ventas"] = (er["ventas"][1:] / ventas_safe[:-1]) - 1
    df_horizontal["Crecimiento AFB"] = (bg["af_bruto"][1:] / afb_safe[:-1]) - 1

    # Tasa de interés CP (sobre deuda CP histórica)
    creditos_cp_safe = np.where(bg["creditos_cp"] == 0, 1, bg["creditos_cp"])
    deuda_lp_safe = np.where(bg["deuda_lp"] == 0, 1, bg["deuda_lp"])
    tasa_cp_calculada = float(np.clip(np.mean(er["intereses"] * 0.5 / creditos_cp_safe), 0.0, 0.15))
    tasa_lp_calculada = float(np.clip(np.mean(er["intereses"] * 0.5 / deuda_lp_safe), 0.0, 0.15))

    # ── MEJORA 2: Ratio CAPEX / Ventas histórico ────────────────────────────
    capex_real = hist.get("capex_real", np.zeros(3))
    capex_sobre_ventas = float(np.mean(capex_real / ventas_safe)) if np.sum(capex_real) > 0 else 0.0

    drivers = {
        "crecimiento_ventas_def": df_horizontal["Crecimiento Ventas"].mean() if not df_horizontal.empty else 0.05,
        "costo_ventas_def": df_vertical.loc["Promedio", "%_costo_ventas"],
        "gastos_personal_def": df_vertical.loc["Promedio", "%_gastos_personal"],
        "depreciacion_ventas_def": df_vertical.loc["Promedio", "%_depreciacion_ventas"],
        "otros_gastos_def": df_vertical.loc["Promedio", "%_Investigación_y_desarrollo_(Otros_Gastos)"],
        "dias_cobro_def": df_vertical.loc["Promedio", "dias_cobro"],
        "dias_inventario_def": df_vertical.loc["Promedio", "dias_inventario"],
        "dias_pago_def": df_vertical.loc["Promedio", "dias_pago"],
        "crecimiento_afb_def": df_horizontal["Crecimiento AFB"].mean() if not df_horizontal.empty else 0.02,
        "depreciacion_afb_def": df_vertical.loc["Promedio", "%_depreciacion_afb"],
        "tax_efectivo_def": df_vertical.loc["Promedio", "%_impuesto_efectivo"],
        "gastos_x_pagar_def": df_vertical.loc["Promedio", "%_gastos_x_pagar"],
        "impuestos_x_pagar_def": df_vertical.loc["Promedio", "%_impuestos_x_pagar"],
        "tasa_cp_def": tasa_cp_calculada,
        "tasa_lp_def": tasa_lp_calculada,
        "capex_sobre_ventas_def": capex_sobre_ventas,
    }
    return drivers, df_vertical, df_horizontal

def calcular_wacc_automatico(hist, tax_rate):
    """MEJORA 1: Calcula el WACC automáticamente usando CAPM."""
    RF = 0.045   # Tasa libre de riesgo (T-Bond 10 años referencial)
    RM_RF = 0.055  # Prima de riesgo de mercado

    beta = hist["mercado"]["beta"]
    precio = hist["mercado"]["precio"]
    shares = hist["mercado"]["shares"]

    # Equity de mercado
    E = precio * shares

    # Deuda total
    D = float(hist["BG"]["creditos_cp"][-1] + hist["BG"]["deuda_lp"][-1])

    # Costo del Equity (CAPM)
    Ke = RF + beta * RM_RF

    # Costo de la Deuda bruto
    deuda_total_safe = D if D > 0 else 1.0
    Kd = float(hist["ER"]["intereses"][-1]) / deuda_total_safe
    Kd = min(max(Kd, 0.0), 0.20)  # Tope entre 0% y 20%
    Kd_after_tax = Kd * (1 - tax_rate)

    # Pesos
    total_capital = E + D if (E + D) > 0 else 1.0
    Peso_E = E / total_capital
    Peso_D = D / total_capital

    # WACC
    WACC = Ke * Peso_E + Kd_after_tax * Peso_D

    componentes = {
        "Beta": beta, "Rf": RF, "Rm_Rf": RM_RF,
        "Ke": Ke, "Kd": Kd, "Kd_after_tax": Kd_after_tax,
        "Peso_E": Peso_E, "Peso_D": Peso_D, "WACC": WACC,
        "E": E, "D": D
    }
    return WACC, componentes

def proyectar_estados_financieros(hist, p, n_anios=5):
    er_h = hist["ER"]; bg_h = hist["BG"]
    ultimo_anio = hist["anios"][-1]
    if isinstance(ultimo_anio, str):
        try:
            ultimo_anio = int(ultimo_anio)
        except ValueError:
            ultimo_anio = datetime.datetime.now().year
    proj_years = [ultimo_anio + i for i in range(1, n_anios + 1)]

    rev_p = [er_h["ventas"][-1]]; cogs_p = [er_h["costo_ventas"][-1]]
    gp_p = [rev_p[0] - cogs_p[0]]; pers_p = [er_h["gastos_personal"][-1]]
    dep_p = [er_h["depreciacion"][-1]]; oth_p = [er_h["otros_gastos"][-1]]
    ebit_p = [er_h["ebit"][-1]]; int_p = [er_h["intereses"][-1]]
    tax_p = [er_h["impuestos"][-1]]; net_p = [er_h["utilidad_neta"][-1]]

    caja_p = [bg_h["caja"][-1]]; cxc_p = [bg_h["cxc"][-1]]; inv_p = [bg_h["inventarios"][-1]]
    afb_p = [bg_h["af_bruto"][-1]]; depacum_p = [bg_h["dep_acum"][-1]]
    prov_p = [bg_h["proveedores"][-1]]; gxp_p = [bg_h["gastos_x_pagar"][-1]]
    ixp_p = [bg_h["impuestos_x_pagar"][-1]]; deudalp_p = [bg_h["deuda_lp"][-1]]
    cap_p = [bg_h["capital_social"][-1]]; util_acum_p = [bg_h["util_acumulada"][-1]]
    plug_p = [bg_h["creditos_cp"][-1]]
    
    caja_minima = float(np.min(bg_h["caja"]))

    # ── MEJORA 2: Determinar si usar CAPEX real sobre ventas ────────────────
    usar_capex_real = p.get("capex_sobre_ventas_def", 0.0) > 0

    for t in range(1, n_anios + 1):
        rev = rev_p[t - 1] * (1 + p["crecimiento_ventas_def"])
        cogs = rev * p["costo_ventas_def"]
        gp = rev - cogs
        pers = rev * p["gastos_personal_def"]
        oth = rev * p["otros_gastos_def"]
        afb = afb_p[t - 1] * (1 + p["crecimiento_afb_def"])
        dep = afb * p["depreciacion_afb_def"]
        ebit = gp - (pers + dep + oth)

        cxc = (p["dias_cobro_def"] / 365) * rev
        inv = (p["dias_inventario_def"] / 365) * cogs
        depacum_actual = depacum_p[t - 1] - dep 
        total_activo = caja_minima + cxc + inv + (afb + depacum_actual)

        compras_t = inv - inv_p[t - 1] + cogs
        prov = (p["dias_pago_def"] / 365) * compras_t
        gxp = rev * p["gastos_x_pagar_def"]
        
        # Deuda a largo plazo estática (refinanciada al 100%)
        deuda_lp = deudalp_p[t - 1]
        
        cap = cap_p[0]

        intereses_iter = int_p[t - 1]
        credito_cp_iter = plug_p[t - 1]
        util_acum_final = util_acum_p[t - 1]
        
        # Bucle iterativo de cuadre simultáneo para Partida Doble
        for _ in range(1000):
            ebt_iter = ebit - intereses_iter
            impuestos_iter = max(0.0, ebt_iter * p["tax_efectivo_def"])
            utilidad_neta_iter = ebt_iter - impuestos_iter
            ixp = impuestos_iter * p["impuestos_x_pagar_def"]

            util_acum_iter = util_acum_p[t - 1] + utilidad_neta_iter

            nuevo_plug = total_activo - (prov + gxp + ixp + deuda_lp + cap + util_acum_iter)

            # Interés CP = Deuda CP del año anterior × Tasa CP
            # Interés LP = Deuda LP del año anterior × Tasa LP
            interes_cp = plug_p[t - 1] * p["tasa_cp_def"]
            interes_lp = deudalp_p[t - 1] * p["tasa_lp_def"]
            nuevos_intereses = interes_cp + interes_lp

            if abs(nuevos_intereses - intereses_iter) < 0.01 and abs(nuevo_plug - credito_cp_iter) < 0.01:
                intereses_iter = nuevos_intereses
                credito_cp_iter = nuevo_plug
                util_acum_final = util_acum_iter
                break
            intereses_iter = nuevos_intereses
            credito_cp_iter = nuevo_plug
            util_acum_final = util_acum_iter

        rev_p.append(rev); cogs_p.append(cogs); gp_p.append(gp); pers_p.append(pers)
        dep_p.append(dep); oth_p.append(oth); ebit_p.append(ebit); int_p.append(intereses_iter)
        tax_p.append(impuestos_iter); net_p.append(utilidad_neta_iter)
        cxc_p.append(cxc); inv_p.append(inv); afb_p.append(afb); depacum_p.append(depacum_actual)
        prov_p.append(prov); gxp_p.append(gxp); ixp_p.append(ixp)
        deudalp_p.append(deuda_lp); cap_p.append(cap); util_acum_p.append(util_acum_final)
        plug_p.append(credito_cp_iter)

    display_years = ["TTM (Base)"] + [str(y) for y in proj_years]

    df_er = pd.DataFrame({
        "Ventas": rev_p, "Costo de Ventas": cogs_p, "Utilidad Bruta": gp_p,
        "Gastos de Personal": pers_p, "Depreciación": dep_p, "Investigación y desarrollo (Otros Gastos)": oth_p,
        "EBIT": ebit_p, "Intereses": int_p, "EBT": [e - i for e, i in zip(ebit_p, int_p)],
        "Impuestos": tax_p, "Utilidad Neta": net_p
    }, index=display_years).T

    df_bg = pd.DataFrame({
        "Caja": [caja_p[0]] + ([caja_minima] * n_anios), "Cuentas por Cobrar": cxc_p, "Inventarios": inv_p,
        "Activo Fijo Bruto": afb_p, "Depreciación Acumulada": depacum_p,
        "TOTAL ACTIVO": [caja_p[0] if idx==0 else caja_minima + cx + i + a + d for idx, (cx, i, a, d) in enumerate(zip(cxc_p, inv_p, afb_p, depacum_p))],
        "Proveedores": prov_p, "Gastos por Pagar": gxp_p, "Impuestos por Pagar": ixp_p,
        "Crédito Bancario CP": plug_p, "Deuda LP": deudalp_p,
        "Capital Social": cap_p, "Utilidad Acumulada": util_acum_p,
        "TOTAL PASIVO Y PATRIMONIO": [(pr + gx + ix + pl + dl) + (cs + ua) for pr, gx, ix, pl, dl, cs, ua in zip(prov_p, gxp_p, ixp_p, plug_p, deudalp_p, cap_p, util_acum_p)]
    }, index=display_years).T

    fcl_proyectados = []
    fco_lista = []
    capex_lista = []
    cambio_nwc_lista = []
    
    for t in range(1, n_anios + 1):
        cambio_nwc = (cxc_p[t] - cxc_p[t - 1]) + (inv_p[t] - inv_p[t - 1]) - (prov_p[t] - prov_p[t - 1]) - (gxp_p[t] - gxp_p[t - 1]) - (ixp_p[t] - ixp_p[t - 1])
        fco = net_p[t] + (int_p[t]*(1-p["tax_efectivo_def"])) + dep_p[t] - cambio_nwc
        
        # MEJORA 2: CAPEX basado en ratio real sobre ventas (si disponible)
        if usar_capex_real:
            capex = max(0.0, rev_p[t] * p["capex_sobre_ventas_def"])
        else:
            capex = max(0.0, afb_p[t] - afb_p[t - 1])
        
        fcff = fco - capex
        
        cambio_nwc_lista.append(cambio_nwc)
        fco_lista.append(fco)
        capex_lista.append(capex)
        fcl_proyectados.append(fcff)

    # ── CÁLCULO DEL FLUJO DE CAJA HISTÓRICO (TTM) ──
    # Restamos el TTM [-1] menos el año anterior [-2] que está en la memoria
    cambio_nwc_ttm = (bg_h["cxc"][-1] - bg_h["cxc"][-2]) + (bg_h["inventarios"][-1] - bg_h["inventarios"][-2]) - (bg_h["proveedores"][-1] - bg_h["proveedores"][-2]) - (bg_h["gastos_x_pagar"][-1] - bg_h["gastos_x_pagar"][-2]) - (bg_h["impuestos_x_pagar"][-1] - bg_h["impuestos_x_pagar"][-2])
    
    fco_ttm = er_h["utilidad_neta"][-1] + (er_h["intereses"][-1] * (1 - p["tax_efectivo_def"])) + er_h["depreciacion"][-1] - cambio_nwc_ttm
    
    # Respetando tu mejora del CAPEX real
    if usar_capex_real:
        capex_ttm = max(0.0, er_h["ventas"][-1] * p["capex_sobre_ventas_def"])
    else:
        capex_ttm = max(0.0, bg_h["af_bruto"][-1] - bg_h["af_bruto"][-2])
    
    fcl_ttm = fco_ttm - capex_ttm

    df_fc = pd.DataFrame({
        "Utilidad Neta": net_p, 
        "+ Intereses (después de impuestos)": [(i*(1-p["tax_efectivo_def"])) for i in int_p],
        "+ Depreciación": dep_p, 
        "- Variación NWC": [cambio_nwc_ttm] + cambio_nwc_lista,
        "= Flujo de Caja Operativo": [fco_ttm] + fco_lista,
        "- CAPEX": [capex_ttm] + capex_lista,
        "= Flujo de Caja Libre": [fcl_ttm] + fcl_proyectados
    }, index=display_years).T

    return fcl_proyectados, proj_years, df_er, df_bg, df_fc

def ejecutar_valorizacion_dcf(fcl, anios_p, hist, wacc, g, usar_deuda_ajustada=False):
    suma_vp_fcl = 0
    valores_presentes = []

    for i, flujo in enumerate(fcl):
        vp = flujo / ((1 + wacc) ** (i + 1))
        suma_vp_fcl += vp
        valores_presentes.append(vp)

    valor_terminal = (fcl[-1] * (1 + g)) / (wacc - g) if wacc > g else 0
    vp_terminal = valor_terminal / ((1 + wacc) ** len(fcl))

    enterprise_value = suma_vp_fcl + vp_terminal

    # ── MEJORA 3: Deuda Neta Ajustada ───────────────────────────────────────
    bg = hist["BG"]
    if usar_deuda_ajustada:
        leases = float(bg.get("leases", np.zeros(3))[-1])
        pensiones = float(bg.get("pensiones", np.zeros(3))[-1])
        inversiones_lp = float(bg.get("inversiones_lp", np.zeros(3))[-1])
        deuda_neta_base = (bg["creditos_cp"][-1] + bg["deuda_lp"][-1] 
                           + leases + pensiones
                           - bg["caja"][-1] - inversiones_lp)
    else:
        deuda_neta_base = (bg["creditos_cp"][-1] + bg["deuda_lp"][-1]) - bg["caja"][-1]

    equity_value = enterprise_value - deuda_neta_base
    precio_intrinseco = equity_value / hist["mercado"]["shares"]
    precio_mercado = hist["mercado"]["precio"]
    upside = ((precio_intrinseco - precio_mercado) / precio_mercado * 100) if precio_mercado > 0 else 0

    df_dcf = pd.DataFrame({
        "Periodo": [f"{y}" for y in anios_p] + ["Terminal"],
        "FCL (M USD)": [f / 1_000_000 for f in fcl] + [valor_terminal / 1_000_000],
        "VP del Flujo (M USD)": [vp / 1_000_000 for vp in valores_presentes] + [vp_terminal / 1_000_000],
    })

    return precio_intrinseco, upside, enterprise_value, df_dcf, deuda_neta_base

def generar_excel(df_vert, df_horiz, df_er, df_bg, df_fc, df_dcf, 
                  df_wacc=None, df_capex=None, df_deuda_aj=None):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df_vert.to_excel(writer, sheet_name='Analisis Vertical')
        df_horiz.to_excel(writer, sheet_name='Analisis Horizontal')
        df_er.to_excel(writer, sheet_name='Estado Resultados Proyectado')
        df_bg.to_excel(writer, sheet_name='Balance General Proyectado')
        df_fc.to_excel(writer, sheet_name='Flujo de Caja Proyectado')
        df_dcf.to_excel(writer, sheet_name='Modelo DCF')
        if df_wacc is not None:
            df_wacc.to_excel(writer, sheet_name='Componentes WACC')
        if df_capex is not None:
            df_capex.to_excel(writer, sheet_name='CAPEX Historico')
        if df_deuda_aj is not None:
            df_deuda_aj.to_excel(writer, sheet_name='Deuda Neta Ajustada')
    return output.getvalue()

# ── 2. INTERFAZ FRONTEND ───────────────────────────────────────────────────────

st.title("📊 Sistema de Valoración Financiera DCF")

st.sidebar.header("1. Configuración Inicial")
ticker = st.sidebar.text_input("Ticker de la empresa", value="AAPL").upper()
n_anios = st.sidebar.slider("Años a proyectar", min_value=3, max_value=10, value=5)

if st.sidebar.button("Extraer Datos Históricos", type="primary"):
    with st.spinner('Descargando datos desde Yahoo Finance...'):
        try:
            hist_data = extraer_datos_financieros(ticker)
            st.session_state['hist_data'] = hist_data
            # Limpiar resultados anteriores para forzar recalcular
            for key in ['dcf_resultados', 'multiplos_resultados', 'patrimonio_contable']:
                st.session_state.pop(key, None)
            st.success("Datos descargados correctamente.")
        except Exception as e:
            st.error(f"Error al descargar datos: {e}")

if 'hist_data' in st.session_state:
    hist = st.session_state['hist_data']
    for msj in hist["fuentes"]: st.info(f"ℹ️ {msj}")

    st.subheader("2. Análisis Histórico")
    drivers_def, df_vert, df_horiz = calcular_analisis_financiero(hist)
    
    t1, t2 = st.tabs(["Análisis Vertical", "Análisis Horizontal"])
    formato_columnas = {
        "%_costo_ventas": "{:.2%}", "%_gastos_personal": "{:.2%}", "%_depreciacion_ventas": "{:.2%}",
        "%_Investigación_y_desarrollo_(Otros_Gastos)": "{:.2%}", "%_impuesto_efectivo": "{:.2%}", "dias_cobro": "{:.2f}",
        "dias_inventario": "{:.2f}", "dias_pago": "{:.2f}", "%_depreciacion_afb": "{:.2%}",
        "%_gastos_x_pagar": "{:.2%}", "%_impuestos_x_pagar": "{:.2%}"
    }
    with t1: st.dataframe(df_vert.style.format(formato_columnas).background_gradient(cmap="Blues"))
    with t2: st.dataframe(df_horiz.style.format("{:.2%}").background_gradient(cmap="Greens"))

    # ══════════════════════════════════════════════════════════════════════════
    # MEJORA 1: Cálculo automático del WACC
    # ══════════════════════════════════════════════════════════════════════════
    st.subheader("3. Parámetros de Proyección y Descuento")

    # Calcular WACC automático
    tax_def = float(drivers_def['tax_efectivo_def'])
    wacc_auto, wacc_componentes = calcular_wacc_automatico(hist, tax_def)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        crec_ventas = st.number_input("Tasa Crec. Ventas (%)", value=float(drivers_def['crecimiento_ventas_def']*100), step=1.0) / 100
        costo_ventas = st.number_input("Costo de Ventas (% sobre ventas)", value=float(drivers_def['costo_ventas_def']*100), step=1.0) / 100
    with col2:
        wacc_usuario = st.number_input(
            "Tasa de Descuento (WACC %)", 
            value=float(round(wacc_auto * 100, 2)), step=0.5,
            help=f"WACC calculado automáticamente: {wacc_auto*100:.2f}%. Puede sobreescribirlo manualmente."
        ) / 100
        g_usuario = st.number_input("Crecimiento a Perpetuidad (g %)", value=2.5, step=0.1) / 100
    with col3:
        tax_usuario = st.number_input("Tasa de Impuestos Efectiva (%)", value=float(drivers_def['tax_efectivo_def']*100), step=1.0) / 100

    st.subheader("💰 Tasas de Interés por Tipo de Deuda")
    col_cp, col_lp = st.columns(2)
    with col_cp:
        tasa_cp_usuario = st.number_input(
            "Tasa de Interés Deuda CP (%)",
            value=float(drivers_def['tasa_cp_def'] * 100),
            step=0.1,
            help="Se aplica sobre el saldo de Deuda CP del año anterior"
        ) / 100
    with col_lp:
        tasa_lp_usuario = st.number_input(
            "Tasa de Interés Deuda LP (%)",
            value=float(drivers_def['tasa_lp_def'] * 100),
            step=0.1,
            help="Se aplica sobre el saldo de Deuda LP del año anterior"
        ) / 100

    # ── MEJORA 3: Toggle para usar Deuda Neta Ajustada ──────────────────────
    usar_deuda_ajustada = st.checkbox(
        "Usar Deuda Neta Ajustada (incluye leases, pensiones, resta inversiones LP)",
        value=True,
        help="Incorpora arrendamientos operativos, pasivos por pensiones y resta inversiones de largo plazo."
    )

    drivers_usuario = drivers_def.copy()
    drivers_usuario['crecimiento_ventas_def'] = crec_ventas
    drivers_usuario['costo_ventas_def'] = costo_ventas
    drivers_usuario['tax_efectivo_def'] = tax_usuario
    drivers_usuario['tasa_cp_def'] = tasa_cp_usuario
    drivers_usuario['tasa_lp_def'] = tasa_lp_usuario

    if st.button("🚀 Correr Proyecciones y Valorización DCF", use_container_width=True):
        with st.spinner("Proyectando estados financieros e iterando cierres..."):
            
            fcl, anios_futuros, df_er, df_bg, df_fc = proyectar_estados_financieros(hist, drivers_usuario, n_anios)
            precio_val, upside, ev_total, df_dcf, deuda_neta_usada = ejecutar_valorizacion_dcf(
                fcl, anios_futuros, hist, wacc_usuario, g_usuario, usar_deuda_ajustada
            )
            
            # Recalcular WACC con la tasa de impuestos del usuario
            _, wacc_comp_final = calcular_wacc_automatico(hist, tax_usuario)
            
            # Guardar resultados DCF en session_state
            st.session_state['dcf_resultados'] = {
                'precio_val': precio_val, 'upside': upside, 'ev_total': ev_total,
                'df_dcf': df_dcf, 'df_er': df_er, 'df_bg': df_bg, 'df_fc': df_fc,
                'df_vert': df_vert, 'df_horiz': df_horiz,
                'wacc_componentes': wacc_comp_final,
                'wacc_usado': wacc_usuario,
                'deuda_neta_usada': deuda_neta_usada,
                'usar_deuda_ajustada': usar_deuda_ajustada,
                'drivers_usuario': drivers_usuario,
            }

    # ── MOSTRAR RESULTADOS DCF (persistentes) ──────────────────────────────────
    if 'dcf_resultados' in st.session_state:
        res = st.session_state['dcf_resultados']
        precio_val = res['precio_val']; upside = res['upside']; ev_total = res['ev_total']
        df_dcf = res['df_dcf']; df_er = res['df_er']; df_bg = res['df_bg']; df_fc = res['df_fc']
        wacc_comp = res['wacc_componentes']

        # ══════════════════════════════════════════════════════════════════════
        # MEJORA 4: Tablas de Datos Clave para la Valorización
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("📋 Datos Clave para la Valorización")

        tab_wacc, tab_capex, tab_deuda = st.tabs([
            "Componentes del WACC", "CAPEX Histórico vs Proyectado", "Deuda Neta Ajustada"
        ])

        # ── Tabla 1: Componentes del WACC ───────────────────────────────────
        with tab_wacc:
            df_wacc = pd.DataFrame({
                "Componente": [
                    "Beta", "Tasa Libre de Riesgo (Rf)", "Prima de Riesgo (Rm - Rf)",
                    "Costo del Equity (Ke)", "Costo de la Deuda bruto (Kd)",
                    "Costo de la Deuda after tax", "Peso del Equity",
                    "Peso de la Deuda", "WACC Calculado", "WACC Usado"
                ],
                "Valor": [
                    f"{wacc_comp['Beta']:.2f}",
                    f"{wacc_comp['Rf']*100:.2f}%",
                    f"{wacc_comp['Rm_Rf']*100:.2f}%",
                    f"{wacc_comp['Ke']*100:.2f}%",
                    f"{wacc_comp['Kd']*100:.2f}%",
                    f"{wacc_comp['Kd_after_tax']*100:.2f}%",
                    f"{wacc_comp['Peso_E']*100:.2f}%",
                    f"{wacc_comp['Peso_D']*100:.2f}%",
                    f"{wacc_comp['WACC']*100:.2f}%",
                    f"{res['wacc_usado']*100:.2f}%",
                ]
            })
            st.dataframe(df_wacc, use_container_width=True, hide_index=True)

        # ── Tabla 2: CAPEX Histórico vs Proyectado ──────────────────────────
        with tab_capex:
            capex_real = hist.get("capex_real", np.zeros(3))
            ventas_hist = hist["ER"]["ventas"]
            ventas_safe = np.where(ventas_hist == 0, 1, ventas_hist)
            anios_hist = hist["anios"]

            capex_hist_data = {
                "Año": [str(a) for a in anios_hist],
                "CAPEX Real (M USD)": [c / 1_000_000 for c in capex_real],
                "CAPEX / Ventas": [c / v for c, v in zip(capex_real, ventas_safe)]
            }
            df_capex_hist = pd.DataFrame(capex_hist_data)
            
            # Agregar fila promedio
            prom_capex = np.mean(capex_real) / 1_000_000
            prom_ratio = np.mean(capex_real / ventas_safe)
            df_capex_hist.loc[len(df_capex_hist)] = ["Promedio", prom_capex, prom_ratio]

            st.dataframe(
                df_capex_hist.style.format({
                    "CAPEX Real (M USD)": "{:,.2f}",
                    "CAPEX / Ventas": "{:.2%}"
                }).background_gradient(cmap="Blues", subset=["CAPEX Real (M USD)"]),
                use_container_width=True, hide_index=True
            )
            if np.sum(capex_real) > 0:
                st.info(f"📊 Ratio CAPEX/Ventas promedio histórico: **{prom_ratio*100:.2f}%** — Se usa para proyectar el CAPEX futuro.")
            else:
                st.warning("⚠️ No se encontró CAPEX real. Se usa la variación del AFB como proxy.")

        # ── Tabla 3: Deuda Neta Ajustada ────────────────────────────────────
        with tab_deuda:
            bg_h = hist["BG"]
            leases_val = float(bg_h.get("leases", np.zeros(3))[-1])
            pensiones_val = float(bg_h.get("pensiones", np.zeros(3))[-1])
            inv_lp_val = float(bg_h.get("inversiones_lp", np.zeros(3))[-1])
            caja_val = float(bg_h["caja"][-1])
            dcp_val = float(bg_h["creditos_cp"][-1])
            dlp_val = float(bg_h["deuda_lp"][-1])

            deuda_neta_aj = dcp_val + dlp_val + leases_val + pensiones_val - caja_val - inv_lp_val
            deuda_neta_simple = dcp_val + dlp_val - caja_val

            df_deuda_aj = pd.DataFrame({
                "Componente": [
                    "Deuda CP", "Deuda LP", "Leases (Arrendamientos)",
                    "Pasivos por Pensiones", "− Caja e Inversiones CP",
                    "− Inversiones LP", "", "Deuda Neta Simple", "Deuda Neta Ajustada"
                ],
                "Valor (M USD)": [
                    dcp_val / 1_000_000, dlp_val / 1_000_000, leases_val / 1_000_000,
                    pensiones_val / 1_000_000, -caja_val / 1_000_000,
                    -inv_lp_val / 1_000_000, float('nan'),
                    deuda_neta_simple / 1_000_000, deuda_neta_aj / 1_000_000
                ]
            })
            st.dataframe(
                df_deuda_aj.style.format({"Valor (M USD)": "{:,.2f}"}, na_rep="──────"),
                use_container_width=True, hide_index=True
            )
            if res.get('usar_deuda_ajustada', False):
                st.success(f"✅ Se usó la **Deuda Neta Ajustada** (${deuda_neta_aj/1_000_000:,.2f} M) para calcular el Equity Value.")
            else:
                st.info(f"ℹ️ Se usó la **Deuda Neta Simple** (${deuda_neta_simple/1_000_000:,.2f} M) para calcular el Equity Value.")

        # ── Estados Financieros Proyectados ─────────────────────────────────
        st.subheader("4. Estados Financieros Proyectados (En Millones USD)")
        t_er, t_bg, t_fc = st.tabs(["Estado de Resultados", "Balance General", "Flujo de Caja"])
        with t_er: st.dataframe((df_er / 1_000_000).style.format("{:,.2f}").background_gradient(cmap="Purples", axis=1), use_container_width=True)
        with t_bg: st.dataframe((df_bg / 1_000_000).style.format("{:,.2f}").background_gradient(cmap="Oranges", axis=1), use_container_width=True)
        with t_fc: st.dataframe((df_fc / 1_000_000).style.format("{:,.2f}").background_gradient(cmap="Greens", axis=1), use_container_width=True)

        st.subheader("5. Resultados de Valorización DCF")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precio Intrínseco", f"${precio_val:,.2f}")
        c2.metric("Precio de Mercado Actual", f"${hist['mercado']['precio']:,.2f}")
        c3.metric("Upside / Potencial", f"{upside:,.2f}%", delta_color="normal")
        c4.metric("Enterprise Value", f"${ev_total/1_000_000_000:,.2f} B")

        st.dataframe(df_dcf.style.format({"FCL (M USD)": "{:,.2f}", "VP del Flujo (M USD)": "{:,.2f}"}), use_container_width=True)

        # ── Exportar Excel (con hojas adicionales) ──────────────────────────
        excel_data = generar_excel(
            res['df_vert'], res['df_horiz'], df_er, df_bg, df_fc, df_dcf,
            df_wacc=df_wacc, df_capex=df_capex_hist, df_deuda_aj=df_deuda_aj
        )
        st.download_button(
            label="📥 Exportar Todo a Excel",
            data=excel_data,
            file_name=f"Valoracion_DCF_{ticker}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        # ══════════════════════════════════════════════════════════════════════
        # MÓDULO 1 — Método de Múltiplos (PER)
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("6. 📊 Valoración por Múltiplos (PER)")

        empresa_info = yf.Ticker(ticker).info
        bpa = empresa_info.get("trailingEps", None)

        if bpa is not None and bpa > 0:
            per_sector = st.number_input(
                "PER del Sector (ingrese manualmente)",
                value=28.0, min_value=1.0, max_value=200.0, step=0.5,
                help="Relación Precio/Utilidad promedio del sector. Consulte fuentes como Damodaran o Bloomberg."
            )

            valor_accion_per = bpa * per_sector
            shares = hist["mercado"]["shares"]
            equity_multiplos = valor_accion_per * shares

            st.session_state['multiplos_resultados'] = {
                'bpa': bpa, 'per_sector': per_sector,
                'valor_accion_per': valor_accion_per, 'equity_multiplos': equity_multiplos
            }

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("BPA (EPS)", f"${bpa:,.2f}")
            m2.metric("PER del Sector", f"{per_sector:,.1f}x")
            m3.metric("Valor por Acción (PER)", f"${valor_accion_per:,.2f}")
            m4.metric("Equity por Múltiplos", f"${equity_multiplos/1_000_000_000:,.2f} B")
        else:
            st.warning("⚠️ No se encontró el BPA (Earnings Per Share) en Yahoo Finance para esta empresa. El método de múltiplos no puede ejecutarse.")
            st.session_state['multiplos_resultados'] = None

        # ══════════════════════════════════════════════════════════════════════
        # MÓDULO 2 — Patrimonio Contable
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("7. 📘 Patrimonio Contable (Valor en Libros)")

        bg_h = hist["BG"]
        total_activos = (bg_h["caja"][-1] + bg_h["cxc"][-1] + bg_h["inventarios"][-1] 
                         + bg_h["af_bruto"][-1] + bg_h["dep_acum"][-1])
        total_pasivos = (bg_h["proveedores"][-1] + bg_h["gastos_x_pagar"][-1] 
                         + bg_h["impuestos_x_pagar"][-1] + bg_h["creditos_cp"][-1] 
                         + bg_h["deuda_lp"][-1])
        patrimonio_contable = total_activos - total_pasivos

        st.session_state['patrimonio_contable'] = {
            'total_activos': total_activos, 'total_pasivos': total_pasivos,
            'patrimonio': patrimonio_contable
        }

        p1, p2, p3 = st.columns(3)
        p1.metric("Total Activos", f"${total_activos/1_000_000:,.2f} M")
        p2.metric("Total Pasivos", f"${total_pasivos/1_000_000:,.2f} M")
        p3.metric("Patrimonio Contable", f"${patrimonio_contable/1_000_000:,.2f} M")

        # ══════════════════════════════════════════════════════════════════════
        # MÓDULO 3 — Tabla Comparativa Final
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("8. 🏆 Comparación de Métodos de Valoración")

        shares = hist["mercado"]["shares"]
        precio_mercado = hist["mercado"]["precio"]
        cap_bursatil = precio_mercado * shares

        # ── EL CÁLCULO QUE PEDISTE: ENTERPRISE VALUE DEL MERCADO ──
        deuda_total = bg_h["creditos_cp"][-1] + bg_h["deuda_lp"][-1]
        caja_actual = bg_h["caja"][-1]
        ev_mercado = cap_bursatil + deuda_total - caja_actual

        # Equity DCF
        deuda_neta = res.get('deuda_neta_usada', 
                            (bg_h["creditos_cp"][-1] + bg_h["deuda_lp"][-1]) - bg_h["caja"][-1])
        equity_dcf = ev_total - deuda_neta

        # ── NUEVAS TARJETAS PARA COMPARAR LOS ENTERPRISE VALUE ──
        st.markdown("#### ⚖️ Comparación de Enterprise Value (EV)")
        col_ev1, col_ev2, col_ev3 = st.columns(3)
        col_ev1.metric("EV Intrínseco (Tu Modelo DCF)", f"${ev_total/1_000_000_000:,.2f} B")
        col_ev2.metric("EV de Mercado (Fórmula Yahoo)", f"${ev_mercado/1_000_000_000:,.2f} B")
        
        diferencia_ev = (ev_total / ev_mercado) - 1 if ev_mercado > 0 else 0
        col_ev3.metric("Diferencia vs Mercado", f"{diferencia_ev*100:,.2f}%", delta_color="normal")
        
        st.markdown("#### 📊 Comparación de Equity (Patrimonio)")

        # Equity Múltiplos
        mult_res = st.session_state.get('multiplos_resultados', None)
        equity_multiplos_val = mult_res['equity_multiplos'] if mult_res else 0.0

        # Obtener precio Monte Carlo si existe
        mc_equity_val = 0.0
        if 'ml_resultados' in st.session_state and st.session_state['ml_resultados'].get('montecarlo'):
            mc_res = st.session_state['ml_resultados']['montecarlo']
            if mc_res.get('exito'):
                mc_equity_val = mc_res['precio_mediano'] * shares

        metodos_comp = [
            "Patrimonio Contable",
            "Patrimonio de Mercado (Cap. Bursátil)",
            "Múltiplos (PER)",
            "Flujo de Caja Descontado (DCF)",
        ]
        valores_comp = [
            patrimonio_contable / 1_000_000,
            cap_bursatil / 1_000_000,
            equity_multiplos_val / 1_000_000,
            equity_dcf / 1_000_000,
        ]
        if mc_equity_val > 0:
            metodos_comp.append("🤖 Monte Carlo DCF (IA)")
            valores_comp.append(mc_equity_val / 1_000_000)

        datos_comparacion = {
            "Método": metodos_comp,
            "Valor Equity (USD Millones)": valores_comp
        }
        df_comparacion = pd.DataFrame(datos_comparacion)

        st.dataframe(
            df_comparacion.style.format({"Valor Equity (USD Millones)": "{:,.2f}"})
            .background_gradient(cmap="YlOrRd", subset=["Valor Equity (USD Millones)"]),
            use_container_width=True, hide_index=True
        )

        st.markdown("#### 📊 Visualización Comparativa")
        df_chart = df_comparacion.set_index("Método")
        st.bar_chart(df_chart, color="#4A90D9")

        st.markdown("#### 💡 Conclusión Automática")
        
        sobrevalorada_dcf = equity_dcf < cap_bursatil
        sobrevalorada_per = equity_multiplos_val < cap_bursatil if equity_multiplos_val > 0 else None

        if sobrevalorada_dcf and sobrevalorada_per:
            st.error(
                f"🔴 **Según DCF y Múltiplos, {ticker} parece SOBREVALORADA.**\n\n"
                f"- Equity DCF: ${equity_dcf/1_000_000_000:,.2f} B vs Cap. Bursátil: ${cap_bursatil/1_000_000_000:,.2f} B\n"
                f"- Equity Múltiplos: ${equity_multiplos_val/1_000_000_000:,.2f} B vs Cap. Bursátil: ${cap_bursatil/1_000_000_000:,.2f} B"
            )
        elif not sobrevalorada_dcf and (sobrevalorada_per == False):
            st.success(
                f"🟢 **Según DCF y Múltiplos, {ticker} parece SUBVALORADA.**\n\n"
                f"- Equity DCF: ${equity_dcf/1_000_000_000:,.2f} B vs Cap. Bursátil: ${cap_bursatil/1_000_000_000:,.2f} B\n"
                f"- Equity Múltiplos: ${equity_multiplos_val/1_000_000_000:,.2f} B vs Cap. Bursátil: ${cap_bursatil/1_000_000_000:,.2f} B"
            )
        elif sobrevalorada_per is None:
            if sobrevalorada_dcf:
                st.warning(
                    f"🟡 **Según DCF, {ticker} parece SOBREVALORADA** (sin datos de Múltiplos disponibles).\n\n"
                    f"- Equity DCF: ${equity_dcf/1_000_000_000:,.2f} B vs Cap. Bursátil: ${cap_bursatil/1_000_000_000:,.2f} B"
                )
            else:
                st.info(
                    f"🔵 **Según DCF, {ticker} parece SUBVALORADA** (sin datos de Múltiplos disponibles).\n\n"
                    f"- Equity DCF: ${equity_dcf/1_000_000_000:,.2f} B vs Cap. Bursátil: ${cap_bursatil/1_000_000_000:,.2f} B"
                )
        else:
            st.warning(
                f"🟡 **Señales mixtas para {ticker}.**\n\n"
                f"- DCF indica {'SOBREVALORADA' if sobrevalorada_dcf else 'SUBVALORADA'}: "
                f"Equity DCF ${equity_dcf/1_000_000_000:,.2f} B vs Cap. Bursátil ${cap_bursatil/1_000_000_000:,.2f} B\n"
                f"- Múltiplos indica {'SOBREVALORADA' if sobrevalorada_per else 'SUBVALORADA'}: "
                f"Equity PER ${equity_multiplos_val/1_000_000_000:,.2f} B vs Cap. Bursátil ${cap_bursatil/1_000_000_000:,.2f} B"
            )

        # ══════════════════════════════════════════════════════════════════════
        # SECCIÓN 9 — VALORIZACIÓN CON INTELIGENCIA ARTIFICIAL
        # ══════════════════════════════════════════════════════════════════════
        st.markdown("---")
        st.subheader("9. 🤖 Valorización con Inteligencia Artificial")
        st.caption("Modelos de Machine Learning complementarios al análisis fundamental tradicional.")

        if st.button("🧠 Ejecutar Análisis de IA", use_container_width=True, type="primary"):
            ml_results = {}

            # ── Módulo 1: Gradient Boosting para Ingresos ────────────────
            with st.spinner("🔄 Entrenando Gradient Boosting para predicción de ingresos..."):
                ml_results['ingresos'] = predecir_ingresos_ml(ticker, n_anios)

            # ── Módulo 2: LSTM para Precio ───────────────────────────────
            with st.spinner("🔄 Entrenando red neuronal LSTM para predicción de precio..."):
                ml_results['precio'] = predecir_precio_lstm(ticker, dias_prediccion=30, epochs=50)

            # ── Módulo 3: Monte Carlo DCF ────────────────────────────────
            with st.spinner("🔄 Ejecutando 10,000 simulaciones Monte Carlo del DCF..."):
                ml_results['montecarlo'] = simulacion_montecarlo_dcf(
                    hist, res.get('drivers_usuario', drivers_def),
                    res['wacc_usado'], g_usuario,
                    n_anios=n_anios, n_simulaciones=10000,
                    usar_deuda_ajustada=res.get('usar_deuda_ajustada', False)
                )

            st.session_state['ml_resultados'] = ml_results
            st.rerun()

        # ── MOSTRAR RESULTADOS ML (persistentes) ─────────────────────────
        if 'ml_resultados' in st.session_state:
            ml_res = st.session_state['ml_resultados']

            tab_ml1, tab_ml2, tab_ml3 = st.tabs([
                "📈 Predicción de Ingresos (Gradient Boosting)",
                "📉 Predicción de Precio (LSTM)",
                "🎲 Simulación Monte Carlo (DCF)"
            ])

            # ════════════════════════════════════════════════════════════
            # TAB 1: Gradient Boosting Revenue Prediction
            # ════════════════════════════════════════════════════════════
            with tab_ml1:
                ing_res = ml_res.get('ingresos', {})
                if ing_res.get('exito'):
                    st.success(f"✅ {ing_res['mensaje']}")

                    # Métricas principales
                    mi1, mi2, mi3 = st.columns(3)
                    mi1.metric("R² del Modelo", f"{ing_res['score_r2']:.3f}")
                    mi2.metric("Crecimiento Implícito ML", f"{ing_res['crecimiento_ml']*100:.1f}%")
                    mi3.metric("Trimestres de Entrenamiento", f"{ing_res['n_trimestres_usados']}")

                    # Tabla de ventas proyectadas
                    df_ventas_ml = pd.DataFrame({
                        "Año": ing_res['anios_prediccion'],
                        "Ventas ML (M USD)": ing_res['ventas_predichas'] / 1_000_000,
                        "Escenario Bajo P10 (M USD)": ing_res['intervalo_bajo'] / 1_000_000,
                        "Escenario Alto P90 (M USD)": ing_res['intervalo_alto'] / 1_000_000,
                    })
                    st.dataframe(
                        df_ventas_ml.style.format({
                            "Ventas ML (M USD)": "{:,.2f}",
                            "Escenario Bajo P10 (M USD)": "{:,.2f}",
                            "Escenario Alto P90 (M USD)": "{:,.2f}"
                        }).background_gradient(cmap="Blues", subset=["Ventas ML (M USD)"]),
                        use_container_width=True, hide_index=True
                    )

                    # Gráfico: Histórico trimestral + predicción
                    st.markdown("##### 📊 Ingresos Trimestrales: Histórico vs Predicción ML")
                    n_hist = len(ing_res['ventas_hist_trim'])
                    n_pred = len(ing_res['prediccion_trimestral'])
                    labels_hist = [f"T{i+1}" for i in range(n_hist)]
                    labels_pred = [f"P{i+1}" for i in range(n_pred)]

                    df_chart_ml = pd.DataFrame({
                        "Histórico (M USD)": list(ing_res['ventas_hist_trim'] / 1_000_000) + [None]*n_pred,
                        "Predicción ML (M USD)": [None]*n_hist + list(ing_res['prediccion_trimestral'] / 1_000_000),
                    }, index=labels_hist + labels_pred)
                    st.line_chart(df_chart_ml)

                else:
                    st.warning(f"⚠️ {ing_res.get('mensaje', 'Error desconocido')}")

            # ════════════════════════════════════════════════════════════
            # TAB 2: LSTM Price Prediction
            # ════════════════════════════════════════════════════════════
            with tab_ml2:
                precio_res = ml_res.get('precio', {})
                if precio_res.get('exito'):
                    st.success(f"✅ {precio_res['mensaje']}")

                    # Métricas
                    mp1, mp2, mp3, mp4 = st.columns(4)
                    mp1.metric("Precio Actual", f"${precio_res['precio_actual']:,.2f}")
                    mp2.metric(f"Predicción {precio_res['dias_prediccion']}d",
                              f"${precio_res['precio_predicho_final']:,.2f}")
                    mp3.metric("Cambio Esperado", f"{precio_res['cambio_pct']:+.1f}%")
                    mp4.metric("RMSE del Modelo", f"${precio_res['rmse']:,.2f}")

                    # Gráfico: Histórico + Predicción + Bandas
                    st.markdown("##### 📊 Precio: Histórico (120d) + Predicción LSTM")

                    hist_prices = precio_res['precios_historicos']
                    pred_prices = precio_res['precios_predichos']
                    fechas_pred = precio_res['fechas_prediccion']
                    banda_sup = precio_res['banda_superior']
                    banda_inf = precio_res['banda_inferior']

                    # Crear DataFrame para gráfico
                    df_hist_plot = pd.DataFrame({
                        "Histórico": hist_prices.values,
                    }, index=hist_prices.index.strftime('%Y-%m-%d'))

                    df_pred_plot = pd.DataFrame({
                        "Predicción LSTM": pred_prices,
                        "Banda Superior (95%)": banda_sup,
                        "Banda Inferior (95%)": banda_inf,
                    }, index=[d.strftime('%Y-%m-%d') for d in fechas_pred])

                    df_combined = pd.concat([df_hist_plot, df_pred_plot])
                    st.line_chart(df_combined)

                    # Disclaimer
                    st.info(
                        "ℹ️ **Nota**: Las predicciones LSTM capturan tendencias técnicas de corto plazo. "
                        "No incorporan análisis fundamental y deben usarse como complemento, no como base de decisión."
                    )

                else:
                    st.warning(f"⚠️ {precio_res.get('mensaje', 'Error desconocido')}")

            # ════════════════════════════════════════════════════════════
            # TAB 3: Monte Carlo DCF
            # ════════════════════════════════════════════════════════════
            with tab_ml3:
                mc_res = ml_res.get('montecarlo', {})
                if mc_res.get('exito'):
                    st.success(f"✅ {mc_res['mensaje']}")

                    # Métricas principales
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("Precio Mediano (P50)", f"${mc_res['percentiles']['P50']:,.2f}")
                    mc2.metric("Rango Justo (P25-P75)",
                              f"${mc_res['percentiles']['P25']:,.2f} – ${mc_res['percentiles']['P75']:,.2f}")
                    mc3.metric("Prob. Subvalorada", f"{mc_res['probabilidad_subvalorada']:.1f}%")
                    mc4.metric("Simulaciones Válidas", f"{mc_res['n_simulaciones_validas']:,}")

                    # Histograma con st.bar_chart
                    st.markdown("##### 📊 Distribución de Precios Intrínsecos (Monte Carlo)")

                    hist_counts = mc_res['hist_counts']
                    hist_edges = mc_res['hist_edges']
                    bin_centers = (hist_edges[:-1] + hist_edges[1:]) / 2

                    df_hist_mc = pd.DataFrame({
                        "Frecuencia": hist_counts
                    }, index=[f"${x:,.0f}" for x in bin_centers])
                    st.bar_chart(df_hist_mc)

                    # Tabla de percentiles
                    st.markdown("##### 📋 Tabla de Percentiles")
                    pct = mc_res['percentiles']
                    df_pct = pd.DataFrame({
                        "Percentil": ["P5 (Pesimista)", "P10", "P25", "P50 (Mediana)", "P75", "P90", "P95 (Optimista)"],
                        "Precio Intrínseco (USD)": [
                            pct['P5'], pct['P10'], pct['P25'], pct['P50'],
                            pct['P75'], pct['P90'], pct['P95']
                        ]
                    })
                    st.dataframe(
                        df_pct.style.format({"Precio Intrínseco (USD)": "${:,.2f}"})
                        .background_gradient(cmap="RdYlGn", subset=["Precio Intrínseco (USD)"]),
                        use_container_width=True, hide_index=True
                    )

                    # Parámetros usados en la simulación
                    with st.expander("🔧 Parámetros de la Simulación"):
                        params = mc_res['parametros_simulacion']
                        st.markdown(f"""
                        | Parámetro | Distribución | Valores |
                        |---|---|---|
                        | Crecimiento Ventas | Normal | μ={params['mean_crec']*100:.2f}%, σ={params['std_crec']*100:.2f}% |
                        | Margen EBIT | Normal | μ={params['mean_margin']*100:.2f}%, σ={params['std_margin']*100:.2f}% |
                        | WACC | Triangular | min={params['wacc_min']*100:.2f}%, moda={params['wacc_base']*100:.2f}%, max={params['wacc_max']*100:.2f}% |
                        | Crec. Perpetuidad (g) | Uniforme | {params['g_min']*100:.1f}% – {params['g_max']*100:.1f}% |
                        """)

                    # Interpretación
                    precio_mkt = hist['mercado']['precio']
                    prob = mc_res['probabilidad_subvalorada']
                    if prob >= 70:
                        st.success(
                            f"🟢 **Alta probabilidad de subvaloración ({prob:.0f}%)**. "
                            f"En {prob:.0f}% de los {mc_res['n_simulaciones_validas']:,} escenarios simulados, "
                            f"el precio intrínseco supera el precio de mercado (${precio_mkt:,.2f})."
                        )
                    elif prob >= 40:
                        st.warning(
                            f"🟡 **Valoración incierta ({prob:.0f}% prob. subvalorada)**. "
                            f"Los escenarios están divididos. Rango justo: "
                            f"${pct['P25']:,.2f} – ${pct['P75']:,.2f}."
                        )
                    else:
                        st.error(
                            f"🔴 **Alta probabilidad de sobrevaloración ({100-prob:.0f}%)**. "
                            f"Solo en {prob:.0f}% de los escenarios el valor intrínseco supera "
                            f"el precio de mercado (${precio_mkt:,.2f})."
                        )

                else:
                    st.warning(f"⚠️ {mc_res.get('mensaje', 'Error desconocido')}")