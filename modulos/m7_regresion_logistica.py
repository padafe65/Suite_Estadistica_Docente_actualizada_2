import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import scipy.stats as stats
import statsmodels.api as sm
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico


# ==============================================================================
# MOTOR DE CÁLCULO DE REGRESIÓN LOGÍSTICA BINARIA (MLE)
# ==============================================================================
def _preparar_y_binaria(serie_y: pd.Series):
    """
    Convierte una serie con 2 valores/categorías distintas en y_bin (0 y 1),
    devolviendo (y_array, etiqueta_0, etiqueta_1, error_msg).
    """
    s = serie_y.dropna()
    unicos = list(pd.unique(s))
    if len(unicos) != 2:
        return None, None, None, f"La variable dependiente Y debe tener exactamente 2 categorías distintas (se encontraron {len(unicos)})."

    # Ordenar de forma determinista: si son numéricos tipo 0/1, 0 es negativo y 1 es positivo
    try:
        unicos_ord = sorted(unicos, key=lambda v: float(v))
    except (ValueError, TypeError):
        unicos_ord = sorted(unicos, key=lambda v: str(v))

    etiqueta_0, etiqueta_1 = unicos_ord[0], unicos_ord[1]
    y_bin = (s == etiqueta_1).astype(float).to_numpy()
    return y_bin, etiqueta_0, etiqueta_1, None


def _calcular_logistica_binaria(df_datos: pd.DataFrame, col_y: str, cols_x: list, umbral: float = 0.5, alpha: float = 0.05):
    sub = df_datos[[col_y] + cols_x].dropna().copy()
    y_bin, et0, et1, err_y = _preparar_y_binaria(sub[col_y])
    if err_y:
        return {"error": err_y}

    X_df = sub[cols_x].copy()
    for c in cols_x:
        X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
    mask_valid = ~X_df.isna().any(axis=1)
    X_df = X_df.loc[mask_valid].reset_index(drop=True)
    y_bin = y_bin[mask_valid.to_numpy()]

    n = len(y_bin)
    k = len(cols_x)
    if n <= k + 2:
        return {"error": f"Se necesitan más observaciones válidas ({n}) que parámetros estimados ({k + 1})."}

    X_design = sm.add_constant(X_df.to_numpy(dtype=float), has_constant="add")
    nombres_param = ["Intercepto (β₀)"] + [f"{c} (β{i+1})" for i, c in enumerate(cols_x)]

    try:
        modelo = sm.Logit(y_bin, X_design).fit(disp=False, maxiter=200)
    except Exception as e:
        return {"error": f"No fue posible ajustar el modelo logit (revise separación perfecta o colinealidad): {e}"}

    params = np.asarray(modelo.params, dtype=float)
    bse = np.asarray(modelo.bse, dtype=float)
    z_stats = np.asarray(modelo.tvalues, dtype=float)
    p_vals = np.asarray(modelo.pvalues, dtype=float)
    z_crit = float(stats.norm.ppf(1 - alpha / 2))

    odds_ratios = np.exp(params)
    or_inf = np.exp(params - z_crit * bse)
    or_sup = np.exp(params + z_crit * bse)

    df_coef = pd.DataFrame({
        "Término": nombres_param,
        "Coeficiente (β̂)": np.round(params, 5),
        "Error Est. (EE)": np.round(bse, 5),
        "Estadístico z": np.round(z_stats, 4),
        "Valor P": [round(float(pv), 6) for pv in p_vals],
        "Odds Ratio (e^β̂)": np.round(odds_ratios, 4),
        f"IC {int((1-alpha)*100)}% OR Inf": np.round(or_inf, 4),
        f"IC {int((1-alpha)*100)}% OR Sup": np.round(or_sup, 4),
        f"¿Significativo? (α={alpha})": [
            "✅ Sí" if pv < alpha else "⚠️ No" for pv in p_vals
        ],
    })

    z_lin = X_design @ params
    p_hat = np.asarray(modelo.predict(X_design), dtype=float)
    y_pred_bin = (p_hat >= umbral).astype(int)

    # Matriz de confusión (0 = et0, 1 = et1)
    tn = int(np.sum((y_bin == 0) & (y_pred_bin == 0)))
    fp = int(np.sum((y_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_bin == 1) & (y_pred_bin == 0)))
    tp = int(np.sum((y_bin == 1) & (y_pred_bin == 1)))

    exactitud = (tp + tn) / n if n > 0 else 0.0
    sensibilidad = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    especificidad = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    precision_pos = tp / (tp + fp) if (tp + fp) > 0 else np.nan

    df_confusion = pd.DataFrame(
        [
            [tn, fp],
            [fn, tp],
        ],
        index=[f"Real: {et0} (0)", f"Real: {et1} (1)"],
        columns=[f"Predicho: {et0} (0)", f"Predicho: {et1} (1)"]
    )

    # Bondad de ajuste y devianza
    llf = float(modelo.llf)
    llnull = float(modelo.llnull)
    devianza_res = -2.0 * llf
    devianza_nula = -2.0 * llnull
    g2_razon = max(0.0, devianza_nula - devianza_res)
    p_omnibus = float(1.0 - stats.chi2.cdf(g2_razon, df=max(k, 1)))
    r2_mcfadden = 1.0 - (llf / llnull) if llnull != 0 else 0.0

    # Tabla paso a paso por observación
    filas_obs = []
    for i in range(n):
        row_d = {"Obs": i + 1}
        for c in cols_x:
            row_d[c] = round(float(X_df[c].iloc[i]), 4)
        row_d[f"Y Real ({et0}=0, {et1}=1)"] = int(y_bin[i])
        row_d["Logit (zᵢ)"] = round(float(z_lin[i]), 4)
        row_d["Prob. P(Y=1)"] = round(float(p_hat[i]), 4)
        row_d[f"Clase (≥{umbral:.2f})"] = int(y_pred_bin[i])
        filas_obs.append(row_d)

    return {
        "n": n,
        "k": k,
        "col_y": col_y,
        "cols_x": cols_x,
        "X_df": X_df,
        "etiqueta_0": et0,
        "etiqueta_1": et1,
        "umbral": umbral,
        "params": params,
        "z_lin": z_lin,
        "p_hat": p_hat,
        "y_bin": y_bin,
        "y_pred_bin": y_pred_bin,
        "llf": llf,
        "llnull": llnull,
        "devianza_res": devianza_res,
        "devianza_nula": devianza_nula,
        "g2_razon": g2_razon,
        "p_omnibus": p_omnibus,
        "r2_mcfadden": r2_mcfadden,
        "aic": float(modelo.aic),
        "bic": float(modelo.bic),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "exactitud": exactitud,
        "sensibilidad": sensibilidad,
        "especificidad": especificidad,
        "precision_pos": precision_pos,
        "df_coef": df_coef,
        "df_confusion": df_confusion,
        "df_obs": pd.DataFrame(filas_obs),
    }


# ==============================================================================
# RENDERIZADOR DE RESULTADOS DE REGRESIÓN LOGÍSTICA BINARIA
# ==============================================================================
def _renderizar_resultados_logistica(res: dict, umbral: float, alpha: float, key_prefix: str):
    if "error" in res:
        st.error(res["error"])
        return

    registrar_resultado_analisis(
        "m7_logistica",
        "Regresión logística binaria",
        {
            "Variable respuesta": res["col_y"],
            "Predictores": ", ".join(res["cols_x"]),
            "Observaciones": res["n"],
            "Pseudo-R² McFadden": f"{res['r2_mcfadden']:.4f}",
            "Exactitud": f"{res['exactitud']:.4f}",
            "Sensibilidad": f"{res['sensibilidad']:.4f}",
            "Especificidad": f"{res['especificidad']:.4f}",
            "P-valor global": f"{res['p_omnibus']:.6g}",
            "Umbral de clasificación": umbral,
            "Alfa": alpha,
            "Coeficientes y odds ratios": "; ".join(
                f"{fila['Término']}: β={fila['Coeficiente (β̂)']}, OR={fila['Odds Ratio (e^β̂)']}"
                for _, fila in res["df_coef"].iterrows()
            )
        },
        (
            "El modelo aporta evidencia global significativa."
            if res["p_omnibus"] < alpha
            else "No hay evidencia suficiente de significancia global al nivel elegido."
        )
    )

    st.markdown("### 1. Ajuste del Modelo, Bondad de Ajuste y Clasificación")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Pseudo-R² (McFadden)", f"{res['r2_mcfadden']*100:.2f}%")
    m2.metric("Exactitud (Accuracy)", f"{res['exactitud']*100:.2f}%")
    m3.metric("Sensibilidad (Recall 1)", f"{res['sensibilidad']*100:.1f}%" if not np.isnan(res["sensibilidad"]) else "N/A")
    m4.metric("Especificidad (0)", f"{res['especificidad']*100:.1f}%" if not np.isnan(res["especificidad"]) else "N/A")
    m5.metric("Log-Verosimilitud", f"{res['llf']:.3f}")

    # Ecuación logit en LaTeX limpio
    y_clean = res["col_y"].replace("_", "\\_")
    et1_clean = str(res["etiqueta_1"]).replace("_", "\\_")
    terminos_z = [f"{res['params'][0]:.4f}"]
    for i, cx in enumerate(res["cols_x"]):
        b_val = res["params"][i + 1]
        signo = "+" if b_val >= 0 else "-"
        x_clean = cx.replace("_", "\\_")
        terminos_z.append(rf"{signo} {abs(b_val):.4f} \cdot \text{{{x_clean}}}")

    st.success(f"**Ecuación Logit Estimada para P({y_clean} = {et1_clean}):**")
    st.latex(r"z_i = \ln\!\left(\frac{p_i}{1 - p_i}\right) = " + " ".join(terminos_z))
    st.latex(r"\hat{p}_i = P(Y_i = 1 \mid \mathbf{x}_i) = \frac{1}{1 + e^{-z_i}}")

    st.info(
        f"**Contraste Global del Modelo (Razón de Verosimilitudes $G^2$):** "
        f"$G^2 = -2(\\ell_{{nulo}} - \\ell_{{modelo}}) = {res['g2_razon']:.4f}$ "
        f"con $gl = {res['k']}$ y valor $p = {res['p_omnibus']:.6f}$ "
        f"({'✅ El modelo aporta información significativa frente al modelo nulo.' if res['p_omnibus'] < alpha else '⚠️ Sin evidencia global significativa al nivel α elegido.'})"
    )

    st.markdown("### 2. Coeficientes Estimados, Odds Ratios ($e^{\\hat{\\beta}}$) e Intervalos de Confianza")
    st.dataframe(res["df_coef"], use_container_width=True, hide_index=True)

    st.markdown(
        "**Cómo leer el Odds Ratio ($OR = e^{\\hat{\\beta}_j}$):**\n"
        "- Si $OR > 1$: al aumentar $X_j$ en 1 unidad (manteniendo las demás constantes), **aumentan los odds** del evento $Y = 1$.\n"
        "- Si $OR < 1$: al aumentar $X_j$ en 1 unidad, **disminuyen los odds** del evento $Y = 1$.\n"
        "- Si el intervalo de confianza del $OR$ incluye el valor $1.0$, el efecto no es estadísticamente significativo al nivel $\\alpha$."
    )

    # 3. Matriz de Confusión y Gráficos
    st.markdown("### 3. Matriz de Confusión y Curva Logística")
    col_c1, col_c2 = st.columns([1, 1.35])

    with col_c1:
        st.markdown(f"**Matriz de Confusión (Umbral de corte = {umbral:.2f}):**")
        st.dataframe(res["df_confusion"], use_container_width=True)
        st.caption(
            f"Verdaderos Positivos (VP): {res['tp']} | Verdaderos Negativos (VN): {res['tn']} | "
            f"Falsos Positivos (FP): {res['fp']} | Falsos Negativos (FN): {res['fn']} | AIC: {res['aic']:.2f}"
        )

    with col_c2:
        fig_log, ax_log = plt.subplots(figsize=(6.2, 4.0))
        if res["k"] == 1:
            x_col = res["cols_x"][0]
            x_vals = res["X_df"][x_col].to_numpy(dtype=float)
            ax_log.scatter(x_vals, res["y_bin"], color="#1f77b4", alpha=0.75, edgecolor="black", label=f"Observaciones reales (0/1)")

            x_grid = np.linspace(x_vals.min(), x_vals.max(), 250)
            X_grid = sm.add_constant(x_grid, has_constant="add")
            z_grid = X_grid @ res["params"]
            p_grid = 1.0 / (1.0 + np.exp(-z_grid))
            ax_log.plot(x_grid, p_grid, color="#d62728", lw=2.3, label="Curva logística P(Y=1)")
            ax_log.axhline(umbral, color="#2ca02c", linestyle="--", lw=1.3, label=f"Umbral ({umbral:.2f})")
            ax_log.set_xlabel(x_col)
            ax_log.set_ylabel(f"Probabilidad P({y_clean} = {et1_clean})")
            ax_log.set_title(f"Curva Logística Ajustada vs. {x_col}", fontweight="bold")
        else:
            orden = np.argsort(res["z_lin"])
            z_ord = res["z_lin"][orden]
            p_ord = res["p_hat"][orden]
            y_ord = res["y_bin"][orden]
            ax_log.scatter(z_ord, y_ord, color="#1f77b4", alpha=0.65, edgecolor="black", label="Observaciones reales (0/1)")
            ax_log.plot(z_ord, p_ord, color="#d62728", lw=2.3, label="Probabilidad estimada P(Y=1)")
            ax_log.axhline(umbral, color="#2ca02c", linestyle="--", lw=1.3, label=f"Umbral ({umbral:.2f})")
            ax_log.set_xlabel("Predictor lineal z = Xβ")
            ax_log.set_ylabel(f"Probabilidad P({y_clean} = {et1_clean})")
            ax_log.set_title("Curva Logística en Función del Índice Lineal z", fontweight="bold")

        ax_log.legend(fontsize=8)
        ax_log.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_log)

    # 4. Tabla de cálculos fila a fila e inspector individual
    with st.expander("📋 Ver Tabla Paso a Paso por Observación (zᵢ, Probabilidad P(Y=1) y Clasificación)"):
        st.dataframe(res["df_obs"], use_container_width=True, hide_index=True)

        idx_sel = st.selectbox(
            "Selecciona una fila para ver la sustitución de zᵢ y P(Y=1):",
            options=list(range(1, res["n"] + 1)),
            key=f"sel_fila_log_{key_prefix}"
        ) - 1
        z_val = res["z_lin"][idx_sel]
        p_val = res["p_hat"][idx_sel]
        st.latex(rf"z_{{{idx_sel+1}}} = {z_val:.4f} \quad \Longrightarrow \quad \hat{{p}}_{{{idx_sel+1}}} = \frac{{1}}{{1 + e^{{-({z_val:.4f})}}}} = \mathbf{{{p_val:.4f}}}")

    # 5. Simulador interactivo de predicción
    st.markdown("### 4. Simulador de Probabilidad para un Nuevo Caso")
    cols_sim = st.columns(min(res["k"], 4))
    x_nuevo = [1.0]
    for i, cx in enumerate(res["cols_x"]):
        ui_col = cols_sim[i % len(cols_sim)]
        med_val = float(res["X_df"][cx].mean())
        v_sim = ui_col.number_input(f"{cx}:", value=round(med_val, 2), key=f"sim_log_{key_prefix}_{cx}")
        x_nuevo.append(v_sim)

    z_sim = float(np.array(x_nuevo, dtype=float) @ res["params"])
    p_sim = float(1.0 / (1.0 + math.exp(-z_sim)))
    pred_sim = et1_clean if p_sim >= umbral else str(res["etiqueta_0"]).replace("_", "\\_")

    s1, s2, s3 = st.columns(3)
    s1.metric("Índice Logit (z)", f"{z_sim:.4f}")
    s2.metric("Probabilidad Estimada P(Y=1)", f"{p_sim*100:.2f}%")
    s3.metric("Clasificación Sugerida", pred_sim)


# ==============================================================================
# VISTAS DEL FLUJO PEDAGÓGICO (TEORÍA + EJEMPLO GUÍA, EJEMPLO VIVO, PRÁCTICA)
# ==============================================================================
def _vista_teoria():
    st.header("Fundamento Teórico: Regresión Logística Binaria")
    st.markdown(
        "Cuando la variable dependiente $Y$ es **binaria** (por ejemplo: *Aprueba / Reprueba*, *Deserta / Continúa*, *Éxito / Fracaso*, codificada como $0$ o $1$), "
        "la regresión lineal clásica puede arrojar probabilidades fuera del intervalo $[0, 1]$ y violar los supuestos de residuos normales con varianza constante. "
        "La **regresión logística binaria** modela directamente la probabilidad de ocurrencia mediante una función sigmoide."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Función Logística, Logit y Odds Ratio")
        st.latex(r"z_i = \beta_0 + \beta_1 x_{i1} + \beta_2 x_{i2} + \dots + \beta_k x_{ik}")
        st.latex(r"P(Y_i = 1 \mid \mathbf{x}_i) = p_i = \frac{1}{1 + e^{-z_i}} = \frac{e^{z_i}}{1 + e^{z_i}}")
        st.latex(r"\text{logit}(p_i) = \ln\!\left(\frac{p_i}{1 - p_i}\right) = z_i \qquad ; \qquad OR_j = e^{\beta_j}")
        st.markdown(r"""
**Significado de cada símbolo:**
- $p_i = P(Y_i = 1 \mid \mathbf{x}_i)$: Probabilidad condicional de que ocurra el evento de interés ($1$) dada la observación $i$.
- $z_i$: Combinación lineal o **logit** (logaritmo natural de los *odds* o momios).
- $\frac{p_i}{1 - p_i}$: *Odds* (razón entre la probabilidad de éxito y la probabilidad de no éxito).
- $OR_j = e^{\beta_j}$: **Odds Ratio** asociado a un incremento unitario en $X_j$.
        """)

    with c2:
        st.subheader("2. Máxima Verosimilitud y Evaluación del Modelo")
        st.latex(r"\ell(\boldsymbol{\beta}) = \sum_{i=1}^{n} \Big[ y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \Big]")
        st.latex(r"\text{Exactitud} = \frac{VP + VN}{n} \quad ; \quad \text{Sensibilidad} = \frac{VP}{VP + FN} \quad ; \quad \text{Especificidad} = \frac{VN}{VN + FP}")
        st.markdown(r"""
**Aspectos clave para el análisis:**
- **Estimación MLE:** Los parámetros $\boldsymbol{\beta}$ se estiman maximizando la log-verosimilitud $\ell(\boldsymbol{\beta})$ (método iterativo de Newton-Raphson / IRLS).
- **Devianza y Prueba $G^2$:** Compara el modelo ajustado contra el modelo nulo (solo intercepto), siguiendo aproximadamente una distribución $\chi^2$ con $k$ grados de libertad.
- **Umbral de clasificación:** Por lo general se asigna clase $1$ si $\hat{p}_i \ge 0.50$, aunque puede ajustarse según el costo de falsos positivos o falsos negativos.
        """)

    st.markdown("---")
    st.subheader("3. Ejemplo Guía Resuelto Paso a Paso (Horas de Estudio vs. Aprobación)")
    st.markdown(
        "A continuación se muestra un ejemplo resuelto ($n = 16$ estudiantes) donde $Y = 1$ indica **Aprueba** y $Y = 0$ indica **No aprueba** en función de las **Horas de estudio**:"
    )

    df_guia_log = pd.DataFrame({
        "Horas_Estudio": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5],
        "Aprueba_Bin":   [0,   0,   0,   0,   0,   1,   0,   1,   1,   0,   1,   1,   1,   1,   1,   1],
    })
    res_guia = _calcular_logistica_binaria(df_guia_log, "Aprueba_Bin", ["Horas_Estudio"], umbral=0.5, alpha=0.05)
    _renderizar_resultados_logistica(res_guia, umbral=0.5, alpha=0.05, key_prefix="teoria_log_guia")


def _vista_ejemplo():
    st.header("Ejemplo Interactivo Tipo Excel (Edita los datos en vivo)")
    st.markdown(
        "Modifica valores en la tabla y observa cómo se actualizan los coeficientes $\\hat{\\beta}$, "
        "los *Odds Ratios* ($e^{\\hat{\\beta}}$), la curva logística y la matriz de confusión."
    )

    caso = st.selectbox(
        "Seleccione el caso precargado:",
        [
            "Caso 1 (Básico): Horas de Estudio vs. Aprobación (1 predictor, n=16)",
            "Caso 2 (Intermedio): Horas de Estudio y Simulacros (2 predictores, n=18)",
            "Caso 3 (Avanzado): Modelo educativo con 3 predictores simulados (n=60)",
        ],
        key="sel_caso_log_ej"
    )
    c_opt1, c_opt2 = st.columns(2)
    umbral = c_opt1.slider("Umbral de clasificación (corte en probabilidad):", min_value=0.10, max_value=0.90, value=0.50, step=0.05, key="umbral_ej_log")
    alpha = c_opt2.select_slider("Nivel de significancia (α):", options=[0.10, 0.05, 0.01], value=0.05, key="alpha_ej_log")

    if "Caso 1" in caso:
        df_base = pd.DataFrame({
            "Horas_Estudio": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5],
            "Aprueba":       [0,   0,   0,   0,   0,   1,   0,   1,   1,   0,   1,   1,   1,   1,   1,   1],
        })
        col_y = "Aprueba"
        cols_x = ["Horas_Estudio"]
    elif "Caso 2" in caso:
        df_base = pd.DataFrame({
            "Horas_Estudio": [1.5, 2.0, 2.5, 3.0, 3.0, 4.0, 4.5, 5.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.0, 8.5, 9.0],
            "Simulacros":    [1,   1,   2,   1,   2,   2,   3,   2,   3,   3,   4,   3,   4,   4,   5,   4,   5,   5],
            "Aprueba":       [0,   0,   0,   0,   0,   0,   1,   0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1],
        })
        col_y = "Aprueba"
        cols_x = ["Horas_Estudio", "Simulacros"]
    else:
        rng = np.random.default_rng(2026)
        horas = rng.uniform(1, 10, 60)
        asistencia = rng.uniform(50, 100, 60)
        simulacros = rng.integers(0, 7, 60)
        logit = -4.0 + 0.28 * horas + 0.035 * asistencia + 0.22 * simulacros
        probabilidad = 1.0 / (1.0 + np.exp(-logit))
        aprueba = rng.binomial(1, probabilidad)
        df_base = pd.DataFrame({
            "Horas_Estudio": horas.round(1),
            "Asistencia_Pct": asistencia.round(1),
            "Simulacros": simulacros,
            "Aprueba": aprueba
        })
        col_y = "Aprueba"
        cols_x = ["Horas_Estudio", "Asistencia_Pct", "Simulacros"]

    df_edit = st.data_editor(df_base, num_rows="dynamic", use_container_width=True, key=f"ed_log_{caso[:6]}")
    res = _calcular_logistica_binaria(df_edit, col_y, cols_x, umbral=umbral, alpha=alpha)
    _renderizar_resultados_logistica(res, umbral=umbral, alpha=alpha, key_prefix="ej_log")


def _vista_practica(df: pd.DataFrame):
    st.header("¡Manos a la Obra! Laboratorio de Regresión Logística Binaria")
    if df is None or df.empty:
        st.warning("Por favor cargue una tabla de datos desde el menú lateral.")
        return

    todas_cols = df.columns.tolist()
    cols_num = df.select_dtypes(include=[np.number]).columns.tolist()

    # Candidatas con exactamente 2 valores únicos
    candidatas_y = [c for c in todas_cols if df[c].nunique(dropna=True) == 2]
    if not candidatas_y:
        st.warning("No se detectaron columnas con exactamente 2 categorías/valores distintos para usar como variable binaria Y.")
        candidatas_y = todas_cols

    c1, c2, c3 = st.columns([1.2, 1.8, 1.0])
    col_y = c1.selectbox("Variable Dependiente Binaria (Y):", options=candidatas_y, key="prac_log_y")
    disponibles_x = [c for c in cols_num if c != col_y]
    cols_x = c2.multiselect(
        "Variables Predictoras Numéricas (X):",
        options=disponibles_x,
        default=[disponibles_x[0]] if disponibles_x else [],
        key="prac_log_x"
    )
    umbral = c3.slider("Umbral corte:", min_value=0.10, max_value=0.90, value=0.50, step=0.05, key="prac_log_umbral")

    alpha = st.select_slider("Nivel de significancia (α):", options=[0.10, 0.05, 0.01], value=0.05, key="prac_log_alpha")

    if not cols_x:
        st.info("Selecciona al menos una variable predictora numérica X.")
        return

    res = _calcular_logistica_binaria(df, col_y, cols_x, umbral=umbral, alpha=alpha)
    _renderizar_resultados_logistica(res, umbral=umbral, alpha=alpha, key_prefix="prac_log")


def mostrar_modulo_regresion_logistica(df: pd.DataFrame):
    st.title("🎯 Módulo 7: Regresión Logística Binaria")
    renderizar_flujo_pedagogico(
        clave_modulo="m7_logistica",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Modelar una variable binaria mediante regresión logística.",
            "Interpretar odds ratios y probabilidades predichas.",
            "Evaluar clasificación con una matriz de confusión.",
            "Seleccionar un umbral según el objetivo del análisis."
        ],
        errores_comunes=[
            "Interpretar odds como probabilidad directa.",
            "Usar una exactitud elevada sin revisar el desbalance de clases.",
            "Elegir el umbral por conveniencia sin considerar costos.",
            "Comparar coeficientes sin considerar su escala."
        ]
    )