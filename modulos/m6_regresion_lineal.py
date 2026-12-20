import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import scipy.stats as stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera, durbin_watson
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico


# ==============================================================================
# MOTOR DE CÁLCULO MATRICIAL Y DE SUMATORIAS PARA CORRELACIÓN Y REGRESIÓN
# ==============================================================================
def _calcular_regresion_lineal(df_datos: pd.DataFrame, col_y: str, cols_x: list, alpha: float = 0.05):
    datos = df_datos[[col_y] + cols_x].dropna().copy()
    for c in [col_y] + cols_x:
        datos[c] = pd.to_numeric(datos[c], errors="coerce")
    datos = datos.dropna().reset_index(drop=True)

    n = len(datos)
    k = len(cols_x)
    p = k + 1  # número de parámetros incluyendo intercepto

    y = datos[col_y].to_numpy(dtype=float)
    X_raw = datos[cols_x].to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), X_raw])
    nombres_param = ["Intercepto (β₀)"] + [f"{c} (β{i+1})" for i, c in enumerate(cols_x)]
    nombres_cols_X = ["1 (Constante)"] + cols_x

    # Matrices paso a paso (estilo hoja de cálculo Regresion con matrices.xlsx)
    XT = X.T
    XTX = XT @ X
    XTX_inv = np.linalg.pinv(XTX)
    XTY = XT @ y
    beta_hat = XTX_inv @ XTY

    y_hat = X @ beta_hat
    residuos = y - y_hat
    y_bar = float(np.mean(y))

    sct = float(np.sum((y - y_bar) ** 2))
    scr = float(np.sum((y_hat - y_bar) ** 2))
    sce = float(np.sum(residuos ** 2))

    gl_reg = k
    gl_res = n - p
    gl_tot = n - 1

    cmr = scr / gl_reg if gl_reg > 0 else np.nan
    cme = sce / gl_res if gl_res > 0 else np.nan
    error_tipico = math.sqrt(cme) if (gl_res > 0 and cme >= 0) else np.nan

    f_calc = cmr / cme if (cme and cme > 0) else np.nan
    f_crit = float(stats.f.ppf(1 - alpha, gl_reg, gl_res)) if gl_res > 0 else np.nan
    p_valor_f = float(1 - stats.f.cdf(f_calc, gl_reg, gl_res)) if (gl_res > 0 and not np.isnan(f_calc)) else np.nan

    r2 = scr / sct if sct > 0 else 0.0
    r_mult = math.sqrt(max(0.0, r2))
    r2_adj = 1.0 - (1.0 - r2) * (n - 1) / gl_res if gl_res > 0 else np.nan

    # Tabla de sumatorias estilo Excel cuando k == 1 (Regresión Simple)
    detalle_simple = None
    if k == 1:
        x_col = cols_x[0]
        x = datos[x_col].to_numpy(dtype=float)
        x_bar = float(np.mean(x))
        dx = x - x_bar
        dy = y - y_bar
        dx_dy = dx * dy
        dx2 = dx ** 2
        dy2 = dy ** 2
        e2 = residuos ** 2

        sxx = float(np.sum(dx2))
        syy = float(np.sum(dy2))
        sxy = float(np.sum(dx_dy))
        r_pearson, p_pearson = stats.pearsonr(x, y) if n >= 3 else (np.nan, np.nan)
        rho_spearman, p_spearman = stats.spearmanr(x, y) if n >= 3 else (np.nan, np.nan)

        filas_tabla = []
        for i in range(n):
            filas_tabla.append({
                "Obs (i)": f"Fila {i + 1}",
                f"X ({x_col})": round(x[i], 4),
                f"Y ({col_y})": round(y[i], 4),
                "xᵢ - x̄": round(dx[i], 4),
                "yᵢ - ȳ": round(dy[i], 4),
                "(xᵢ - x̄)(yᵢ - ȳ)": round(dx_dy[i], 4),
                "(xᵢ - x̄)²": round(dx2[i], 4),
                "(yᵢ - ȳ)²": round(dy2[i], 4),
                "Pronóstico (ŷᵢ)": round(y_hat[i], 4),
                "Residuo (eᵢ)": round(residuos[i], 4),
                "eᵢ²": round(e2[i], 4),
            })

        # Fila de Sumas (Σ)
        filas_tabla.append({
            "Obs (i)": "SUMA (Σ)",
            f"X ({x_col})": round(float(np.sum(x)), 4),
            f"Y ({col_y})": round(float(np.sum(y)), 4),
            "xᵢ - x̄": 0.0,
            "yᵢ - ȳ": 0.0,
            "(xᵢ - x̄)(yᵢ - ȳ)": round(sxy, 4),
            "(xᵢ - x̄)²": round(sxx, 4),
            "(yᵢ - ȳ)²": round(syy, 4),
            "Pronóstico (ŷᵢ)": round(float(np.sum(y_hat)), 4),
            "Residuo (eᵢ)": 0.0,
            "eᵢ²": round(sce, 4),
        })

        # Fila de Medias
        filas_tabla.append({
            "Obs (i)": "MEDIA (x̄, ȳ)",
            f"X ({x_col})": round(x_bar, 4),
            f"Y ({col_y})": round(y_bar, 4),
            "xᵢ - x̄": "-",
            "yᵢ - ȳ": "-",
            "(xᵢ - x̄)(yᵢ - ȳ)": f"Sxy = {sxy:.4f}",
            "(xᵢ - x̄)²": f"Sxx = {sxx:.4f}",
            "(yᵢ - ȳ)²": f"Syy = {syy:.4f}",
            "Pronóstico (ŷᵢ)": round(float(np.mean(y_hat)), 4),
            "Residuo (eᵢ)": "-",
            "eᵢ²": f"SCE = {sce:.4f}",
        })

        detalle_simple = {
            "x_col": x_col,
            "x": x,
            "x_bar": x_bar,
            "y_bar": y_bar,
            "sxx": sxx,
            "syy": syy,
            "sxy": sxy,
            "r_pearson": float(r_pearson),
            "p_pearson": float(p_pearson),
            "rho_spearman": float(rho_spearman),
            "p_spearman": float(p_spearman),
            "df_hoja_simple": pd.DataFrame(filas_tabla),
        }

    # Errores estándar, estadísticos t, p-valores e IC de los coeficientes
    cov_beta = cme * XTX_inv
    se_beta = np.sqrt(np.maximum(np.diag(cov_beta), 0.0))
    t_stats = np.where(se_beta > 0, beta_hat / se_beta, np.nan)
    p_vals_t = [float(2 * (1 - stats.t.cdf(abs(t), df=gl_res))) if not np.isnan(t) else np.nan for t in t_stats]
    t_crit = float(stats.t.ppf(1 - alpha / 2, df=gl_res)) if gl_res > 0 else np.nan
    ic_inf = beta_hat - t_crit * se_beta
    ic_sup = beta_hat + t_crit * se_beta

    # VIF para multicolinealidad
    vifs = [np.nan]
    if k >= 2:
        for idx_col in range(1, p):
            try:
                vifs.append(round(float(variance_inflation_factor(X, idx_col)), 4))
            except Exception:
                vifs.append(np.nan)
    else:
        vifs.append(1.0)

    df_coef = pd.DataFrame({
        "Término": nombres_param,
        "Coeficiente (β̂)": np.round(beta_hat, 6),
        "Error Estándar": np.round(se_beta, 6),
        "Estadístico t": np.round(t_stats, 4),
        "Valor P": [round(pv, 6) if not np.isnan(pv) else np.nan for pv in p_vals_t],
        f"IC {int((1-alpha)*100)}% Inferior": np.round(ic_inf, 4),
        f"IC {int((1-alpha)*100)}% Superior": np.round(ic_sup, 4),
        "VIF": vifs,
        f"¿Significativo? (α={alpha})": [
            "✅ Sí" if (not np.isnan(pv) and pv < alpha) else "⚠️ No" for pv in p_vals_t
        ],
    })

    df_anova_reg = pd.DataFrame([
        {
            "Fuente de Variación": "Regresión (Modelo)",
            "Grados de Libertad (gl)": gl_reg,
            "Suma de Cuadrados (SC)": round(scr, 4),
            "Cuadrado Medio (CM)": round(cmr, 4),
            "Razón F": round(f_calc, 4),
            "F Crítico": round(f_crit, 4),
            "Valor P (F)": round(p_valor_f, 6),
        },
        {
            "Fuente de Variación": "Residuos (Error)",
            "Grados de Libertad (gl)": gl_res,
            "Suma de Cuadrados (SC)": round(sce, 4),
            "Cuadrado Medio (CM)": round(cme, 4),
            "Razón F": np.nan,
            "F Crítico": np.nan,
            "Valor P (F)": np.nan,
        },
        {
            "Fuente de Variación": "Total",
            "Grados de Libertad (gl)": gl_tot,
            "Suma de Cuadrados (SC)": round(sct, 4),
            "Cuadrado Medio (CM)": np.nan,
            "Razón F": np.nan,
            "F Crítico": np.nan,
            "Valor P (F)": np.nan,
        },
    ])

    res_std = residuos / np.std(residuos, ddof=1) if np.std(residuos, ddof=1) > 0 else np.zeros_like(residuos)
    df_residuos = pd.DataFrame({
        "Observación": np.arange(1, n + 1),
        f"Y Real ({col_y})": np.round(y, 4),
        "Pronóstico (Ŷ)": np.round(y_hat, 4),
        "Residuo (e = Y - Ŷ)": np.round(residuos, 4),
        "Residuo Estándar": np.round(res_std, 4),
    })

    jb_stat, jb_p, skew_res, kurt_res = jarque_bera(residuos)
    sw_stat, sw_p = stats.shapiro(residuos[:5000]) if n >= 3 else (np.nan, np.nan)
    dw_stat = float(durbin_watson(residuos))

    df_X = pd.DataFrame(np.round(X, 4), columns=nombres_cols_X, index=[f"Obs {i+1}" for i in range(n)])
    df_XTX = pd.DataFrame(np.round(XTX, 4), columns=nombres_cols_X, index=nombres_cols_X)
    df_XTX_inv = pd.DataFrame(np.round(XTX_inv, 6), columns=nombres_cols_X, index=nombres_cols_X)
    df_XTY = pd.DataFrame({"Xᵀ·Y": np.round(XTY, 4)}, index=nombres_cols_X)
    df_beta_vec = pd.DataFrame({
        "Parámetro": [f"β{i}" for i in range(p)],
        "Variable": nombres_cols_X,
        "Estimación (XᵀX)⁻¹(XᵀY)": np.round(beta_hat, 6)
    })

    return {
        "n": n,
        "k": k,
        "p": p,
        "col_y": col_y,
        "cols_x": cols_x,
        "datos": datos,
        "y": y,
        "X": X,
        "y_hat": y_hat,
        "residuos": residuos,
        "res_std": res_std,
        "beta_hat": beta_hat,
        "XTX_inv": XTX_inv,
        "cme": cme,
        "gl_res": gl_res,
        "r_mult": r_mult,
        "r2": r2,
        "r2_adj": r2_adj,
        "error_tipico": error_tipico,
        "sct": sct,
        "scr": scr,
        "sce": sce,
        "f_calc": f_calc,
        "f_crit": f_crit,
        "p_valor_f": p_valor_f,
        "df_coef": df_coef,
        "df_anova_reg": df_anova_reg,
        "df_residuos": df_residuos,
        "df_X": df_X,
        "df_XTX": df_XTX,
        "df_XTX_inv": df_XTX_inv,
        "df_XTY": df_XTY,
        "df_beta_vec": df_beta_vec,
        "detalle_simple": detalle_simple,
        "jb": (float(jb_stat), float(jb_p), float(skew_res), float(kurt_res)),
        "shapiro": (float(sw_stat), float(sw_p)),
        "dw": dw_stat,
    }


def _exportar_excel_regresion(res: dict) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        resumen_metricas = pd.DataFrame({
            "Indicador": [
                "Coeficiente de correlación múltiple (R)",
                "Coeficiente de determinación (R²)",
                "R² ajustado",
                "Error típico de estimación",
                "Observaciones (n)",
                "Predictores (k)",
                "Estadístico Jarque-Bera (Normalidad residuos)",
                "Valor P Jarque-Bera",
                "Estadístico Durbin-Watson"
            ],
            "Valor": [
                round(res["r_mult"], 6),
                round(res["r2"], 6),
                round(res["r2_adj"], 6),
                round(res["error_tipico"], 6),
                res["n"],
                res["k"],
                round(res["jb"][0], 4),
                round(res["jb"][1], 6),
                round(res["dw"], 4),
            ]
        })
        resumen_metricas.to_excel(writer, sheet_name="1_Resumen_Modelo", index=False)
        res["df_anova_reg"].to_excel(writer, sheet_name="1_Resumen_Modelo", startrow=12, index=False)
        res["df_coef"].to_excel(writer, sheet_name="1_Resumen_Modelo", startrow=18, index=False)

        if res["detalle_simple"] is not None:
            res["detalle_simple"]["df_hoja_simple"].to_excel(writer, sheet_name="2_Sumatorias_Simple", index=False)

        res["df_X"].to_excel(writer, sheet_name="3_Matrices_OLS")
        start_r = len(res["df_X"]) + 4
        res["df_XTX"].to_excel(writer, sheet_name="3_Matrices_OLS", startrow=start_r)
        start_r += len(res["df_XTX"]) + 4
        res["df_XTX_inv"].to_excel(writer, sheet_name="3_Matrices_OLS", startrow=start_r)
        start_r += len(res["df_XTX_inv"]) + 4
        res["df_beta_vec"].to_excel(writer, sheet_name="3_Matrices_OLS", startrow=start_r, index=False)

        res["df_residuos"].to_excel(writer, sheet_name="4_Pronosticos_Residuos", index=False)
    return output.getvalue()


def _estilizar_hoja_simple(df_s: pd.DataFrame):
    def _row_style(row):
        obs = str(row["Obs (i)"])
        if "SUMA" in obs:
            return ["background-color: #FFF2CC; font-weight: bold; color: #111;"] * len(row)
        if "MEDIA" in obs:
            return ["background-color: #D9E1F2; font-weight: bold; color: #0B2545;"] * len(row)
        return [""] * len(row)

    return df_s.style.apply(_row_style, axis=1)


# ==============================================================================
# RENDERIZADOR COMPLETO DE RESULTADOS DE CORRELACIÓN Y REGRESIÓN LINEAL
# ==============================================================================
def _renderizar_resultados_regresion(res: dict, alpha: float, key_prefix: str):
    terminos_reporte = [f"{res['beta_hat'][0]:.4g}"]
    for indice, nombre_x in enumerate(res["cols_x"], start=1):
        coeficiente = float(res["beta_hat"][indice])
        terminos_reporte.append(f"{coeficiente:+.4g}·{nombre_x}")
    registrar_resultado_analisis(
        "m6_reg_lineal",
        "Regresión lineal",
        {
            "Variable respuesta": res["col_y"],
            "Predictores": ", ".join(res["cols_x"]),
            "Observaciones": res["n"],
            "R²": f"{res['r2']:.4f}",
            "R² ajustado": f"{res['r2_adj']:.4f}",
            "F global": f"{res['f_calc']:.4f}",
            "P-valor global": f"{res['p_valor_f']:.6g}",
            "Alfa": alpha,
            "Ecuación": f"{res['col_y']} estimada = " + " ".join(terminos_reporte)
        },
        (
            "El modelo es globalmente significativo al nivel elegido."
            if res["p_valor_f"] < alpha
            else "No hay evidencia suficiente de significancia global al nivel elegido."
        )
    )
    # 1. Métricas resumen (estilo salida de Análisis de Datos Excel)
    st.markdown("### 1. Estadísticas de la Regresión, Correlación y Bondad de Ajuste")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Correlación Múltiple (R)", f"{res['r_mult']:.4f}")
    m2.metric("Coef. Determinación (R²)", f"{res['r2']*100:.2f}%")
    m3.metric("R² Ajustado", f"{res['r2_adj']*100:.2f}%")
    m4.metric("Error Típico (sₑ)", f"{res['error_tipico']:.4f}")
    m5.metric("Observaciones (n)", res["n"])

    # Ecuación estimada en LaTeX limpio (con doble barra \\ en rf-string)
    y_clean = res["col_y"].replace("_", "\\_")
    terminos_eq = [f"{res['beta_hat'][0]:.4f}"]
    for i, col_x in enumerate(res["cols_x"]):
        b_val = res["beta_hat"][i + 1]
        signo = "+" if b_val >= 0 else "-"
        x_clean = col_x.replace("_", "\\_")
        terminos_eq.append(rf"{signo} {abs(b_val):.4f} \cdot \text{{{x_clean}}}")

    st.success("**Ecuación de Regresión Estimada:**")
    st.latex(rf"\widehat{{\text{{{y_clean}}}}} = " + " ".join(terminos_eq))

    # 2. Si es Regresión Lineal Simple (k == 1): Tabla de Sumatorias Tipo Excel + Sustitución Paso a Paso
    if res["detalle_simple"] is not None:
        det = res["detalle_simple"]
        st.markdown("### 2. Hoja de Cálculo de Sumatorias y Correlación (Paso a Paso Tipo Excel)")
        st.markdown(
            "En regresión simple, cada fila calcula cuánto se desvía $x_i$ de su media $\\bar{x}$ y cuánto se desvía $y_i$ de su media $\\bar{y}$. "
            "Al sumar las columnas obtenemos $S_{xy}$, $S_{xx}$ y $S_{yy}$:"
        )
        st.dataframe(_estilizar_hoja_simple(det["df_hoja_simple"]), use_container_width=True, hide_index=True)

        # Sustitución numérica paso a paso de Pendiente, Intercepto y Correlación r
        c_f1, c_f2 = st.columns(2)
        with c_f1:
            st.markdown("**Sustitución para Pendiente ($\\hat{\\beta}_1$) e Intercepto ($\\hat{\\beta}_0$):**")
            st.latex(
                rf"\hat{{\beta}}_1 = \frac{{S_{{xy}}}}{{S_{{xx}}}} = \frac{{\sum (x_i - \bar{{x}})(y_i - \bar{{y}})}}{{\sum (x_i - \bar{{x}})^2}} "
                rf"= \frac{{{det['sxy']:.4f}}}{{{det['sxx']:.4f}}} = \mathbf{{{res['beta_hat'][1]:.4f}}}"
            )
            st.latex(
                rf"\hat{{\beta}}_0 = \bar{{y}} - \hat{{\beta}}_1 \bar{{x}} = {det['y_bar']:.4f} - ({res['beta_hat'][1]:.4f})({det['x_bar']:.4f}) "
                rf"= \mathbf{{{res['beta_hat'][0]:.4f}}}"
            )
        with c_f2:
            st.markdown("**Sustitución para Correlación de Pearson ($r$) y $R^2$:**")
            st.latex(
                rf"r = \frac{{S_{{xy}}}}{{\sqrt{{S_{{xx}} \cdot S_{{yy}}}}}} = \frac{{{det['sxy']:.4f}}}{{\sqrt{{{det['sxx']:.4f} \cdot {det['syy']:.4f}}}}} "
                rf"= \mathbf{{{det['r_pearson']:.4f}}}"
            )
            st.latex(
                rf"R^2 = r^2 = ({det['r_pearson']:.4f})^2 = \mathbf{{{res['r2']:.4f}}} \; ({res['r2']*100:.2f}\%)"
            )
            st.caption(
                f"Correlación de Pearson: r = {det['r_pearson']:.4f} (p = {det['p_pearson']:.5f}) | "
                f"Correlación no paramétrica de Spearman: ρ = {det['rho_spearman']:.4f} (p = {det['p_spearman']:.5f})"
            )

        # Inspector interactivo de una observación individual
        with st.expander("🔎 Inspector de Fila Individual (Para explicar una observación paso a paso en clase)"):
            idx_obs = st.selectbox(
                "Selecciona una observación (fila):",
                options=list(range(1, res["n"] + 1)),
                key=f"ins_obs_{key_prefix}"
            ) - 1
            xi = det["x"][idx_obs]
            yi = res["y"][idx_obs]
            yhi = res["y_hat"][idx_obs]
            ei = res["residuos"][idx_obs]
            st.latex(
                rf"\text{{Observación {idx_obs+1}:}} \quad x_{{{idx_obs+1}}} = {xi:.4f}, \; y_{{{idx_obs+1}}} = {yi:.4f} "
                rf"\quad \Rightarrow \quad \hat{{y}}_{{{idx_obs+1}}} = {res['beta_hat'][0]:.4f} + ({res['beta_hat'][1]:.4f})({xi:.4f}) = \mathbf{{{yhi:.4f}}}"
            )
            st.latex(
                rf"\text{{Residuo (Error de pronóstico):}} \quad e_{{{idx_obs+1}}} = y_{{{idx_obs+1}}} - \hat{{y}}_{{{idx_obs+1}}} "
                rf"= {yi:.4f} - {yhi:.4f} = \mathbf{{{ei:.4f}}}"
            )

    # 3. Tabla ANOVA de la Regresión y Significancia Global
    st.markdown("### 3. Análisis de Varianza (ANOVA del Modelo) y Coeficientes")
    st.dataframe(res["df_anova_reg"], use_container_width=True, hide_index=True)

    rechaza_global = res["p_valor_f"] < alpha
    if rechaza_global:
        st.info(
            f"✅ **Significancia Global del Modelo (Prueba F):** Como $F_{{calc}} = {res['f_calc']:.4f} > F_{{crit}} = {res['f_crit']:.4f}$ "
            f"($p = {res['p_valor_f']:.6f} < {alpha}$), **se rechaza $H_0: \\beta_1 = \\dots = \\beta_{{{res['k']}}} = 0$**. "
            f"El modelo en conjunto explica significativamente la variabilidad de **{res['col_y']}**."
        )
    else:
        st.warning(
            f"⚠️ **Significancia Global del Modelo (Prueba F):** Como $p = {res['p_valor_f']:.6f} \\ge {alpha}$, "
            f"no hay evidencia suficiente para afirmar que el modelo sea globalmente significativo."
        )

    st.markdown("**Tabla de Parámetros Estimados, Pruebas Individuales $t$, Intervalos de Confianza y VIF:**")
    st.dataframe(res["df_coef"], use_container_width=True, hide_index=True)

    if res["k"] >= 2:
        max_vif = res["df_coef"]["VIF"].dropna().max()
        if max_vif > 10:
            st.warning(f"⚠️ **Alerta de Multicolinealidad:** El Factor de Inflación de Varianza máximo es $VIF = {max_vif:.2f} > 10$. Existen variables predictoras fuertemente correlacionadas entre sí.")
        elif max_vif > 5:
            st.info(f"ℹ️ **Multicolinealidad Moderada:** $VIF_{{max}} = {max_vif:.2f}$ (entre 5 y 10).")
        else:
            st.success(f"✅ **Sin Multicolinealidad Severa:** Todos los $VIF < 5$ ($VIF_{{max}} = {max_vif:.2f}$).")

    # 4. Álgebra Matricial Paso a Paso
    with st.expander("🧮 Ver Solución Matricial Paso a Paso: β̂ = (XᵀX)⁻¹(XᵀY) — Estilo Hoja de Cálculo", expanded=(res["k"] >= 2)):
        st.markdown(
            f"En el enfoque matricial, añadimos una columna de unos ($1$) para el intercepto $\\beta_0$ formando la matriz de diseño $\\mathbf{{X}}$ "
            f"de dimensión $({res['n']} \\times {res['p']})$:"
        )
        st.latex(r"\hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} (\mathbf{X}^T \mathbf{y})")

        cm1, cm2 = st.columns(2)
        with cm1:
            st.markdown(f"**1. Matriz de Diseño $\\mathbf{{X}}$ ({res['n']}×{res['p']}):**")
            st.dataframe(res["df_X"], use_container_width=True, height=220)
            st.markdown(f"**3. Inversa $(\\mathbf{{X}}^T\\mathbf{{X}})^{{-1}}$ ({res['p']}×{res['p']}):**")
            st.dataframe(res["df_XTX_inv"], use_container_width=True)
        with cm2:
            st.markdown(f"**2. Matriz $\\mathbf{{X}}^T\\mathbf{{X}}$ ({res['p']}×{res['p']}):**")
            st.dataframe(res["df_XTX"], use_container_width=True)
            st.markdown(f"**4. Vector $\\mathbf{{X}}^T\\mathbf{{y}}$ y Vector Solución $\\hat{{\\boldsymbol{{\\beta}}}}$ ({res['p']}×1):**")
            c_sub1, c_sub2 = st.columns(2)
            c_sub1.dataframe(res["df_XTY"], use_container_width=True)
            c_sub2.dataframe(res["df_beta_vec"], use_container_width=True, hide_index=True)

    # 5. Gráficos de Ajuste y Diagnóstico de Residuos
    st.markdown("### 4. Visualización del Ajuste y Diagnóstico de Supuestos")
    g1, g2 = st.columns(2)

    with g1:
        fig1, ax1 = plt.subplots(figsize=(6.2, 4.0))
        if res["k"] == 1:
            x_col = res["cols_x"][0]
            x_vals = res["datos"][x_col].to_numpy(dtype=float)
            y_vals = res["y"]
            ax1.scatter(x_vals, y_vals, color="#1f77b4", s=55, alpha=0.85, edgecolor="black", label="Datos observados")

            x_line = np.linspace(x_vals.min(), x_vals.max(), 200)
            X_line = np.column_stack([np.ones_like(x_line), x_line])
            y_line = X_line @ res["beta_hat"]
            ax1.plot(x_line, y_line, color="#d62728", lw=2.2, label="Recta MCO (Ŷ)")

            t_cr = stats.t.ppf(1 - alpha / 2, df=res["gl_res"])
            se_line = np.sqrt(res["cme"] * np.sum((X_line @ res["XTX_inv"]) * X_line, axis=1))
            ax1.fill_between(x_line, y_line - t_cr * se_line, y_line + t_cr * se_line, color="#d62728", alpha=0.18, label=f"IC {int((1-alpha)*100)}% media")

            ax1.set_xlabel(x_col)
            ax1.set_ylabel(res["col_y"])
            ax1.set_title(f"Regresión Lineal Simple: {res['col_y']} vs. {x_col}", fontweight="bold")
        else:
            ax1.scatter(res["y"], res["y_hat"], color="#2ca02c", s=55, alpha=0.85, edgecolor="black")
            lims = [min(res["y"].min(), res["y_hat"].min()), max(res["y"].max(), res["y_hat"].max())]
            ax1.plot(lims, lims, "r--", lw=1.8, label="Ajuste perfecto (Y = Ŷ)")
            ax1.set_xlabel(f"Valores Reales ({res['col_y']})")
            ax1.set_ylabel("Valores Pronosticados (Ŷ)")
            ax1.set_title("Valores Observados vs. Pronosticados (Múltiple)", fontweight="bold")

        ax1.legend(fontsize=8.5)
        ax1.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig1)

    with g2:
        fig2, ax2 = plt.subplots(figsize=(6.2, 4.0))
        ax2.scatter(res["y_hat"], res["residuos"], color="#ff7f0e", s=55, alpha=0.85, edgecolor="black")
        ax2.axhline(0, color="black", linestyle="--", lw=1.5)
        ax2.set_xlabel("Valores Pronosticados (Ŷ)")
        ax2.set_ylabel("Residuos (e = Y - Ŷ)")
        ax2.set_title("Residuos vs. Pronósticos (Homocedasticidad)", fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig2)

    col_sup1, col_sup2 = st.columns([1.15, 1])
    with col_sup1:
        jb_stat, jb_p, skew_r, kurt_r = res["jb"]
        sw_stat, sw_p = res["shapiro"]
        st.markdown("**Verificación Formal de Supuestos en los Residuos ($\\varepsilon$):**")
        df_sup = pd.DataFrame([
            {
                "Prueba / Métrica": "Jarque-Bera (Normalidad ε ~ N)",
                "Estadístico": round(jb_stat, 4),
                "Valor P": round(jb_p, 4),
                "Diagnóstico": "✅ Residuos normales" if jb_p >= alpha else "⚠️ No normalidad en residuos",
            },
            {
                "Prueba / Métrica": "Shapiro-Wilk (Normalidad)",
                "Estadístico": round(sw_stat, 4) if not np.isnan(sw_stat) else np.nan,
                "Valor P": round(sw_p, 4) if not np.isnan(sw_p) else np.nan,
                "Diagnóstico": "✅ Residuos normales" if (not np.isnan(sw_p) and sw_p >= alpha) else "⚠️ Revisar colas/asimetría",
            },
            {
                "Prueba / Métrica": "Durbin-Watson (Independencia)",
                "Estadístico": round(res["dw"], 4),
                "Valor P": np.nan,
                "Diagnóstico": "✅ Sin autocorrelación (≈ 2.0)" if 1.5 <= res["dw"] <= 2.5 else "⚠️ Posible autocorrelación",
            },
        ])
        st.dataframe(df_sup, use_container_width=True, hide_index=True)
        st.caption(f"Asimetría de residuos = {skew_r:.4f} | Curtosis = {kurt_r:.4f}")

        with st.expander("📋 Ver Tabla de Pronósticos y Residuos por Observación"):
            st.dataframe(res["df_residuos"], use_container_width=True, hide_index=True)

    with col_sup2:
        fig_qq, ax_qq = plt.subplots(figsize=(5.5, 3.4))
        stats.probplot(res["residuos"], dist="norm", plot=ax_qq)
        ax_qq.set_title("Gráfico Q-Q de Normalidad de Residuos", fontweight="bold", fontsize=10)
        ax_qq.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_qq)

    # 6. Simulador de Pronóstico con Intervalos de Confianza y Predicción
    st.markdown("### 5. Calculadora de Pronóstico e Intervalos (Confianza vs. Predicción)")
    cols_in = st.columns(min(res["k"], 4))
    x_nuevo = [1.0]
    for i, col_x in enumerate(res["cols_x"]):
        col_ui = cols_in[i % len(cols_in)]
        val_med = float(res["datos"][col_x].mean())
        v_in = col_ui.number_input(
            f"Valor de {col_x}:",
            value=round(val_med, 2),
            key=f"pred_{key_prefix}_{col_x}"
        )
        x_nuevo.append(v_in)

    x_vec = np.array(x_nuevo, dtype=float)
    y_pred = float(x_vec @ res["beta_hat"])
    var_factor = float(x_vec @ res["XTX_inv"] @ x_vec)
    t_cr = float(stats.t.ppf(1 - alpha / 2, df=res["gl_res"]))

    ee_media = math.sqrt(max(0.0, res["cme"] * var_factor))
    ee_indiv = math.sqrt(max(0.0, res["cme"] * (1.0 + var_factor)))

    p1, p2, p3 = st.columns(3)
    p1.metric(f"Pronóstico Puntual Ŷ ({res['col_y']})", f"{y_pred:.4f}")
    p2.metric(f"IC {int((1-alpha)*100)}% Media Esperada E(Y|X)", f"[{y_pred - t_cr*ee_media:.3f}, {y_pred + t_cr*ee_media:.3f}]")
    p3.metric(f"IP {int((1-alpha)*100)}% Valor Individual Nuevo", f"[{y_pred - t_cr*ee_indiv:.3f}, {y_pred + t_cr*ee_indiv:.3f}]")

    excel_bytes = _exportar_excel_regresion(res)
    st.download_button(
        label="📥 Descargar Reporte Completo de Regresión en Excel (.xlsx)",
        data=excel_bytes,
        file_name=f"Regresion_Lineal_{res['col_y']}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"dl_reg_{key_prefix}"
    )


# ==============================================================================
# VISTAS DEL FLUJO PEDAGÓGICO (TEORÍA COMPLETA + EJEMPLO GUÍA, EJEMPLO VIVO, LAB)
# ==============================================================================
def _vista_teoria():
    st.header("Fundamento Teórico: Correlación y Regresión Lineal Simple y Múltiple")
    st.markdown(
        "El **análisis de correlación y regresión lineal** estudia la intensidad, dirección y forma funcional de la relación "
        "entre una variable respuesta continua $Y$ y una o más variables explicativas $X_1, X_2, \\dots, X_k$ mediante el método de **Mínimos Cuadrados Ordinarios (MCO)**."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Correlación y Regresión Lineal Simple ($k = 1$)")
        st.latex(r"r = \frac{S_{xy}}{\sqrt{S_{xx} \cdot S_{yy}}} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}")
        st.latex(r"\hat{y}_i = \hat{\beta}_0 + \hat{\beta}_1 x_i \quad ; \quad \hat{\beta}_1 = \frac{S_{xy}}{S_{xx}} \quad ; \quad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}")
        st.markdown(r"""
**Significado de cada símbolo:**
- $r \in [-1, 1]$: **Coeficiente de correlación de Pearson** ($r > 0$ directa, $r < 0$ inversa, $r \approx 0$ sin relación lineal).
- $S_{xx} = \sum (x_i - \bar{x})^2$: Suma de cuadrados de las desviaciones de $X$.
- $S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y})$: Suma de productos cruzados (covarianza no estandarizada).
- $\hat{\beta}_1$: **Pendiente** (cambio esperado en $Y$ por cada incremento de 1 unidad en $X$).
- $\hat{\beta}_0$: **Intercepto** (valor estimado de $Y$ cuando $X = 0$).
- $e_i = y_i - \hat{y}_i$: **Residuo** o error de estimación de la observación $i$.
        """)

    with c2:
        st.subheader("2. Regresión Múltiple ($k \ge 2$), $R^2$ y Supuestos")
        st.latex(r"\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon} \quad \Longrightarrow \quad \hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}")
        st.latex(r"SC_{Total} = SC_{Reg} + SC_{Error} \quad ; \quad R^2 = \frac{SC_{Reg}}{SC_{Total}} \quad ; \quad R^2_{aj} = 1 - \frac{(1 - R^2)(n - 1)}{n - k - 1}")
        st.markdown(r"""
**Interpretación y Condiciones de Validez (Gauss-Markov):**
- **$R^2$ (Coeficiente de determinación):** Proporción de la variabilidad total de $Y$ explicada por el modelo. En regresión simple coincide exactamente con $r^2$.
- **$R^2$ ajustado:** Penaliza la inclusión de variables predictoras que no aportan capacidad explicativa real.
- **Prueba Global $F$:** Contrasta $H_0: \beta_1 = \beta_2 = \dots = \beta_k = 0$ (si el modelo sirve en conjunto).
- **Supuestos sobre los errores $\varepsilon_i$:**
  1. **Normalidad:** $\varepsilon_i \sim N(0, \sigma^2)$ (verificada con **Jarque-Bera**, **Shapiro-Wilk** y **Q-Q Plot**).
  2. **Homocedasticidad:** Varianza constante $\text{Var}(\varepsilon_i) = \sigma^2$.
  3. **Independencia:** Sin autocorrelación (**Durbin-Watson** $\approx 2.0$).
  4. **No multicolinealidad:** Factor $VIF_j = \frac{1}{1 - R_j^2} < 10$.
        """)

    st.markdown("---")
    st.subheader("3. Ejemplo Guía Completo Paso a Paso (Volumen de Producción vs. Costos Totales)")
    st.markdown(
        r"A continuación se desarrolla completo un caso clásico de clase ($n = 6$ lotes) para que el estudiante vea "
        r"la tabla de sumatorias $(x_i - \bar{x})$, $(y_i - \bar{y})$, el cálculo de $S_{xy}$, $S_{xx}$, $\hat{\beta}_1$, $\hat{\beta}_0$, $r$, $R^2$ y la tabla ANOVA:"
    )
    df_guia = pd.DataFrame({
        "Volumen_Produccion": [450.0, 550.0, 600.0, 700.0, 750.0, 800.0],
        "Costos_Totales": [4000.0, 5000.0, 5400.0, 5900.0, 6400.0, 7000.0],
    })
    res_guia = _calcular_regresion_lineal(df_guia, "Costos_Totales", ["Volumen_Produccion"], alpha=0.05)
    _renderizar_resultados_regresion(res_guia, alpha=0.05, key_prefix="teoria_reg_guia")


def _vista_ejemplo():
    st.header("Ejemplo Interactivo Tipo Excel (Edita celdas en vivo)")
    st.markdown(
        "Selecciona cualquiera de los casos de clase (regresión múltiple matricial o regresión simple) "
        "y edita los valores directamente en la tabla para observar cómo cambian las matrices, sumatorias y pronósticos."
    )

    caso = st.selectbox(
        "Seleccione el caso de clase:",
        [
            "Caso 1: Regresión Múltiple Matricial (n=8: y vs. x1, x2, x3)",
            "Caso 2: Regresión Simple desde el mismo caso (n=8: y vs. x1)",
            "Caso 3: Volumen de Producción vs. Costos Totales (n=6)",
            "Caso 4: Número de Cajas vs. Tiempo de Entrega en Minutos (n=9)"
        ],
        key="sel_caso_reg_ej"
    )
    alpha = st.select_slider("Nivel de significancia (α):", options=[0.10, 0.05, 0.01], value=0.05, key="alpha_ej_reg")

    if "Caso 1" in caso or "Caso 2" in caso:
        df_base = pd.DataFrame({
            "y": [250.0, 220.0, 200.0, 350.0, 210.0, 205.0, 285.0, 190.0],
            "x1": [76.0, 61.0, 50.0, 94.0, 55.0, 61.0, 80.0, 52.0],
            "x2": [80.0, 72.0, 70.0, 122.0, 75.0, 95.0, 120.0, 68.0],
            "x3": [13.5, 12.1, 11.6, 12.5, 13.5, 14.0, 12.5, 14.5],
        })
        col_y = "y"
        cols_x = ["x1", "x2", "x3"] if "Caso 1" in caso else ["x1"]
    elif "Caso 3" in caso:
        df_base = pd.DataFrame({
            "Volumen_Produccion": [450.0, 550.0, 600.0, 700.0, 750.0, 800.0],
            "Costos_Totales": [4000.0, 5000.0, 5400.0, 5900.0, 6400.0, 7000.0],
        })
        col_y = "Costos_Totales"
        cols_x = ["Volumen_Produccion"]
    else:
        df_base = pd.DataFrame({
            "Numero_Cajas": [60.0, 40.0, 104.0, 128.0, 90.0, 76.0, 50.0, 115.0, 85.0],
            "Tiempo_Entrega_Min": [41.0, 41.0, 51.0, 60.0, 48.0, 44.0, 39.0, 55.0, 47.0],
        })
        col_y = "Tiempo_Entrega_Min"
        cols_x = ["Numero_Cajas"]

    df_edit = st.data_editor(df_base, num_rows="dynamic", use_container_width=True, key=f"ed_reg_{caso[:6]}")
    if len(df_edit.dropna()) < len(cols_x) + 2:
        st.warning("Se requieren más observaciones que parámetros para estimar el modelo.")
        return

    res = _calcular_regresion_lineal(df_edit, col_y, cols_x, alpha=alpha)
    _renderizar_resultados_regresion(res, alpha=alpha, key_prefix="ej_mat")


def _vista_practica(df: pd.DataFrame):
    st.header("¡Manos a la Obra! Laboratorio de Regresión Lineal Simple y Múltiple")
    if df is None or df.empty:
        st.warning("Por favor cargue una tabla de datos en el menú izquierdo.")
        return

    cols_num = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(cols_num) < 2:
        st.error("Se necesitan al menos 2 variables numéricas en el conjunto de datos activo.")
        return

    c1, c2, c3 = st.columns([1.2, 1.8, 0.8])
    col_y = c1.selectbox("Variable Dependiente (Y):", options=cols_num, index=len(cols_num) - 1, key="prac_reg_y")
    disponibles_x = [c for c in cols_num if c != col_y]
    cols_x = c2.multiselect(
        "Variables Predictoras (X₁, X₂, ...):",
        options=disponibles_x,
        default=[disponibles_x[0]],
        key="prac_reg_x"
    )
    alpha = c3.selectbox("Nivel α:", [0.10, 0.05, 0.01], index=1, key="prac_reg_alpha")

    if not cols_x:
        st.info("👈 Seleccione al menos una variable predictora X (elija 1 para Regresión Simple o 2 o más para Regresión Múltiple).")
        return

    datos_validos = df[[col_y] + cols_x].dropna()
    if len(datos_validos) <= len(cols_x) + 1:
        st.error(f"Se necesitan al menos {len(cols_x) + 2} registros completos para estimar {len(cols_x) + 1} parámetros.")
        return

    res = _calcular_regresion_lineal(df, col_y, cols_x, alpha=alpha)
    _renderizar_resultados_regresion(res, alpha=alpha, key_prefix="prac_reg")


def mostrar_modulo_regresion_lineal(df: pd.DataFrame):
    st.title("📈 Módulo 6: Regresión Lineal Simple y Múltiple (MCO)")
    renderizar_flujo_pedagogico(
        clave_modulo="m6_reg_lineal",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Estimar relaciones lineales simples y múltiples.",
            "Interpretar coeficientes, intervalos y medida de ajuste.",
            "Detectar multicolinealidad y residuos problemáticos.",
            "Redactar conclusiones sin atribuir causalidad automática."
        ],
        errores_comunes=[
            "Interpretar R² como probabilidad de acierto.",
            "Extrapolar fuera del rango observado.",
            "Ignorar outliers y observaciones influyentes.",
            "Confundir asociación predictiva con causalidad."
        ]
    )