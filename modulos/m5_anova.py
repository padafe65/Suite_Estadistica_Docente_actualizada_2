import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from itertools import combinations
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico


# ==============================================================================
# MOTOR DE CÁLCULO ESTADÍSTICO PARA ANOVA (1 FACTOR, POST-HOC Y 2 FACTORES)
# ==============================================================================
def _calcular_anova_1_factor(grupos_dict: dict, alpha: float = 0.05):
    """
    Calcula ANOVA de 1 factor para k >= 2 grupos de tamaños iguales o desiguales.
    Genera matrices estilo hoja de cálculo adaptable a cualquier número k de muestras.
    """
    nombres = list(grupos_dict.keys())
    k = len(nombres)
    arrays = [np.asarray(grupos_dict[g], dtype=float) for g in nombres]
    ns = [len(a) for a in arrays]
    N = sum(ns)
    max_len = max(ns)

    todos = np.concatenate(arrays)
    gran_media = float(np.mean(todos))
    gran_suma = float(np.sum(todos))

    # 1. Tabla Resumen por Grupo (con subíndices Unicode limpios)
    resumen_rows = []
    medias_dict = {}
    sumas_dict = {}
    for g, a in zip(nombres, arrays):
        n_j = len(a)
        suma_j = float(np.sum(a))
        media_j = float(np.mean(a))
        sd_j = float(np.std(a, ddof=1)) if n_j > 1 else 0.0
        var_j = float(np.var(a, ddof=1)) if n_j > 1 else 0.0
        ee_j = sd_j / np.sqrt(n_j) if n_j > 0 else 0.0
        t_crit = stats.t.ppf(1 - alpha / 2, df=max(n_j - 1, 1))

        medias_dict[g] = media_j
        sumas_dict[g] = suma_j

        resumen_rows.append({
            "Grupo / Tratamiento": g,
            "nⱼ": n_j,
            "Suma (Σx)": round(suma_j, 4),
            "Media (x̄ⱼ)": round(media_j, 4),
            "Desv. Est. (sⱼ)": round(sd_j, 4),
            "Varianza (s²ⱼ)": round(var_j, 4),
            "Error Est. (EE)": round(ee_j, 4),
            f"IC {int((1-alpha)*100)}% Inf": round(media_j - t_crit * ee_j, 4),
            f"IC {int((1-alpha)*100)}% Sup": round(media_j + t_crit * ee_j, 4),
            "Mediana": round(float(np.median(a)), 4),
        })
    df_resumen = pd.DataFrame(resumen_rows)

    # 2. Construcción de la Hoja de Cálculo Tipo Excel (Adaptable a k columnas)
    filas_sup = []
    fila_n = {"Concepto / Fila": "Tamaño muestra (nⱼ)"}
    for g, n_j in zip(nombres, ns):
        fila_n[g] = f"{n_j}"
    fila_n["Global / Total"] = f"k = {k} | N = {N}"
    filas_sup.append(fila_n)

    for i in range(max_len):
        fila_obs = {"Concepto / Fila": f"Dato {i + 1}"}
        for g, a in zip(nombres, arrays):
            if i < len(a):
                fila_obs[g] = f"{a[i]:.3f}".rstrip("0").rstrip(".")
            else:
                fila_obs[g] = ""
        fila_obs["Global / Total"] = ""
        filas_sup.append(fila_obs)

    fila_suma = {"Concepto / Fila": "Suma (Σxᵢⱼ)"}
    for g in nombres:
        fila_suma[g] = f"{sumas_dict[g]:.3f}".rstrip("0").rstrip(".")
    fila_suma["Global / Total"] = f"ΣX = {gran_suma:.3f}".rstrip("0").rstrip(".")
    filas_sup.append(fila_suma)

    fila_media = {"Concepto / Fila": "Media (x̄ⱼ)"}
    for g in nombres:
        fila_media[g] = f"{medias_dict[g]:.4f}"
    fila_media["Global / Total"] = f"x̄·· = {gran_media:.4f}"
    filas_sup.append(fila_media)

    df_hoja_superior = pd.DataFrame(filas_sup)

    # 3. Bloque Inferior: Desviaciones al Cuadrado Dentro (SC_dentro) y Entre (SC_entre)
    filas_sq_num = []
    filas_sq_dev = []
    sc_dentro_por_grupo = {}
    sc_dentro = 0.0
    sc_entre = 0.0
    terminos_entre = []

    for g, a in zip(nombres, arrays):
        m_j = medias_dict[g]
        n_j = len(a)
        dev_sq = (a - m_j) ** 2
        suma_sq_j = float(np.sum(dev_sq))
        sc_dentro_por_grupo[g] = suma_sq_j
        sc_dentro += suma_sq_j

        aporte_entre = n_j * ((m_j - gran_media) ** 2)
        sc_entre += float(aporte_entre)
        terminos_entre.append({
            "Grupo": g,
            "nⱼ": str(n_j),
            "x̄ⱼ": f"{m_j:.4f}",
            "x̄·· (Gran Media)": f"{gran_media:.4f}",
            "(x̄ⱼ - x̄··)²": f"{(m_j - gran_media) ** 2:.4f}",
            "nⱼ·(x̄ⱼ - x̄··)²": round(aporte_entre, 4),
        })

    # Fila única de TOTAL al final (FUERA del ciclo for)
    terminos_entre.append({
        "Grupo": "TOTAL (SC entre)",
        "nⱼ": str(N),
        "x̄ⱼ": "-",
        "x̄·· (Gran Media)": f"{gran_media:.4f}",
        "(x̄ⱼ - x̄··)²": "-",
        "nⱼ·(x̄ⱼ - x̄··)²": round(sc_entre, 4),
    })

    for i in range(max_len):
        r_num = {"Fila": f"Dato {i + 1}"}
        r_dev = {"Fila": f"Dato {i + 1}"}
        for g, a in zip(nombres, arrays):
            m_j = medias_dict[g]
            col_label = f"{g}: (x - {m_j:.3f})²"
            if i < len(a):
                val_sq = (a[i] - m_j) ** 2
                val_str = f"{a[i]:.3f}".rstrip("0").rstrip(".")
                r_num[col_label] = f"{val_sq:.4f}"
                r_dev[col_label] = f"({val_str} - {m_j:.3f})² = {val_sq:.4f}"
            else:
                r_num[col_label] = ""
                r_dev[col_label] = ""
        r_num["Acumulado Error"] = ""
        r_dev["Acumulado Error"] = ""
        filas_sq_num.append(r_num)
        filas_sq_dev.append(r_dev)

    r_tot_num = {"Fila": "Suma Σ(xᵢⱼ - x̄ⱼ)²"}
    r_tot_dev = {"Fila": "Suma Σ(xᵢⱼ - x̄ⱼ)²"}
    for g in nombres:
        m_j = medias_dict[g]
        col_label = f"{g}: (x - {m_j:.3f})²"
        r_tot_num[col_label] = f"{sc_dentro_por_grupo[g]:.4f}"
        r_tot_dev[col_label] = f"Σ = {sc_dentro_por_grupo[g]:.4f}"
    r_tot_num["Acumulado Error"] = f"SC dentro = {sc_dentro:.4f}"
    r_tot_dev["Acumulado Error"] = f"SC dentro = {sc_dentro:.4f}"
    filas_sq_num.append(r_tot_num)
    filas_sq_dev.append(r_tot_dev)

    df_sq_num = pd.DataFrame(filas_sq_num)
    df_sq_dev = pd.DataFrame(filas_sq_dev)

    # 4. Tabla ANOVA Clásica
    sc_total = sc_entre + sc_dentro
    gl_entre = k - 1
    gl_dentro = N - k
    gl_total = N - 1

    cm_entre = sc_entre / gl_entre
    cm_dentro = sc_dentro / gl_dentro if gl_dentro > 0 else np.nan
    f_calc = cm_entre / cm_dentro if cm_dentro > 0 else np.nan
    f_crit = float(stats.f.ppf(1 - alpha, gl_entre, gl_dentro))
    p_valor = float(1 - stats.f.cdf(f_calc, gl_entre, gl_dentro))
    eta_sq = sc_entre / sc_total if sc_total > 0 else 0.0

    df_anova = pd.DataFrame([
        {
            "Fuente de Variación": "Entre grupos (Tratamientos)",
            "Suma de Cuadrados (SC)": round(sc_entre, 4),
            "Grados de Libertad (gl)": gl_entre,
            "Cuadrado Medio (CM)": round(cm_entre, 4),
            "Razón F": round(f_calc, 4),
            "F Crítico": round(f_crit, 4),
            "Valor P": round(p_valor, 6),
        },
        {
            "Fuente de Variación": "Dentro de grupos (Error)",
            "Suma de Cuadrados (SC)": round(sc_dentro, 4),
            "Grados de Libertad (gl)": gl_dentro,
            "Cuadrado Medio (CM)": round(cm_dentro, 4),
            "Razón F": np.nan,
            "F Crítico": np.nan,
            "Valor P": np.nan,
        },
        {
            "Fuente de Variación": "Total",
            "Suma de Cuadrados (SC)": round(sc_total, 4),
            "Grados de Libertad (gl)": gl_total,
            "Cuadrado Medio (CM)": np.nan,
            "Razón F": np.nan,
            "F Crítico": np.nan,
            "Valor P": np.nan,
        },
    ])

    # 5. Supuestos (Normalidad por grupo + Levene + Bartlett)
    norm_rows = []
    todos_normales = True
    for g, a in zip(nombres, arrays):
        if len(a) >= 3:
            w_stat, p_sw = stats.shapiro(a)
            cumple = p_sw >= alpha
            if not cumple:
                todos_normales = False
            norm_rows.append({
                "Grupo": g,
                "n": len(a),
                "Estadístico Shapiro-Wilk (W)": round(float(w_stat), 4),
                "Valor P (Shapiro)": round(float(p_sw), 4),
                f"¿Normal? (α={alpha})": "✅ Sí (Normal)" if cumple else "⚠️ No (Asimétrica/Colas)",
            })
        else:
            norm_rows.append({
                "Grupo": g,
                "n": len(a),
                "Estadístico Shapiro-Wilk (W)": np.nan,
                "Valor P (Shapiro)": np.nan,
                f"¿Normal? (α={alpha})": "n < 3 (Insuficiente)",
            })
    df_normalidad = pd.DataFrame(norm_rows)

    lev_stat, lev_p = stats.levene(*arrays)
    bart_stat, bart_p = stats.bartlett(*arrays)
    homocedastico = lev_p >= alpha

    kw_stat, kw_p = stats.kruskal(*arrays)
    weights = np.array([len(a) / np.var(a, ddof=1) for a in arrays])
    means = np.array([np.mean(a) for a in arrays])
    ns_arr = np.array(ns, dtype=float)
    w_sum = np.sum(weights)
    x_bar_w = np.sum(weights * means) / w_sum
    num_w = np.sum(weights * ((means - x_bar_w) ** 2)) / (k - 1)
    term_lambda = np.sum(((1 - weights / w_sum) ** 2) / (ns_arr - 1))
    denom_w = 1 + (2 * (k - 2) / (k**2 - 1)) * term_lambda
    f_welch = num_w / denom_w
    df2_welch = (k**2 - 1) / (3 * term_lambda)
    p_welch = float(1 - stats.f.cdf(f_welch, k - 1, df2_welch))

    # 6. Comparaciones Múltiples Post-Hoc (Todos los pares posibles)
    t_tabla_lsd = float(stats.t.ppf(1 - alpha / 2, df=gl_dentro))
    q_tukey_crit = float(stats.studentized_range.ppf(1 - alpha, k, gl_dentro))

    posthoc_rows = []
    for (i, g1), (j, g2) in combinations(enumerate(nombres), 2):
        a1, a2 = arrays[i], arrays[j]
        n1, n2 = len(a1), len(a2)
        m1, m2 = float(np.mean(a1)), float(np.mean(a2))
        v1, v2 = float(np.var(a1, ddof=1)), float(np.var(a2, ddof=1))
        diff = m1 - m2

        ee_lsd = np.sqrt(cm_dentro * (1.0 / n1 + 1.0 / n2))
        t_lsd = diff / ee_lsd
        p_lsd = float(2 * (1 - stats.t.cdf(abs(t_lsd), df=gl_dentro)))

        ee_tukey = np.sqrt((cm_dentro / 2.0) * (1.0 / n1 + 1.0 / n2))
        q_calc = abs(diff) / ee_tukey
        p_tukey = float(1 - stats.studentized_range.cdf(q_calc, k, gl_dentro))
        hsd_margen = q_tukey_crit * ee_tukey

        ee_gh = np.sqrt(v1 / n1 + v2 / n2)
        q_gh = abs(diff) / (ee_gh / np.sqrt(2.0))
        df_gh = ((v1 / n1 + v2 / n2) ** 2) / (
            ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
        )
        p_gh = float(1 - stats.studentized_range.cdf(q_gh, k, df_gh))

        posthoc_rows.append({
            "Par Comparado": f"{g1} vs {g2}",
            "Dif. Medias (x̄₁ - x̄₂)": round(diff, 4),
            "t calc (LSD)": round(t_lsd, 4),
            "t tabla (LSD)": round(t_tabla_lsd, 4),
            "P-valor LSD": round(p_lsd, 5),
            "Decisión LSD (Excel)": "Hay diferencias" if abs(t_lsd) > t_tabla_lsd else "No diferencias",
            "P-valor Tukey HSD": round(p_tukey, 5),
            "IC 95% Tukey Inf": round(diff - hsd_margen, 4),
            "IC 95% Tukey Sup": round(diff + hsd_margen, 4),
            "Decisión Tukey": "Significativa" if p_tukey < alpha else "No significativa",
            "P-valor Games-Howell": round(p_gh, 5),
            "Decisión Games-Howell": "Significativa" if p_gh < alpha else "No significativa",
        })
    df_posthoc = pd.DataFrame(posthoc_rows)

    return {
        "k": k,
        "N": N,
        "gran_media": gran_media,
        "gran_suma": gran_suma,
        "sc_entre": sc_entre,
        "sc_dentro": sc_dentro,
        "sc_total": sc_total,
        "gl_entre": gl_entre,
        "gl_dentro": gl_dentro,
        "gl_total": gl_total,
        "cm_entre": cm_entre,
        "cm_dentro": cm_dentro,
        "f_calc": f_calc,
        "f_crit": f_crit,
        "p_valor": p_valor,
        "eta_sq": eta_sq,
        "df_resumen": df_resumen,
        "df_hoja_superior": df_hoja_superior,
        "df_sq_num": df_sq_num,
        "df_sq_dev": df_sq_dev,
        "df_terminos_entre": pd.DataFrame(terminos_entre),
        "df_anova": df_anova,
        "df_normalidad": df_normalidad,
        "todos_normales": todos_normales,
        "levene": (float(lev_stat), float(lev_p)),
        "bartlett": (float(bart_stat), float(bart_p)),
        "homocedastico": homocedastico,
        "welch": (float(f_welch), float(df2_welch), p_welch),
        "kruskal": (float(kw_stat), float(kw_p)),
        "df_posthoc": df_posthoc,
        "arrays": grupos_dict,
        "medias_dict": medias_dict,
    }


def _calcular_anova_2_factores(df_long: pd.DataFrame, col_a: str, col_b: str, col_y: str, alpha: float = 0.05):
    datos = df_long[[col_a, col_b, col_y]].dropna().copy()
    datos[col_a] = datos[col_a].astype(str)
    datos[col_b] = datos[col_b].astype(str)
    datos[col_y] = pd.to_numeric(datos[col_y], errors="coerce")
    datos = datos.dropna()

    niveles_a = sorted(datos[col_a].unique())
    niveles_b = sorted(datos[col_b].unique())
    a = len(niveles_a)
    b = len(niveles_b)
    N = len(datos)
    gran_media = float(datos[col_y].mean())

    sc_total = float(((datos[col_y] - gran_media) ** 2).sum())

    sc_a = sum(
        len(datos[datos[col_a] == lv_a]) * ((float(datos[datos[col_a] == lv_a][col_y].mean()) - gran_media) ** 2)
        for lv_a in niveles_a
    )
    sc_b = sum(
        len(datos[datos[col_b] == lv_b]) * ((float(datos[datos[col_b] == lv_b][col_y].mean()) - gran_media) ** 2)
        for lv_b in niveles_b
    )

    sc_celdas = 0.0
    sc_error = 0.0
    tabla_celdas = []
    for lv_a in niveles_a:
        for lv_b in niveles_b:
            sub = datos[(datos[col_a] == lv_a) & (datos[col_b] == lv_b)][col_y]
            n_ij = len(sub)
            m_ij = float(sub.mean()) if n_ij > 0 else np.nan
            s_ij = float(sub.std(ddof=1)) if n_ij > 1 else 0.0
            if n_ij > 0:
                sc_celdas += n_ij * ((m_ij - gran_media) ** 2)
                sc_error += float(((sub - m_ij) ** 2).sum())
            tabla_celdas.append({
                col_a: lv_a,
                col_b: lv_b,
                "nᵢⱼ": n_ij,
                "Suma": round(float(sub.sum()), 4),
                "Media (x̄ᵢⱼ)": round(m_ij, 4),
                "Desv. Est.": round(s_ij, 4),
            })

    sc_ab = max(sc_celdas - sc_a - sc_b, 0.0)
    gl_a, gl_b, gl_ab = a - 1, b - 1, (a - 1) * (b - 1)
    gl_error = N - (a * b)
    gl_total = N - 1

    cm_a, cm_b, cm_ab = sc_a / gl_a, sc_b / gl_b, sc_ab / gl_ab
    cm_error = sc_error / gl_error if gl_error > 0 else np.nan

    f_a, f_b, f_ab = cm_a / cm_error, cm_b / cm_error, cm_ab / cm_error
    p_a = float(1 - stats.f.cdf(f_a, gl_a, gl_error))
    p_b = float(1 - stats.f.cdf(f_b, gl_b, gl_error))
    p_ab = float(1 - stats.f.cdf(f_ab, gl_ab, gl_error))

    df_anova2 = pd.DataFrame([
        {
            "Fuente de Variación": f"Factor A ({col_a})",
            "SC": round(sc_a, 4), "gl": gl_a, "CM": round(cm_a, 4),
            "Razón F": round(f_a, 4),
            "F Crítico": round(float(stats.f.ppf(1 - alpha, gl_a, gl_error)), 4),
            "Valor P": round(p_a, 6),
            "Conclusión": "Significativo" if p_a < alpha else "No significativo",
        },
        {
            "Fuente de Variación": f"Factor B ({col_b})",
            "SC": round(sc_b, 4), "gl": gl_b, "CM": round(cm_b, 4),
            "Razón F": round(f_b, 4),
            "F Crítico": round(float(stats.f.ppf(1 - alpha, gl_b, gl_error)), 4),
            "Valor P": round(p_b, 6),
            "Conclusión": "Significativo" if p_b < alpha else "No significativo",
        },
        {
            "Fuente de Variación": f"Interacción ({col_a} × {col_b})",
            "SC": round(sc_ab, 4), "gl": gl_ab, "CM": round(cm_ab, 4),
            "Razón F": round(f_ab, 4),
            "F Crítico": round(float(stats.f.ppf(1 - alpha, gl_ab, gl_error)), 4),
            "Valor P": round(p_ab, 6),
            "Conclusión": "Significativa" if p_ab < alpha else "No significativa",
        },
        {
            "Fuente de Variación": "Error Experimental (Dentro)",
            "SC": round(sc_error, 4), "gl": gl_error, "CM": round(cm_error, 4),
            "Razón F": np.nan, "F Crítico": np.nan, "Valor P": np.nan, "Conclusión": "-",
        },
        {
            "Fuente de Variación": "Total",
            "SC": round(sc_total, 4), "gl": gl_total, "CM": np.nan,
            "Razón F": np.nan, "F Crítico": np.nan, "Valor P": np.nan, "Conclusión": "-",
        },
    ])

    return {
        "a": a, "b": b, "N": N, "gran_media": gran_media,
        "df_anova2": df_anova2,
        "df_celdas": pd.DataFrame(tabla_celdas),
        "datos": datos,
    }


def _registrar_resultado_anova_dos_factores(res: dict, alpha: float, col_a: str, col_b: str):
    indicadores = {"N": res["N"], "Media global": f"{res['gran_media']:.4f}", "Alfa": alpha}
    conclusiones = []
    for _, fila in res["df_anova2"].iloc[:3].iterrows():
        fuente = str(fila["Fuente de Variación"])
        indicadores[f"{fuente} (F / p)"] = (
            f"{fila['Razón F']:.4f} / {fila['Valor P']:.6g}"
        )
        conclusiones.append(f"{fuente}: {fila['Conclusión']}")
    registrar_resultado_analisis(
        "m5_anova",
        f"ANOVA bifactorial: {col_a} × {col_b}",
        indicadores,
        "; ".join(conclusiones)
    )


# ==============================================================================
# ESTILOS TIPO HOJA DE CÁLCULO EXCEL ADAPTABLE (PARA CUALQUIER K)
# ==============================================================================
def _estilizar_hoja_superior(df_sup: pd.DataFrame):
    def _row_style(row):
        concepto = str(row["Concepto / Fila"])
        if "Tamaño" in concepto:
            return ["background-color: #FFF2CC; font-weight: bold; color: #111;"] * len(row)
        if "Suma" in concepto:
            return ["background-color: #FCE4D6; font-weight: bold; color: #111;"] * len(row)
        if "Media" in concepto:
            return ["background-color: #D9E1F2; font-weight: bold; color: #0B2545;"] * len(row)
        return [""] * len(row)

    return df_sup.style.apply(_row_style, axis=1)


def _estilizar_hoja_cuadrados(df_sq: pd.DataFrame):
    def _row_style(row):
        fila = str(row["Fila"])
        if "Suma" in fila:
            styles = ["background-color: #FFF2CC; font-weight: bold; color: #111;"] * (len(row) - 1)
            styles.append("background-color: #F4B084; font-weight: bold; color: #111;")
            return styles
        return [""] * len(row)

    return df_sq.style.apply(_row_style, axis=1)


# ==============================================================================
# RENDERIZADOR MAESTRO DE RESULTADOS ANOVA (HOJA EXCEL + Q-Q + POST-HOC)
# ==============================================================================
def _renderizar_resultados_anova_1_factor(res: dict, alpha: float, key_prefix: str):
    st.markdown("### 1. Hoja de Cálculo ANOVA Adaptable (Vista Tipo Excel Paso a Paso)")
    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    c_m1.metric("Grupos detectados (k)", res["k"])
    c_m2.metric("Total observaciones (N)", res["N"])
    c_m3.metric("Gran Media Global (x̄··)", f"{res['gran_media']:.4f}")
    c_m4.metric("Variación explicada (η²)", f"{res['eta_sq']*100:.2f}%")

    # BLOQUE A: Tabla Superior con Tamaños, Datos, Sumas y Medias por columna
    st.markdown("**A. Tabla de Muestras, Sumas y Medias por Grupo (Bloque Superior):**")
    st.dataframe(_estilizar_hoja_superior(res["df_hoja_superior"]), use_container_width=True, hide_index=True)

    # BLOQUE B: Explicación pedagógica + Tabla Inferior de Cuadrados Dentro de cada Muestra
    st.markdown("**B. Tabla de Desviaciones al Cuadrado Dentro de cada Muestra — Cálculo del Error ($SC_{dentro}$):**")
    st.info(
        "**¿Cómo se construye esta tabla y qué significa cada celda?**\n"
        "- Mide qué tanto se alejan los datos individuales de la media de **su propia columna** (variabilidad interna).\n"
        "- **Fórmula en cada celda:** $(x_{ij} - \\bar{x}_j)^2$ — es decir, tomamos cada dato $x_{ij}$, le restamos la media $\\bar{x}_j$ de su grupo y elevamos el resultado al cuadrado.\n"
        "- Al sumar cada columna obtenemos la dispersión interna de ese grupo, y al sumar todas las columnas en la esquina inferior derecha obtenemos **$SC_{dentro}$ (Suma de Cuadrados del Error)**."
    )

    modo_celdas = st.radio(
        "Modo de visualización de las celdas de desviación al cuadrado:",
        [
            "Fórmula desarrollada en cada celda: (dato - media)² = resultado",
            "Solo resultado numérico (igual que en Excel)",
        ],
        horizontal=True,
        key=f"modo_sq_{key_prefix}"
    )

    df_sq_mostrar = res["df_sq_dev"] if "Fórmula desarrollada" in modo_celdas else res["df_sq_num"]
    st.dataframe(_estilizar_hoja_cuadrados(df_sq_mostrar), use_container_width=True, hide_index=True)

    # Inspector interactivo de una celda individual
    with st.expander("🔎 Inspector de Celda Individual (Para explicar un dato específico en clase)"):
        col_ins1, col_ins2 = st.columns(2)
        grupo_sel = col_ins1.selectbox("Selecciona una columna (Grupo):", options=list(res["arrays"].keys()), key=f"ins_g_{key_prefix}")
        arr_sel = res["arrays"][grupo_sel]
        fila_idx = col_ins2.selectbox("Selecciona la fila (Observación):", options=list(range(1, len(arr_sel) + 1)), key=f"ins_f_{key_prefix}") - 1

        x_val = arr_sel[fila_idx]
        m_val = res["medias_dict"][grupo_sel]
        diff_val = x_val - m_val
        sq_val = diff_val ** 2

        st.latex(
            rf"\text{{Celda (Fila {fila_idx+1}, Grupo {grupo_sel}):}} \quad "
            rf"(x_{{{fila_idx+1},{grupo_sel}}} - \bar{{x}}_{{{grupo_sel}}})^2 = "
            rf"({x_val:.3f} - {m_val:.4f})^2 = ({diff_val:.4f})^2 = \mathbf{{{sq_val:.4f}}}"
        )

    # BLOQUE C: Cálculo de SC_entre (Variación entre tratamientos) con fila única de Total y fórmula desarrollada
    with st.expander("📐 Ver Tabla de Variación Entre Grupos (Tratamientos) — Cálculo de SC entre", expanded=True):
        st.markdown(
            "**¿Cómo se calcula $SC_{entre}$?** "
            "Se compara la media de cada grupo ($\\bar{x}_j$) contra la Gran Media Global ($\\bar{x}_{..}$), "
            "se eleva al cuadrado, se multiplica por el tamaño $n_j$ de cada muestra y finalmente **se suman todos los grupos**:"
        )
        st.latex(r"SC_{entre} = \sum_{j=1}^{k} n_j (\bar{x}_j - \bar{x}_{..})^2")

        def _estilo_entre(row):
            if "TOTAL" in str(row["Grupo"]):
                styles = ["background-color: #FFF2CC; font-weight: bold; color: #111;"] * (len(row) - 1)
                styles.append("background-color: #9BC2E6; font-weight: bold; color: #0B2545;")
                return styles
            return [""] * len(row)

        st.dataframe(
            res["df_terminos_entre"].style.apply(_estilo_entre, axis=1),
            use_container_width=True,
            hide_index=True
        )

        filas_grupos = res["df_terminos_entre"].iloc[:-1]
        terminos_str = " + ".join(
            [f"{r['nⱼ']}({r['x̄ⱼ']} - {r['x̄·· (Gran Media)']})^2" for _, r in filas_grupos.iterrows()]
        )
        valores_str = " + ".join(
            [f"{r['nⱼ·(x̄ⱼ - x̄··)²']:.4f}" for _, r in filas_grupos.iterrows()]
        )
        st.latex(rf"SC_{{entre}} = {terminos_str}")
        st.latex(rf"SC_{{entre}} = {valores_str} = \mathbf{{{res['sc_entre']:.4f}}}")

        st.success(
            f"**Identidad Fundamental del ANOVA ($SC_{{total}} = SC_{{entre}} + SC_{{dentro}}$):** "
            f"${res['sc_entre']:.4f} + {res['sc_dentro']:.4f} = \\mathbf{{{res['sc_total']:.4f}}}$"
        )

    st.markdown("---")
    st.markdown("### 2. Tabla ANOVA, Fórmulas Reemplazadas y Decisión en 5 Pasos")
    col_t, col_f = st.columns([1.55, 1])

    with col_t:
        st.dataframe(res["df_anova"], use_container_width=True, hide_index=True)
        with st.expander("📋 Ver Tabla Resumen Estadístico Completo (Desv. Estándar, IC 95%, Medianas)"):
            st.dataframe(res["df_resumen"], use_container_width=True, hide_index=True)

    with col_f:
        st.markdown("**Fórmulas y Sustitución Numérica:**")
        st.latex(rf"CM_{{entre}} = \frac{{SC_{{entre}}}}{{k - 1}} = \frac{{{res['sc_entre']:.4f}}}{{{res['gl_entre']}}} = {res['cm_entre']:.4f}")
        st.latex(rf"CM_{{dentro}} = \frac{{SC_{{dentro}}}}{{N - k}} = \frac{{{res['sc_dentro']:.4f}}}{{{res['gl_dentro']}}} = {res['cm_dentro']:.4f}")
        st.latex(rf"F_{{calc}} = \frac{{CM_{{entre}}}}{{CM_{{dentro}}}} = \frac{{{res['cm_entre']:.4f}}}{{{res['cm_dentro']:.4f}}} = {res['f_calc']:.4f}")

    rechaza = res["p_valor"] < alpha
    decision_txt = "SE RECHAZA $H_0$" if rechaza else "NO SE RECHAZA $H_0$"
    concl_txt = (
        "Existe evidencia estadísticamente significativa de que **al menos una media poblacional difiere** de las demás."
        if rechaza else
        "No existe evidencia suficiente para afirmar que las medias de los grupos sean diferentes."
    )
    registrar_resultado_analisis(
        "m5_anova",
        "ANOVA de un factor",
        {
            "Grupos": res["k"],
            "Observaciones": res["N"],
            "F": f"{res['f_calc']:.4f}",
            "P-valor": f"{res['p_valor']:.6g}",
            "Eta cuadrado (%)": f"{res['eta_sq'] * 100:.2f}%",
            "Alfa": alpha
        },
        (
            "Existe evidencia de que al menos una media de grupo difiere."
            if rechaza
            else "No hay evidencia suficiente para afirmar que las medias de grupo difieren."
        )
    )
    st.info(
        f"**Procedimiento de Decisión (5 Pasos):**\n"
        f"1. **Hipótesis:** $H_0: \\mu_1 = \\mu_2 = \\dots = \\mu_{{{res['k']}}}$ vs. $H_1:$ Al menos una $\\mu_j$ es distinta.\n"
        f"2. **Nivel de significancia:** $\\alpha = {alpha}$ ($gl_1 = {res['gl_entre']}, gl_2 = {res['gl_dentro']}$).\n"
        f"3. **Estadístico de prueba:** $F_{{calc}} = {res['f_calc']:.4f}$ (Valor $P = {res['p_valor']:.6f}$).\n"
        f"4. **Regla crítica:** Rechazar $H_0$ si $F_{{calc}} > F_{{crit}} = {res['f_crit']:.4f}$ (o si $P < {alpha}$).\n"
        f"5. **Decisión:** **{decision_txt}**. {concl_txt}"
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_f, ax_f = plt.subplots(figsize=(6, 3.8))
        x_max = max(res["f_crit"] * 1.6, res["f_calc"] * 1.25, 5.0)
        x = np.linspace(0.001, x_max, 400)
        y = stats.f.pdf(x, res["gl_entre"], res["gl_dentro"])
        ax_f.plot(x, y, color="#1f77b4", lw=2, label=f"F({res['gl_entre']}, {res['gl_dentro']})")

        x_crit = np.linspace(res["f_crit"], x_max, 200)
        ax_f.fill_between(x_crit, stats.f.pdf(x_crit, res["gl_entre"], res["gl_dentro"]), color="#d62728", alpha=0.35, label=f"Zona Rechazo (α={alpha})")
        ax_f.axvline(res["f_crit"], color="#d62728", linestyle="--", lw=1.5, label=f"F crítico = {res['f_crit']:.3f}")
        ax_f.axvline(res["f_calc"], color="#2ca02c", linestyle="-", lw=2.2, label=f"F calculado = {res['f_calc']:.3f}")
        ax_f.set_title("Distribución F y Región Crítica", fontweight="bold")
        ax_f.set_xlabel("Valor F")
        ax_f.set_ylabel("Densidad")
        ax_f.legend(fontsize=8)
        ax_f.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_f)

    with col_g2:
        fig_box, ax_box = plt.subplots(figsize=(6, 3.8))
        labels = list(res["arrays"].keys())
        data_vals = list(res["arrays"].values())
        bp = ax_box.boxplot(
            data_vals,
            tick_labels=labels,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"}
        )
        colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
        ax_box.axhline(res["gran_media"], color="red", linestyle="--", lw=1.2, label=f"Gran Media = {res['gran_media']:.2f}")
        ax_box.set_title("Comparación de Distribuciones y Medias", fontweight="bold")
        ax_box.set_ylabel("Valor")
        ax_box.legend(fontsize=8)
        ax_box.grid(True, linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_box)

    st.markdown("---")
    st.markdown("### 3. Comparaciones Múltiples Post-Hoc (¿Qué muestras son diferentes?)")
    st.dataframe(res["df_posthoc"], use_container_width=True, hide_index=True)

    p0 = res["df_posthoc"].iloc[0]
    st.latex(
        rf"t_{{LSD}} = \frac{{\bar{{x}}_1 - \bar{{x}}_2}}{{\sqrt{{CM_{{dentro}} \left(\frac{{1}}{{n_1}} + \frac{{1}}{{n_2}}\right)}}}} "
        rf"\quad \Rightarrow \quad \text{{Ejemplo ({p0['Par Comparado']}): }} t_{{calc}} = {p0['t calc (LSD)']} \text{{ vs. }} t_{{tabla}} = {p0['t tabla (LSD)']} \text{{ ({p0['Decisión LSD (Excel)']})}}"
    )

    st.markdown("---")
    st.markdown("### 4. Verificación de Supuestos: Normalidad, Gráficos Q-Q y Homocedasticidad")
    col_s1, col_s2 = st.columns([1.2, 1])

    with col_s1:
        st.markdown("**Prueba de Normalidad por Grupo (Shapiro-Wilk):**")
        st.dataframe(res["df_normalidad"], use_container_width=True, hide_index=True)

    with col_s2:
        lev_stat, lev_p = res["levene"]
        bart_stat, bart_p = res["bartlett"]
        st.markdown("**Homogeneidad de Varianzas (Homocedasticidad):**")
        df_var = pd.DataFrame([
            {"Prueba": "Levene (Robusta)", "Estadístico": round(lev_stat, 4), "Valor P": round(lev_p, 4),
             "Resultado": "✅ Varianzas iguales" if lev_p >= alpha else "⚠️ Varianzas desiguales"},
            {"Prueba": "Bartlett (Normalidad)", "Estadístico": round(bart_stat, 4), "Valor P": round(bart_p, 4),
             "Resultado": "✅ Varianzas iguales" if bart_p >= alpha else "⚠️ Varianzas desiguales"},
        ])
        st.dataframe(df_var, use_container_width=True, hide_index=True)

    if res["todos_normales"] and res["homocedastico"]:
        st.success("✅ **Diagnóstico de Ruta:** Se cumplen Normalidad y Homocedasticidad. El **ANOVA Clásico (F)** y las pruebas **Tukey HSD / LSD** son plenamente válidos.")
    elif res["todos_normales"] and not res["homocedastico"]:
        f_w, df2_w, p_w = res["welch"]
        st.warning(f"⚠️ **Diagnóstico de Ruta:** Hay normalidad pero varianzas desiguales. Se recomienda **ANOVA de Welch** ($F_{{Welch}} = {f_w:.4f}, gl_2 = {df2_w:.2f}, p = {p_w:.5f}$) y **Games-Howell**.")
    else:
        kw_s, kw_p = res["kruskal"]
        st.warning(f"⚠️ **Diagnóstico de Ruta:** Al menos un grupo no sigue distribución normal. Se recomienda contrastar con **Kruskal-Wallis** ($H = {kw_s:.4f}, p = {kw_p:.5f}$).")

    with st.expander("📈 Ver Gráficos Q-Q (Quantile-Quantile) por Grupo", expanded=True):
        grupos_list = list(res["arrays"].items())
        n_cols = min(len(grupos_list), 4)
        n_rows = int(np.ceil(len(grupos_list) / n_cols))
        fig_qq, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))
        axes_flat = np.array(axes).reshape(-1) if len(grupos_list) > 1 else [axes]

        for idx, (g_name, arr) in enumerate(grupos_list):
            ax = axes_flat[idx]
            stats.probplot(arr, dist="norm", plot=ax)
            ax.set_title(f"Q-Q Plot: {g_name} (n={len(arr)})", fontsize=10, fontweight="bold")
            ax.set_xlabel("Cuantiles Teóricos (Normal)", fontsize=8)
            ax.set_ylabel("Valores Ordenados", fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.4)

        for idx in range(len(grupos_list), len(axes_flat)):
            axes_flat[idx].axis("off")

        plt.tight_layout()
        st.pyplot(fig_qq)


# ==============================================================================
# VISTAS DEL FLUJO PEDAGÓGICO (TEORÍA CON EJEMPLO EXCEL, EJEMPLO VIVO, PRÁCTICA)
# ==============================================================================
def _vista_teoria():
    st.header("Fundamento Teórico: Análisis de Varianza (ANOVA)")
    st.markdown(
        "El **Análisis de Varianza (ANOVA)** permite contrastar simultáneamente si las medias de **$k \\ge 2$ poblaciones** "
        "son iguales, descomponiendo la variabilidad total de los datos en dos fuentes: la variación **entre los grupos** y la variación **dentro de cada grupo**."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Anatomía de Fórmulas (ANOVA 1 Factor)")
        st.latex(r"SC_{total} = SC_{entre} + SC_{dentro}")
        st.latex(r"SC_{entre} = \sum_{j=1}^{k} n_j (\bar{x}_j - \bar{x}_{..})^2 \quad ; \quad CM_{entre} = \frac{SC_{entre}}{k - 1}")
        st.latex(r"SC_{dentro} = \sum_{j=1}^{k} \sum_{i=1}^{n_j} (x_{ij} - \bar{x}_j)^2 \quad ; \quad CM_{dentro} = \frac{SC_{dentro}}{N - k}")
        st.latex(r"F_{calc} = \frac{CM_{entre}}{CM_{dentro}} \sim F_{(k-1,\; N-k)}")
        st.markdown(
            "**Significado de cada símbolo:**\n"
            "- $k$: Número total de grupos o tratamientos (adaptable a $3, 4, 5, \\dots, n$ grupos).\n"
            "- $n_j$: Tamaño de la muestra del grupo $j$ (pueden ser iguales o desiguales).\n"
            "- $N = \\sum n_j$: Total global de observaciones.\n"
            "- $\\bar{x}_j$: Media muestral del grupo $j$.\n"
            "- $\\bar{x}_{..}$: Gran media global de todos los datos.\n"
            "- $CM_{dentro}$ ($CME$): Varianza combinada dentro de las muestras."
        )

    with col2:
        st.subheader("2. Supuestos, Gráficos Q-Q y Post-Hoc")
        st.markdown(
            "**Condiciones de validez:**\n"
            "1. **Independencia:** Observaciones independientes dentro y entre grupos.\n"
            "2. **Normalidad:** Cada grupo sigue una distribución normal (**Shapiro-Wilk** y **Gráficos Q-Q**).\n"
            "3. **Homocedasticidad:** Varianzas iguales entre grupos (**Levene**).\n\n"
            "**Comparaciones Múltiples (Post-Hoc):**\n"
            "- **LSD de Fisher ($t$ por pares):** $t = \\frac{\\bar{x}_1 - \\bar{x}_2}{\\sqrt{CME(\\frac{1}{n_1} + \\frac{1}{n_2})}}$.\n"
            "- **Tukey HSD:** Controla el error Tipo I global al comparar todos los pares.\n"
            "- **Games-Howell / Welch:** Cuando las varianzas son desiguales.\n"
            "- **Kruskal-Wallis:** Alternativa no paramétrica cuando no hay normalidad."
        )

    st.markdown("---")
    st.subheader("3. Ejemplo Guía Completo en Formato Hoja de Cálculo (Caso Dosis de Nitrato)")
    st.markdown(
        "A continuación se muestra un ejemplo resuelto completo tal como se construye en hoja de cálculo, "
        "para que el estudiante observe de dónde sale cada suma, cada media, cada celda de $(x_{ij} - \\bar{x}_j)^2$ y el total $SC_{entre}$:"
    )

    grupos_guia = {
        "A": np.array([15.0, 14.0, 15.0, 16.0, 17.0, 20.0, 17.0, 13.0]),
        "B": np.array([14.0, 14.0, 14.0, 11.0, 13.0, 12.0, 15.0, 15.0]),
        "C": np.array([14.0, 16.0, 15.0, 14.0, 14.0, 13.0, 17.0, 14.0]),
        "D": np.array([11.0, 13.0, 16.0, 15.0, 10.0, 11.0, 12.0]),
    }
    res_guia = _calcular_anova_1_factor(grupos_guia, alpha=0.05)
    _renderizar_resultados_anova_1_factor(res_guia, alpha=0.05, key_prefix="teoria_guia")


def _vista_ejemplo():
    st.header("Ejemplo Interactivo Tipo Excel (Edita celdas o añade más grupos)")
    st.markdown(
        "Digita o pega tus propios valores en la tabla. Puedes **agregar nuevas columnas** (`E, F, G, H...`) "
        "o **añadir filas**, y toda la hoja de cálculo ANOVA se adaptará automáticamente."
    )

    caso = st.selectbox(
        "Seleccione el caso precargado de clase:",
        [
            "Caso 1: Dosis de Nitrato (4 Grupos desbalanceados: A, B, C, D — N=31)",
            "Caso 2: Dosis de Nitrato (3 Grupos balanceados: 0, 50, 100 Lb/acre — N=12)",
            "Caso 3: Diseño Factorial 2 Factores (Tipo de Guadual × Tipo de Biomasa — N=27)",
        ],
        key="sel_caso_anova_ej"
    )

    alpha = st.select_slider("Nivel de significancia (α):", options=[0.10, 0.05, 0.01], value=0.05, key="alpha_ej_anova")

    if "Caso 1" in caso or "Caso 2" in caso:
        session_key = f"df_anova_edit_{caso[:6]}"
        if session_key not in st.session_state:
            if "Caso 1" in caso:
                st.session_state[session_key] = pd.DataFrame({
                    "A": [15.0, 14.0, 15.0, 16.0, 17.0, 20.0, 17.0, 13.0],
                    "B": [14.0, 14.0, 14.0, 11.0, 13.0, 12.0, 15.0, 15.0],
                    "C": [14.0, 16.0, 15.0, 14.0, 14.0, 13.0, 17.0, 14.0],
                    "D": [11.0, 13.0, 16.0, 15.0, 10.0, 11.0, 12.0, np.nan],
                })
            else:
                st.session_state[session_key] = pd.DataFrame({
                    "0 Lb/acre": [104.0, 114.0, 110.0, 108.0],
                    "50 Lb/acre": [134.0, 130.0, 128.0, 132.0],
                    "100 Lb/acre": [146.0, 142.0, 140.0, 144.0],
                })

        col_add1, col_add2, col_add3 = st.columns([2, 1, 1])
        with col_add1:
            nuevo_grupo = st.text_input("Nombre del nuevo grupo a agregar:", placeholder="Ej: E, F, G...", key=f"new_grp_{caso[:6]}")
        with col_add2:
            st.write("")
            st.write("")
            if st.button("➕ Añadir grupo", key=f"btn_add_{caso[:6]}") and nuevo_grupo.strip():
                col_name = nuevo_grupo.strip()
                if col_name not in st.session_state[session_key].columns:
                    st.session_state[session_key][col_name] = np.nan
                    st.rerun()
        with col_add3:
            st.write("")
            st.write("")
            if st.button("🔄 Reiniciar tabla", key=f"btn_rst_{caso[:6]}"):
                del st.session_state[session_key]
                st.rerun()

        st.markdown("**Tabla de Datos Editables (puedes digitar o pegar desde Excel):**")
        df_editado = st.data_editor(
            st.session_state[session_key],
            num_rows="dynamic",
            use_container_width=True,
            key=f"editor_anova_{caso[:6]}"
        )

        grupos_dict = {}
        for col in df_editado.columns:
            serie = pd.to_numeric(df_editado[col], errors="coerce").dropna().values
            if len(serie) >= 2:
                grupos_dict[str(col)] = serie

        if len(grupos_dict) < 2:
            st.warning("Se necesitan al menos 2 grupos con mínimo 2 datos numéricos cada uno.")
            return

        res = _calcular_anova_1_factor(grupos_dict, alpha=alpha)
        _renderizar_resultados_anova_1_factor(res, alpha=alpha, key_prefix="ej1")

    else:
        df_fac_base = pd.DataFrame({
            "Tipo_Guadual": (["Guadua_Silvester"]*9 + ["Guadua_Cafetal"]*9 + ["Guadua_Bosque"]*9),
            "Tipo_Biomasa": (["Hojas", "Ramas", "Otros"] * 9),
            "Biomasa_kg": [
                158.7, 252.0, 163.8, 112.1, 512.0, 168.8, 325.3, 329.5, 172.3,
                325.52, 106.1, 68.9, 231.0, 198.5, 98.8, 280.4, 150.2, 85.1,
                190.5, 210.4, 110.2, 205.1, 225.0, 120.4, 198.0, 218.6, 115.0
            ]
        })

        st.markdown("**Tabla de Diseño Factorial Editable (Factor A × Factor B × Réplicas):**")
        df_fac_edit = st.data_editor(
            df_fac_base,
            num_rows="dynamic",
            use_container_width=True,
            key="editor_factorial_guadual"
        )

        res2 = _calcular_anova_2_factores(df_fac_edit, "Tipo_Guadual", "Tipo_Biomasa", "Biomasa_kg", alpha=alpha)
        _registrar_resultado_anova_dos_factores(
            res2, alpha, "Tipo_Guadual", "Tipo_Biomasa"
        )
        st.markdown("### 1. Resumen por Celdas (Combinaciones Factor A × Factor B)")
        st.dataframe(res2["df_celdas"], use_container_width=True, hide_index=True)

        st.markdown("### 2. Tabla ANOVA Bifactorial (Efectos Principales e Interacción)")
        st.dataframe(res2["df_anova2"], use_container_width=True, hide_index=True)

        fig_int, ax_int = plt.subplots(figsize=(7, 4))
        pivot_medias = res2["datos"].pivot_table(index="Tipo_Biomasa", columns="Tipo_Guadual", values="Biomasa_kg", aggfunc="mean")
        pivot_medias.plot(marker="o", lw=2, ax=ax_int)
        ax_int.set_title("Gráfico de Interacción: Tipo de Biomasa × Tipo de Guadual", fontweight="bold")
        ax_int.set_ylabel("Media de Biomasa (kg)")
        ax_int.set_xlabel("Tipo de Biomasa")
        ax_int.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_int)

        with st.expander("🧮 Ver solución paso a paso del Diseño Factorial (ANOVA 2 Factores)", expanded=False):
            st.latex(r"SC_{\text{Total}} = SC_A + SC_B + SC_{A \times B} + SC_{\text{Error}} \quad ; \quad F = \frac{CM_{\text{Fuente}}}{CM_{\text{Error}}}")
            st.markdown(
                "1. Se calculan las medias por celda ($A \\times B$), las medias marginales de cada factor y la gran media global.\n"
                "2. Se descompone la suma de cuadrados en **Efecto Principal A**, **Efecto Principal B**, **Interacción A × B** y **Error Residual**.\n"
                "3. Se divide cada suma de cuadrados entre sus grados de libertad ($CM = SC / gl$) y se obtiene cada razón $F = CM / CM_{\\text{Error}}$."
            )



def _vista_practica(df: pd.DataFrame):
    st.header("¡Manos a la Obra! Laboratorio ANOVA con tus Datos")

    if df is None or df.empty:
        st.warning("Por favor carga un archivo desde la barra lateral o usa la pestaña 'Ejemplo Resuelto Paso a Paso'.")
        return

    tipo_modelo = st.radio(
        "Seleccione el diseño experimental:",
        ["ANOVA Unifactorial (1 Factor — adaptable a cualquier número k de grupos)", "ANOVA Bifactorial (2 Factores A × B con Interacción)"],
        horizontal=True,
        key="radio_tipo_anova_prac"
    )
    alpha = st.select_slider("Nivel de significancia (α):", options=[0.10, 0.05, 0.01], value=0.05, key="alpha_prac_anova")

    cols_num = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_cat = df.select_dtypes(exclude=[np.number]).columns.tolist()
    todas_cols = df.columns.tolist()

    if "Unifactorial" in tipo_modelo:
        formato = st.radio(
            "Formato de los datos en tu archivo:",
            ["Formato Largo (1 columna de Grupo + 1 columna Numérica)", "Formato Ancho (Cada columna es una muestra distinta: A, B, C, D, E...)"],
            horizontal=True,
            key="formato_anova_prac"
        )

        grupos_dict = {}
        if "Largo" in formato:
            if not cols_num:
                st.error("El dataset no tiene columnas numéricas.")
                return
            c1, c2 = st.columns(2)
            col_grupo = c1.selectbox("Variable Categórica (Grupos):", options=cols_cat if cols_cat else todas_cols, key="prac_col_grp")
            col_valor = c2.selectbox("Variable Numérica (Respuesta):", options=cols_num, key="prac_col_val")

            df_clean = df[[col_grupo, col_valor]].dropna()
            for g, sub in df_clean.groupby(col_grupo):
                vals = pd.to_numeric(sub[col_valor], errors="coerce").dropna().values
                if len(vals) >= 2:
                    grupos_dict[str(g)] = vals
        else:
            cols_sel = st.multiselect(
                "Selecciona las columnas que representan cada muestra/grupo (sin límite de grupos):",
                options=cols_num,
                default=cols_num,
                key="prac_cols_wide"
            )
            for c in cols_sel:
                vals = pd.to_numeric(df[c], errors="coerce").dropna().values
                if len(vals) >= 2:
                    grupos_dict[str(c)] = vals

        if len(grupos_dict) < 2:
            st.info("Selecciona una variable que contenga al menos 2 grupos con mínimo 2 datos cada uno.")
            return

        res = _calcular_anova_1_factor(grupos_dict, alpha=alpha)
        _renderizar_resultados_anova_1_factor(res, alpha=alpha, key_prefix="prac1")

    else:
        if len(todas_cols) < 3 or not cols_num:
            st.error("Para ANOVA Bifactorial se necesitan al menos 2 columnas categóricas (Factores A y B) y 1 columna numérica.")
            return
        c1, c2, c3 = st.columns(3)
        col_a = c1.selectbox("Factor A:", options=cols_cat if cols_cat else todas_cols, index=0, key="prac_fac_a")
        col_b = c2.selectbox("Factor B:", options=[c for c in (cols_cat if cols_cat else todas_cols) if c != col_a], index=0, key="prac_fac_b")
        col_y = c3.selectbox("Variable Respuesta (Numérica):", options=cols_num, key="prac_fac_y")

        res2 = _calcular_anova_2_factores(df, col_a, col_b, col_y, alpha=alpha)
        _registrar_resultado_anova_dos_factores(res2, alpha, col_a, col_b)
        st.markdown("### 1. Resumen por Celdas (Factor A × Factor B)")
        st.dataframe(res2["df_celdas"], use_container_width=True, hide_index=True)

        st.markdown("### 2. Tabla ANOVA Bifactorial")
        st.dataframe(res2["df_anova2"], use_container_width=True, hide_index=True)

        fig_int, ax_int = plt.subplots(figsize=(7, 4))
        pivot_medias = res2["datos"].pivot_table(index=col_b, columns=col_a, values=col_y, aggfunc="mean")
        pivot_medias.plot(marker="o", lw=2, ax=ax_int)
        ax_int.set_title(f"Gráfico de Interacción: {col_b} × {col_a}", fontweight="bold")
        ax_int.set_ylabel(f"Media de {col_y}")
        ax_int.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_int)

        with st.expander("🧮 Ver solución paso a paso del Diseño Factorial (ANOVA 2 Factores)", expanded=False):
            st.latex(r"SC_{\text{Total}} = SC_A + SC_B + SC_{A \times B} + SC_{\text{Error}} \quad ; \quad F = \frac{CM_{\text{Fuente}}}{CM_{\text{Error}}}")
            st.markdown(
                "1. Se calculan las medias por celda ($A \\times B$), las medias marginales de cada factor y la gran media global.\n"
                "2. Se descompone la suma de cuadrados en **Efecto Principal A**, **Efecto Principal B**, **Interacción A × B** y **Error Residual**.\n"
                "3. Se divide cada suma de cuadrados entre sus grados de libertad ($CM = SC / gl$) y se obtiene cada razón $F = CM / CM_{\\text{Error}}$."
            )



def mostrar_modulo_anova(df: pd.DataFrame):
    st.title("📊 Módulo 5: Análisis de Varianza (ANOVA 1 y 2 Factores + Post-Hoc)")
    renderizar_flujo_pedagogico(
        clave_modulo="m5_anova",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Comparar medias entre dos o más grupos.",
            "Diferenciar ANOVA de un factor y ANOVA bifactorial.",
            "Aplicar comparaciones post-hoc después de un resultado significativo.",
            "Interpretar efectos principales e interacción."
        ],
        errores_comunes=[
            "Realizar múltiples pruebas t sin ajustar comparaciones.",
            "Interpretar un resultado global sin revisar diferencias específicas.",
            "Confundir interacción estadística con correlación.",
            "Omitir normalidad, homogeneidad y independencia al validar supuestos."
        ]
    )