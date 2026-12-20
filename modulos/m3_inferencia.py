import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats
from utils.componentes_ui import (
    registrar_resultado_analisis,
    renderizar_boton_paso_a_paso,
    renderizar_flujo_pedagogico,
)
from utils.banco_ejercicios import (
    BANCO_INFERENCIA_30,
    GUIA_SUPUESTOS,
    TEMAS_INFERENCIA_30,
    CASOS_EXCEL_M3,
)
from modulos.inferencia_interactiva import renderizar_asistente_inferencial


def _cero_limpio(val: float, dec: int) -> float:
    limpio = 0.0 if abs(val) < 1e-9 else val
    return round(limpio, dec)


def _dibujar_esquema_hipotesis():
    """Dibuja las regiones de aceptación/rechazo sin superposición de títulos ni etiquetas."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8))
    x = np.linspace(-4, 4, 400)
    y = stats.norm.pdf(x)

    configs = [
        ("1. Cola Izquierda\n(H₁: θ < θ₀)", x <= -1.645, None, "z_α = -1.645"),
        ("2. Dos Colas\n(H₁: θ ≠ θ₀)", x <= -1.96, x >= 1.96, "±z_{α/2} = ±1.96"),
        ("3. Cola Derecha\n(H₁: θ > θ₀)", x >= 1.645, None, "z_α = +1.645"),
    ]

    for ax, (titulo, cond1, cond2, etiq) in zip(axes, configs):
        ax.plot(x, y, color="#1b365d", lw=1.8)
        ax.fill_between(x[cond1], y[cond1], color="#e45756", alpha=0.65, label="Zona rechazo (α)")
        if cond2 is not None:
            ax.fill_between(x[cond2], y[cond2], color="#e45756", alpha=0.65)
        ax.set_title(titulo, fontsize=9.5, fontweight="bold", pad=8)
        ax.set_xlabel(etiq, fontsize=8.5, labelpad=6)
        ax.set_yticks([])
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.25)

    plt.subplots_adjust(wspace=0.25, top=0.78, bottom=0.22, left=0.04, right=0.98)
    return fig


def _tabla_paso_a_paso_mann_whitney(s1: pd.Series, s2: pd.Series, g1: str, g2: str) -> pd.DataFrame:
    """Construye la tabla ordenada conjunta con rangos para Mann-Whitney U."""
    df_comb = pd.DataFrame({
        "Grupo": [str(g1)] * len(s1) + [str(g2)] * len(s2),
        "Valor_Original": np.concatenate([s1.to_numpy(dtype=float), s2.to_numpy(dtype=float)]),
    })
    df_comb = df_comb.sort_values("Valor_Original", ascending=True).reset_index(drop=True)
    df_comb["Posicion"] = np.arange(1, len(df_comb) + 1)
    df_comb["Rango_Asignado"] = df_comb["Valor_Original"].rank(method="average")
    return df_comb


def _tabla_paso_a_paso_wilcoxon(pre: pd.Series, post: pd.Series) -> pd.DataFrame:
    """Construye la tabla de diferencias, |d_i|, rangos y rangos con signo para Wilcoxon."""
    dif = (post - pre).to_numpy(dtype=float)
    abs_dif = np.abs(dif)
    df_w = pd.DataFrame({
        "Par": np.arange(1, len(dif) + 1),
        "Antes": pre.to_numpy(dtype=float),
        "Despues": post.to_numpy(dtype=float),
        "Diferencia_d": np.round(dif, 4),
        "Abs_d": np.round(abs_dif, 4),
    })
    mask_nz = df_w["Abs_d"] > 0
    df_w["Rango_Abs_d"] = 0.0
    df_w.loc[mask_nz, "Rango_Abs_d"] = df_w.loc[mask_nz, "Abs_d"].rank(method="average")
    df_w["Rango_Con_Signo"] = np.sign(df_w["Diferencia_d"]) * df_w["Rango_Abs_d"]
    return df_w


def _tabla_paso_a_paso_levene(grupos_dict: dict, centro: str = "median") -> tuple[pd.DataFrame, float, float]:
    """Calcula paso a paso la tabla de desviaciones absolutas Z_ij y el estadístico W de Levene."""
    filas = []
    for nombre, arr in grupos_dict.items():
        y = np.asarray(arr, dtype=float)
        c_val = float(np.median(y)) if centro == "median" else float(np.mean(y))
        z = np.abs(y - c_val)
        for idx, (yi, zi) in enumerate(zip(y, z), 1):
            filas.append({
                "Grupo": str(nombre),
                "Obs": idx,
                "Valor_y": round(float(yi), 4),
                "Centro_Grupo": round(c_val, 4),
                "Desv_Abs_Zij": round(float(zi), 4),
            })
    w_stat, p_val = stats.levene(*[np.asarray(v, dtype=float) for v in grupos_dict.values()], center=centro)
    return pd.DataFrame(filas), float(w_stat), float(p_val)


def _tabla_hoja_welch_pooled(s1: pd.Series, s2: pd.Series, g1: str, g2: str, alfa: float = 0.05) -> pd.DataFrame:
    """Genera una hoja resumen estilo Excel con fórmulas de referencia para t-pooled y t-Welch."""
    n1, n2 = len(s1), len(s2)
    m1, m2 = float(s1.mean()), float(s2.mean())
    v1, v2 = float(s1.var(ddof=1)), float(s2.var(ddof=1))

    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    sp = math.sqrt(sp2)
    ee_pool = sp * math.sqrt(1 / n1 + 1 / n2)
    gl_pool = n1 + n2 - 2
    t_pool = (m1 - m2) / ee_pool
    p_pool = 2 * (1 - stats.t.cdf(abs(t_pool), df=gl_pool))

    ee_welch = math.sqrt(v1 / n1 + v2 / n2)
    gl_welch = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    t_welch = (m1 - m2) / ee_welch
    p_welch = 2 * (1 - stats.t.cdf(abs(t_welch), df=gl_welch))
    t_crit_w = float(stats.t.ppf(1 - alfa / 2, df=gl_welch))
    ic_l, ic_u = (m1 - m2) - t_crit_w * ee_welch, (m1 - m2) + t_crit_w * ee_welch

    return pd.DataFrame([
        {"Paso_Celda": "n1, n2", "Concepto": f"Tamaños ({g1}, {g2})", "Valor": f"{n1}, {n2}", "Formula_Ref_Excel": "=CONTAR(rango1); =CONTAR(rango2)"},
        {"Paso_Celda": "Media_1", "Concepto": f"Media {g1}", "Valor": round(m1, 4), "Formula_Ref_Excel": "=PROMEDIO(rango1)"},
        {"Paso_Celda": "Media_2", "Concepto": f"Media {g2}", "Valor": round(m2, 4), "Formula_Ref_Excel": "=PROMEDIO(rango2)"},
        {"Paso_Celda": "Var_1, Var_2", "Concepto": "Varianzas muestrales s1², s2²", "Valor": f"{v1:.4f}, {v2:.4f}", "Formula_Ref_Excel": "=VAR.S(rango1); =VAR.S(rango2)"},
        {"Paso_Celda": "s_p²", "Concepto": "Varianza combinada (pooled)", "Valor": round(sp2, 4), "Formula_Ref_Excel": "=((n1-1)*s1^2+(n2-1)*s2^2)/(n1+n2-2)"},
        {"Paso_Celda": "s_p", "Concepto": "Desviación combinada", "Valor": round(sp, 4), "Formula_Ref_Excel": "=RAIZ(sp2)"},
        {"Paso_Celda": "EE_pool", "Concepto": "Error estándar pooled", "Valor": round(ee_pool, 4), "Formula_Ref_Excel": "=sp*RAIZ(1/n1+1/n2)"},
        {"Paso_Celda": "t_pool / p", "Concepto": f"t-Student (gl={gl_pool})", "Valor": f"{t_pool:.4f} (p={p_pool:.2e})", "Formula_Ref_Excel": "=2*(1-DISTR.T.N(ABS(t);gl;VERDADERO))"},
        {"Paso_Celda": "EE_Welch", "Concepto": "Error estándar Welch", "Valor": round(ee_welch, 4), "Formula_Ref_Excel": "=RAIZ(s1^2/n1+s2^2/n2)"},
        {"Paso_Celda": "gl_Welch (ν)", "Concepto": "Grados de libertad Satterthwaite", "Valor": round(gl_welch, 2), "Formula_Ref_Excel": "=(s1^2/n1+s2^2/n2)^2/((s1^2/n1)^2/(n1-1)+(s2^2/n2)^2/(n2-1))"},
        {"Paso_Celda": "t_Welch / p", "Concepto": "t de Welch y p-valor", "Valor": f"{t_welch:.4f} (p={p_welch:.2e})", "Formula_Ref_Excel": "=2*(1-DISTR.T.N(ABS(t);gl_w;VERDADERO))"},
        {"Paso_Celda": f"IC_{int((1-alfa)*100)}%", "Concepto": "Intervalo diferencia (Welch)", "Valor": f"[{ic_l:.4f}, {ic_u:.4f}]", "Formula_Ref_Excel": "=(m1-m2)+/-INV.T.2C(alfa;gl_w)*EE_Welch"},
    ])


def _renderizar_levene_estilo_excel(g1_vals, g2_vals, nombre1="Rural", nombre2="Urbano", alfa=0.05):
    """Replica exactamente la hoja 'Test de Levene' de Excel: columnas lado a lado + recuadro de sumatorias."""
    x1 = np.asarray(g1_vals, dtype=float)
    x2 = np.asarray(g2_vals, dtype=float)
    n1, n2 = len(x1), len(x2)
    N = n1 + n2
    k = 2

    me1, me2 = float(np.median(x1)), float(np.median(x2))
    z1, z2 = np.abs(x1 - me1), np.abs(x2 - me2)
    z1_bar, z2_bar = float(np.mean(z1)), float(np.mean(z2))
    z_tot_bar = float(np.mean(np.concatenate([z1, z2])))

    sq1 = (z1 - z1_bar) ** 2
    sq2 = (z2 - z2_bar) ** 2

    num_sum = n1 * (z1_bar - z_tot_bar) ** 2 + n2 * (z2_bar - z_tot_bar) ** 2
    den_sum = float(np.sum(sq1) + np.sum(sq2))

    W = ((N - k) / (k - 1)) * (num_sum / den_sum)
    f_crit = float(stats.f.ppf(1 - alfa, k - 1, N - k))
    p_val = float(1 - stats.f.cdf(W, k - 1, N - k))

    n_max = max(n1, n2)
    def pad(arr, dec=5):
        return [round(float(v), dec) for v in arr] + [None] * (n_max - len(arr))

    df_excel = pd.DataFrame({
        "Nro": list(range(1, n_max + 1)),
        nombre1: pad(x1, 1),
        nombre2: pad(x2, 1),
        "Z1j = |X1j - Me1|": pad(z1, 1),
        "Z2j = |X2j - Me2|": pad(z2, 1),
        "(Z1j - Z̄1.)²": pad(sq1, 5),
        "(Z2j - Z̄2.)²": pad(sq2, 5),
    })

    col_izq, col_der = st.columns([1.45, 1.0])

    with col_izq:
        st.markdown("**Tabla de trabajo (idéntica a las columnas A–G de tu Excel):**")
        st.dataframe(df_excel, width="stretch", hide_index=True)
        st.caption(
            rf"**Medianas:** `Me({nombre1}) = {me1:.1f}` | `Me({nombre2}) = {me2:.1f}`  \n"
            f"**Promedios de desviaciones:** `Z̄1. = {z1_bar:.5f}` | `Z̄2. = {z2_bar:.5f}` | `Z̄.. = {z_tot_bar:.5f}`"
        )

    with col_der:
        st.markdown("**Resumen de cálculo (columnas I–K de tu Excel):**")
        resumen = pd.DataFrame([
            {"Concepto": "Nivel de significancia (α)", "Valor": f"{alfa:.2f}"},
            {"Concepto": "Total de datos (N = n1 + n2)", "Valor": f"{N:.1f}"},
            {"Concepto": "Número de grupos (k)", "Valor": f"{k}"},
            {"Concepto": "∑ n_i (Z̄_i. - Z̄..)² (Numerador)", "Valor": f"{num_sum:.5f}"},
            {"Concepto": "∑∑ (Z_ij - Z̄_i.)² (Denominador)", "Valor": f"{den_sum:.5f}"},
            {"Concepto": "Estadístico W (F calculado)", "Valor": f"{W:.4f}"},
            {"Concepto": f"Valor Crítico F(1-α; {k-1}, {N-k})", "Valor": f"{f_crit:.4f}"},
            {"Concepto": "P-valor (P > F)", "Valor": f"{p_val:.5f}"},
        ])
        resumen["Valor"] = resumen["Valor"].astype(str)
        st.dataframe(resumen, width="stretch", hide_index=True)

        if p_val > alfa:
            st.success(f"**Decisión:** No se rechaza H₀: Varianzas iguales (Homocedasticidad) [p = {p_val:.5f} > {alfa:.2f}]")
        else:
            st.error(f"**Decisión:** Se rechaza H₀: Varianzas diferentes (Heterocedasticidad) [p = {p_val:.5f} ≤ {alfa:.2f}]")

    st.latex(
        rf"W = \frac{{N - k}}{{k - 1}} \times \frac{{\sum_{{i=1}}^{{k}} n_i(\bar{{Z}}_{{i\cdot}} - \bar{{Z}}_{{\cdot\cdot}})^2}}"
        rf"{{\sum_{{i=1}}^{{k}}\sum_{{j=1}}^{{n_i}}(Z_{{ij}} - \bar{{Z}}_{{i\cdot}})^2}} "
        rf"= \frac{{{N}-{k}}}{{{k}-1}} \times \frac{{{num_sum:.5f}}}{{{den_sum:.5f}}} = \mathbf{{{W:.4f}}}"
    )
    st.markdown(
        f"**Cómo explicarlo fila por fila (ej. Fila 1):** "
        rf"En `{nombre1}`, $Z_{{11}} = |{x1[0]:.1f} - {me1:.1f}| = \mathbf{{{z1[0]:.1f}}}$ y "
        rf"$(Z_{{11}} - \bar{{Z}}_{{1\cdot}})^2 = ({z1[0]:.1f} - {z1_bar:.5f})^2 = \mathbf{{{sq1[0]:.5f}}}$. "
        rf"En `{nombre2}`, $Z_{{21}} = |{x2[0]:.1f} - {me2:.1f}| = \mathbf{{{z2[0]:.1f}}}$ y "
        rf"$(Z_{{21}} - \bar{{Z}}_{{2\cdot}})^2 = ({z2[0]:.1f} - {z2_bar:.5f})^2 = \mathbf{{{sq2[0]:.5f}}}$."
    )


def _panel_verificador_supuestos():
    """Combo interactivo para verificar normalidad, homocedasticidad e independencia antes de elegir prueba."""
    with st.expander("🧭 Verificador Interactivo de Supuestos (¿Cuándo usar cada prueba?)", expanded=False):
        sup_sel = st.selectbox(
            "Seleccione el supuesto estadístico que desea consultar y probar con datos:",
            list(GUIA_SUPUESTOS.keys()),
            key="combo_supuestos_m3",
        )
        info = GUIA_SUPUESTOS[sup_sel]
        st.info(
            rf"**Autores de referencia:** {info['autores']}\n\n"
            rf"**¿Cuándo se aplica?** {info['cuando_aplicar']}\n\n"
            f"**Regla de decisión:** {info['regla']}"
        )

        if sup_sel.startswith("Normalidad"):
            txt_datos = st.text_input(
                "Ingrese una muestra numérica (separada por comas) para evaluar normalidad (Shapiro-Wilk):",
                value="11.8, 12.4, 12.1, 11.9, 12.6, 12.3, 11.7, 12.5, 12.2, 12.0",
                key="txt_shapiro_sup",
            )
            try:
                vals = np.array([float(x.strip()) for x in txt_datos.split(",") if x.strip()])
                if len(vals) >= 3:
                    w_s, p_s = stats.shapiro(vals)
                    conclusion = (
                        r"$p > 0.05 \implies$ Se mantiene normalidad (puede usar Z, t, F o Bartlett)."
                        if p_s > 0.05
                        else r"$p \le 0.05 \implies$ No hay normalidad (use Mann-Whitney, Wilcoxon o Levene en mediana)."
                    )
                    st.markdown(
                        rf"- **Paso 1:** $H_0$: Los datos provienen de una distribución normal ($n = {len(vals)}$).\n"
                        rf"- **Paso 2:** Estadístico $W = \mathbf{{{w_s:.4f}}}$, valor $p = \mathbf{{{p_s:.4f}}}$.\n"
                        rf"- **Conclusión:** {conclusion}"
                    )
            except ValueError:
                st.warning("Ingrese solo números separados por comas.")

        elif sup_sel.startswith("Homocedasticidad"):
            c1, c2 = st.columns(2)
            t1 = c1.text_input("Grupo 1:", value="12, 15, 14, 10, 13, 14", key="txt_lev_g1")
            t2 = c2.text_input("Grupo 2:", value="10, 22, 8, 25, 15, 29", key="txt_lev_g2")
            try:
                a1 = np.array([float(x.strip()) for x in t1.split(",") if x.strip()])
                a2 = np.array([float(x.strip()) for x in t2.split(",") if x.strip()])
                if len(a1) >= 2 and len(a2) >= 2:
                    w_l, p_l = stats.levene(a1, a2, center="median")
                    b_s, p_b = stats.bartlett(a1, a2)
                    conclusion = (
                        r"$p > 0.05 \implies$ Varianzas homogéneas (use t-pooled / ANOVA clásico)."
                        if p_l > 0.05
                        else r"$p \le 0.05 \implies$ Varianzas heterogéneas (use t de Welch / ANOVA de Welch)."
                    )
                    st.markdown(
                        rf"- **Levene / Brown-Forsythe (mediana, robusta):** $W = \mathbf{{{w_l:.4f}}}$, $p = \mathbf{{{p_l:.4f}}}$\n"
                        rf"- **Bartlett (sensible a no normalidad):** $K^2 = \mathbf{{{b_s:.4f}}}$, $p = \mathbf{{{p_b:.4f}}}$\n"
                        rf"- **Decisión:** {conclusion}"
                    )
            except ValueError:
                st.warning("Ingrese solo números separados por comas.")

        else:
            st.markdown(r"Ingrese frecuencias observadas de una tabla $2 \times 2$:")
            col_a, col_b = st.columns(2)
            a11 = col_a.number_input("Fila 1, Col 1:", min_value=0, value=18, key="ind_11")
            a12 = col_b.number_input("Fila 1, Col 2:", min_value=0, value=7, key="ind_12")
            a21 = col_a.number_input("Fila 2, Col 1:", min_value=0, value=6, key="ind_21")
            a22 = col_b.number_input("Fila 2, Col 2:", min_value=0, value=19, key="ind_22")
            obs = np.array([[a11, a12], [a21, a22]])
            if obs.sum() > 0 and obs.sum(axis=0).min() > 0 and obs.sum(axis=1).min() > 0:
                chi2_v, p_chi, _, esp = stats.chi2_contingency(obs, correction=False)
                _, p_fis = stats.fisher_exact(obs)
                st.markdown(
                    rf"- **Frecuencia esperada mínima:** $E_{{\min}} = \mathbf{{{esp.min():.2f}}}$ "
                    rf"({'≥ 5: Chi-cuadrado válido' if esp.min() >= 5 else '< 5: preferir Exacta de Fisher'}).\n"
                    rf"- **Chi-cuadrado de Pearson:** $\chi^2 = \mathbf{{{chi2_v:.4f}}}$, $p = \mathbf{{{p_chi:.4f}}}$ | "
                    rf"**Exacta de Fisher:** $p = \mathbf{{{p_fis:.4f}}}$."
                )


def _vista_teoria():
    st.header("Fundamento Teórico: Estimación, Intervalos de Confianza y Pruebas de Hipótesis")
    st.markdown(
        "La **inferencia estadística** permite extraer conclusiones válidas sobre una **población** "
        r"(parámetros $\mu, \sigma^2, p$) o comparar **dos o más poblaciones** "
        r"($\mu_1 - \mu_2$, $p_1 - p_2$, $\sigma_1^2 / \sigma_2^2$) a partir de muestras aleatorias."
    )

    _panel_verificador_supuestos()

    st.subheader("1. Intervalos de Confianza (1 y 2 Poblaciones) con Ejemplos Paso a Paso")
    st.markdown(r"""
    Estructura general al nivel $(1 - \alpha) \times 100\%$:
    $$\text{IC}_{(1-\alpha)} = \text{Estimador Puntual} \pm \left(\text{Valor Crítico}\right) \times \left(\text{Error Estándar}\right)$$
    """)

    ic1, ic2, ic3, ic4 = st.columns(4)
    with ic1:
        st.info(r"""
        **A. Media ($\sigma$ conocida — $Z$)**
        $$\bar{x} \pm z_{\alpha/2} \frac{\sigma}{\sqrt{n}}$$
- *Cuándo:* $\sigma$ conocida o $n \ge 30$.
- *Ejemplo:* $\bar{x}=72, \sigma=15, n=36 \implies 72 \pm 1.96(2.5) = [67.10, 76.90]$.
        """)
    with ic2:
        st.info(r"""
        **B. Media ($\sigma$ desconocida — $t$)**
        $$\bar{x} \pm t_{\alpha/2,\,n-1} \frac{s}{\sqrt{n}}$$
- *Cuándo:* $\sigma$ desconocida (normalidad).
- *Ejemplo:* $\bar{x}=42.5, s=4.0, n=16 \implies 42.5 \pm 2.131(1.0) = [40.37, 44.63]$.
        """)
    with ic3:
        st.info(r"""
        **C. Proporción ($p$)**
        $$\hat{p} \pm z_{\alpha/2} \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$
- *Cuándo:* $n\hat{p} \ge 5$ y $n(1-\hat{p}) \ge 5$.
- *Ejemplo:* $\hat{p}=0.60, n=400 \implies 0.60 \pm 1.96(0.0245) = [0.552, 0.648]$.
        """)
    with ic4:
        st.info(r"""
        **D. Varianza ($\sigma^2$ — $\chi^2$)**
        $$\left[\frac{(n-1)s^2}{\chi^2_{\alpha/2,\,n-1}},\; \frac{(n-1)s^2}{\chi^2_{1-\alpha/2,\,n-1}}\right]$$
- *Cuándo:* Población normal (Pearson, 1900).
- *Ejemplo:* $n=10, s^2=0.05, gl=9 \implies [\frac{0.45}{19.02}, \frac{0.45}{2.70}] = [0.0237, 0.1667]$.
        """)

    st.markdown("#### Comparación de Dos Poblaciones (Medias, Proporciones y Varianzas)")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.success(r"""
        **E. Diferencia de Medias ($\mu_1 - \mu_2$)**
- *Varianza combinada ($s_p^2$ y $s_p$):*
          $$s_p^2 = \frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}, \quad s_p = \sqrt{s_p^2}$$
- *Varianzas iguales ($gl = n_1+n_2-2$):*
          $$(\bar{x}_1-\bar{x}_2) \pm t_{\alpha/2,\,gl}\, s_p\sqrt{\frac{1}{n_1}+\frac{1}{n_2}}$$
- *Varianzas desiguales (Welch, 1947):*
          $$(\bar{x}_1-\bar{x}_2) \pm t_{\alpha/2,\,\nu}\sqrt{\frac{s_1^2}{n_1}+\frac{s_2^2}{n_2}}$$
- *Ejemplo:* $\bar{x}_1=4.10, \bar{x}_2=3.65 \implies \text{dif} = +0.45$.
        """)
    with d2:
        st.success(r"""
        **F. Diferencia de Proporciones ($p_1 - p_2$)**
        $$(\hat{p}_1-\hat{p}_2) \pm z_{\alpha/2}\sqrt{\frac{\hat{p}_1(1-\hat{p}_1)}{n_1}+\frac{\hat{p}_2(1-\hat{p}_2)}{n_2}}$$
- *Ejemplo:* $\hat{p}_1=48/80=0.60$, $\hat{p}_2=30/75=0.40 \implies \text{dif}=0.20$, $\text{IC}_{95\%}=[0.045, 0.355]$.
        """)
    with d3:
        st.success(r"""
        **G. Cociente de Varianzas ($\sigma_1^2 / \sigma_2^2$ — $F$)**
        $$\left[\frac{s_1^2/s_2^2}{F_{\alpha/2,\,gl_1,gl_2}},\; \frac{s_1^2/s_2^2}{F_{1-\alpha/2,\,gl_1,gl_2}}\right]$$
- *Cuándo:* Dos muestras normales (Fisher-Snedecor).
- *Ejemplo:* $s_1^2=0.20, s_2^2=0.017, gl=(7,7) \implies F=11.67$, $\text{IC}_{95\%}=[2.34, 58.29]$ (no contiene 1).
        """)

    st.divider()

    st.subheader("2. Pruebas de Hipótesis y Homogeneidad de Varianzas (F, χ², Levene y Bartlett)")
    st.pyplot(_dibujar_esquema_hipotesis())

    ph1, ph2 = st.columns(2)
    with ph1:
        st.markdown(r"""
- **Regla de Decisión con P-valor:**
  - Si **$p\text{-valor} \le \alpha$**: **Se rechaza $H_0$** (diferencia estadísticamente significativa).
  - Si **$p\text{-valor} > \alpha$**: **No se rechaza $H_0$** (evidencia insuficiente contra $H_0$).
- **Pruebas de Varianzas ($\sigma^2$) y cuándo aplicarlas:**
  - **1 Varianza ($\chi^2$, Pearson):** $\chi^2 = \frac{(n-1)s^2}{\sigma_0^2}$. Exige normalidad.
  - **2 Varianzas (Prueba $F$, Fisher):** $F = \frac{s_1^2}{s_2^2} \sim F_{(n_1-1, n_2-1)}$. Exige normalidad.
  - **$k \ge 2$ Varianzas (Levene, 1960 / Brown-Forsythe, 1974):** Transforma $Z_{ij} = |y_{ij} - \tilde{y}_i|$ (usando mediana) y ejecuta un ANOVA sobre $Z_{ij}$. **No exige normalidad** (robusta).
  - **$k \ge 2$ Varianzas (Bartlett, 1937):** Más potente bajo normalidad estricta, pero muy sensible a colas pesadas.
        """)
    with ph2:
        st.markdown(r"""
- **Ejemplo Paso a Paso — Prueba de Levene (Brown-Forsythe) en 3 grupos:**
  1. **Datos:** Grupo 1: `[12, 15, 14, 10, 13, 14]` ($\tilde{y}_1 = 13.5$); Grupo 2: `[10, 22, 8, 25, 15, 29]` ($\tilde{y}_2 = 18.5$); Grupo 3: `[14, 16, 15, 13, 15, 17]` ($\tilde{y}_3 = 15.0$).
  2. **Desviaciones absolutas $Z_{ij} = |y_{ij} - \tilde{y}_i|$:**
    - $Z_1 = [1.5, 1.5, 0.5, 3.5, 0.5, 0.5] \implies \bar{Z}_{1\cdot} = 1.3333$
    - $Z_2 = [8.5, 3.5, 10.5, 6.5, 3.5, 10.5] \implies \bar{Z}_{2\cdot} = 7.1667$
    - $Z_3 = [1.0, 1.0, 0.0, 2.0, 0.0, 2.0] \implies \bar{Z}_{3\cdot} = 1.0000$
  3. **ANOVA sobre $Z_{ij}$:** Gran media $\bar{Z}_{\cdot\cdot} = 3.1667$, $SC_{\text{entre}} = 144.33$, $SC_{\text{dentro}} = 62.17$.
  4. **Estadístico:** $W = \frac{144.33 / (3-1)}{62.17 / (18-3)} = \frac{72.17}{4.14} = \mathbf{17.41}$ ($p = 0.0001 < 0.05 \implies$ varianzas heterogéneas).
        """)

    st.subheader("3. Tabla Maestra de Selección (Paramétricas vs. No Paramétricas)")
    tabla_guia = pd.DataFrame({
        "Objetivo del Análisis": [
            "1 Media (σ conocida / desconocida)",
            "1 Proporción / 1 Varianza",
            "2 Medias Independientes",
            "2 Medias Pareadas (Antes vs. Después)",
            "2 Proporciones (p₁ vs. p₂)",
            "2 o más Varianzas (Homocedasticidad)",
            "Aleatoriedad de una secuencia temporal",
        ],
        "Método Paramétrico (Normalidad)": [
            "Prueba Z / Prueba t (1 muestra)",
            "Prueba Z proporción / Prueba χ² varianza",
            "t-Student (iguales) / t-Welch (desiguales)",
            "Prueba t Pareada sobre d_i = Post - Pre",
            "Prueba Z de 2 proporciones (p̂ combinada)",
            "Prueba F (2 grupos) / Bartlett (k grupos)",
            "Autocorrelación / Durbin-Watson (residuos)",
        ],
        "Alternativa No Paramétrica / Robusta": [
            "Prueba de los Signos / Wilcoxon 1 muestra",
            "Prueba Exacta de Fisher / Bootstrap",
            "U de Mann-Whitney (suma de rangos)",
            "Wilcoxon de rangos con signo / Signos",
            "Prueba Exacta de Fisher (muestra pequeña)",
            "Levene / Brown-Forsythe (mediana)",
            "Prueba de Rachas (Wald-Wolfowitz)",
        ],
    })
    st.dataframe(tabla_guia, width="stretch", hide_index=True)

    st.divider()

    st.subheader("4. Prueba de los Signos (No Paramétrica — Distribución Binomial)")
    st.markdown(r"""
    Evalúa si la mediana poblacional $Me$ difiere de un valor hipotético $Me_0$ contando únicamente
    el signo de $d_i = X_i - Me_0$: positivo (`+`), negativo (`-`) o empate (`0`, que se descarta).
    Bajo $H_0$, $R^+ \sim \text{Binomial}(n, p = 0.5)$.
    """)
    tabla_signos = pd.DataFrame({
        "Tipo de Prueba": [
            "Bilateral (2 colas)",
            "Unilateral inferior (cola izq.)",
            "Unilateral superior (cola der.)",
        ],
        "Hipótesis Alterna (H₁)": ["Me ≠ Me₀", "Me < Me₀", "Me > Me₀"],
        "¿Se compara r+ vs. n/2?": ["SÍ", "NO", "NO"],
        "Fórmula del p-valor": [
            "Si r+ < n/2: 2·P(R+ ≤ r+) | Si r+ > n/2: 2·P(R+ ≥ r+)",
            "P(R+ ≤ r+)",
            "P(R+ ≥ r+)",
        ],
    })
    st.dataframe(tabla_signos, width="stretch", hide_index=True)
    st.caption("Nota: En la probabilidad exacta binomial siempre se incluye el valor observado (≤ o ≥, nunca < o > estricto).")

    st.divider()

    st.subheader("5. Prueba de Rachas (Wald-Wolfowitz — Aleatoriedad)")
    st.markdown(r"""
    Evalúa si una secuencia de datos observados **en orden** es **aleatoria** ($H_0$) o si presenta
    patrones no aleatorios como tendencias, agrupaciones o ciclos artificiales ($H_1$).
- **Corte por mediana ($Me$):** Se asigna `+` si $X_i > Me$, `-` si $X_i < Me$, y se descartan los valores iguales a $Me$.
- **Racha ($R$):** Cadena ininterrumpida de símbolos iguales consecutivos.
- **Estadístico $Z$ (aproximación normal):**
      $$\mu_R = \frac{2n_1 n_2}{n_1 + n_2} + 1 \quad ; \quad \sigma_R = \sqrt{\frac{2n_1 n_2 (2n_1 n_2 - n_1 - n_2)}{(n_1 + n_2)^2 (n_1 + n_2 - 1)}} \quad ; \quad Z = \frac{R - \mu_R}{\sigma_R}$$
- **Regla de decisión ($\alpha = 0.05$):** Si $|Z| > 1.96$, se rechaza $H_0$ (la secuencia **NO** es aleatoria).
  - Muy pocas rachas ($Z < -1.96$): indica **tendencia o agrupación**.
  - Demasiadas rachas ($Z > +1.96$): indica **oscilación artificial**.
    """)

    st.divider()

    st.subheader("6. Prueba de Shapiro-Wilk (Normalidad)")
    st.markdown(r"""
    Verifica si una muestra proviene de una **distribución normal** antes de aplicar pruebas
    paramétricas ($Z$, $t$ de Student, $F$, ANOVA o Bartlett).

- **$H_0$:** Los datos provienen de una distribución normal.
- **$H_1$:** Los datos **NO** provienen de una distribución normal.
    """)
    st.latex(
        r"\begin{aligned}"
        r"W &= \frac{\left(\sum_{i=1}^{n} a_i\, x_{(i)}\right)^2}{\sum_{i=1}^{n} (x_i - \bar{x})^2} \\"
        r"\text{con}\quad p_i &= \frac{i - 0.375}{n + 0.25},\quad m_i = \Phi^{-1}(p_i),\quad a_i = \frac{m_i}{\sqrt{\sum m_j^2}}"
        r"\end{aligned}"
    )

    tabla_sw = pd.DataFrame({
        "Resultado": ["W cercano a 1 y p > 0.05", "W bajo y p ≤ 0.05"],
        "Decisión sobre H₀": ["No se rechaza H₀", "Se rechaza H₀"],
        "Qué prueba usar después": [
            "Paramétricas: t de Student, t de Welch, ANOVA, Prueba F, Bartlett",
            "No paramétricas / robustas: Mann-Whitney, Wilcoxon, Signos, Kruskal-Wallis, Levene (mediana)",
        ],
    })
    st.dataframe(tabla_sw, width="stretch", hide_index=True)

    # --- Ejemplo paso a paso idéntico al Excel ---
    st.markdown("#### Ejemplo Paso a Paso (Formato Excel: tabla de cálculo + resumen + gráfico Q-Q)")
    datos_sw_demo = np.array([11.8, 12.4, 12.1, 11.9, 12.6, 12.3, 11.7, 12.5])
    x_ord = np.sort(datos_sw_demo)
    n_sw = len(x_ord)
    x_bar = float(np.mean(x_ord))
    i_idx = np.arange(1, n_sw + 1)

    p_blom = (i_idx - 0.375) / (n_sw + 0.25)
    m_i = stats.norm.ppf(p_blom)
    m_sq = m_i ** 2
    a_i = m_i / np.sqrt(np.sum(m_sq))
    ax_prod = a_i * x_ord
    diff_sq = (x_ord - x_bar) ** 2

    b_val = float(np.sum(ax_prod))
    b_sq = b_val ** 2
    sc_total = float(np.sum(diff_sq))
    w_approx = b_sq / sc_total
    w_exact, p_exact = stats.shapiro(datos_sw_demo)

    df_sw_pasos = pd.DataFrame({
        "i": i_idx,
        "x_(i)": np.round(x_ord, 2),
        "p_i": np.round(p_blom, 4),
        "m_i (Z)": np.round(m_i, 4),
        "m_i²": np.round(m_sq, 4),
        "a_i (peso)": np.round(a_i, 4),
        "a_i·x_(i)": np.round(ax_prod, 4),
        "(x_(i)-x̄)²": np.round(diff_sq, 5),
    })

    fila_suma = pd.DataFrame([{
        "i": "Suma",
        "x_(i)": "—",
        "p_i": "—",
        "m_i (Z)": _cero_limpio(float(np.sum(m_i)), 4),
        "m_i²": _cero_limpio(float(np.sum(m_sq)), 4),
        "a_i (peso)": _cero_limpio(float(np.sum(a_i)), 4),
        "a_i·x_(i)": _cero_limpio(b_val, 4),
        "(x_(i)-x̄)²": _cero_limpio(sc_total, 5),
    }])
    df_sw_mostrar = pd.concat([df_sw_pasos.astype(str), fila_suma.astype(str)], ignore_index=True)

    col_tbl, col_res = st.columns([1.65, 1.0])

    with col_tbl:
        st.markdown("**Tabla de trabajo (columnas A–H del Excel):**")
        st.dataframe(df_sw_mostrar, width="stretch", hide_index=True)

    with col_res:
        st.markdown("**Resumen de cálculo (columnas J–K del Excel):**")
        df_sw_res = pd.DataFrame([
            {"Concepto": "Media muestral (x̄)", "Valor": f"{x_bar:.4f}"},
            {"Concepto": "Tamaño de muestra (n)", "Valor": f"{n_sw}"},
            {"Concepto": "b = ∑ a_i · x_(i)", "Valor": f"{b_val:.4f}"},
            {"Concepto": "Numerador (b²)", "Valor": f"{b_sq:.5f}"},
            {"Concepto": "Denominador SC = ∑(x_(i)-x̄)²", "Valor": f"{sc_total:.5f}"},
            {"Concepto": "W aprox. (Blom / Excel)", "Valor": f"{w_approx:.4f}"},
            {"Concepto": "W exacto (SciPy / Royston)", "Valor": f"{w_exact:.4f}"},
            {"Concepto": "p-valor exacto (SciPy)", "Valor": f"{p_exact:.4f}"},
        ])
        st.dataframe(df_sw_res, width="stretch", hide_index=True)
        if p_exact > 0.05:
            st.success(f"**Decisión:** p = {p_exact:.4f} > 0.05 → No se rechaza H₀ (Normal)")
        else:
            st.error(f"**Decisión:** p = {p_exact:.4f} ≤ 0.05 → Se rechaza H₀ (No normal)")

    st.latex(
        rf"W_{{\text{{aprox}}}} = \frac{{b^2}}{{SC}} = \frac{{{b_val:.4f}^2}}{{{sc_total:.5f}}} "
        rf"= \frac{{{b_sq:.5f}}}{{{sc_total:.5f}}} = \mathbf{{{w_approx:.4f}}} "
        rf"\quad \Big|\quad W_{{\text{{exacto (SciPy)}}}} = \mathbf{{{w_exact:.4f}}}, \; p = \mathbf{{{p_exact:.4f}}}"
    )

    fig_qq, ax_qq = plt.subplots(figsize=(6.4, 3.6))
    (osm, osr), (slope, intercept, r_val) = stats.probplot(datos_sw_demo, dist="norm")
    ax_qq.scatter(osm, osr, color="#1b365d", s=50, zorder=3, label="Datos ordenados x_(i)")
    ax_qq.plot(
        osm,
        slope * osm + intercept,
        color="#e45756",
        lw=2,
        label=f"Recta teórica normal (R² = {r_val**2:.4f})",
    )
    ax_qq.set_title(
        f"Gráfico Q-Q Normal — Shapiro-Wilk: W = {w_exact:.4f}, p = {p_exact:.4f}",
        fontsize=10,
        fontweight="bold",
    )
    ax_qq.set_xlabel("Cuantiles teóricos normales (m_i)", fontsize=9)
    ax_qq.set_ylabel("Datos ordenados x_(i)", fontsize=9)
    ax_qq.legend(fontsize=8)
    ax_qq.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    _, col_graf, _ = st.columns([0.5, 2.2, 0.5])
    with col_graf:
        st.pyplot(fig_qq)
    plt.close(fig_qq)

    st.caption(
        "Recomendación práctica: Shapiro-Wilk es la prueba de normalidad más potente para muestras pequeñas y medianas (n < 50). "
        "La ligera diferencia entre W aproximado (0.9588, fórmula de Blom) y W exacto (0.9364, algoritmo de Royston) "
        "se debe a la matriz exacta de covarianzas que usa SciPy."
    )


def _mostrar_tabla_pasos(filas: list[dict]) -> None:
    tabla = pd.DataFrame(filas)
    if "Valor" in tabla:
        tabla["Valor"] = tabla["Valor"].astype(str)
    st.dataframe(tabla, width="stretch", hide_index=True)


def _resolver_ejercicio_banco_paso_a_paso(ej: dict):
    """Renderiza la solución matemática paso a paso y tablas estilo Excel de cualquiera de los ejercicios."""
    p = ej["params"]
    alfa = p.get("alfa", 0.05)
    conf = int((1 - alfa) * 100)
    tipo = ej["tipo"]

    st.markdown(f"**Enunciado:** {ej['enunciado']}")
    st.caption(f"🧭 **Supuestos y criterio metodológico:** {ej['supuestos']}")

    if tipo == "1_media_z":
        xb, sig, n, mu0, alt = p["xbar"], p["sigma"], p["n"], p["mu0"], p["alt"]
        ee = sig / math.sqrt(n)
        z_crit = float(stats.norm.ppf(1 - alfa / 2))
        ic_l, ic_u = xb - z_crit * ee, xb + z_crit * ee
        z_calc = (xb - mu0) / ee
        p_val = 2 * (1 - stats.norm.cdf(abs(z_calc))) if alt == "two-sided" else (1 - stats.norm.cdf(z_calc) if alt == "greater" else stats.norm.cdf(z_calc))

        st.latex(r"EE = \frac{\sigma}{\sqrt{n}} \quad ; \quad \text{IC} = \bar{x} \pm z_{\alpha/2}\,EE \quad ; \quad Z_{\text{calc}} = \frac{\bar{x} - \mu_0}{EE}")
        _mostrar_tabla_pasos([
            {"Paso": "1. Error estándar", "Valor": round(ee, 4), "Formula_Ref_Excel": "=sigma/RAIZ(n)"},
            {"Paso": f"2. IC {conf}%", "Valor": f"[{ic_l:.4f}, {ic_u:.4f}]", "Formula_Ref_Excel": "=xbar +/- INV.NORM.ESTAND(1-alfa/2)*EE"},
            {"Paso": "3. Z calculado", "Valor": round(z_calc, 4), "Formula_Ref_Excel": "=(xbar-mu0)/EE"},
            {"Paso": "4. P-valor", "Valor": f"{p_val:.6g}", "Formula_Ref_Excel": "=2*(1-DISTR.NORM.ESTAND.N(ABS(Z);VERDADERO))"},
        ])
        if p_val <= alfa:
            st.success(f"Conclusión (α = {alfa}): p ≤ α → Se rechaza H₀.")
        else:
            st.info(f"Conclusión (α = {alfa}): p > α → No se rechaza H₀.")

    elif tipo == "1_media_t":
        s = pd.Series(p["datos"], dtype=float)
        n, mu0, alt = len(s), p["mu0"], p["alt"]
        xb, sb = float(s.mean()), float(s.std(ddof=1))
        ee = sb / math.sqrt(n)
        t_crit = float(stats.t.ppf(1 - alfa / 2, df=n - 1))
        ic_l, ic_u = xb - t_crit * ee, xb + t_crit * ee
        t_calc, p_val = stats.ttest_1samp(s, popmean=mu0, alternative=alt)
        _, p_shap = stats.shapiro(s)

        st.latex(r"t_{\text{calc}} = \frac{\bar{x} - \mu_0}{s / \sqrt{n}} \sim t_{(n-1)}")
        _mostrar_tabla_pasos([
            {"Paso": "1. Shapiro-Wilk p", "Valor": round(p_shap, 4), "Formula_Ref_Excel": "Prueba de normalidad (SciPy)"},
            {"Paso": "2. Media / s / EE", "Valor": f"{xb:.4f} / {sb:.4f} / {ee:.4f}", "Formula_Ref_Excel": "=PROMEDIO; =DESVEST.M; =s/RAIZ(n)"},
            {"Paso": f"3. IC {conf}%", "Valor": f"[{ic_l:.4f}, {ic_u:.4f}]", "Formula_Ref_Excel": "=xbar +/- INV.T.2C(alfa;n-1)*EE"},
            {"Paso": "4. t calc / p", "Valor": f"{t_calc:+.4f} / {p_val:.6g}", "Formula_Ref_Excel": "=2*(1-DISTR.T.N(ABS(t);n-1;VERDADERO))"},
        ])
        if p_val <= alfa:
            st.success(f"Conclusión (α = {alfa}): p ≤ α → Se rechaza H₀.")
        else:
            st.info(f"Conclusión (α = {alfa}): p > α → No se rechaza H₀.")

    elif tipo == "1_prop":
        x, n, p0, alt = p["x"], p["n"], p["p0"], p["alt"]
        phat = x / n
        z_crit = float(stats.norm.ppf(1 - alfa / 2))
        ee_ic = math.sqrt(phat * (1 - phat) / n)
        ic_l, ic_u = max(0.0, phat - z_crit * ee_ic), min(1.0, phat + z_crit * ee_ic)
        ee_h0 = math.sqrt(p0 * (1 - p0) / n)
        z_calc = (phat - p0) / ee_h0
        p_val = 2 * (1 - stats.norm.cdf(abs(z_calc))) if alt == "two-sided" else (1 - stats.norm.cdf(z_calc) if alt == "greater" else stats.norm.cdf(z_calc))

        st.latex(r"\hat{p} = \frac{x}{n} \quad ; \quad Z_{\text{calc}} = \frac{\hat{p} - p_0}{\sqrt{\frac{p_0(1-p_0)}{n}}}")
        _mostrar_tabla_pasos([
            {"Paso": "1. Proporción p̂", "Valor": round(phat, 4), "Formula_Ref_Excel": "=x/n"},
            {"Paso": f"2. IC {conf}%", "Valor": f"[{ic_l:.4f}, {ic_u:.4f}]", "Formula_Ref_Excel": "=phat +/- INV.NORM.ESTAND(1-alfa/2)*RAIZ(phat*(1-phat)/n)"},
            {"Paso": "3. Z calc / p", "Valor": f"{z_calc:+.4f} / {p_val:.6g}", "Formula_Ref_Excel": "=(phat-p0)/RAIZ(p0*(1-p0)/n)"},
        ])
        if p_val <= alfa:
            st.success(f"Conclusión (α = {alfa}): p ≤ α → Se rechaza H₀.")
        else:
            st.info(f"Conclusión (α = {alfa}): p > α → No se rechaza H₀.")

    elif tipo == "1_var":
        s = pd.Series(p["datos"], dtype=float)
        n, var0, alt = len(s), p["var0"], p["alt"]
        gl = n - 1
        s2 = float(s.var(ddof=1))
        chi_sup = float(stats.chi2.ppf(1 - alfa / 2, df=gl))
        chi_inf = float(stats.chi2.ppf(alfa / 2, df=gl))
        ic_l, ic_u = (gl * s2) / chi_sup, (gl * s2) / chi_inf
        chi_calc = (gl * s2) / var0
        p_val = 2 * min(stats.chi2.cdf(chi_calc, gl), 1 - stats.chi2.cdf(chi_calc, gl)) if alt == "two-sided" else (1 - stats.chi2.cdf(chi_calc, gl) if alt == "greater" else stats.chi2.cdf(chi_calc, gl))

        st.latex(r"\text{IC}(\sigma^2) = \left[\frac{(n-1)s^2}{\chi^2_{\alpha/2,\,n-1}},\; \frac{(n-1)s^2}{\chi^2_{1-\alpha/2,\,n-1}}\right] \quad ; \quad \chi^2_{\text{calc}} = \frac{(n-1)s^2}{\sigma_0^2}")
        _mostrar_tabla_pasos([
            {"Paso": "1. Varianza s² (gl)", "Valor": f"{s2:.5f} ({gl})", "Formula_Ref_Excel": "=VAR.S(rango)"},
            {"Paso": f"2. IC {conf}% σ²", "Valor": f"[{ic_l:.5f}, {ic_u:.5f}]", "Formula_Ref_Excel": "=[(n-1)*s^2/INV.CHICUAD.CD(alfa/2;gl); (n-1)*s^2/INV.CHICUAD.CD(1-alfa/2;gl)]"},
            {"Paso": "3. χ² calc / p", "Valor": f"{chi_calc:.4f} / {p_val:.6g}", "Formula_Ref_Excel": "=(n-1)*s^2/var0"},
        ])
        if p_val <= alfa:
            st.success(f"Conclusión (α = {alfa}): p ≤ α → Se rechaza H₀.")
        else:
            st.info(f"Conclusión (α = {alfa}): p > α → No se rechaza H₀.")

    elif tipo == "2_medias":
        s1 = pd.Series(p["g1"], dtype=float)
        s2 = pd.Series(p["g2"], dtype=float)
        _, p_lev = stats.levene(s1, s2, center="median")
        st.latex(r"s_p^2 = \frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2} \quad ; \quad \nu = \frac{(s_1^2/n_1 + s_2^2/n_2)^2}{\frac{(s_1^2/n_1)^2}{n_1-1} + \frac{(s_2^2/n_2)^2}{n_2-1}}")
        st.dataframe(_tabla_hoja_welch_pooled(s1, s2, p["n1_lbl"], p["n2_lbl"], alfa=alfa), width="stretch", hide_index=True)
        st.caption(f"Diagnóstico de homocedasticidad (Levene en mediana): **p = {p_lev:.4f}** → " + ("Varianzas homogéneas (t-pooled válido)." if p_lev > 0.05 else "Varianzas heterogéneas (priorizar t-Welch)."))

    elif tipo == "2_prop":
        x1, n1, x2, n2 = p["x1"], p["n1"], p["x2"], p["n2"]
        p1, p2 = x1 / n1, x2 / n2
        dif = p1 - p2
        p_comb = (x1 + x2) / (n1 + n2)
        z_crit = float(stats.norm.ppf(1 - alfa / 2))
        ee_ic = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        ee_h0 = math.sqrt(p_comb * (1 - p_comb) * (1 / n1 + 1 / n2))
        z_calc = dif / ee_h0
        p_val = 2 * (1 - stats.norm.cdf(abs(z_calc)))

        _mostrar_tabla_pasos([
            {"Paso": "1. p̂1, p̂2, dif", "Valor": f"{p1:.4f}, {p2:.4f}, {dif:+.4f}", "Formula_Ref_Excel": "=x1/n1; =x2/n2; =p1-p2"},
            {"Paso": f"2. IC {conf}%", "Valor": f"[{dif - z_crit*ee_ic:.4f}, {dif + z_crit*ee_ic:.4f}]", "Formula_Ref_Excel": "=dif +/- z*RAIZ(p1*(1-p1)/n1+p2*(1-p2)/n2)"},
            {"Paso": "3. p̂ comb / Z / p", "Valor": f"{p_comb:.4f} / {z_calc:+.4f} / {p_val:.6g}", "Formula_Ref_Excel": "=(x1+x2)/(n1+n2)"},
        ])

    elif tipo == "2_var_f":
        s1 = pd.Series(p["g1"], dtype=float)
        s2 = pd.Series(p["g2"], dtype=float)
        gl1, gl2 = len(s1) - 1, len(s2) - 1
        v1, v2 = float(s1.var(ddof=1)), float(s2.var(ddof=1))
        f_calc = v1 / v2
        f_sup = float(stats.f.ppf(1 - alfa / 2, gl1, gl2))
        f_inf = float(stats.f.ppf(alfa / 2, gl1, gl2))
        p_val = 2 * min(stats.f.cdf(f_calc, gl1, gl2), 1 - stats.f.cdf(f_calc, gl1, gl2))

        _mostrar_tabla_pasos([
            {"Paso": "1. s1², s2²", "Valor": f"{v1:.5f}, {v2:.5f}", "Formula_Ref_Excel": "=VAR.S(rango1); =VAR.S(rango2)"},
            {"Paso": "2. F calculado", "Valor": round(f_calc, 4), "Formula_Ref_Excel": "=s1^2/s2^2"},
            {"Paso": f"3. IC {conf}% σ1²/σ2²", "Valor": f"[{f_calc/f_sup:.4f}, {f_calc/f_inf:.4f}]", "Formula_Ref_Excel": "=[F/INV.F.CD(alfa/2;gl1;gl2); F/INV.F.CD(1-alfa/2;gl1;gl2)]"},
            {"Paso": "4. P-valor", "Valor": f"{p_val:.6g}", "Formula_Ref_Excel": "=2*MIN(DISTR.F.N(F;gl1;gl2;1); 1-DISTR.F.N(F;gl1;gl2;1))"},
        ])

    elif tipo == "levene_k":
        nombres = list(p["grupos"].keys())
        if len(nombres) == 2:
            _renderizar_levene_estilo_excel(
                p["grupos"][nombres[0]],
                p["grupos"][nombres[1]],
                nombre1=nombres[0],
                nombre2=nombres[1],
                alfa=alfa,
            )
        else:
            df_z, w_stat, p_val = _tabla_paso_a_paso_levene(p["grupos"], centro="median")
            b_stat, p_bart = stats.bartlett(*[np.asarray(v, dtype=float) for v in p["grupos"].values()])
            st.latex(r"Z_{ij} = |y_{ij} - \tilde{y}_i| \quad ; \quad W = \frac{N - k}{k - 1}\frac{\sum n_i(\bar{Z}_{i\cdot}-\bar{Z}_{\cdot\cdot})^2}{\sum\sum(Z_{ij}-\bar{Z}_{i\cdot})^2}")
            st.dataframe(pd.DataFrame([
                {"Prueba": "Levene / Brown-Forsythe (mediana)", "Estadistico": round(w_stat, 4), "P_valor": f"{p_val:.6g}"},
                {"Prueba": "Bartlett (normalidad estricta)", "Estadistico": round(b_stat, 4), "P_valor": f"{p_bart:.6g}"},
            ]), width="stretch", hide_index=True)
            st.dataframe(df_z, width="stretch", hide_index=True, height=220)

    elif tipo == "pareadas":
        pre = pd.Series(p["pre"], dtype=float)
        post = pd.Series(p["post"], dtype=float)
        df_w = _tabla_paso_a_paso_wilcoxon(pre, post)
        t_p, p_tp = stats.ttest_rel(post, pre)
        w_p, p_wp = stats.wilcoxon(post - pre)
        st.dataframe(pd.DataFrame([
            {"Prueba": "t-Pareada (diferencias d_i)", "Estadistico": round(float(t_p), 4), "P_valor": f"{p_tp:.6g}", "Formula_Ref_Excel": "=PROMEDIO(d)/(DESVEST.M(d)/RAIZ(n))"},
            {"Prueba": "Wilcoxon (rangos con signo)", "Estadistico": round(float(w_p), 1), "P_valor": f"{p_wp:.6g}", "Formula_Ref_Excel": "=MIN(SUMA(R+); SUMA(|R-|))"},
        ]), width="stretch", hide_index=True)
        st.dataframe(df_w, width="stretch", hide_index=True, height=220)

    elif tipo == "mann_whitney":
        s1 = pd.Series(p["g1"], dtype=float)
        s2 = pd.Series(p["g2"], dtype=float)
        df_mw = _tabla_paso_a_paso_mann_whitney(s1, s2, p["n1_lbl"], p["n2_lbl"])
        r1 = float(df_mw[df_mw["Grupo"] == p["n1_lbl"]]["Rango_Asignado"].sum())
        r2 = float(df_mw[df_mw["Grupo"] == p["n2_lbl"]]["Rango_Asignado"].sum())
        u_stat, p_u = stats.mannwhitneyu(s1, s2, alternative="two-sided")
        st.dataframe(pd.DataFrame([
            {"Suma_Rangos": f"R1={r1:.1f}, R2={r2:.1f}", "U_calc": round(float(u_stat), 1), "P_valor": f"{p_u:.6g}", "Formula_Ref_Excel": "=n1*n2+n1*(n1+1)/2-R1"},
        ]), width="stretch", hide_index=True)
        st.dataframe(df_mw, width="stretch", hide_index=True, height=220)

    elif tipo == "kruskal_3":
        grupos = [np.asarray(v, dtype=float) for v in p["grupos"].values()]
        h_stat, p_kw = stats.kruskal(*grupos)
        st.markdown(
            rf"- **Paso 1:** Se ordenan conjuntamente las observaciones de los $k = {len(grupos)}$ grupos y se asignan rangos promedio.\n"
            rf"- **Paso 2 (Kruskal-Wallis):** $H = \mathbf{{{h_stat:.4f}}}$, valor $p = \mathbf{{{p_kw:.6g}}}$."
        )

    elif tipo == "prueba_signos":
        datos = np.asarray(p["datos"], dtype=float)
        me0 = float(p["me0"])
        alt = p.get("alt", "two-sided")
        diffs = datos - me0
        signos = np.where(diffs > 0, "+", np.where(diffs < 0, "-", "0"))
        r_pos = int(np.sum(diffs > 0))
        r_neg = int(np.sum(diffs < 0))
        n_nz = r_pos + r_neg

        if n_nz == 0:
            p_val = 1.0
        elif alt == "two-sided":
            p_val = float(min(1.0, 2 * stats.binom.cdf(min(r_pos, r_neg), n_nz, 0.5)))
        elif alt == "less":
            p_val = float(stats.binom.cdf(r_pos, n_nz, 0.5))
        else:
            p_val = float(stats.binom.sf(r_pos - 1, n_nz, 0.5))

        df_s = pd.DataFrame({
            "Obs": np.arange(1, len(datos) + 1),
            "X": datos,
            "Me0": me0,
            "Dif_X_Me0": np.round(diffs, 4),
            "Signo": signos,
        })
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("r+ (positivos)", r_pos)
        c2.metric("r- (negativos)", r_neg)
        c3.metric("n (sin empates)", n_nz)
        c4.metric(f"p-valor ({alt})", f"{p_val:.4f}")
        st.dataframe(df_s, width="stretch", hide_index=True, height=240)
        if p_val <= alfa:
            st.success(f"Conclusión (α = {alfa}): p = {p_val:.4f} ≤ {alfa} → Se rechaza H₀.")
        else:
            st.info(f"Conclusión (α = {alfa}): p = {p_val:.4f} > {alfa} → No se rechaza H₀.")

    elif tipo == "prueba_rachas":
        datos = np.asarray(p["datos"], dtype=float)
        me = float(np.median(datos))
        signos = ["+" if x > me else ("-" if x < me else "") for x in datos]
        nueva_racha = []
        signo_prev = None
        for sg in signos:
            if sg == "":
                nueva_racha.append(0)
            elif signo_prev is None or sg != signo_prev:
                nueva_racha.append(1)
                signo_prev = sg
            else:
                nueva_racha.append(0)

        n1 = signos.count("+")
        n2 = signos.count("-")
        n_eff = n1 + n2
        r_obs = int(sum(nueva_racha))

        if n1 == 0 or n2 == 0 or n_eff <= 1:
            st.warning("No hay suficientes signos positivos y negativos para calcular la prueba de rachas.")
            return

        mu_r = (2 * n1 * n2) / n_eff + 1
        var_r = (2 * n1 * n2 * (2 * n1 * n2 - n_eff)) / ((n_eff ** 2) * (n_eff - 1))
        sd_r = math.sqrt(var_r) if var_r > 0 else 0.0
        z_calc = (r_obs - mu_r) / sd_r if sd_r > 0 else 0.0
        p_val = float(2 * (1 - stats.norm.cdf(abs(z_calc))))

        df_r = pd.DataFrame({
            "Obs": np.arange(1, len(datos) + 1),
            "Valor": datos,
            "Signo_vs_Me": [sg if sg != "" else "Empate (0)" for sg in signos],
            "Nueva_Racha": nueva_racha,
        })
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mediana (Me)", f"{me:.4f}")
        c2.metric("n₁ (+) / n₂ (-)", f"{n1} / {n2}")
        c3.metric("Rachas (R)", r_obs)
        c4.metric("Estadístico Z", f"{z_calc:.4f}")
        c5.metric("p-valor (2 colas)", f"{p_val:.4f}")

        st.latex(
            rf"\mu_R = \frac{{2({n1})({n2})}}{{{n_eff}}} + 1 = {mu_r:.4f} \quad ; \quad "
            rf"\sigma_R = {sd_r:.4f} \quad ; \quad Z = \frac{{{r_obs} - {mu_r:.4f}}}{{{sd_r:.4f}}} = \mathbf{{{z_calc:.4f}}}"
        )
        st.dataframe(df_r, width="stretch", hide_index=True, height=240)
        z_crit = float(stats.norm.ppf(1 - alfa / 2))
        if abs(z_calc) > z_crit:
            patron = "tendencia o agrupación (muy pocas rachas)" if z_calc < 0 else "oscilación artificial (demasiadas rachas)"
            st.error(f"Conclusión (α = {alfa}): |Z| = {abs(z_calc):.4f} > {z_crit:.4f} → Se rechaza H₀: la secuencia NO es aleatoria ({patron}).")
        else:
            st.success(f"Conclusión (α = {alfa}): |Z| = {abs(z_calc):.4f} ≤ {z_crit:.4f} → No se rechaza H₀: no hay evidencia contra la aleatoriedad.")


def _vista_ejemplo():
    st.header("Banco de 30 Ejercicios Resueltos Paso a Paso + Taller Editable Estilo Excel")

    modo_ej = st.radio(
        "Seleccione el modo de trabajo:",
        [
            "📚 Banco de 30 Ejercicios Resueltos Paso a Paso (10 Temas × 3 Niveles)",
            "🧮 Taller Interactivo Estilo Excel (Edite sus propios datos paso a paso)",
            "📁 Casos de tus Excels (Paso a Paso)",
        ],
        horizontal=True,
        key="radio_modo_m3_ej",
    )

    if modo_ej.startswith("📚"):
        c1, c2, c3 = st.columns([1.4, 1, 1])
        tema_sel = c1.selectbox("Tema (10 bloques):", TEMAS_INFERENCIA_30, key="sel_tema_30_m3")
        area_sel = c2.selectbox("Enfoque:", ["Todos", "Bioestadística", "Ingeniería"], key="sel_area_30_m3")
        nivel_sel = c3.selectbox("Nivel:", ["Todos", "Básico", "Intermedio", "Avanzado"], key="sel_nivel_30_m3")

        candidatos = [
            e for e in BANCO_INFERENCIA_30
            if e["tema"] == tema_sel
            and (area_sel == "Todos" or e["area"] == area_sel)
            and (nivel_sel == "Todos" or e["nivel"] == nivel_sel)
        ]
        if not candidatos:
            candidatos = [e for e in BANCO_INFERENCIA_30 if e["tema"] == tema_sel]

        ej_elegido = st.selectbox(
            "Seleccione el ejercicio a resolver paso a paso:",
            candidatos,
            format_func=lambda e: f"Ejercicio #{e['id']} [{e['nivel']} — {e['area']}]: {e['enunciado'][:85]}...",
            key="sel_ej_especifico_30",
        )
        st.divider()
        _resolver_ejercicio_banco_paso_a_paso(ej_elegido)

    elif modo_ej.startswith("📁"):
        ej_excel = st.selectbox(
            "Seleccione un caso de sus Excels:",
            CASOS_EXCEL_M3,
            format_func=lambda e: f"#{e['id']} [{e['nivel']}]: {e['enunciado'][:80]}...",
            key="sel_caso_excel_m3",
        )
        st.divider()
        _resolver_ejercicio_banco_paso_a_paso(ej_excel)

    else:
        st.markdown("Edite las celdas tipo Excel o pegue datos de su ejercicio y observe el cálculo paso a paso:")
        caso_ed = st.selectbox(
            "Caso interactivo editable:",
            [
                "1. Una Muestra: IC y Prueba t / Z (con Shapiro-Wilk)",
                "2. Varianza de 1 Población: Prueba χ² e IC",
                "3. Dos Poblaciones: Comparación de Varianzas (Prueba F) y Medias (t-Welch)",
                "4. Homogeneidad de Varianzas (Levene / Brown-Forsythe paso a paso)",
                "5. Prueba de los Signos (Tabla editable)",
                "6. Prueba de Rachas / Aleatoriedad (Tabla editable)",
            ],
            key="sel_taller_editable_m3",
        )
        conf = st.selectbox("Nivel de confianza:", [0.90, 0.95, 0.99], index=1, key="conf_ed_m3")
        alfa = round(1.0 - conf, 4)

        if caso_ed.startswith("1."):
            df_ed = st.data_editor(pd.DataFrame({"Dato": [11.8, 12.4, 12.1, 11.9, 12.6, 12.3, 11.7, 12.5]}), num_rows="dynamic", key="ed_t1")
            mu0 = st.number_input("Valor hipotético μ₀:", value=11.5, key="mu0_t1")
            s = pd.to_numeric(df_ed["Dato"], errors="coerce").dropna()
            if len(s) >= 3:
                _resolver_ejercicio_banco_paso_a_paso({
                    "tipo": "1_media_t",
                    "enunciado": "Muestra editable ingresada por el usuario.",
                    "supuestos": "Verificación automática con Shapiro-Wilk y distribución t de Student.",
                    "params": {"datos": s.tolist(), "mu0": mu0, "alfa": alfa, "alt": "two-sided"},
                })
        elif caso_ed.startswith("2."):
            df_ed = st.data_editor(pd.DataFrame({"Dato": [500.2, 499.8, 500.4, 499.7, 500.1, 499.9, 500.3, 499.6]}), num_rows="dynamic", key="ed_t2")
            var0 = st.number_input("Varianza hipotética σ₀²:", value=0.04, format="%.4f", key="var0_t2")
            s = pd.to_numeric(df_ed["Dato"], errors="coerce").dropna()
            if len(s) >= 2:
                _resolver_ejercicio_banco_paso_a_paso({
                    "tipo": "1_var",
                    "enunciado": "Prueba χ² para varianza sobre muestra editable.",
                    "supuestos": "Requiere normalidad en los datos.",
                    "params": {"datos": s.tolist(), "var0": var0, "alfa": alfa, "alt": "two-sided"},
                })
        elif caso_ed.startswith("3."):
            df_ed = st.data_editor(pd.DataFrame({"Grupo_1": [10.4, 9.6, 10.5, 9.5, 10.3, 9.7], "Grupo_2": [10.1, 9.9, 10.0, 10.2, 9.8, 10.1]}), num_rows="dynamic", key="ed_t3")
            s1 = pd.to_numeric(df_ed["Grupo_1"], errors="coerce").dropna()
            s2 = pd.to_numeric(df_ed["Grupo_2"], errors="coerce").dropna()
            if len(s1) >= 2 and len(s2) >= 2:
                _resolver_ejercicio_banco_paso_a_paso({
                    "tipo": "2_var_f",
                    "enunciado": "Comparación de varianzas (Prueba F) sobre datos editables.",
                    "supuestos": "Evalúa cociente s₁²/s₂² e IC para σ₁²/σ₂².",
                    "params": {"g1": s1.tolist(), "g2": s2.tolist(), "n1_lbl": "Grupo_1", "n2_lbl": "Grupo_2", "alfa": alfa},
                })
                st.markdown("#### Comparación de Medias (t-pooled vs. t-Welch) sobre los mismos grupos:")
                st.dataframe(_tabla_hoja_welch_pooled(s1, s2, "Grupo_1", "Grupo_2", alfa=alfa), width="stretch", hide_index=True)
        elif caso_ed.startswith("4."):
            df_ed = st.data_editor(
                pd.DataFrame({
                    "G1": [12.0, 15.0, 14.0, 10.0, 13.0, 14.0],
                    "G2": [10.0, 22.0, 8.0, 25.0, 15.0, 29.0],
                    "G3": [14.0, 16.0, 15.0, 13.0, 15.0, 17.0],
                }),
                num_rows="dynamic",
                key="ed_t4",
            )
            grupos = {c: pd.to_numeric(df_ed[c], errors="coerce").dropna().tolist() for c in df_ed.columns}
            grupos = {k: v for k, v in grupos.items() if len(v) >= 2}
            if len(grupos) >= 2:
                _resolver_ejercicio_banco_paso_a_paso({
                    "tipo": "levene_k",
                    "enunciado": "Prueba de Levene / Brown-Forsythe paso a paso sobre datos editables.",
                    "supuestos": "Robusta frente a desviaciones de normalidad.",
                    "params": {"grupos": grupos, "alfa": alfa},
                })
        elif caso_ed.startswith("5."):
            df_ed = st.data_editor(
                pd.DataFrame({"Dato": [15, 25, 32, 20, 34, 30, 31, 16, 28, 22, 36, 23, 24]}),
                num_rows="dynamic",
                key="ed_t5_signos",
            )
            c1, c2 = st.columns(2)
            me0 = c1.number_input("Mediana hipotética Me₀:", value=20.0, key="me0_t5")
            alt = c2.selectbox(
                "Hipótesis alterna H₁:",
                ["two-sided", "less", "greater"],
                format_func=lambda a: {
                    "two-sided": "Bilateral (Me ≠ Me₀)",
                    "less": "Cola izquierda (Me < Me₀)",
                    "greater": "Cola derecha (Me > Me₀)",
                }[a],
                key="alt_t5",
            )
            s = pd.to_numeric(df_ed["Dato"], errors="coerce").dropna()
            if len(s) >= 2:
                _resolver_ejercicio_banco_paso_a_paso({
                    "tipo": "prueba_signos",
                    "enunciado": "Prueba de los Signos sobre tabla editable ingresada manualmente.",
                    "supuestos": "Distribución Binomial(n, 0.5) descartando empates (X = Me₀).",
                    "params": {"datos": s.tolist(), "me0": me0, "alfa": alfa, "alt": alt},
                })
        else:
            df_ed = st.data_editor(
                pd.DataFrame({"Valor": [18, 21, 24, 19, 15, 25, 28, 14, 12, 22, 26, 20]}),
                num_rows="dynamic",
                key="ed_t6_rachas",
            )
            s = pd.to_numeric(df_ed["Valor"], errors="coerce").dropna()
            if len(s) >= 4:
                _resolver_ejercicio_banco_paso_a_paso({
                    "tipo": "prueba_rachas",
                    "enunciado": "Prueba de Rachas (Wald-Wolfowitz) sobre secuencia editable en orden.",
                    "supuestos": "Evalúa aleatoriedad con corte en la mediana muestral (descartando empates).",
                    "params": {"datos": s.tolist(), "alfa": alfa},
                })


def _vista_practica(df: pd.DataFrame):
    renderizar_asistente_inferencial(df)


def mostrar_modulo_inferencia(df: pd.DataFrame, info_contexto: dict | None = None):
    st.title("Módulo 3: Inferencia Estadística, Intervalos de Confianza y Pruebas de Hipótesis")
    renderizar_flujo_pedagogico(
        "m3_inferencia",
        _vista_teoria,
        _vista_ejemplo,
        _vista_practica,
        df,
    )