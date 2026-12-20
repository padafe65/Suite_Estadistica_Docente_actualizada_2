import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from utils.componentes_ui import (
    registrar_resultado_analisis,
    renderizar_boton_paso_a_paso,
    renderizar_flujo_pedagogico,
)


def _vista_teoria():
    st.header("Fundamento Teórico: Tablas de Contingencia y Prueba Ji-Cuadrado (χ²)")
    st.markdown(
        "Cuando ambas variables son **categóricas (cualitativas)**, analizamos su relación construyendo una "
        "**tabla de contingencia** de $r$ filas por $c$ columnas y contrastando si son independientes o están asociadas."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Frecuencias Esperadas y Estadístico χ²")
        st.markdown(r"""
        * **Hipótesis del contraste:**
          * $H_0$: Las dos variables categóricas son **independientes** (no hay asociación).
          * $H_1$: Existe **asociación o dependencia** entre las dos variables.
        * **Frecuencia Esperada bajo $H_0$ ($E_{ij}$):**
          $$E_{ij} = \frac{(\text{Total Fila } i) \times (\text{Total Columna } j)}{N}$$
        * **Estadístico Ji-Cuadrado de Pearson ($\chi^2$):**
          $$\chi^2 = \sum_{i=1}^{r} \sum_{j=1}^{c} \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$
        * **Grados de libertad ($gl$):**
          $$gl = (r - 1)(c - 1)$$
        """)

    with c2:
        st.subheader("2. Intensidad de Asociación y Condiciones de Validez")
        st.markdown(r"""
        * **V de Cramér (Tamaño del efecto — fuerza de asociación):**
          El valor $\chi^2$ crece con el tamaño de muestra $N$. Para medir la fuerza real de relación entre $0$ y $1$ se usa:
          $$V = \sqrt{\frac{\chi^2}{N \cdot \min(r - 1,\; c - 1)}}$$
          * $V < 0.10$: Asociación despreciable.
          * $0.10 \le V < 0.30$: Asociación débil a moderada.
          * $V \ge 0.30$: Asociación fuerte.
        * **Condición de Cochran y Prueba Exacta de Fisher:**
          * Para que $\chi^2$ sea válida, al menos el **$80\%$ de las celdas** deben tener $E_{ij} \ge 5$ y ninguna celda debe tener $E_{ij} < 1$.
          * En tablas **$2 \times 2$** con muestras pequeñas ($E_{ij} < 5$), se aplica la **Prueba Exacta de Fisher**.
        """)


def _vista_ejemplo():
    st.header("Ejemplos Resueltos Paso a Paso (3 Niveles)")

    nivel = st.radio(
        "Seleccione el nivel del ejemplo:",
        [
            "Nivel 1 (Básico): Tabla 2×2 — Método de Estudio vs. Aprobación",
            "Nivel 2 (Intermedio): Tabla 3×2 — Estrato vs. Modalidad de Curso",
            "Nivel 3 (Avanzado): Tabla 2×2 con Muestra Pequeña (Exacta de Fisher)"
        ],
        horizontal=True
    )

    if nivel.startswith("Nivel 1"):
        st.subheader("Nivel 1: Tabla 2×2 — Taller de Nivelación vs. Aprobación (N = 100)")
        c1, c2 = st.columns([1.1, 1])
        with c1:
            obs = np.array([[42, 8], [28, 22]])
            df_obs = pd.DataFrame(obs, index=["Asistió al Taller", "No Asistió"], columns=["Aprobó", "Reprobó"])
            st.markdown("**Tabla de Frecuencias Observadas ($O_{ij}$):**")
            st.dataframe(df_obs, use_container_width=True)
            st.markdown(r"""
            1. **Totales:** Filas = $50$ y $50$; Columnas = $70$ (Aprobó) y $30$ (Reprobó); $N = 100$.
            2. **Frecuencias Esperadas ($E_{ij} = \frac{\text{Fila} \times \text{Columna}}{100}$):**
               * $E_{11} = \frac{50 \times 70}{100} = 35$, $\quad E_{12} = \frac{50 \times 30}{100} = 15$
               * $E_{21} = \frac{50 \times 70}{100} = 35$, $\quad E_{22} = \frac{50 \times 30}{100} = 15$
            3. **Cálculo de $\chi^2$ ($gl = (2-1)(2-1) = 1$):**
               $$\chi^2 = \frac{(42-35)^2}{35} + \frac{(8-15)^2}{15} + \frac{(28-35)^2}{35} + \frac{(22-15)^2}{15} = 1.40 + 3.27 + 1.40 + 3.27 = \mathbf{9.333}$$
            4. **Decisión y V de Cramér:** Como $9.333 > 3.841$ ($p = 0.0022 < 0.05$), **se rechaza $H_0$**.
               $$V = \sqrt{\frac{9.333}{100 \times 1}} = \mathbf{0.3055} \quad (\text{Asociación moderada-fuerte}).$$
            """)
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            df_obs.plot(kind='bar', ax=ax, color=['#2ca02c', '#e45756'], edgecolor='black')
            ax.set_title("Frecuencias Observadas por Grupo")
            ax.set_ylabel("Estudiantes")
            plt.xticks(rotation=0)
            st.pyplot(fig)

    elif nivel.startswith("Nivel 2"):
        st.subheader("Nivel 2: Tabla 3×2 — Jornada Académica vs. Preferencia de Evaluación (N = 150)")
        st.markdown(r"""
        **Enunciado:** Se encuestó a $150$ estudiantes de tres jornadas ($50$ Mañana, $50$ Tarde, $50$ Noche) sobre su preferencia entre examen **Escrito** ($90$ en total) o **Proyecto** ($60$ en total):
        * Observados: Mañana $(38, 12)$, Tarde $(30, 20)$, Noche $(22, 28)$.
        * Esperados en cada fila de $50$: $E_{\text{Escrito}} = \frac{50 \times 90}{150} = \mathbf{30}$, $\; E_{\text{Proyecto}} = \frac{50 \times 60}{150} = \mathbf{20}$.
        * **Cálculo de $\chi^2$ ($gl = (3-1)(2-1) = 2$):**
          $$\chi^2 = \frac{(38-30)^2}{30} + \frac{(12-20)^2}{20} + 0 + 0 + \frac{(22-30)^2}{30} + \frac{(28-20)^2}{20} = 2.133 + 3.20 + 2.133 + 3.20 = \mathbf{10.667}$$
        * Como $10.667 > 5.991$ ($p = 0.0048 < 0.05$), existe asociación significativa ($V = \sqrt{\frac{10.667}{150 \times 1}} = \mathbf{0.2667}$).
        """)

    else:
        st.subheader("Nivel 3: Tabla 2×2 con Frecuencias Esperadas Bajas — Prueba Exacta de Fisher (N = 16)")
        st.markdown(r"""
        **Enunciado:** En un ensayo piloto con $N = 16$ pacientes, $8$ recibieron el **Tratamiento Nuevo** ($7$ mejoraron, $1$ no) y $8$ recibieron **Placebo** ($2$ mejoraron, $6$ no).
        * Algunas celdas esperadas son $E_{ij} = \frac{8 \times 7}{16} = \mathbf{3.5 < 5}$, por lo que no se cumple el criterio de Cochran para $\chi^2$.
        * Aplicando la **Prueba Exacta de Fisher** (basada en la distribución hipergeométrica):
          $$p = \frac{\binom{8}{7}\binom{8}{2}}{\binom{16}{9}} = \mathbf{0.0406} < 0.05 \implies \textbf{Diferencia significativa incluso con muestra pequeña.}$$
        """)


def _vista_practica(df: pd.DataFrame):
    cols_cat = df.select_dtypes(exclude=[np.number]).columns.tolist()
    # También incluir columnas numéricas con pocos valores únicos (ej. 0/1)
    cols_discretas_cat = [c for c in df.select_dtypes(include=[np.number]).columns if df[c].nunique() <= 8]
    candidatas = cols_cat + [c for c in cols_discretas_cat if c not in cols_cat]

    if len(candidatas) < 2:
        st.warning("Se requieren al menos dos variables categóricas (o discretas con pocos niveles) en la tabla activa.")
        return

    c1, c2, c3 = st.columns(3)
    var_filas = c1.selectbox("Variable en Filas:", candidatas, index=0, key="chi_f")
    var_cols = c2.selectbox("Variable en Columnas:", [c for c in candidatas if c != var_filas], index=0, key="chi_c")
    alfa = c3.selectbox("Nivel de significancia (α):", [0.10, 0.05, 0.01], index=1, key="chi_a")

    tabla_obs = pd.crosstab(df[var_filas], df[var_cols])
    chi2_stat, p_val, gl, esperados = stats.chi2_contingency(tabla_obs)
    n_total = int(tabla_obs.values.sum())
    min_dim = min(tabla_obs.shape[0] - 1, tabla_obs.shape[1] - 1)
    v_cramer = math.sqrt(chi2_stat / (n_total * min_dim)) if (n_total > 0 and min_dim > 0) else 0.0
    decision = "Se rechaza H0; hay evidencia de asociación." if p_val <= alfa else "No se rechaza H0; evidencia insuficiente de asociación."
    registrar_resultado_analisis(
        "m4_chi2",
        "Prueba de independencia Ji-cuadrado",
        {
            "Variables": f"{var_filas} × {var_cols}",
            "N": n_total,
            "Chi-cuadrado": f"{chi2_stat:.4f}",
            "Grados de libertad": gl,
            "P-valor": f"{p_val:.6g}",
            "V de Cramér": f"{v_cramer:.4f}",
            "Frecuencia esperada mínima": f"{np.min(esperados):.3g}",
            "Alfa": alfa
        },
        decision
    )
    porcentaje_bajos = float(np.mean(esperados < 5) * 100)
    if np.min(esperados) < 1 or porcentaje_bajos > 20:
        st.warning(
            f"La aproximación Ji-cuadrado puede ser inadecuada: {porcentaje_bajos:.1f}% "
            f"de las celdas tienen frecuencia esperada menor que 5 y el mínimo es "
            f"{np.min(esperados):.2f}. Para tablas 2×2 considere la prueba exacta de Fisher; "
            "para tablas mayores evalúe combinar categorías con criterio sustantivo o un método exacto."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estadístico χ²", f"{chi2_stat:.4f}")
    m2.metric("Grados de libertad (gl)", gl)
    m3.metric("P-valor", f"{p_val:.4g}")
    m4.metric("V de Cramér (Fuerza)", f"{v_cramer:.4f}")

    if p_val <= alfa:
        st.success(f"✅ **Decisión (α = {alfa}):** Se **rechaza $H_0$** ($p = {p_val:.4g} \\le {alfa}$). Existe asociación estadísticamente significativa entre **{var_filas}** y **{var_cols}** ($V = {v_cramer:.3f}$).")
    else:
        st.info(f"ℹ️ **Decisión (α = {alfa}):** No se rechaza $H_0$ ($p = {p_val:.4g} > {alfa}$). No hay evidencia suficiente de asociación.")

    if tabla_obs.shape == (2, 2):
        _, p_fisher = stats.fisher_exact(tabla_obs.values)
        st.caption(f"Tabla 2×2 detectada — P-valor de la Prueba Exacta de Fisher: **{p_fisher:.4g}**")
        registrar_resultado_analisis(
            "m4_chi2",
            "Asociación en tabla 2×2",
            {
                "Variables": f"{var_filas} × {var_cols}",
                "Chi-cuadrado": f"{chi2_stat:.4f}",
                "P-valor Chi-cuadrado": f"{p_val:.6g}",
                "P-valor Fisher": f"{p_fisher:.6g}",
                "V de Cramér": f"{v_cramer:.4f}",
                "Frecuencia esperada mínima": f"{np.min(esperados):.3g}",
                "Alfa": alfa
            },
            decision + (
                " Fisher se incluye como alternativa exacta para muestras pequeñas."
                if np.min(esperados) < 5
                else " Revise las frecuencias esperadas para seleccionar la inferencia adecuada."
            )
        )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Frecuencias Observadas ($O_{ij}$):**")
        st.dataframe(tabla_obs, use_container_width=True)
        st.markdown("**Frecuencias Esperadas bajo Independencia ($E_{ij}$):**")
        df_esp = pd.DataFrame(np.round(esperados, 2), index=tabla_obs.index, columns=tabla_obs.columns)
        st.dataframe(df_esp, use_container_width=True)

    with t2:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        tabla_pct = pd.crosstab(df[var_filas], df[var_cols], normalize='index') * 100
        tabla_pct.plot(kind='bar', stacked=True, ax=ax, colormap='Set2', edgecolor='black')
        ax.set_title(f"Distribución Porcentual por Fila: {var_filas} vs. {var_cols}")
        ax.set_ylabel("Porcentaje (%)")
        plt.xticks(rotation=25)
        ax.legend(title=var_cols, bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        st.pyplot(fig)




def _bloque_bondad_ajuste(df: pd.DataFrame, candidatas: list):
    c1, c2, c3 = st.columns(3)
    var_cat = c1.selectbox("Variable categórica:", candidatas, key="chi_ba_var")
    tipo_esp = c2.selectbox(
        "Distribución esperada:",
        ["Uniforme (proporciones iguales)", "Pesos / proporciones manuales"],
        key="chi_ba_tipo",
    )
    alfa_ba = c3.selectbox("Nivel de significancia (α):", [0.10, 0.05, 0.01], index=1, key="chi_ba_alfa")

    conteos = df[var_cat].dropna().value_counts()
    if conteos.empty:
        st.warning("La variable seleccionada no tiene datos válidos.")
        return

    obs_a = conteos.to_numpy(dtype=float)
    labs = conteos.index.astype(str).tolist()
    n_b = float(obs_a.sum())

    if tipo_esp.startswith("Uniforme"):
        props = np.full(len(obs_a), 1.0 / len(obs_a))
    else:
        txt = st.text_input(
            f"Ingrese {len(obs_a)} pesos separados por coma:",
            value=", ".join(["1"] * len(obs_a)),
            key="chi_ba_pesos",
        )
        try:
            pesos = [float(x.strip()) for x in txt.split(",") if x.strip()]
            if len(pesos) != len(obs_a) or sum(pesos) <= 0:
                st.warning("Ingrese exactamente un peso positivo por categoría.")
                return
            props = np.array(pesos, dtype=float) / sum(pesos)
        except ValueError:
            st.warning("Ingrese números válidos separados por coma.")
            return

    esp_a = n_b * props
    chi2_b, p_b = stats.chisquare(f_obs=obs_a, f_exp=esp_a)
    gl_b = len(obs_a) - 1
    dec_b = (
        "Se rechaza H0; la distribución difiere de la esperada."
        if p_b <= alfa_ba
        else "No se rechaza H0; es compatible con la esperada."
    )

    registrar_resultado_analisis(
        "m4_chi2",
        f"Bondad de ajuste Ji-cuadrado: {var_cat}",
        {"N": int(n_b), "Chi-cuadrado": f"{chi2_b:.4f}", "gl": gl_b, "P-valor": f"{p_b:.6g}", "Alfa": alfa_ba},
        dec_b,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Estadístico χ²", f"{chi2_b:.4f}")
    m2.metric("Grados de libertad (gl)", gl_b)
    m3.metric("P-valor", f"{p_b:.4g}")

    df_ba = pd.DataFrame({
        "Categoría": labs,
        "Observado (O)": obs_a.astype(int),
        "Esperado (E)": np.round(esp_a, 2),
        "Aporte (O-E)²/E": np.round(((obs_a - esp_a) ** 2) / np.where(esp_a > 0, esp_a, 1.0), 4),
    })
    st.dataframe(df_ba, width="stretch", hide_index=True)

    renderizar_boton_paso_a_paso(
        titulo_paso=f"Bondad de Ajuste ({var_cat})",
        hipotesis_o_modelo=f"$H_0$: **{var_cat}** sigue la distribución esperada vs. $H_1$: Difiere ($\\alpha = {alfa_ba}$).",
        formula_latex=r"\\chi^2 = \\sum_{i=1}^{k} \\frac{(O_i - E_i)^2}{E_i}, \\quad E_i = N \\cdot p_i, \\quad gl = k - 1",
        sustitucion_markdown=f"- Total $N = {int(n_b)}$, $gl = {gl_b}$, $\\chi^2_{{\\text{{calc}}}} = \\mathbf{{{chi2_b:.4f}}}$, valor $p = \\mathbf{{{p_b:.6g}}}$.",
        conclusion_texto=dec_b,
        key_boton="paso_ba_practica",
    )


def mostrar_modulo_chi_cuadrado(df: pd.DataFrame):
    st.title("🧩 Módulo 4: Tablas de Contingencia y Prueba Ji-Cuadrado (χ²)")
    renderizar_flujo_pedagogico(
        clave_modulo="m4_chi2",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Organizar datos en tablas de contingencia.",
            "Aplicar la prueba Ji-cuadrado de independencia o bondad de ajuste.",
            "Comprobar el tamaño esperado de las frecuencias.",
            "Interpretar asociaciones entre variables categóricas."
        ],
        errores_comunes=[
            "Comparar porcentajes sin considerar el tamaño muestral.",
            "Usar porcentajes y frecuencias mixtos dentro de la misma tabla.",
            "Ignorar frecuencias esperadas demasiado pequeñas.",
            "Interpretar asociación estadística como causalidad."
        ]
    )