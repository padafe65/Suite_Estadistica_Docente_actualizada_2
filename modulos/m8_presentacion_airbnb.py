import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats
from utils.preparacion_datos import filtrar_outliers_iqr, tabla_comparativa_con_sin_outliers
from utils.componentes_ui import registrar_resultado_analisis, renderizar_boton_paso_a_paso

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATOS_EJEMPLO = os.path.join(RUTA_BASE, "datos_ejemplo")
RUTA_DATA = os.path.join(RUTA_BASE, "data")


@st.cache_data(show_spinner="Cargando los datos de Airbnb...", max_entries=2)
def _leer_archivo_airbnb_cacheado(ruta: str, mtime_ns: int, tamano: int) -> pd.DataFrame:
    """Reutiliza el archivo cargado mientras su ruta, fecha o tamaño no cambien."""
    if ruta.lower().endswith(".xlsx"):
        return pd.read_excel(ruta)
    return pd.read_csv(ruta)


def _cargar_airbnb_dedicado(df_activo: pd.DataFrame | None) -> tuple[pd.DataFrame | None, str]:
    """Busca archivos de Airbnb en data/ o datos_ejemplo/, o usa el DataFrame activo."""
    candidatos = ["listings_m.xlsx", "listings.csv"]
    for carpeta, etiqueta in [(RUTA_DATA, "data"), (RUTA_DATOS_EJEMPLO, "datos_ejemplo")]:
        for nombre in candidatos:
            ruta = os.path.join(carpeta, nombre)
            if os.path.exists(ruta):
                stat = os.stat(ruta)
                return (
                    _leer_archivo_airbnb_cacheado(ruta, stat.st_mtime_ns, stat.st_size),
                    f"{etiqueta}/{nombre}",
                )
    if isinstance(df_activo, pd.DataFrame) and not df_activo.empty:
        return df_activo.copy(), "Conjunto de datos activo en sesión"
    return None, "Sin datos"


def mostrar_modulo_presentacion_airbnb(df_activo: pd.DataFrame | None, contexto_datos: dict | None = None):
    st.title("🎤 Módulo 8: Presentación Ejecutiva a Airbnb & Preparación del Video")
    st.caption(
        "Caso y presentación ejecutiva para Airbnb: rigor técnico, comparativa Con vs. Sin Outliers, "
        "solución paso a paso, mejoras de proceso y de análisis, y próximos pasos."
    )

    df_air, origen_air = _cargar_airbnb_dedicado(df_activo)
    if df_air is None or df_air.empty:
        st.warning(
            "Coloque `listings_m.xlsx` o `listings.csv` en `datos_ejemplo/` o `data/`, "
            "o cargue un conjunto de datos desde la barra lateral."
        )
        return

    st.info(
        f"**Dataset analizado para el caso Airbnb:** `{origen_air}` — "
        f"**{df_air.shape[0]:,} registros** × **{df_air.shape[1]} variables**."
    )

    cols_num = df_air.select_dtypes(include=[np.number]).columns.tolist()
    cols_cat = df_air.select_dtypes(exclude=[np.number]).columns.tolist()

    idx_num_def = cols_num.index("price") if "price" in cols_num else 0
    idx_cat_def = cols_cat.index("room_type") if "room_type" in cols_cat else 0

    pestana_pitch, pestana_outliers_test, pestana_video = st.tabs([
        "1. Pitch Ejecutivo (Fortalezas, Mejoras y Próximos Pasos)",
        "2. Caso Airbnb: Con vs. Sin Outliers + Prueba de Hipótesis",
        "3. Guion y Estructura del Video",
    ])

    with pestana_pitch:
        st.subheader("Qué Salió Bien en el Proyecto")
        st.markdown(
            "- **Arquitectura modular y mantenible:** separación clara entre carga/preparación de datos, "
            "componentes de interfaz/exportación y módulos estadísticos (`m1` a `m7`) más la vista ejecutiva.\n"
            "- **Flujo multi-formato y edición manual:** soporte para `.xlsx`, `.csv` y `.json`, carpeta abierta `data/`, "
            "archivos de ejemplo y tabla manual editable tipo Excel para validar cambios al instante.\n"
            "- **Criterio estadístico frente a asimetría y extremos:** contraste explícito entre media/desviación estándar "
            "y mediana/IQR, además de pruebas no paramétricas y Q-Q plots cuando no se cumple normalidad."
        )

        c_proc, c_ana = st.columns(2)
        with c_proc:
            st.subheader("Qué Mejorar a Nivel de Proceso")
            st.markdown(
                "- **Validación automática de esquemas:** estandarizar formatos numéricos (moneda, separadores, nulos) "
                "y nombres de columnas al recibir archivos externos.\n"
                "- **Cobertura de pruebas automatizadas:** ampliar las pruebas en `tests/` para escenarios límite "
                "(muestras pequeñas, nulos, archivos vacíos) y mantener limpio el repositorio.\n"
                "- **Trazabilidad de versiones:** documentar supuestos, filtros aplicados y parámetros de cada corrida."
            )
        with c_ana:
            st.subheader("Qué Mejorar a Nivel de Análisis")
            st.markdown(
                "- **Segmentación por contexto de mercado:** analizar tarifas y reseñas controlando por tipo de alojamiento "
                "(`room_type`), capacidad (`accommodates`) y zona (`neighbourhood_cleansed`).\n"
                "- **Profundidad en modelos y post-hoc:** complementar comparaciones múltiples y combinar regresión lineal "
                "y logística con validación cruzada y métricas por clase.\n"
                "- **Diagnóstico fino de valores atípicos:** distinguir propiedades de alto valor genuinas de anomalías o "
                "errores de registro antes de tomar decisiones de precio."
            )

        st.subheader("Direcciones para una Próxima Interacción con Airbnb")
        st.markdown(
            "1. **Alineación con métricas clave:** validar junto al equipo de Airbnb qué indicadores priorizar "
            "(competitividad de tarifa, tasa de ocupación, calidad de reseñas o retención de anfitriones).\n"
            "2. **Piloto focalizado:** aplicar el flujo analítico a un segmento o zona específica para medir impacto práctico.\n"
            "3. **Monitoreo recurrente:** establecer revisiones periódicas con alertas de dispersión y valores atípicos."
        )

    with pestana_outliers_test:
        if not cols_num:
            st.warning("El dataset no contiene columnas numéricas para evaluar outliers.")
            return

        c_v1, c_v2, c_v3 = st.columns(3)
        col_num_sel = c_v1.selectbox("Variable numérica principal:", cols_num, index=idx_num_def, key="air_col_num")
        mult_sel = c_v2.slider("Multiplicador IQR:", 1.0, 3.0, 1.5, 0.5, key="air_mult_iqr")
        alfa_sel = c_v3.selectbox("Nivel de significancia (α):", [0.10, 0.05, 0.01], index=1, key="air_alfa")

        df_sin_out, df_solo_out, res_out = filtrar_outliers_iqr(df_air, [col_num_sel], multiplicador=mult_sel)
        df_comp = tabla_comparativa_con_sin_outliers(df_air, df_sin_out, [col_num_sel])

        m1, m2, m3 = st.columns(3)
        m1.metric("Registros Con Outliers", f"{len(df_air):,}")
        m2.metric("Registros Sin Outliers", f"{len(df_sin_out):,}")
        m3.metric("Atípicos detectados", f"{len(df_solo_out):,} ({res_out.get('pct_excluidos', 0)}%)")

        if not df_comp.empty:
            st.dataframe(df_comp, width="stretch", hide_index=True)

        g1, g2 = st.columns(2)
        with g1:
            fig_b, ax_b = plt.subplots(figsize=(6.0, 3.8))
            s_con = pd.to_numeric(df_air[col_num_sel], errors="coerce").dropna()
            s_sin = pd.to_numeric(df_sin_out[col_num_sel], errors="coerce").dropna()
            ax_b.boxplot([s_con, s_sin], tick_labels=["Con Outliers", "Sin Outliers"], patch_artist=True, showmeans=True)
            ax_b.set_title(f"Distribución de {col_num_sel}: Con vs. Sin Outliers")
            ax_b.set_ylabel(col_num_sel)
            plt.tight_layout()
            st.pyplot(fig_b)

        with g2:
            fig_qq, ax_qq = plt.subplots(figsize=(6.0, 3.8))
            muestra_qq = s_sin.iloc[:2000] if len(s_sin) > 2000 else s_sin
            stats.probplot(muestra_qq, dist="norm", plot=ax_qq)
            ax_qq.set_title(f"Q-Q Plot ({col_num_sel} sin outliers, n={len(muestra_qq)})")
            plt.tight_layout()
            st.pyplot(fig_qq)

        if cols_cat:
            var_grupo = st.selectbox("Variable categórica para comparar 2 grupos:", cols_cat, index=idx_cat_def, key="air_var_grp")
            cats = df_air[var_grupo].dropna().value_counts().head(2).index.tolist()
            if len(cats) == 2:
                gA, gB = cats[0], cats[1]
                a_con = pd.to_numeric(df_air[df_air[var_grupo] == gA][col_num_sel], errors="coerce").dropna()
                b_con = pd.to_numeric(df_air[df_air[var_grupo] == gB][col_num_sel], errors="coerce").dropna()
                a_sin = pd.to_numeric(df_sin_out[df_sin_out[var_grupo] == gA][col_num_sel], errors="coerce").dropna()
                b_sin = pd.to_numeric(df_sin_out[df_sin_out[var_grupo] == gB][col_num_sel], errors="coerce").dropna()

                if len(a_con) >= 2 and len(b_con) >= 2 and len(a_sin) >= 2 and len(b_sin) >= 2:
                    t_con, p_t_con = stats.ttest_ind(a_con, b_con, equal_var=False)
                    u_sin, p_u_sin = stats.mannwhitneyu(a_sin, b_sin, alternative="two-sided")

                    registrar_resultado_analisis(
                        "m8_airbnb",
                        f"Comparativa Airbnb ({col_num_sel}) entre {gA} y {gB}",
                        {
                            "Grupos": f"{gA} vs. {gB}",
                            "t-Welch (Con outliers)": f"t={t_con:.4f}, p={p_t_con:.6g}",
                            "U Mann-Whitney (Sin outliers)": f"U={u_sin:.1f}, p={p_u_sin:.6g}",
                            "Alfa": alfa_sel,
                        },
                        "Se contrastan ambos escenarios para verificar cómo influyen los valores extremos en la inferencia.",
                    )

                    renderizar_boton_paso_a_paso(
                        titulo_paso=f"Prueba {gA} vs. {gB} en {col_num_sel} (Con y Sin Outliers)",
                        hipotesis_o_modelo=f"$H_0$: No hay diferencia entre **{gA}** y **{gB}** en **{col_num_sel}** vs. $H_1$: Sí existe diferencia ($\\alpha = {alfa_sel}$).",
                        formula_latex=r"t_{\text{Welch}} = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}} \quad ; \quad U = \min(U_1, U_2)",
                        sustitucion_markdown=(
                            f"- **Con outliers (t-Welch):** $t = \\mathbf{{{t_con:.4f}}}$, $p = \\mathbf{{{p_t_con:.6g}}}$. "
                            f"Medianas: {gA} = {a_con.median():.2f} vs. {gB} = {b_con.median():.2f}.\n"
                            f"- **Sin outliers (Mann-Whitney):** $U = \\mathbf{{{u_sin:.1f}}}$, $p = \\mathbf{{{p_u_sin:.6g}}}$. "
                            f"Medianas: {gA} = {a_sin.median():.2f} vs. {gB} = {b_sin.median():.2f}."
                        ),
                        conclusion_texto=(
                            "Ambos contrastes evidencian diferencias significativas entre los segmentos comparados; "
                            "reportar mediana e IQR evita que los extremos sesguen la lectura."
                            if (p_t_con <= alfa_sel and p_u_sin <= alfa_sel)
                            else "Revise el efecto de los valores atípicos y el tamaño muestral de cada grupo antes de concluir."
                        ),
                        key_boton="paso_airbnb_hipotesis",
                        expanded_default=True,
                    )

    with pestana_video:
        st.subheader("Guion Sugerido para Tu Video de Presentación (3 a 5 Minutos)")
        guion = pd.DataFrame([
            {"Bloque": "1. Apertura y propuesta de valor", "Tiempo aprox.": "45 seg", "Qué mostrar en pantalla": "Tu rol como científico de datos, el selector de módulos y la carga multi-formato (.xlsx, .csv, .json) o manual tipo tabla."},
            {"Bloque": "2. Calidad de datos y outliers", "Tiempo aprox.": "60 seg", "Qué mostrar en pantalla": "Auditoría de duplicados/vacíos y comparativa Con vs. Sin Outliers (media vs. mediana e IQR)."},
            {"Bloque": "3. Pruebas y solución paso a paso", "Tiempo aprox.": "75 seg", "Qué mostrar en pantalla": "Contraste de hipótesis/inferencia, gráficos/Q-Q plots y el desplegable de solución paso a paso con fórmulas."},
            {"Bloque": "4. Aciertos, mejoras y próximos pasos", "Tiempo aprox.": "60 seg", "Qué mostrar en pantalla": "Qué salió bien, mejoras de proceso y de análisis, y propuesta para la próxima iteración con Airbnb."},
        ])
        st.dataframe(guion, width="stretch", hide_index=True)
