import pandas as pd
import streamlit as st
from utils.cargador_datos import gestionar_carga_datos
from utils.componentes_ui import MODULOS_ANALISIS


def _sincronizar_modulo_desde_sidebar():
    st.session_state["selector_modulo_practica"] = st.session_state["selector_principal_combo"]

st.set_page_config(
    page_title="Suite Estadística Docente & Investigación",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("📊 Suite Estadística")
st.sidebar.caption("Plataforma Interactiva para Docencia e Investigación")

# 1. Panel de carga de datos universal + limpieza + escenario Con/Sin Outliers
resultado_carga = gestionar_carga_datos()
if isinstance(resultado_carga, tuple) and len(resultado_carga) == 2:
    df_activo, contexto_datos = resultado_carga
else:
    df_activo, contexto_datos = resultado_carga, {"escenario": "Con outliers"}

if not isinstance(contexto_datos, dict):
    contexto_datos = {"escenario": "Con outliers"}

if df_activo is not None and not isinstance(df_activo, pd.DataFrame):
    df_activo = None

st.sidebar.divider()
st.sidebar.header("2. Temario de Estadística")

modulo = st.sidebar.selectbox(
    "Seleccione el módulo a proyectar:",
    MODULOS_ANALISIS,
    key="selector_principal_combo",
    on_change=_sincronizar_modulo_desde_sidebar,
)

if contexto_datos.get("fuente") == "Tabla manual tipo Excel":
    if "tabla_manual_excel" not in st.session_state:
        st.session_state["tabla_manual_excel"] = pd.DataFrame({
            "Segmento": ["A", "A", "B", "B", "C", "C"],
            "Valor_1": [12.0, 15.0, 22.0, 25.0, 31.0, 34.0],
            "Valor_2": [100.0, 110.0, 140.0, 155.0, 190.0, 205.0],
            "Resultado_Bin": [0, 0, 1, 1, 1, 1],
        })
    st.subheader("✏️ Editor Manual Tipo Tabla / Excel")
    editada = st.data_editor(
        st.session_state["tabla_manual_excel"],
        num_rows="dynamic",
        width="stretch",
        key="editor_excel_global",
    )
    st.session_state["tabla_manual_excel"] = editada
    df_activo = editada

# Vista previa desplegable y acotada para evitar bloqueos con tablas grandes
if isinstance(df_activo, pd.DataFrame):
    with st.expander("📋 Vista previa de la tabla de datos activa", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total de registros (n)", int(df_activo.shape[0]))
        c2.metric("Total de variables", int(df_activo.shape[1]))
        c3.metric("Valores faltantes totales", int(df_activo.isna().sum().sum()))
        c4.metric("Escenario", contexto_datos.get("escenario", "Con outliers"))
        max_preview = st.slider(
            "Filas a mostrar en vista previa:",
            min_value=50,
            max_value=1000,
            value=200,
            step=50,
            key="slider_preview_filas",
        )
        st.dataframe(df_activo.head(max_preview), width="stretch", height=230)

# Enrutamiento hacia cada módulo temático
if modulo.startswith("1."):
    from modulos.m1_descriptiva import mostrar_modulo_descriptiva
    mostrar_modulo_descriptiva(df_activo)

elif modulo.startswith("2."):
    from modulos.m2_probabilidad import mostrar_modulo_probabilidad
    mostrar_modulo_probabilidad(df_activo)

elif modulo.startswith("3."):
    from modulos.m3_inferencia import mostrar_modulo_inferencia
    mostrar_modulo_inferencia(df_activo)

elif modulo.startswith("4."):
    from modulos.m4_chi_cuadrado import mostrar_modulo_chi_cuadrado
    mostrar_modulo_chi_cuadrado(df_activo)

elif modulo.startswith("5."):
    from modulos.m5_anova import mostrar_modulo_anova
    mostrar_modulo_anova(df_activo)

elif modulo.startswith("6."):
    from modulos.m6_regresion_lineal import mostrar_modulo_regresion_lineal
    mostrar_modulo_regresion_lineal(df_activo)

elif modulo.startswith("7."):
    from modulos.m7_regresion_logistica import mostrar_modulo_regresion_logistica
    mostrar_modulo_regresion_logistica(df_activo)

elif modulo.startswith("8."):
    from modulos.m8_presentacion_airbnb import mostrar_modulo_presentacion_airbnb
    mostrar_modulo_presentacion_airbnb(df_activo, contexto_datos)
