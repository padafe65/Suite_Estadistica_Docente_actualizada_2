import numpy as np
import pandas as pd
import streamlit as st


def limpiar_base_datos(
    df: pd.DataFrame,
    eliminar_duplicados: bool = True,
    eliminar_filas_vacias: bool = False,
    columnas_clave_nulos: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Aplica limpieza inicial controlada y devuelve (df_limpio, reporte_limpieza)."""
    filas_iniciales = int(df.shape[0])
    cols_iniciales = int(df.shape[1])

    df_out = df.copy()
    duplicados_eliminados = 0
    filas_vacias_eliminadas = 0

    if eliminar_duplicados:
        antes = len(df_out)
        df_out = df_out.drop_duplicates().reset_index(drop=True)
        duplicados_eliminados = int(antes - len(df_out))

    if eliminar_filas_vacias:
        antes = len(df_out)
        subset_cols = columnas_clave_nulos if columnas_clave_nulos else None
        df_out = df_out.dropna(subset=subset_cols).reset_index(drop=True)
        filas_vacias_eliminadas = int(antes - len(df_out))

    reporte = {
        "filas_iniciales": filas_iniciales,
        "columnas_iniciales": cols_iniciales,
        "filas_finales": int(len(df_out)),
        "columnas_finales": int(df_out.shape[1]),
        "duplicados_eliminados": duplicados_eliminados,
        "filas_vacias_eliminadas": filas_vacias_eliminadas,
        "nulos_restantes": int(df_out.isna().sum().sum()),
    }
    return df_out, reporte


def filtrar_outliers_iqr(
    df: pd.DataFrame,
    columnas: list[str],
    multiplicador: float = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Identifica outliers por regla IQR en las columnas seleccionadas."""
    if df.empty or not columnas:
        return df.copy(), df.iloc[0:0].copy(), {}

    mascara_valida = pd.Series(True, index=df.index)
    limites_por_col = {}

    for col in columnas:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lim_inf = q1 - multiplicador * iqr
        lim_sup = q3 + multiplicador * iqr

        fuera_rango = (s < lim_inf) | (s > lim_sup)
        mascara_valida = mascara_valida & (~fuera_rango.fillna(False))

        limites_por_col[col] = {
            "Q1": round(q1, 4),
            "Q3": round(q3, 4),
            "IQR": round(iqr, 4),
            "Lim_Inf": round(lim_inf, 4),
            "Lim_Sup": round(lim_sup, 4),
            "Outliers_en_col": int(fuera_rango.sum()),
        }

    df_sin = df.loc[mascara_valida].reset_index(drop=True)
    df_out = df.loc[~mascara_valida].reset_index(drop=True)

    resumen = {
        "total_inicial": int(len(df)),
        "total_sin_outliers": int(len(df_sin)),
        "total_outliers_excluidos": int(len(df_out)),
        "pct_excluidos": round((len(df_out) / len(df) * 100) if len(df) > 0 else 0.0, 2),
        "multiplicador_iqr": multiplicador,
        "limites": limites_por_col,
    }
    return df_sin, df_out, resumen


def tabla_comparativa_con_sin_outliers(
    df_con: pd.DataFrame,
    df_sin: pd.DataFrame,
    columnas_num: list[str],
) -> pd.DataFrame:
    """Genera tabla comparativa de media, mediana, desv. estándar e IQR entre ambos escenarios."""
    filas = []
    for col in columnas_num:
        s_con = pd.to_numeric(df_con[col], errors="coerce").dropna()
        s_sin = pd.to_numeric(df_sin[col], errors="coerce").dropna()
        if s_con.empty or s_sin.empty:
            continue
        iqr_con = float(s_con.quantile(0.75) - s_con.quantile(0.25))
        iqr_sin = float(s_sin.quantile(0.75) - s_sin.quantile(0.25))
        filas.append({
            "Variable": col,
            "Media (Con Outliers)": round(float(s_con.mean()), 2),
            "Media (Sin Outliers)": round(float(s_sin.mean()), 2),
            "Mediana (Con Outliers)": round(float(s_con.median()), 2),
            "Mediana (Sin Outliers)": round(float(s_sin.median()), 2),
            "Desv. Est. (Con)": round(float(s_con.std(ddof=1)), 2),
            "Desv. Est. (Sin)": round(float(s_sin.std(ddof=1)), 2),
            "IQR (Con)": round(iqr_con, 2),
            "IQR (Sin)": round(iqr_sin, 2),
        })
    return pd.DataFrame(filas)


def renderizar_panel_calidad_y_outliers(
    df_limpio: pd.DataFrame,
    reporte_limpieza: dict,
) -> tuple[pd.DataFrame, dict]:
    """Muestra el diagnóstico de limpieza y permite alternar Con vs. Sin Outliers."""
    cols_num = df_limpio.select_dtypes(include=[np.number]).columns.tolist()

    with st.expander("🧹 Auditoría de Calidad de Datos y Escenario Con vs. Sin Outliers", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Filas iniciales", reporte_limpieza["filas_iniciales"])
        c2.metric("Duplicados eliminados", reporte_limpieza["duplicados_eliminados"])
        c3.metric("Filas vacías eliminadas", reporte_limpieza["filas_vacias_eliminadas"])
        c4.metric("Nulos restantes", reporte_limpieza["nulos_restantes"])

        if not cols_num:
            st.info("No hay columnas numéricas para evaluar outliers por IQR en esta tabla.")
            return df_limpio, {"escenario": "Con outliers", "resumen_outliers": None}

        idx_defecto = cols_num.index("price") if "price" in cols_num else 0
        cols_iqr = st.multiselect(
            "Columnas numéricas para evaluar outliers (regla IQR):",
            options=cols_num,
            default=[cols_num[idx_defecto]],
            key="sel_cols_iqr_global",
        )
        mult_iqr = st.slider(
            "Multiplicador IQR (1.5 = estándar, 3.0 = extremos severos):",
            min_value=1.0,
            max_value=4.0,
            value=1.5,
            step=0.5,
            key="mult_iqr_global",
        )

        df_sin, _, resumen_out = filtrar_outliers_iqr(df_limpio, cols_iqr, multiplicador=mult_iqr)

        if resumen_out:
            o1, o2, o3 = st.columns(3)
            o1.metric("Registros Con Outliers", resumen_out["total_inicial"])
            o2.metric("Registros Sin Outliers", resumen_out["total_sin_outliers"])
            o3.metric(
                "Atípicos detectados",
                f"{resumen_out['total_outliers_excluidos']} ({resumen_out['pct_excluidos']}%)",
            )

        escenario = st.radio(
            "Escenario activo para los módulos de análisis:",
            ["Con outliers (datos completos)", "Sin outliers (filtrado IQR)"],
            horizontal=True,
            key="radio_escenario_outliers",
        )

        if cols_iqr and resumen_out:
            df_comp = tabla_comparativa_con_sin_outliers(df_limpio, df_sin, cols_iqr)
            if not df_comp.empty:
                st.markdown("**Comparativa rápida Con vs. Sin Outliers:**")
                st.dataframe(df_comp, width="stretch", hide_index=True)

        if escenario.startswith("Sin outliers") and cols_iqr:
            return df_sin, {"escenario": "Sin outliers", "resumen_outliers": resumen_out}

    return df_limpio, {"escenario": "Con outliers", "resumen_outliers": None}


def _es_columna_id_o_coordenada(col_name: str, serie: pd.Series) -> bool:
    """Detecta nombres típicos de ID, códigos, coordenadas o cabeceras numéricas."""
    col_l = str(col_name).lower().strip()
    if col_l.isdigit():
        return True
    patrones_id = (
        "_id", "id_", "codigo", "código", "cedula", "documento",
        "license", "licencia", "zip", "postal", "url", "scrape",
        "latitude", "longitude", "latitud", "longitud",
    )
    if col_l == "id" or any(p in col_l for p in patrones_id):
        return True
    return False


def aplicar_clasificacion_columnas_excel(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Selector interactivo por columna estilo Excel con casilla de verificación (Usar)
    y selector de Rol (Numérica vs. Categórica / ID) que actualiza el DataFrame activo
    para TODOS los módulos (m1 a m8) y sus pestañas.
    """
    if df is None or df.empty:
        return df, {"excluidas": [], "categoricas_forzadas": [], "numericas_forzadas": [], "activas": []}

    cols_str = [str(c) for c in df.columns]
    firma_cols = "|".join(cols_str) + f"_{df.shape[1]}"

    # Inicializar o reiniciar configuración si cambió la estructura de columnas del archivo cargado
    if st.session_state.get("firma_columnas_excel") != firma_cols:
        filas_init = []
        for col in df.columns:
            c_str = str(col)
            es_id_coord = _es_columna_id_o_coordenada(c_str, df[col])
            es_num = pd.api.types.is_numeric_dtype(df[col]) and not es_id_coord
            # Si hay muchas columnas (>20), desactivar por defecto los IDs/coordenadas para dejar la tabla limpia
            usar_def = False if (len(df.columns) > 20 and es_id_coord) else True
            rol_def = "Numérica" if es_num else "Categórica / ID"
            muestra_val = str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else "NaN"
            filas_init.append({
                "Usar": usar_def,
                "Columna": c_str,
                "Tipo_Original": str(df[col].dtype),
                "Ejemplo_Dato": muestra_val[:45],
                "Rol_Analitico": rol_def,
            })
        st.session_state["df_config_columnas_excel"] = pd.DataFrame(filas_init)
        st.session_state["firma_columnas_excel"] = firma_cols

    with st.expander("🗂️ Selector y Clasificador de Columnas Estilo Excel (Usar / Numérica / Categórica-ID)", expanded=False):
        st.caption(
            "Marque o desmarque la casilla **Usar** para activar/desactivar columnas en TODOS los módulos y pestañas, "
            "y elija si cada columna activa es **Numérica** (para promedios/modelos) o **Categórica / ID** (para agrupar, sin promediar)."
        )

        b1, b2, b3, b4 = st.columns(4)
        if b1.button("✅ Marcar todas", key="btn_chk_all_cols"):
            st.session_state["df_config_columnas_excel"]["Usar"] = True
            st.rerun()
        if b2.button("🧹 Desactivar IDs y Coordenadas", key="btn_uncheck_ids_cols"):
            cfg_tmp = st.session_state["df_config_columnas_excel"].copy()
            for idx_r, r_val in cfg_tmp.iterrows():
                if _es_columna_id_o_coordenada(r_val["Columna"], df[r_val["Columna"]]):
                    cfg_tmp.at[idx_r, "Usar"] = False
                    cfg_tmp.at[idx_r, "Rol_Analitico"] = "Categórica / ID"
            st.session_state["df_config_columnas_excel"] = cfg_tmp
            st.rerun()
        if b3.button("🎯 Solo pareja rápida (1 Cat + 1 Num)", key="btn_quick_pair_cols"):
            cfg_tmp = st.session_state["df_config_columnas_excel"].copy()
            cfg_tmp["Usar"] = False
            idx_cat = cfg_tmp[cfg_tmp["Rol_Analitico"] == "Categórica / ID"].index
            idx_num = cfg_tmp[cfg_tmp["Rol_Analitico"] == "Numérica"].index
            if len(idx_cat) > 0:
                cfg_tmp.at[idx_cat[0], "Usar"] = True
            if len(idx_num) > 0:
                cfg_tmp.at[idx_num[0], "Usar"] = True
            st.session_state["df_config_columnas_excel"] = cfg_tmp
            st.rerun()
        if b4.button("🔄 Restablecer auto-detección", key="btn_reset_cols_cfg"):
            del st.session_state["firma_columnas_excel"]
            st.rerun()

        edit_cfg = st.data_editor(
            st.session_state["df_config_columnas_excel"],
            column_config={
                "Usar": st.column_config.CheckboxColumn(
                    "Usar",
                    help="Active o desactive esta variable para todos los módulos",
                    default=True,
                ),
                "Columna": st.column_config.TextColumn("Columna", disabled=True),
                "Tipo_Original": st.column_config.TextColumn("Tipo detectado", disabled=True),
                "Ejemplo_Dato": st.column_config.TextColumn("Muestra", disabled=True),
                "Rol_Analitico": st.column_config.SelectboxColumn(
                    "Rol en el análisis",
                    options=["Numérica", "Categórica / ID"],
                    required=True,
                ),
            },
            hide_index=True,
            width="stretch",
            key="editor_roles_columnas_excel",
        )
        st.session_state["df_config_columnas_excel"] = edit_cfg

        # Construir el DataFrame filtrado y tipado que recibirán TODOS los módulos
        cols_activas = []
        excluidas = []
        cat_forzadas = []
        num_forzadas = []
        df_proc = pd.DataFrame(index=df.index)

        for _, row in edit_cfg.iterrows():
            col_name = row["Columna"]
            if col_name not in df.columns:
                continue
            if not bool(row["Usar"]):
                excluidas.append(col_name)
                continue

            cols_activas.append(col_name)
            rol = row["Rol_Analitico"]
            if rol == "Categórica / ID":
                cat_forzadas.append(col_name)
                # La conversión vectorizada evita ejecutar una función Python por fila
                # y conserva los valores faltantes como nulos reales.
                df_proc[col_name] = df[col_name].astype("string")
            else:
                num_forzadas.append(col_name)
                df_proc[col_name] = pd.to_numeric(df[col_name], errors="coerce")

        # Respaldo de seguridad si el usuario desmarcó absolutamente todas las columnas
        if df_proc.shape[1] == 0:
            st.warning("⚠️ Has desmarcado todas las columnas. Se mantiene la primera columna activa como respaldo.")
            primera = df.columns[0]
            df_proc[primera] = df[primera]
            cols_activas = [str(primera)]

        c_m1, c_m2, c_m3 = st.columns(3)
        c_m1.metric("Variables activas", len(cols_activas))
        c_m2.metric("Numéricas activas", len(num_forzadas))
        c_m3.metric("Categóricas / ID activas", len(cat_forzadas))

        return df_proc, {
            "activas": cols_activas,
            "excluidas": excluidas,
            "categoricas_forzadas": cat_forzadas,
            "numericas_forzadas": num_forzadas,
        }
