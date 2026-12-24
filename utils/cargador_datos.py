import io
import json
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from utils.preparacion_datos import (
    aplicar_clasificacion_columnas_excel,
    limpiar_base_datos,
    renderizar_panel_calidad_y_outliers,
)

RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATOS_EJEMPLO = os.path.join(RUTA_BASE, "datos_ejemplo")
RUTA_CARPETA_DATA = os.path.join(RUTA_BASE, "data")

EXTENSIONES_SOPORTADAS = (".xlsx", ".xls", ".xlsm", ".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson")


def parsear_lista_numerica(texto: str) -> list[float]:
    tokens = re.split(r"[,;\s]+", texto.strip())
    try:
        valores = [float(token) for token in tokens if token]
    except ValueError as exc:
        raise ValueError("Use números separados por comas, espacios o punto y coma.") from exc
    if not valores or not np.isfinite(valores).all():
        raise ValueError("Ingrese al menos un número finito.")
    return valores


def construir_dataframe_muestras(muestras: dict[str, list[float]]) -> pd.DataFrame:
    if not 2 <= len(muestras) <= 5:
        raise ValueError("Se requieren entre 2 y 5 muestras.")
    muestras_limpias = {nombre.strip(): valores for nombre, valores in muestras.items()}
    nombres = list(muestras_limpias)
    if any(not nombre for nombre in nombres) or len({n.casefold() for n in nombres}) != len(nombres):
        raise ValueError("Cada muestra debe tener un nombre único y no vacío.")
    if any(not valores or not np.isfinite(valores).all() for valores in muestras_limpias.values()):
        raise ValueError("Cada muestra debe contener números finitos.")

    return pd.DataFrame({
        "Muestra": [
            nombre
            for nombre, valores in muestras_limpias.items()
            for _ in valores
        ],
        "Valor": [
            valor
            for valores in muestras_limpias.values()
            for valor in valores
        ],
    })


def construir_dataframe_variables(variables: dict[str, list[float]]) -> pd.DataFrame:
    if not 2 <= len(variables) <= 6:
        raise ValueError("Se requieren entre 2 y 6 variables.")
    variables_limpias = {nombre.strip(): valores for nombre, valores in variables.items()}
    nombres = list(variables_limpias)
    if any(not nombre for nombre in nombres) or len({n.casefold() for n in nombres}) != len(nombres):
        raise ValueError("Cada variable debe tener un nombre único y no vacío.")
    if any(not valores or not np.isfinite(valores).all() for valores in variables_limpias.values()):
        raise ValueError("Cada variable debe contener números finitos.")

    return pd.DataFrame({
        nombre.strip(): pd.Series(valores, dtype=float)
        for nombre, valores in variables_limpias.items()
    })


def generar_dataset_academico() -> pd.DataFrame:
    """Genera un dataset sintético completo para demostraciones rápidas en clase."""
    rng = np.random.default_rng(42)
    n = 150
    jornadas = rng.choice(["Mañana", "Tarde", "Noche"], size=n, p=[0.4, 0.35, 0.25])
    metodos = rng.choice(["Tradicional", "Interactivo"], size=n, p=[0.5, 0.5])

    base_nota = np.where(jornadas == "Mañana", 3.8, np.where(jornadas == "Tarde", 3.5, 3.2))
    bono_metodo = np.where(metodos == "Interactivo", 0.35, 0.0)
    nota_final = np.clip(np.round(base_nota + bono_metodo + rng.normal(0, 0.45, n), 2), 1.0, 5.0)

    horas_estudio = np.clip(np.round(nota_final * 2.1 + rng.normal(0, 1.1, n), 1), 0.5, 16.0)
    asistencia = np.clip(np.round(65 + nota_final * 6.5 + rng.normal(0, 5.0, n), 1), 40.0, 100.0)
    aprobado = np.where(nota_final >= 3.0, "Sí", "No")

    return pd.DataFrame({
        "Jornada": jornadas,
        "Metodo_Ensenanza": metodos,
        "Horas_Estudio": horas_estudio,
        "Asistencia_Pct": asistencia,
        "Nota_Final": nota_final,
        "Aprobado": aprobado,
    })


def _parsear_texto_json(texto: str) -> pd.DataFrame:
    """Convierte JSON estándar (lista, dict normalizable o dict de columnas) o JSON Lines a DataFrame."""
    limpio = texto.strip()
    if not limpio:
        return pd.DataFrame()
    try:
        raw = json.loads(limpio)
        if isinstance(raw, list):
            return pd.json_normalize(raw) if raw and isinstance(raw[0], dict) else pd.DataFrame(raw)
        if isinstance(raw, dict):
            # Si hay claves con listas de igual longitud, construye tabla; si no, normaliza
            if raw and all(isinstance(v, list) for v in raw.values()):
                try:
                    return pd.DataFrame(raw)
                except ValueError:
                    return pd.json_normalize(raw)
            return pd.json_normalize(raw)
        return pd.DataFrame({"valor": [raw]})
    except json.JSONDecodeError:
        return pd.read_json(io.StringIO(limpio), lines=True)


def _leer_excel_con_selector_hoja(origen, key_hoja: str, titulo_selector: str, nombre_bajo: str) -> pd.DataFrame:
    """Lee .xlsx, .xls o .xlsm (solo valores de celdas; las macros VBA no se ejecutan)."""
    engine = "openpyxl" if nombre_bajo.endswith((".xlsx", ".xlsm")) else None
    if isinstance(origen, (str, os.PathLike)):
        stat = os.stat(origen)
        firma = ("ruta", os.path.abspath(origen), stat.st_mtime_ns, stat.st_size)
    else:
        firma = (
            "subido",
            getattr(origen, "file_id", None),
            origen.name,
            getattr(origen, "size", len(origen.getvalue())),
        )

    cache = st.session_state.get("_cache_archivo_fuente", {})
    xls = None
    if cache.get("firma") == firma:
        nombres_hojas = cache["nombres_hojas"]
    else:
        xls = pd.ExcelFile(origen, engine=engine)
        nombres_hojas = xls.sheet_names
        cache = {"firma": firma, "nombres_hojas": nombres_hojas}

    if len(nombres_hojas) > 1:
        hoja = st.sidebar.selectbox(titulo_selector, nombres_hojas, key=key_hoja)
    else:
        hoja = nombres_hojas[0]

    if cache.get("hoja") == hoja and isinstance(cache.get("df"), pd.DataFrame):
        return cache["df"]

    if xls is None:
        xls = pd.ExcelFile(origen, engine=engine)
    df = pd.read_excel(xls, sheet_name=hoja)
    cache.update({"firma": firma, "nombres_hojas": nombres_hojas, "hoja": hoja, "df": df})
    st.session_state["_cache_archivo_fuente"] = cache
    return df


def _parsear_texto_delimitado(contenido: str, es_tsv: bool = False) -> pd.DataFrame:
    """Detecta separador (; , \t |) y lee CSV/TSV/TXT."""
    if es_tsv:
        return pd.read_csv(io.StringIO(contenido), sep="\t")
    primera = next((ln for ln in contenido.splitlines() if ln.strip()), "")
    conteos = {
        ";": primera.count(";"),
        ",": primera.count(","),
        "\t": primera.count("\t"),
        "|": primera.count("|"),
    }
    sep = max(conteos, key=conteos.get) if max(conteos.values()) > 0 else ","
    return pd.read_csv(io.StringIO(contenido), sep=sep)


def _leer_archivo_desde_ruta(ruta: str, key_hoja: str) -> pd.DataFrame | None:
    bajo = ruta.lower()
    if bajo.endswith((".xlsx", ".xls", ".xlsm")):
        return _leer_excel_con_selector_hoja(ruta, key_hoja, "Hoja:", bajo)
    stat = os.stat(ruta)
    firma = ("ruta", os.path.abspath(ruta), stat.st_mtime_ns, stat.st_size)
    cache = st.session_state.get("_cache_archivo_fuente", {})
    if cache.get("firma") == firma and isinstance(cache.get("df"), pd.DataFrame):
        return cache["df"]
    if bajo.endswith((".csv", ".tsv", ".txt")):
        with open(ruta, "r", encoding="utf-8-sig", errors="replace") as f:
            contenido = f.read()
        df = _parsear_texto_delimitado(contenido, es_tsv=bajo.endswith(".tsv"))
    elif bajo.endswith((".json", ".jsonl", ".ndjson")):
        with open(ruta, "r", encoding="utf-8-sig", errors="replace") as f:
            contenido = f.read()
        df = _parsear_texto_json(contenido)
    else:
        return None
    st.session_state["_cache_archivo_fuente"] = {"firma": firma, "df": df}
    return df


def leer_archivo_subido(uploaded_file) -> pd.DataFrame | None:
    """Lee archivos .xlsx, .xls, .xlsm, .csv, .tsv, .txt, .json, .jsonl y .ndjson."""
    nombre = uploaded_file.name.lower()

    firma = (
        "subido",
        getattr(uploaded_file, "file_id", None),
        uploaded_file.name,
        getattr(uploaded_file, "size", len(uploaded_file.getvalue())),
    )

    if nombre.endswith((".xlsx", ".xls", ".xlsm")):
        return _leer_excel_con_selector_hoja(
            uploaded_file,
            key_hoja="hoja_archivo_subido",
            titulo_selector="Seleccione la hoja del libro Excel:",
            nombre_bajo=nombre,
        )

    if nombre.endswith((".csv", ".tsv", ".txt")):
        cache = st.session_state.get("_cache_archivo_fuente", {})
        if cache.get("firma") == firma and isinstance(cache.get("df"), pd.DataFrame):
            return cache["df"]
        contenido = uploaded_file.getvalue().decode("utf-8-sig", errors="replace")
        df = _parsear_texto_delimitado(contenido, es_tsv=nombre.endswith(".tsv"))
        st.session_state["_cache_archivo_fuente"] = {"firma": firma, "df": df}
        return df

    if nombre.endswith((".json", ".jsonl", ".ndjson")):
        cache = st.session_state.get("_cache_archivo_fuente", {})
        if cache.get("firma") == firma and isinstance(cache.get("df"), pd.DataFrame):
            return cache["df"]
        contenido = uploaded_file.getvalue().decode("utf-8-sig", errors="replace")
        df = _parsear_texto_json(contenido)
        st.session_state["_cache_archivo_fuente"] = {"firma": firma, "df": df}
        return df

    return None


def _listar_archivos_carpeta(carpeta: str) -> list[str]:
    if not os.path.exists(carpeta):
        return []
    return sorted([
        f for f in os.listdir(carpeta)
        if f.lower().endswith(EXTENSIONES_SOPORTADAS)
    ])


def gestionar_carga_datos() -> tuple[pd.DataFrame | None, dict]:
    """Renderiza el panel lateral de origen de datos, limpieza y escenario de outliers."""
    st.sidebar.header("1. Origen de los Datos")

    os.makedirs(RUTA_CARPETA_DATA, exist_ok=True)
    archivos_data = _listar_archivos_carpeta(RUTA_CARPETA_DATA)
    archivos_ejemplo = _listar_archivos_carpeta(RUTA_DATOS_EJEMPLO)

    opciones = [
        "Cargar archivo desde el PC (Excel, CSV, JSON)",
        "Carpeta abierta data/ (Multi-formato)",
        "Archivos guardados en datos_ejemplo/",
        "Tabla manual tipo Excel (Editable)",
        "Ingresar lista manual de números",
        "Ingresar varias muestras manuales (comparaciones)",
        "Ingresar variables manuales (regresión)",
        "Dataset académico de demostración",
    ]

    fuente = st.sidebar.radio("Seleccione la fuente de datos:", opciones, key="fuente_datos_radio")
    df = None
    nombre_fuente = fuente

    if fuente == "Cargar archivo desde el PC (Excel, CSV, JSON)":
        archivo = st.sidebar.file_uploader(
            "Suba su archivo:",
            type=["xlsx", "xls", "xlsm", "csv", "tsv", "txt", "json", "jsonl", "ndjson"],
            key="uploader_pc",
        )
        if archivo is not None:
            nombre_fuente = archivo.name
            try:
                df = leer_archivo_subido(archivo)
            except Exception as e:
                st.sidebar.error(f"Error al leer el archivo: {e}")

    elif fuente == "Carpeta abierta data/ (Multi-formato)":
        st.sidebar.caption("Deposite aquí archivos .xlsx, .xlsm, .csv, .tsv, .txt o .json.")
        if archivos_data:
            elegido = st.sidebar.selectbox("Archivo en data/:", archivos_data, key="sel_carpeta_data")
            nombre_fuente = f"data/{elegido}"
            try:
                df = _leer_archivo_desde_ruta(os.path.join(RUTA_CARPETA_DATA, elegido), "hoja_data_dir")
            except Exception as e:
                st.sidebar.error(f"Error al abrir {elegido}: {e}")
        else:
            st.sidebar.info("La carpeta `data/` está vacía. Coloque un archivo soportado allí.")

    elif fuente == "Archivos guardados en datos_ejemplo/":
        if archivos_ejemplo:
            idx_def = archivos_ejemplo.index("listings_m.xlsx") if "listings_m.xlsx" in archivos_ejemplo else 0
            elegido = st.sidebar.selectbox(
                "Seleccione el archivo de ejemplo:",
                archivos_ejemplo,
                index=idx_def,
                key="sel_datos_ejemplo",
            )
            nombre_fuente = f"datos_ejemplo/{elegido}"
            try:
                df = _leer_archivo_desde_ruta(os.path.join(RUTA_DATOS_EJEMPLO, elegido), "hoja_ejemplo_dir")
            except Exception as e:
                st.sidebar.error(f"Error al abrir {elegido}: {e}")
        else:
            st.sidebar.info("No se encontraron archivos en `datos_ejemplo/`.")

    elif fuente == "Tabla manual tipo Excel (Editable)":
        if "tabla_manual_excel" not in st.session_state:
            st.session_state["tabla_manual_excel"] = pd.DataFrame({
                "Segmento": ["A", "A", "B", "B", "C", "C"],
                "Valor_1": [12.0, 15.0, 22.0, 25.0, 31.0, 34.0],
                "Valor_2": [100.0, 110.0, 140.0, 155.0, 190.0, 205.0],
                "Resultado_Bin": [0, 0, 1, 1, 1, 1],
            })
        df = st.session_state["tabla_manual_excel"].copy()
        nombre_fuente = "Tabla manual tipo Excel"

    elif fuente == "Ingresar lista manual de números":
        texto = st.sidebar.text_area(
            "Pegue los datos separados por coma, espacio o salto de línea:",
            value="12, 15, 16, 18, 19, 20, 21, 22, 22, 24, 25, 26, 28, 30, 31, 33, 35, 38, 42, 52",
            key="lista_manual_texto",
        )
        nombre_col = st.sidebar.text_input("Nombre de la variable:", value="Datos_Muestra", key="lista_manual_col")
        nombre_fuente = f"Lista manual ({nombre_col})"
        try:
            df = pd.DataFrame({nombre_col: parsear_lista_numerica(texto)})
        except ValueError as exc:
            st.sidebar.error(str(exc))

    elif fuente == "Ingresar varias muestras manuales (comparaciones)":
        n_muestras = st.sidebar.slider(
            "Número de muestras independientes:",
            min_value=2,
            max_value=5,
            value=2,
            key="manual_n_muestras"
        )
        muestras = {}
        entrada_completa = True
        for indice in range(n_muestras):
            st.sidebar.markdown(f"**Muestra {indice + 1}**")
            nombre = st.sidebar.text_input(
                f"Nombre de la muestra {indice + 1}:",
                value=f"Muestra {chr(65 + indice)}",
                key=f"manual_muestra_nombre_{indice}"
            ).strip()
            texto = st.sidebar.text_area(
                f"Valores de {nombre or f'Muestra {indice + 1}'}:",
                placeholder="12, 15, 16, 18, 20",
                key=f"manual_muestra_datos_{indice}"
            )
            if not nombre or not texto.strip():
                entrada_completa = False
                continue
            if any(nombre.casefold() == existente.casefold() for existente in muestras):
                st.sidebar.error("Cada muestra debe tener un nombre distinto.")
                entrada_completa = False
                continue
            try:
                muestras[nombre] = parsear_lista_numerica(texto)
            except ValueError as exc:
                st.sidebar.error(f"{nombre}: {exc}")
                entrada_completa = False

        if entrada_completa and len(muestras) == n_muestras:
            try:
                df = construir_dataframe_muestras(muestras)
                nombre_fuente = "Muestras manuales para comparación"
            except ValueError as exc:
                st.sidebar.error(str(exc))
        else:
            st.sidebar.info("Complete el nombre y los datos de cada muestra para continuar.")

    elif fuente == "Ingresar variables manuales (regresión)":
        n_variables = st.sidebar.slider(
            "Número de variables (Y y predictores X):",
            min_value=2,
            max_value=6,
            value=3,
            key="manual_n_variables_reg"
        )
        st.sidebar.caption(
            "Ingrese variables observadas en los mismos casos y en el mismo orden. "
            "En el módulo de regresión podrá elegir cuál es Y y cuáles son las X."
        )
        variables = {}
        entrada_completa = True
        for indice in range(n_variables):
            nombre = st.sidebar.text_input(
                f"Nombre de la variable {indice + 1}:",
                value=f"Variable_{indice + 1}",
                key=f"manual_reg_nombre_{indice}"
            ).strip()
            texto = st.sidebar.text_area(
                f"Valores de {nombre or f'Variable {indice + 1}'} (en el mismo orden por fila):",
                placeholder="1, 2, 3, 4, 5",
                key=f"manual_reg_datos_{indice}"
            )
            if not nombre or not texto.strip():
                entrada_completa = False
                continue
            if any(nombre.casefold() == existente.casefold() for existente in variables):
                st.sidebar.error("Cada variable debe tener un nombre distinto.")
                entrada_completa = False
                continue
            try:
                variables[nombre] = parsear_lista_numerica(texto)
            except ValueError as exc:
                st.sidebar.error(f"{nombre}: {exc}")
                entrada_completa = False

        if entrada_completa and len(variables) == n_variables:
            try:
                df = construir_dataframe_variables(variables)
                nombre_fuente = "Variables manuales para regresión"
                st.sidebar.caption(
                    "Las listas se emparejan por posición. Si tienen longitudes distintas, "
                    "las filas incompletas no entrarán en el ajuste de regresión."
                )
            except ValueError as exc:
                st.sidebar.error(str(exc))
        else:
            st.sidebar.info("Complete el nombre y los valores de cada variable para continuar.")

    else:
        df = generar_dataset_academico()
        nombre_fuente = "Dataset académico sintético"

    if df is not None:
        cols_limpias = [c for c in df.columns if not (str(c).startswith("Unnamed:") and df[c].isna().all())]
        df = df[cols_limpias]

        df, info_roles = aplicar_clasificacion_columnas_excel(df)
        entrada_manual = fuente in {
            "Tabla manual tipo Excel (Editable)",
            "Ingresar lista manual de números",
            "Ingresar varias muestras manuales (comparaciones)",
            "Ingresar variables manuales (regresión)",
        }
        elim_dup = st.sidebar.checkbox(
            "Eliminar filas duplicadas",
            value=not entrada_manual,
            key="chk_elim_dup_manual" if entrada_manual else "chk_elim_dup",
            help="Las observaciones repetidas pueden ser válidas en una muestra; actívelo solo si desea quitarlas.",
        )
        elim_vac = st.sidebar.checkbox("Eliminar filas con vacíos/nulos", value=False, key="chk_elim_vac")

        df_limpio, reporte_limp = limpiar_base_datos(
            df,
            eliminar_duplicados=elim_dup,
            eliminar_filas_vacias=elim_vac,
        )
        df_final, info_outliers = renderizar_panel_calidad_y_outliers(df_limpio, reporte_limp)

        st.sidebar.success(
            f"Activo ({info_outliers['escenario']}): {df_final.shape[0]} filas × {df_final.shape[1]} col."
        )
        return df_final, {
            "fuente": nombre_fuente,
            "limpieza": reporte_limp,
            "roles_columnas": info_roles,
            **info_outliers,
        }

    return None, {"fuente": nombre_fuente, "limpieza": None, "escenario": "Con outliers", "resumen_outliers": None}
