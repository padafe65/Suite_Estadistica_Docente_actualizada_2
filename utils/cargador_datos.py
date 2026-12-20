import io
import json
import os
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
            tokens = [
                t.strip()
                for t in texto.replace("\n", ",").replace(";", ",").replace(" ", ",").split(",")
                if t.strip()
            ]
            valores = [float(x) for x in tokens]
            if valores:
                df = pd.DataFrame({nombre_col: valores})
        except ValueError:
            st.sidebar.error("Ingrese únicamente números válidos.")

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
