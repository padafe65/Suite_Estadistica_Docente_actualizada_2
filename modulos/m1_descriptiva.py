import math
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import PchipInterpolator
from scipy.stats import gaussian_kde
from utils.cargador_datos import parsear_lista_numerica
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico


def _renderizar_visualizador_kde(
    datos: list[float] | None = None,
    muestras: list[list[float]] | None = None,
    etiquetas: list[str] | None = None,
    series: list[dict] | None = None,
):
    ruta_html = (
        Path(__file__).resolve().parent.parent
        / "utils"
        / "visualizador_interactivo_de_kde.html"
    )
    html_kde = ruta_html.read_text(encoding="utf-8")

    if series is not None and any(value is not None for value in (datos, muestras, etiquetas)):
        raise ValueError("Pasa series o el formato anterior, no ambos.")

    if series is None:
        if muestras is not None:
            datos_muestras = ([datos] if datos is not None else []) + list(muestras)
            nombres = etiquetas or [
                f"Muestra {chr(65 + indice)}" for indice in range(len(datos_muestras))
            ]
            if len(nombres) != len(datos_muestras):
                raise ValueError("Cada muestra debe tener una etiqueta.")
            paleta = ["#2563eb", "#e11d48", "#059669", "#d97706"]
            series = [
                {"name": nombre, "color": paleta[indice % len(paleta)], "data": muestra}
                for indice, (nombre, muestra) in enumerate(zip(nombres, datos_muestras))
            ]
        elif datos is not None:
            series = [{"name": "Muestra 1", "color": "#2563eb", "data": datos}]

    if series is not None:
        if not series:
            raise ValueError("El visualizador requiere al menos una serie.")
        series_validadas = []
        paleta = ["#2563eb", "#e11d48", "#059669", "#d97706"]
        for indice, serie in enumerate(series):
            if not isinstance(serie, dict) or not {"name", "data"}.issubset(serie):
                raise ValueError("Cada serie debe incluir 'name' y 'data'.")
            try:
                valores_serie = np.asarray(serie["data"], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Los datos de {serie['name']} deben ser numéricos.") from exc
            if (
                valores_serie.size < 2
                or not np.isfinite(valores_serie).all()
                or np.unique(valores_serie).size < 2
            ):
                raise ValueError(f"{serie['name']} requiere al menos dos valores finitos distintos.")
            color = str(serie.get("color", paleta[indice % len(paleta)]))
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
                raise ValueError(f"El color de {serie['name']} debe ser hexadecimal #RRGGBB.")
            series_validadas.append({
                "name": str(serie["name"]),
                "color": color,
                "data": valores_serie.tolist(),
            })

        series_json = json.dumps(series_validadas, ensure_ascii=False).replace("<", "\\u003c")
        html_kde, reemplazos = re.subn(
            r"const SERIES = \[[\s\S]*?\n    \];",
            lambda _: f"const SERIES = {series_json};",
            html_kde,
            count=1,
        )
        if reemplazos != 1:
            raise ValueError(f"No se encontró el marcador SERIES en {ruta_html}.")

    components.html(html_kde, height=850, scrolling=True)


def _parsear_datos_kde(texto: str) -> list[float]:
    return parsear_lista_numerica(texto)


def _serie_numerica_por_grupo(
    df: pd.DataFrame,
    variable: str,
    grupo_columna: str | None = None,
    grupo: object | None = None,
) -> pd.Series:
    if grupo_columna is not None:
        if grupo is None:
            return pd.Series(dtype=float)
        df = df.loc[df[grupo_columna] == grupo]
    serie = pd.to_numeric(df[variable], errors="coerce").dropna()
    return serie[np.isfinite(serie.to_numpy(dtype=float))]


def _evaluar_kde_gaussiana(
    valores: np.ndarray,
    puntos: np.ndarray,
    ancho_banda: float,
) -> np.ndarray:
    """Evalúa la KDE gaussiana usando el ancho de banda absoluto indicado."""
    valores = np.asarray(valores, dtype=float)
    puntos = np.asarray(puntos, dtype=float)
    desviacion = float(np.std(valores, ddof=1))
    return gaussian_kde(valores, bw_method=ancho_banda / desviacion)(puntos)


def _curva_ojiva_suavizada(bordes: np.ndarray, conteos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpola la frecuencia acumulada sin perder monotonía ni los puntos de clase."""
    acumulada = np.r_[0, np.cumsum(conteos)]
    interpolador = PchipInterpolator(bordes, acumulada)
    puntos_por_clase = 60
    x_suave = np.concatenate([
        np.linspace(bordes[i], bordes[i + 1], puntos_por_clase, endpoint=False)
        for i in range(len(bordes) - 1)
    ] + [np.array([bordes[-1]])])
    return x_suave, interpolador(x_suave)


def calcular_estadisticos_completos(serie: pd.Series) -> dict:
    """Calcula medidas de tendencia central, posición, dispersión y forma."""
    s = serie.dropna()
    n = len(s)
    if n == 0:
        return {}
    media = s.mean()
    mediana = s.median()
    modas = s.mode()
    if len(modas) == 0 or len(modas) == n:
        moda_str = "Amodal (sin repetición)"
    else:
        tipo_m = "Unimodal" if len(modas) == 1 else ("Bimodal" if len(modas) == 2 else "Multimodal")
        vals = ", ".join([f"{m:.4g}" for m in modas.iloc[:4]])
        moda_str = f"{vals} ({tipo_m})"

    desv_media = np.mean(np.abs(s - media))
    var_m = s.var(ddof=1) if n > 1 else 0.0
    std_m = s.std(ddof=1) if n > 1 else 0.0
    sem = std_m / math.sqrt(n) if n > 0 else 0.0
    cv = (std_m / abs(media) * 100) if media != 0 else np.nan
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    minimo = s.min()
    maximo = s.max()
    rango = maximo - minimo
    asimetria = s.skew() if n > 2 else np.nan
    curtosis = s.kurt() if n > 3 else np.nan

    return {
        "n (Conteo)": n,
        "Media (x̄)": round(media, 4),
        "Mediana (Q2)": round(mediana, 4),
        "Moda (Mo)": moda_str,
        "Mínimo": round(minimo, 4),
        "Máximo": round(maximo, 4),
        "Rango (R)": round(rango, 4),
        "Desviación Media (DM)": round(desv_media, 4),
        "Varianza muestral (s²)": round(var_m, 4),
        "Desv. Estándar (s)": round(std_m, 4),
        "Error Estándar (SEM)": round(sem, 4),
        "Coef. Variación (CV %)": round(cv, 2) if not np.isnan(cv) else np.nan,
        "Cuartil 1 (Q1)": round(q1, 4),
        "Cuartil 3 (Q3)": round(q3, 4),
        "Rango Intercuartílico (IQR)": round(iqr, 4),
        "Asimetría (Skewness)": round(asimetria, 4) if not np.isnan(asimetria) else np.nan,
        "Curtosis": round(curtosis, 4) if not np.isnan(curtosis) else np.nan,
    }


def calcular_cuantil_tabla_discreta(valores_unicos: np.ndarray, freq_acum: np.ndarray, n: int, fraccion: float):
    """
    Calcula un cuantil (mediana, cuartil, decil, percentil) sobre una tabla de frecuencias discretas.
    Retorna (valor_calculado, posicion_objetivo, explicacion_paso).
    """
    pos = fraccion * n
    idx = int(np.searchsorted(freq_acum, pos, side='left'))
    if idx >= len(valores_unicos):
        idx = len(valores_unicos) - 1

    fi_actual = int(freq_acum[idx])
    xi_actual = valores_unicos[idx]

    if fi_actual > pos or idx == len(valores_unicos) - 1:
        valor = float(xi_actual)
        explicacion = (
            f"Posición = {pos:.2f}. La primera frecuencia acumulada $F_i \\ge {pos:.2f}$ es "
            f"$F_{{{idx+1}}} = {fi_actual}$ (estrictamente mayor), por lo tanto el valor es directamente "
            f"$x_{{{idx+1}}} = \\mathbf{{{valor:.4g}}}$."
        )
    else:
        # Caso exacto Fi == pos: se promedia x_i con x_{i+1}
        xi_siguiente = valores_unicos[idx + 1]
        valor = float((xi_actual + xi_siguiente) / 2.0)
        explicacion = (
            f"Posición = {pos:.2f}. Coincide exactamente con $F_{{{idx+1}}} = {fi_actual}$, "
            f"por lo tanto se promedian $x_{{{idx+1}}} = {xi_actual:.4g}$ y $x_{{{idx+2}}} = {xi_siguiente:.4g}$: "
            f"$\\frac{{{xi_actual:.4g} + {xi_siguiente:.4g}}}{{2}} = \\mathbf{{{valor:.4g}}}$."
        )
    return valor, pos, explicacion


def calcular_cuantil_intervalos(
    bordes: np.ndarray,
    frecuencias: np.ndarray,
    fraccion: float
) -> float:
    """Interpola un cuantil agrupado suponiendo distribución uniforme en la clase."""
    acumuladas = np.cumsum(frecuencias)
    posicion = fraccion * float(np.sum(frecuencias))
    indice = min(int(np.searchsorted(acumuladas, posicion, side="left")), len(frecuencias) - 1)
    anterior = acumuladas[indice - 1] if indice > 0 else 0.0
    frecuencia_clase = frecuencias[indice]
    if frecuencia_clase == 0:
        return float((bordes[indice] + bordes[indice + 1]) / 2)
    amplitud = bordes[indice + 1] - bordes[indice]
    return float(bordes[indice] + ((posicion - anterior) / frecuencia_clase) * amplitud)


def calcular_estadisticos_intervalos(bordes: np.ndarray, frecuencias: np.ndarray) -> dict:
    """Calcula medidas aproximadas desde marcas de clase e interpolación."""
    frecuencias = np.asarray(frecuencias, dtype=float)
    bordes = np.asarray(bordes, dtype=float)
    n = int(frecuencias.sum())
    if n == 0 or len(bordes) != len(frecuencias) + 1:
        return {}

    marcas = (bordes[:-1] + bordes[1:]) / 2
    media = float(np.sum(marcas * frecuencias) / n)
    desv_media = float(np.sum(frecuencias * np.abs(marcas - media)) / n)
    varianza = (
        float(np.sum(frecuencias * (marcas - media) ** 2) / (n - 1))
        if n > 1 else 0.0
    )
    desviacion = math.sqrt(varianza)
    varianza_poblacional = float(np.sum(frecuencias * (marcas - media) ** 2) / n)
    momento3 = float(np.sum(frecuencias * (marcas - media) ** 3) / n)
    momento4 = float(np.sum(frecuencias * (marcas - media) ** 4) / n)
    asimetria = momento3 / varianza_poblacional ** 1.5 if varianza_poblacional else np.nan
    curtosis = momento4 / varianza_poblacional ** 2 - 3 if varianza_poblacional else np.nan

    indice_moda = int(np.argmax(frecuencias))
    f_modal = frecuencias[indice_moda]
    f_anterior = frecuencias[indice_moda - 1] if indice_moda > 0 else 0.0
    f_siguiente = frecuencias[indice_moda + 1] if indice_moda + 1 < len(frecuencias) else 0.0
    delta = (f_modal - f_anterior) + (f_modal - f_siguiente)
    moda = (
        float(bordes[indice_moda] + ((f_modal - f_anterior) / delta) *
              (bordes[indice_moda + 1] - bordes[indice_moda]))
        if delta > 0 else float(marcas[indice_moda])
    )

    q1 = calcular_cuantil_intervalos(bordes, frecuencias, 0.25)
    mediana = calcular_cuantil_intervalos(bordes, frecuencias, 0.50)
    q3 = calcular_cuantil_intervalos(bordes, frecuencias, 0.75)
    desv = desviacion
    return {
        "Media estimada": media,
        "Mediana estimada": mediana,
        "Moda estimada": moda,
        "Desviación media estimada": desv_media,
        "Varianza estimada (muestral)": varianza,
        "Desviación estándar estimada": desv,
        "Error estándar estimado": desv / math.sqrt(n),
        "Coeficiente de variación (%)": desv / abs(media) * 100 if media else np.nan,
        "Q1 estimado": q1,
        "Q3 estimado": q3,
        "IQR estimado": q3 - q1,
        "Asimetría estimada": asimetria,
        "Curtosis estimada (exceso)": curtosis,
        "Rango observado": float(bordes[-1] - bordes[0])
    }


def _vista_teoria():
    st.header("Fundamento Teórico y Fórmulas de la Estadística Descriptiva")
    st.markdown(
        "La **estadística descriptiva** organiza, sintetiza y presenta los datos recolectados según su estructura: "
        "**(A) Datos Simples (sin tabular)**, **(B) Datos Agrupados Puntualmente (tablas discretas sin intervalos)** "
        "y **(C) Datos Agrupados en Intervalos de Clase (variables continuas)**."
    )

    st.subheader("0. Tipos de datos, variables y niveles de medición")
    st.markdown(
        "Antes de calcular una medida o elegir un gráfico, identifique **qué representa cada columna**. "
        "El tipo de variable determina qué operaciones e interpretaciones son válidas; que una categoría "
        "esté codificada con números no la convierte automáticamente en una cantidad."
    )
    tipo_num, tipo_cat = st.columns(2)
    with tipo_num:
        st.markdown("""
        **Variables cuantitativas (numéricas)** expresan cantidades y permiten operaciones aritméticas.

        - **Discretas:** toman valores separados, normalmente conteos enteros. Ejemplos: número de hijos por familia; cantidad de respuestas correctas en una prueba.
        - **Continuas:** pueden tomar cualquier valor dentro de un intervalo, según la precisión de medición. Ejemplos: tiempo de espera en minutos y segundos; estatura en centímetros.

        Una medición continua puede registrarse redondeada (por ejemplo, estatura en centímetros enteros) sin dejar de representar un fenómeno continuo.
        """)
    with tipo_cat:
        st.markdown("""
        **Variables cualitativas (categóricas)** describen grupos o atributos. Sus códigos numéricos son etiquetas, no cantidades.

        - **Nominales:** categorías sin orden. Ejemplos: tipo de institución (pública/privada); grupo sanguíneo (A/B/AB/O).
        - **Ordinales:** categorías con orden, pero sin distancias numéricas necesariamente iguales. Ejemplos: nivel de satisfacción (bajo/medio/alto); nivel educativo (primaria/secundaria/universitaria).
        """)

    st.markdown("#### Niveles de medición y qué resumen es apropiado")
    niveles = pd.DataFrame([
        {
            "Nivel": "Nominal",
            "Qué significa": "Categorías distintas, sin jerarquía.",
            "Ejemplos": "Carrera universitaria; tipo de sangre.",
            "Resúmenes y gráficos": "Frecuencias, porcentajes y moda; barras o sectores."
        },
        {
            "Nivel": "Ordinal",
            "Qué significa": "Categorías ordenables, sin asumir distancias iguales.",
            "Ejemplos": "Satisfacción baja/media/alta; nivel educativo.",
            "Resúmenes y gráficos": "Frecuencias acumuladas, mediana o moda; barras ordenadas."
        },
        {
            "Nivel": "Intervalo",
            "Qué significa": "Diferencias comparables, pero el cero no representa ausencia.",
            "Ejemplos": "Temperatura en °C; año del calendario.",
            "Resúmenes y gráficos": "Diferencias, media y desviación; no interpretar razones como 'el doble'."
        },
        {
            "Nivel": "Razón",
            "Qué significa": "Diferencias comparables y cero absoluto.",
            "Ejemplos": "Edad; peso o tiempo transcurrido.",
            "Resúmenes y gráficos": "Todas las operaciones aritméticas; media, mediana, dispersión y razones."
        }
    ])
    st.dataframe(niveles, use_container_width=True, hide_index=True)
    st.info(
        "Una variable con códigos 1 = primaria, 2 = secundaria y 3 = universitaria sigue siendo **ordinal**: "
        "no es válido afirmar que el nivel 2 representa el doble del nivel 1. Para variables ordinales, "
        "respete el orden de las categorías y evite interpretar diferencias entre códigos."
    )
    st.markdown("""
    **Regla práctica para elegir un resumen:** en variables nominales describa composición con conteos y porcentajes; 
    en ordinales use además el orden y, cuando tenga sentido, la mediana; en cuantitativas describa centro y 
    variabilidad. Para datos cuantitativos, conserve las observaciones originales si necesita resultados exactos; 
    agrupar en intervalos facilita la lectura, pero las medidas calculadas con marcas de clase son aproximaciones.
    """)

    # ==========================================================================
    # SECCIÓN 1: MEDIDAS DE TENDENCIA CENTRAL
    # ==========================================================================
    st.subheader("1. Medidas de Tendencia Central (El centro de la distribución)")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("#### A. Datos Simples (No Agrupados)")
        st.markdown(r"""
        * **Media aritmética ($\bar{x}$):** Centro de gravedad; sensible a valores atípicos:
          $$\bar{x} = \frac{\sum_{i=1}^{n} x_i}{n}$$
        * **Mediana ($Me$):** Dato central con los valores ordenados:
          * **Si $n$ es impar:**
            $$Me = x_{\left(\frac{n+1}{2}\right)}$$
          * **Si $n$ es par:**
            $$Me = \frac{x_{\left(\frac{n}{2}\right)} + x_{\left(\frac{n}{2} + 1\right)}}{2}$$
        * **Moda ($Mo$):** Valor con mayor frecuencia:
          * **Amodal:** sin repeticiones.
          * **Unimodal:** 1 moda.
          * **Bimodal:** 2 modas empatadas.
          * **Multimodal:** 3 o más modas.
        """)

    with col_b:
        st.markdown("#### B. Tabla Discreta (Sin Intervalos)")
        st.markdown(r"""
        Cuando una variable discreta toma $m$ valores distintos $x_1, x_2, \dots, x_m$ con frecuencias $f_i$ y acumulada $F_i$:
        * **Media ponderada ($\bar{x}$):**
          $$\bar{x} = \frac{\sum_{i=1}^{m} f_i \cdot x_i}{n}$$
        * **Mediana ($Me$) por acumulada $F_i$:**
          Se calcula $Pos = \frac{n}{2}$ y se busca en $F_i$:
          * Si $F_i > \frac{n}{2}$ por primera vez:
            $$Me = x_i$$
          * Si $F_i = \frac{n}{2}$ exactamente:
            $$Me = \frac{x_i + x_{i+1}}{2}$$
        * **Moda ($Mo$):** El valor $x_i$ que posee la mayor frecuencia absoluta $f_i$.
        """)

    with col_c:
        st.markdown("#### C. Tabla Agrupada en Intervalos")
        st.markdown(r"""
        Para variables continuas organizadas en $k$ intervalos $[L_i, L_s)$ con marca $X_i = \frac{L_i + L_s}{2}$ y amplitud $A$:
        * **Media agrupada ($\bar{x}$):**
          $$\bar{x} = \frac{\sum_{i=1}^{k} f_i \cdot X_i}{n}$$
        * **Mediana interpolada ($Me$):** En la clase donde $F_i \ge \frac{n}{2}$:
          $$Me = L_i + \left( \frac{\frac{n}{2} - F_{i-1}}{f_i} \right) \cdot A$$
        * **Moda de Czuber ($Mo$):** En la clase con máxima frecuencia $f_i$:
          $$Mo = L_i + \left( \frac{f_i - f_{i-1}}{(f_i - f_{i-1}) + (f_i - f_{i+1})} \right) \cdot A$$
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 2: MEDIDAS DE POSICIÓN (CUANTILES)
    # ==========================================================================
    st.subheader("2. Medidas de Posición (Cuartiles $Q_k$, Deciles $D_k$ y Percentiles $P_k$)")
    st.markdown(r"""
    Dividen los datos ordenados en partes iguales: **Cuartiles** en $4$ partes ($25\%$ c/u), **Deciles** en $10$ partes ($10\%$ c/u) y **Percentiles** en $100$ partes ($1\%$ c/u).
    """)

    p1, p2, p3 = st.columns(3)
    with p1:
        st.info(r"""
        **A. En Datos Simples:**
        1. Ordenar los $n$ datos.
        2. Hallar la posición $L$:
           $$L_{Q_k} = \frac{k(n+1)}{4}$$
           $$L_{D_k} = \frac{k(n+1)}{10}$$
           $$L_{P_k} = \frac{k(n+1)}{100}$$
        3. Si $L = E + d$ (entero + decimal):
           $$\text{Cuantil} = x_{(E)} + d\left(x_{(E+1)} - x_{(E)}\right)$$
        """)
    with p2:
        st.info(r"""
        **B. En Tabla Discreta (Sin Intervalos):**
        1. Calcular la posición objetivo:
           $$Pos = \frac{k \cdot n}{4} \;\text{ ó }\; \frac{k \cdot n}{10} \;\text{ ó }\; \frac{k \cdot n}{100}$$
        2. Buscar la primera $F_i \ge Pos$:
           * Si $F_i > Pos \implies \text{Cuantil} = x_i$
           * Si $F_i = Pos \implies \text{Cuantil} = \frac{x_i + x_{i+1}}{2}$
        """)
    with p3:
        st.info(r"""
        **C. En Tabla con Intervalos:**
        1. Ubicar el intervalo donde $F_i \ge Pos$:
           $$Q_k = L_i + \left( \frac{\frac{k \cdot n}{4} - F_{i-1}}{f_i} \right) \cdot A$$
           $$D_k = L_i + \left( \frac{\frac{k \cdot n}{10} - F_{i-1}}{f_i} \right) \cdot A$$
           $$P_k = L_i + \left( \frac{\frac{k \cdot n}{100} - F_{i-1}}{f_i} \right) \cdot A$$
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 3: MEDIDAS DE DISPERSIÓN O VARIABILIDAD
    # ==========================================================================
    st.subheader("3. Medidas de Dispersión (Variabilidad respecto al centro)")
    col_d1, col_d2 = st.columns(2)

    with col_d1:
        st.markdown(r"""
        * **Rango ($R$):** $R = X_{\max} - X_{\min}$
        * **Rango Intercuartílico ($IQR$):** $IQR = Q_3 - Q_1$ (dispersión del $50\%$ central; *outliers* fuera de $[Q_1 - 1,5\cdot IQR,\; Q_3 + 1,5\cdot IQR]$).
        * **Desviación Media ($DM$):** Promedio de desviaciones absolutas respecto a $\bar{x}$:
          * **Simple:** $DM = \frac{\sum_{i=1}^{n} |x_i - \bar{x}|}{n}$
          * **Tabulada (discreta o intervalos):** $DM = \frac{\sum f_i \cdot |x_i - \bar{x}|}{n}$
        """)

    with col_d2:
        st.markdown(r"""
        * **Varianza muestral ($s^2$):**
          * **Simple:** $s^2 = \frac{\sum_{i=1}^{n} (x_i - \bar{x})^2}{n - 1}$
          * **Tabulada (discreta o intervalos):** $s^2 = \frac{\sum f_i \cdot (x_i - \bar{x})^2}{n - 1}$
        * **Desviación Estándar ($s$):** $s = \sqrt{s^2}$ (en las mismas unidades de la variable).
        * **Coeficiente de Variación ($CV$):** $CV = \left(\frac{s}{|\bar{x}|}\right) \times 100\%$
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 4: CONSTRUCCIÓN DE INTERVALOS (REGLA DE STURGES)
    # ==========================================================================
    st.subheader("4. Construcción de Intervalos de Clase para Variables Continuas (Sturges)")
    f1, f2, f3 = st.columns(3)
    f1.info(r"**Paso A: Rango ($R$)**" + "\n" + r"$$R = X_{\max} - X_{\min}$$")
    f2.info(r"**Paso B: Intervalos ($k$ - Sturges)**" + "\n" + r"$$k = 1 + 3,322 \cdot \log_{10}(n)$$")
    f3.info(r"**Paso C: Amplitud de clase ($A$)**" + "\n" + r"$$A = \frac{R}{k}$$")

    _mostrar_teoria_kde()


def _mostrar_teoria_kde():
    st.divider()
    st.subheader("5. Estimación de Densidad por Kernel (KDE)")
    st.markdown(
        "El histograma resume los datos en intervalos; la estimación KDE construye una curva "
        "suave sumando una campana gaussiana centrada en cada observación. No requiere suponer "
        "que los datos tengan distribución normal."
    )

    col_formula, col_ancho = st.columns(2)
    with col_formula:
        st.markdown("#### A. Fórmula de la KDE gaussiana")
        st.markdown(r"""
            $$\hat{f}_h(x) = \frac{1}{n}\sum_{i=1}^{n}\frac{1}{h}K\left(\frac{x-x_i}{h}\right)$$

            $$K(u)=\frac{1}{\sqrt{2\pi}}e^{-u^2/2}$$

            Cada $x_i$ es el centro de una campana, $h$ controla su ancho y $x$ es el punto
            donde se calcula la densidad. La matriz de la gráfica muestra los aportes de cada
            observación y su promedio, que corresponde a $\hat{f}_h(x)$.
            """)
    with col_ancho:
        st.markdown("#### B. Ancho de banda de Silverman")
        st.markdown(r"""
            $$h = 0.9\min\left(s,\frac{IQR}{1.34}\right)n^{-1/5}$$

            Un $h$ menor produce más detalle y posibles picos; uno mayor genera más suavidad.
            El control de la gráfica multiplica este ancho de banda. Con factor $1$, la curva
            usa el valor de Silverman calculado.
            """)

    st.info(
        "En escala de **densidad**, el área de la curva es 1. En escala de **frecuencia**, "
        "la curva se escala por el tamaño de muestra y el ancho de los intervalos para compararla "
        "con las barras del histograma."
    )
    st.caption(
        "La matriz con los datos activos se encuentra en «3. ¡Manos a la Obra!» → "
        "«Gráficos Simples y Comparativos» → «Histograma y Densidad (KDE)»."
    )
    with st.expander(
        "Ampliar sobre la función de densidad (Visualizador interactivo KDE)"
    ):
        _renderizar_visualizador_kde(
            series=[{
                "name": "Datos de ejemplo",
                "color": "#2563eb",
                "data": [12, 15, 16, 18, 19, 20, 21, 22, 22, 24, 25, 26, 28, 30, 31, 33, 35, 38, 42, 52],
            }]
        )


def _vista_ejemplo():
    st.header("Ejemplos Resueltos Paso a Paso (Pizarra Docente)")

    tipo_ejemplo = st.radio(
        "Seleccione el caso didáctico que desea proyectar en clase:",
        [
            "Caso 1: Datos Simples con n IMPAR (n = 9)",
            "Caso 2: Datos Simples con n PAR (n = 10)",
            "Caso 3: Tabla Discreta sin Intervalos (n = 20 familias)",
            "Caso 4: Tabla Agrupada en Intervalos (n = 20 pacientes)",
            "Caso 5: Variable Categórica (nominal y ordinal)"
        ],
        horizontal=True
    )

    st.divider()

    # ==========================================================================
    # CASO 1: DATOS SIMPLES CON n IMPAR
    # ==========================================================================
    if tipo_ejemplo == "Caso 1: Datos Simples con n IMPAR (n = 9)":
        st.subheader("Caso 1: Calificaciones de 9 estudiantes (n = 9, número impar)")
        st.markdown(r"""
        **Datos ordenados ($n = 9$):**
        $$x_{(1)}=2.8,\; x_{(2)}=3.0,\; x_{(3)}=3.5,\; x_{(4)}=3.5,\; \mathbf{x_{(5)}=3.5},\; x_{(6)}=4.0,\; x_{(7)}=4.2,\; x_{(8)}=4.5,\; x_{(9)}=4.8$$
        """)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(r"""
            * **Media:** $\bar{x} = \frac{33.8}{9} = \mathbf{3.7556}$
            * **Mediana ($n=9$ impar):** Posición $\frac{9+1}{2} = 5 \implies Me = x_{(5)} = \mathbf{3.50}$
            * **Moda:** $Mo = \mathbf{3.50}$ (se repite 3 veces $\rightarrow$ **Unimodal**).
            """)
        with c2:
            st.markdown(r"""
            * **Cuartiles:** $Q_1 = \mathbf{3.25}$, $Q_3 = \mathbf{4.35} \implies IQR = \mathbf{1.10}$
            * **Desviación Media ($DM$):** $\mathbf{0.5457}$
            * **Varianza ($s^2$):** $\mathbf{0.4578}$ | **Desv. Estándar ($s$):** $\mathbf{0.6766}$ | **$CV$:** $\mathbf{18.02\%}$
            """)

    # ==========================================================================
    # CASO 2: DATOS SIMPLES CON n PAR
    # ==========================================================================
    elif tipo_ejemplo == "Caso 2: Datos Simples con n PAR (n = 10)":
        st.subheader("Caso 2: Tiempos de respuesta en segundos (n = 10, número par)")
        st.markdown(r"""
        **Datos ordenados ($n = 10$):**
        $$x_{(1)}=10,\; x_{(2)}=12,\; x_{(3)}=12,\; x_{(4)}=15,\; \mathbf{x_{(5)}=18,\; x_{(6)}=20},\; x_{(7)}=22,\; x_{(8)}=25,\; x_{(9)}=25,\; x_{(10)}=31$$
        """)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(r"""
            * **Media:** $\bar{x} = \frac{190}{10} = \mathbf{19.0\text{ seg}}$
            * **Mediana ($n=10$ par):** Posiciones $\frac{10}{2}=5$ y $6 \implies Me = \frac{18 + 20}{2} = \mathbf{19.0\text{ seg}}$
            * **Moda:** $Mo = \mathbf{12\text{ y }25}$ (**Bimodal**).
            """)
        with c2:
            st.markdown(r"""
            * **Cuartiles y Percentil 80:** $Q_1 = \mathbf{12.0}$, $Q_3 = \mathbf{25.0}$, $IQR = \mathbf{13.0}$, $P_{80} = \mathbf{25.0}$
            * **Desviación Media ($DM$):** $\mathbf{5.40\text{ seg}}$
            * **Varianza ($s^2$):** $\mathbf{46.4444}$ | **Desv. Estándar ($s$):** $\mathbf{6.8150\text{ seg}}$ | **$CV$:** $\mathbf{35.87\%}$
            """)

    # ==========================================================================
    # CASO 3: TABLA DISCRETA SIN INTERVALOS
    # ==========================================================================
    elif tipo_ejemplo == "Caso 3: Tabla Discreta sin Intervalos (n = 20 familias)":
        st.subheader("Caso 3: Número de hijos por familia en una encuesta (n = 20, variable discreta)")
        st.markdown("Cuando una variable discreta toma pocos valores distintos (`0, 1, 2, 3, 4`), se agrupa en una **tabla de frecuencias puntuales sin intervalos**:")

        xi_ej = np.array([0, 1, 2, 3, 4])
        fi_ej = np.array([3, 5, 7, 3, 2])
        Fi_ej = np.cumsum(fi_ej)
        hi_ej = fi_ej / 20
        Hi_ej = np.cumsum(hi_ej)

        c1, c2 = st.columns([1.15, 1])
        with c1:
            df_disc_ej = pd.DataFrame({
                "Hijos (xi)": xi_ej,
                "Frec. Abs (fi)": fi_ej,
                "Frec. Acum (Fi)": Fi_ej,
                "Frec. Rel (hi)": hi_ej,
                "Acum. Rel (Hi)": Hi_ej,
                "fi · xi": fi_ej * xi_ej
            })
            st.dataframe(df_disc_ej, use_container_width=True, hide_index=True)

            st.markdown(r"""
            **Cálculo paso a paso usando la tabla:**
            1. **Media ponderada ($\bar{x}$):**
               $$\bar{x} = \frac{0(3) + 1(5) + 2(7) + 3(3) + 4(2)}{20} = \frac{36}{20} = \mathbf{1.80\text{ hijos}}$$
            2. **Moda ($Mo$):** La mayor frecuencia es $f_3 = 7$, que corresponde a $x_3 = \mathbf{2\text{ hijos}}$ (**Unimodal**).
            3. **Mediana ($Me$):** $Pos = \frac{20}{2} = 10$. En la columna $F_i$, la primera frecuencia acumulada $\ge 10$ es $F_3 = 15$ (estrictamente mayor que $10$) $\implies Me = x_3 = \mathbf{2\text{ hijos}}$.
            4. **Cuartil 1 ($Q_1$):** $Pos = \frac{1 \cdot 20}{4} = 5$. Como $F_2 = 8 > 5 \implies Q_1 = x_2 = \mathbf{1\text{ hijo}}$.
            5. **Cuartil 3 ($Q_3$):** $Pos = \frac{3 \cdot 20}{4} = 15$. Como $F_3 = 15$ **coincide exactamente** con $15$, se promedian $x_3 = 2$ y $x_4 = 3$:
               $$Q_3 = \frac{2 + 3}{2} = \mathbf{2.50\text{ hijos}} \implies IQR = 2.50 - 1.0 = \mathbf{1.50}$$
            6. **Decil 8 ($D_8$) y Percentil 90 ($P_{90}$):**
               * $D_8$: $Pos = \frac{8 \cdot 20}{10} = 16$. Como $F_4 = 18 > 16 \implies D_8 = x_4 = \mathbf{3\text{ hijos}}$.
               * $P_{90}$: $Pos = \frac{90 \cdot 20}{100} = 18$. Como $F_4 = 18$ (exacto) $\implies P_{90} = \frac{3 + 4}{2} = \mathbf{3.50\text{ hijos}}$.
            """)

        with c2:
            fig_d, ax_d = plt.subplots(figsize=(6, 4.2))
            ax_d.bar(xi_ej, fi_ej, width=0.5, color='#2b5c8f', edgecolor='black', alpha=0.85)
            ax_d.axvline(1.80, color='red', linestyle='--', linewidth=1.8, label='Media (1.80)')
            ax_d.axvline(2.00, color='green', linestyle='-', linewidth=1.8, label='Mediana y Moda (2.00)')
            ax_d.set_xticks(xi_ej)
            ax_d.set_title("Diagrama de Barras - Variable Discreta")
            ax_d.set_xlabel("Número de hijos (xi)")
            ax_d.set_ylabel("Frecuencia Absoluta (fi)")
            ax_d.legend()
            ax_d.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig_d)

    # ==========================================================================
    # CASO 4: TABLA AGRUPADA EN INTERVALOS
    # ==========================================================================
    elif tipo_ejemplo == "Caso 4: Tabla Agrupada en Intervalos (n = 20 pacientes)":
        st.subheader("Caso 4: Datos Agrupados en Intervalos — Tiempos de espera en urgencias (n = 20)")
        datos_ej = pd.Series([12, 15, 16, 18, 19, 20, 21, 22, 22, 24, 25, 26, 28, 30, 31, 33, 35, 38, 42, 52])
        bins_ej = [12, 20, 28, 36, 44, 52]
        conteos_ej, _ = np.histogram(datos_ej, bins=bins_ej)

        col1, col2 = st.columns([1.15, 1])
        with col1:
            tabla_ej = pd.DataFrame({
                "Intervalo": ["[12, 20)", "[20, 28)", "[28, 36)", "[36, 44)", "[44, 52]"],
                "Marca (Xi)": [16, 24, 32, 40, 48],
                "fi": conteos_ej,
                "Fi": np.cumsum(conteos_ej),
                "fi · Xi": conteos_ej * np.array([16, 24, 32, 40, 48])
            })
            st.dataframe(tabla_ej, use_container_width=True, hide_index=True)

            st.markdown(r"""
            * **Media agrupada:** $\bar{x} = \frac{536}{20} = \mathbf{26.80\text{ min}}$
            * **Mediana agrupada ($\frac{n}{2} = 10 \rightarrow [20, 28)$):**
              $$Me = 20 + \left(\frac{10 - 5}{7}\right) \cdot 8 = \mathbf{25.71\text{ min}}$$
            * **Cuartil 3 ($Pos = 15 \rightarrow [28, 36)$):**
              $$Q_3 = 28 + \left(\frac{15 - 12}{5}\right) \cdot 8 = \mathbf{32.80\text{ min}}$$
            * **Moda agrupada ($[20, 28)$):**
              $$Mo = 20 + \left(\frac{7 - 5}{(7 - 5) + (7 - 5)}\right) \cdot 8 = \mathbf{24.00\text{ min}}$$
            """)
            st.info(
                "Al conservar los 20 tiempos originales, la media exacta es **26,45 min**. "
                "La media agrupada es **26,80 min** porque aproxima cada observación mediante "
                "la marca de su intervalo; agrupar facilita resumir, pero pierde precisión."
            )

        with col2:
            fig_ej, ax_ej = plt.subplots(figsize=(6, 4.2))
            ax_ej.hist(datos_ej, bins=bins_ej, edgecolor='black', color='#4c78a8', alpha=0.8)
            ax_ej.axvline(26.80, color='red', linestyle='--', linewidth=1.8, label='Media agrupada (26.80)')
            ax_ej.axvline(25.71, color='green', linestyle='-', linewidth=1.8, label='Mediana agrupada (25.71)')
            ax_ej.axvline(24.00, color='orange', linestyle=':', linewidth=2, label='Moda agrupada (24.00)')
            ax_ej.set_title("Histograma del Caso 4 (Datos Agrupados)")
            ax_ej.set_xlabel("Tiempo de espera (min)")
            ax_ej.set_ylabel("Frecuencia (fi)")
            ax_ej.legend()
            ax_ej.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig_ej)

    else:
        st.subheader("Caso 5: Describir variables categóricas sin tratarlas como números")
        st.markdown("""
        Una encuesta a **20 estudiantes** registra su modalidad de estudio y su satisfacción.
        La modalidad es **nominal** (no hay un orden natural); la satisfacción es **ordinal**
        (las categorías sí tienen orden). Los códigos de la tabla son únicamente etiquetas.
        """)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Modalidad de estudio (nominal)**")
            modalidad = pd.Series(
                ["Presencial"] * 9 + ["Virtual"] * 7 + ["Híbrida"] * 4,
                name="Modalidad"
            )
            freq_modalidad = modalidad.value_counts().reindex(
                ["Presencial", "Virtual", "Híbrida"], fill_value=0
            )
            tabla_modalidad = pd.DataFrame({
                "Categoría": freq_modalidad.index,
                "Frecuencia (fi)": freq_modalidad.values,
                "Porcentaje (%)": (freq_modalidad.values / len(modalidad) * 100).round(1)
            })
            st.dataframe(tabla_modalidad, use_container_width=True, hide_index=True)
            st.markdown("""
            **Interpretación:** la categoría modal es **Presencial**, con 9 de 20 estudiantes (45 %).
            No tiene sentido calcular una media de las categorías ni ordenar Presencial, Virtual e Híbrida
            por magnitud: son etiquetas sin jerarquía.
            """)
        with c2:
            st.markdown("**Satisfacción (ordinal)**")
            satisfaccion = pd.Series(
                ["Baja"] * 3 + ["Media"] * 8 + ["Alta"] * 9,
                name="Satisfacción"
            )
            orden = ["Baja", "Media", "Alta"]
            freq_satisfaccion = satisfaccion.value_counts().reindex(orden, fill_value=0)
            tabla_satisfaccion = pd.DataFrame({
                "Categoría ordenada": orden,
                "Frecuencia (fi)": freq_satisfaccion.values,
                "Frecuencia acumulada (Fi)": freq_satisfaccion.values.cumsum(),
                "Porcentaje (%)": (freq_satisfaccion.values / len(satisfaccion) * 100).round(1)
            })
            st.dataframe(tabla_satisfaccion, use_container_width=True, hide_index=True)
            st.markdown("""
            **Interpretación:** la categoría modal es **Alta** (45 %). La mediana ordinal es **Media**,
            porque las observaciones centrales (posiciones 10 y 11) pertenecen a esa categoría.
            No se promedian códigos para asignar una satisfacción media.
            """)

def _vista_practica(df: pd.DataFrame):
    cols_num = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_cat = df.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
    es_muestras_manuales = (
        set(df.columns) == {"Muestra", "Valor"}
        and "Muestra" in df
        and "Valor" in cols_num
        and df["Muestra"].nunique(dropna=True) > 1
    )
    cols_cat_disponibles = cols_cat + [
        c for c in cols_num
        if df[c].nunique(dropna=True) <= 8 and c not in cols_cat
    ]
    cols_cat_frecuencia = [
        columna for columna in cols_cat_disponibles
        if not (es_muestras_manuales and columna == "Muestra")
    ]

    sub1, sub2, sub3 = st.tabs([
        "📊 Medidas Resumen (Global o por Grupos)",
        "📋 Tablas de Frecuencias (Categóricas y Numéricas)",
        "📈 Gráficos Simples y Comparativos"
    ])

    # --- SUBPESTAÑA 1: MEDIDAS RESUMEN ---
    with sub1:
        if not cols_num:
            st.warning("La tabla actual no contiene variables numéricas.")
        else:
            modo = st.radio(
                "Alcance del resumen descriptivo:",
                ["Todas las variables numéricas", "Comparar grupos (Variable numérica agrupada por categoría)"],
                horizontal=True
            )
            if modo == "Todas las variables numéricas":
                resumen = {c: calcular_estadisticos_completos(df[c]) for c in cols_num}
                st.dataframe(pd.DataFrame(resumen).astype(str), use_container_width=True)
                registrar_resultado_analisis(
                    "m1_desc",
                    "Resumen descriptivo de variables numéricas",
                    {
                        columna: ", ".join(
                            f"{medida}: {valor}" for medida, valor in medidas.items()
                        )
                        for columna, medidas in resumen.items()
                    },
                    "Las medidas resumen centro, posición y variabilidad; interprételas junto con los gráficos y el contexto."
                )
            else:
                if not cols_cat_disponibles:
                    st.info("No hay variables categóricas disponibles para agrupar.")
                else:
                    c1, c2 = st.columns(2)
                    vy = c1.selectbox("Variable numérica:", cols_num, key="m1_vy")
                    vg = c2.selectbox(
                        "Agrupar por:",
                        cols_cat_disponibles,
                        help="Incluye columnas numéricas con pocos valores; confirme que sus códigos representan categorías.",
                        key="m1_vg"
                    )
                    grupos_res = {str(k): calcular_estadisticos_completos(sub[vy]) for k, sub in df.groupby(vg, dropna=False)}
                    st.dataframe(pd.DataFrame(grupos_res), use_container_width=True)
                    registrar_resultado_analisis(
                        "m1_desc",
                        f"Resumen de {vy} por {vg}",
                        {
                            grupo: ", ".join(
                                f"{medida}: {valor}" for medida, valor in medidas.items()
                            )
                            for grupo, medidas in grupos_res.items()
                        },
                        "Compare centro y dispersión entre grupos sin asumir que una diferencia descriptiva demuestra causalidad."
                    )

    configuracion_intervalos = None

    # --- SUBPESTAÑA 2: TABLAS DE FRECUENCIAS (DISCRETA VS. INTERVALOS) ---
    with sub2:
        if es_muestras_manuales:
            with st.expander("Ver tamaño de cada muestra cargada"):
                tamanos_muestras = (
                    df["Muestra"].value_counts(dropna=False)
                    .rename_axis("Muestra")
                    .reset_index(name="n")
                )
                st.dataframe(tamanos_muestras, use_container_width=True, hide_index=True)

        if cols_cat_frecuencia:
            st.subheader("Tabla de frecuencias para variables categóricas")
            var_cat_freq = st.selectbox(
                "Seleccione una variable categórica:",
                cols_cat_frecuencia,
                help="Las columnas numéricas con pocos valores se incluyen como posibles códigos categóricos; compruebe su significado.",
                key="m1_cat_freq"
            )
            conteo_cat = df[var_cat_freq].astype("object").fillna("Sin dato").value_counts(dropna=False)
            tabla_cat = pd.DataFrame({
                "Categoría": conteo_cat.index.astype(str),
                "Frecuencia absoluta (fi)": conteo_cat.values,
                "Frecuencia relativa (hi)": (conteo_cat.values / len(df)).round(4),
                "Porcentaje (%)": (conteo_cat.values / len(df) * 100).round(2)
            })
            st.dataframe(tabla_cat, use_container_width=True, hide_index=True)
            registrar_resultado_analisis(
                "m1_desc",
                f"Frecuencias de {var_cat_freq}",
                {
                    str(fila["Categoría"]): f"{fila['Frecuencia absoluta (fi)']} ({fila['Porcentaje (%)']}%)"
                    for _, fila in tabla_cat.iterrows()
                },
                "La categoría con mayor frecuencia es la moda. No calcule medias sobre códigos nominales."
            )
            st.caption(
                "No se presenta frecuencia acumulada porque esta variable se trata como nominal. "
                "Si las categorías tienen orden, establezca ese orden antes de interpretar cuantiles."
            )

        if not cols_num:
            if not cols_cat_frecuencia and not es_muestras_manuales:
                st.warning("La tabla no contiene variables numéricas ni categóricas.")
            else:
                st.info("Este conjunto contiene variables categóricas; se muestra su tabla de frecuencias.")
        else:
            c_var, c_tipo = st.columns([1, 1.5])
            v_freq = c_var.selectbox("Variable numérica a tabular:", cols_num, key="m1_vfreq")
            grupo_columna = None
            grupo_seleccionado = None
            alcance_frecuencias = "Todas las observaciones combinadas (global)"
            columnas_grupo_frecuencias = [
                columna for columna in cols_cat_disponibles if columna != v_freq
            ]
            if columnas_grupo_frecuencias:
                alcance_frecuencias = st.radio(
                    "Alcance de la tabla numérica:",
                    [
                        "Por muestra / grupo independiente",
                        "Todas las observaciones combinadas (global)",
                    ],
                    index=0 if es_muestras_manuales else 1,
                    horizontal=True,
                    key="m1_alcance_frecuencias",
                )
                if alcance_frecuencias.startswith("Por muestra"):
                    grupo_columna = st.selectbox(
                        "Columna de muestra / grupo:",
                        columnas_grupo_frecuencias,
                        index=(
                            columnas_grupo_frecuencias.index("Muestra")
                            if es_muestras_manuales and "Muestra" in columnas_grupo_frecuencias
                            else 0
                        ),
                        key="m1_grupo_frecuencias",
                    )
                    grupos_disponibles = df[grupo_columna].dropna().unique().tolist()
                    if not grupos_disponibles:
                        st.warning("La columna seleccionada no contiene grupos válidos.")
                        grupo_seleccionado = None
                    else:
                        grupo_seleccionado = st.selectbox(
                            "Ver muestra / grupo:",
                            grupos_disponibles,
                            format_func=str,
                            key="m1_grupo_actual_frecuencias",
                        )
            serie = _serie_numerica_por_grupo(
                df,
                v_freq,
                grupo_columna,
                grupo_seleccionado,
            )
            contexto_grupo = (
                f" por {grupo_columna} = {grupo_seleccionado}"
                if grupo_columna is not None and grupo_seleccionado is not None
                else ""
            )
            n = len(serie)
            n_unicos = serie.nunique()

            sugerencia_idx = 0 if n_unicos <= 15 else 1
            tipo_tabla = c_tipo.radio(
                f"Modo de agrupación ({n_unicos} valores distintos detectados):",
                [
                    "Tabla Discreta (Valores puntuales xi sin intervalos)",
                    "Tabla Continua (Intervalos de clase - Regla de Sturges)"
                ],
                index=sugerencia_idx,
                horizontal=True
            )

            if n >= 2:
                # --------------------------------------------------------------
                # MODO A: TABLA DISCRETA SIN INTERVALOS + CALCULADORA DE CUANTILES
                # --------------------------------------------------------------
                if tipo_tabla == "Tabla Discreta (Valores puntuales xi sin intervalos)":
                    conteos_serie = serie.value_counts().sort_index()
                    valores_u = conteos_serie.index.to_numpy()
                    fi_arr = conteos_serie.values
                    Fi_arr = np.cumsum(fi_arr)
                    hi_arr = fi_arr / n
                    Hi_arr = np.cumsum(hi_arr)

                    df_disc = pd.DataFrame({
                        "Valor (xi)": valores_u,
                        "Frec. Absoluta (fi)": fi_arr,
                        "Frec. Acumulada (Fi)": Fi_arr,
                        "Frec. Relativa (hi)": np.round(hi_arr, 4),
                        "Frec. Rel. Acum. (Hi)": np.round(Hi_arr, 4),
                        "Porcentaje (%)": np.round(hi_arr * 100, 2),
                        "fi · xi": np.round(fi_arr * valores_u, 4)
                    })

                    col_t, col_g = st.columns([1.2, 1])
                    with col_t:
                        st.dataframe(df_disc, use_container_width=True, hide_index=True)

                        # Indicadores calculados desde la tabla discreta
                        media_tab = float(np.sum(fi_arr * valores_u) / n)
                        mediana_tab, _, exp_med = calcular_cuantil_tabla_discreta(valores_u, Fi_arr, n, 0.5)
                        max_fi = int(np.max(fi_arr))
                        modas_tab = valores_u[fi_arr == max_fi]
                        moda_tab_str = ", ".join([f"{m:.4g}" for m in modas_tab[:4]])
                        dm_tab = float(np.sum(fi_arr * np.abs(valores_u - media_tab)) / n)
                        var_tab = float(np.sum(fi_arr * (valores_u - media_tab) ** 2) / (n - 1))

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Media (x̄)", f"{media_tab:.4g}")
                        m2.metric("Mediana (Me)", f"{mediana_tab:.4g}")
                        m3.metric("Moda (Mo)", moda_tab_str)
                        m4.metric("Desv. Estándar (s)", f"{math.sqrt(var_tab):.4g}")
                        st.caption(
                            f"n = {n} · Rango = "
                            f"{float(np.max(valores_u) - np.min(valores_u)):.4g}"
                        )
                        q1_tab, _, _ = calcular_cuantil_tabla_discreta(valores_u, Fi_arr, n, 0.25)
                        q3_tab, _, _ = calcular_cuantil_tabla_discreta(valores_u, Fi_arr, n, 0.75)
                        s_tab = math.sqrt(var_tab)
                        medidas_discretas = [
                            ("Desviación media", dm_tab),
                            ("Varianza muestral", var_tab),
                            ("Error estándar", s_tab / math.sqrt(n)),
                            ("Coeficiente de variación (%)", s_tab / abs(media_tab) * 100 if media_tab else np.nan),
                            ("Mínimo", float(np.min(valores_u))),
                            ("Máximo", float(np.max(valores_u))),
                            ("Rango", float(np.max(valores_u) - np.min(valores_u))),
                            ("Q1", q1_tab),
                            ("Q3", q3_tab),
                            ("IQR", q3_tab - q1_tab)
                        ]
                        for inicio in range(0, len(medidas_discretas), 5):
                            cols_medidas = st.columns(5)
                            for columna, (nombre_medida, valor_medida) in zip(
                                cols_medidas, medidas_discretas[inicio:inicio + 5]
                            ):
                                columna.metric(
                                    nombre_medida,
                                    f"{valor_medida:.4g}" if np.isfinite(valor_medida) else "N/D"
                                )
                        registrar_resultado_analisis(
                            "m1_desc",
                            f"Tabla discreta de {v_freq}{contexto_grupo}",
                            {
                                "n": n,
                                "Media ponderada": f"{media_tab:.4g}",
                                "Mediana": f"{mediana_tab:.4g}",
                                "Moda": moda_tab_str,
                                "Desviación media": f"{dm_tab:.4g}",
                                "Varianza muestral": f"{var_tab:.4g}",
                                "Desviación estándar": f"{math.sqrt(var_tab):.4g}",
                                "Error estándar": f"{s_tab / math.sqrt(n):.4g}",
                                "Q1": f"{q1_tab:.4g}",
                                "Q3": f"{q3_tab:.4g}",
                                "IQR": f"{q3_tab - q1_tab:.4g}",
                                "Rango": f"{np.max(valores_u) - np.min(valores_u):.4g}"
                            },
                            "Las medidas se calcularon ponderando cada valor por su frecuencia absoluta."
                        )

                    with col_g:
                        fig, ax = plt.subplots(figsize=(6, 4))
                        ax.bar(valores_u.astype(str), fi_arr, color='#2b5c8f', edgecolor='black', alpha=0.85)
                        ax.set_title(f"Frecuencias Puntuales de {v_freq}")
                        ax.set_xlabel(v_freq)
                        ax.set_ylabel("Frecuencia Absoluta (fi)")
                        if len(valores_u) > 10:
                            plt.xticks(rotation=45)
                        ax.grid(True, linestyle='--', alpha=0.3)
                        st.pyplot(fig)

                    st.divider()
                    st.subheader("🎯 Calculadora Interactiva de Posición en Tabla Discreta (Qk, Dk, Pk)")
                    cc1, cc2 = st.columns([1, 2])
                    familia_c = cc1.selectbox("Medida de posición:", ["Cuartil (Qk)", "Decil (Dk)", "Percentil (Pk)"])
                    if familia_c == "Cuartil (Qk)":
                        k_pos = cc1.slider("Seleccione k (1 a 3):", 1, 3, 1)
                        frac = k_pos / 4.0
                        etiqueta_c = f"Q_{k_pos}"
                    elif familia_c == "Decil (Dk)":
                        k_pos = cc1.slider("Seleccione k (1 a 9):", 1, 9, 5)
                        frac = k_pos / 10.0
                        etiqueta_c = f"D_{k_pos}"
                    else:
                        k_pos = cc1.slider("Seleccione k (1 a 99):", 1, 99, 75)
                        frac = k_pos / 100.0
                        etiqueta_c = f"P_{{{k_pos}}}"

                    val_c, _, exp_c = calcular_cuantil_tabla_discreta(valores_u, Fi_arr, n, frac)
                    cc2.success(f"**Resultado de ${etiqueta_c} = {val_c:.4g}$**\n\n{exp_c}")

                # --------------------------------------------------------------
                # MODO B: TABLA CONTINUA EN INTERVALOS (REGLA DE STURGES)
                # --------------------------------------------------------------
                else:
                    xmin, xmax = float(serie.min()), float(serie.max())
                    rango = xmax - xmin
                    k_sturges = max(2, round(1 + 3.322 * math.log10(n)))

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("n (Datos)", n)
                    c2.metric("Rango (R)", f"{rango:.4g}")
                    c3.metric("k sugerido (Sturges)", k_sturges)
                    k_sel = st.slider("Ajustar número de intervalos (k):", 2, min(30, max(5, n)), min(k_sturges, max(2, n)))
                    ancho = rango / k_sel if rango > 0 else 1.0
                    c4.metric("Ancho de clase (A)", f"{ancho:.4g}")

                    if rango > 0:
                        bins = np.linspace(xmin, xmax, k_sel + 1)
                    else:
                        bins = xmin + np.arange(k_sel + 1) - k_sel / 2
                    conteos, bordes = np.histogram(serie, bins=bins)
                    etiquetas_intervalos = [
                        f"[{bordes[i]:.2f}, {bordes[i + 1]:.2f}{']' if i == k_sel - 1 else ')'}"
                        for i in range(k_sel)
                    ]
                    configuracion_intervalos = {
                        "variable": v_freq,
                        "bordes": bordes,
                        "conteos": conteos,
                        "etiquetas": etiquetas_intervalos,
                        "grupo_columna": grupo_columna,
                        "grupo_seleccionado": grupo_seleccionado,
                    }

                    filas = []
                    f_ac, h_ac = 0, 0.0
                    for i in range(k_sel):
                        fi = int(conteos[i])
                        f_ac += fi
                        hi = fi / n
                        h_ac += hi
                        filas.append({
                            "Clase": i + 1,
                            "Intervalo": etiquetas_intervalos[i],
                            "Marca (Xi)": round((bordes[i] + bordes[i+1]) / 2, 4),
                            "fi": fi,
                            "Fi": f_ac,
                            "hi": round(hi, 4),
                            "Hi": round(h_ac, 4),
                            "Porcentaje (%)": round(hi * 100, 2)
                        })
                    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

                    est_intervalos = calcular_estadisticos_intervalos(bordes, conteos)
                    registrar_resultado_analisis(
                        "m1_desc",
                        f"Medidas estimadas en intervalos para {v_freq}{contexto_grupo}",
                        est_intervalos,
                        "Estas medidas son aproximadas: usan marcas de clase e interpolación, y no sustituyen los resultados exactos obtenidos con los datos individuales."
                    )
                    st.markdown("#### Medidas estimadas desde los intervalos")
                    st.caption(
                        "Son aproximaciones: usan la marca de clase para representar cada intervalo "
                        "y suponen una distribución uniforme dentro de la clase para interpolar cuantiles."
                    )
                    metricas_intervalos = [
                        ("Media", est_intervalos["Media estimada"]),
                        ("Mediana", est_intervalos["Mediana estimada"]),
                        ("Moda", est_intervalos["Moda estimada"]),
                        ("Desv. media", est_intervalos["Desviación media estimada"]),
                        ("Desv. estándar", est_intervalos["Desviación estándar estimada"]),
                        ("Varianza muestral", est_intervalos["Varianza estimada (muestral)"]),
                        ("Error estándar", est_intervalos["Error estándar estimado"]),
                        ("CV (%)", est_intervalos["Coeficiente de variación (%)"]),
                        ("Q1", est_intervalos["Q1 estimado"]),
                        ("Q3", est_intervalos["Q3 estimado"]),
                        ("IQR", est_intervalos["IQR estimado"]),
                        ("Asimetría", est_intervalos["Asimetría estimada"]),
                        ("Curtosis (exceso)", est_intervalos["Curtosis estimada (exceso)"]),
                        ("Rango", est_intervalos["Rango observado"])
                    ]
                    for inicio in range(0, len(metricas_intervalos), 5):
                        columnas_metricas = st.columns(5)
                        for columna, (etiqueta, valor) in zip(
                            columnas_metricas, metricas_intervalos[inicio:inicio + 5]
                        ):
                            columna.metric(etiqueta, f"{valor:.4g}" if np.isfinite(valor) else "N/D")
                    tipo_cuantil = st.selectbox(
                        "Cuantil agrupado a estimar:",
                        ["Cuartil", "Decil", "Percentil"],
                        key="m1_tipo_cuantil_intervalos"
                    )
                    c_k, c_resultado = st.columns([1, 3])
                    if tipo_cuantil == "Cuartil":
                        k_c = c_k.slider("k:", 1, 3, 1, key="m1_k_c_intervalos")
                        frac_c = k_c / 4
                        etiqueta_c = f"Q{k_c}"
                    elif tipo_cuantil == "Decil":
                        k_c = c_k.slider("k:", 1, 9, 5, key="m1_k_d_intervalos")
                        frac_c = k_c / 10
                        etiqueta_c = f"D{k_c}"
                    else:
                        k_c = c_k.slider("k:", 1, 99, 75, key="m1_k_p_intervalos")
                        frac_c = k_c / 100
                        etiqueta_c = f"P{k_c}"
                    resultado_c = calcular_cuantil_intervalos(bordes, conteos, frac_c)
                    c_resultado.info(
                        f"**{etiqueta_c} agrupado estimado = {resultado_c:.4g}**. "
                        "La estimación usa interpolación dentro de la clase que contiene la posición."
                    )

                    fig, ax = plt.subplots(figsize=(9, 4))
                    ax.hist(serie, bins=bins, edgecolor='black', color='#4c78a8', alpha=0.75, label='Histograma')
                    ax.plot([f["Marca (Xi)"] for f in filas], conteos, color='#e45756', marker='o', linewidth=2, label='Polígono de frecuencias')
                    ax.set_title(f"Histograma y Polígono de {v_freq} (k = {k_sel})")
                    ax.set_xlabel(v_freq)
                    ax.set_ylabel("Frecuencia (fi)")
                    ax.legend()
                    ax.grid(True, linestyle='--', alpha=0.3)
                    st.pyplot(fig)
            else:
                st.info("Se necesitan al menos dos observaciones numéricas válidas para construir la tabla.")

    # --- SUBPESTAÑA 3: GRÁFICOS SIMPLES Y COMPARATIVOS ---
    with sub3:
        opciones_graficos = []
        if cols_num:
            opciones_graficos.extend([
                "Diagrama de Cajas Comparativo (Boxplot Simple o Agrupado)",
                "Histograma y Densidad (KDE)",
                "Polígono de Frecuencias",
                "Ojiva (Frecuencia Acumulada)",
            ])
        if cols_cat_disponibles:
            opciones_graficos.extend([
                "Barras de Frecuencia Categórica",
                "Diagrama de Pareto",
            ])
        if len(cols_cat_disponibles) >= 2 or (cols_num and cols_cat_disponibles):
            opciones_graficos.append(
                "Diagrama de Barras Agrupadas (Comparar 2 o más muestras/categorías)"
            )
        if cols_cat_disponibles or configuracion_intervalos is not None:
            opciones_graficos.append("Diagrama Circular / Pastel")
        if len(cols_num) >= 2:
            opciones_graficos.append("Diagrama de Dispersión (2 variables numéricas)")

        if not opciones_graficos:
            st.info("No hay variables compatibles para construir gráficos con los datos actuales.")
        else:
            grafico = st.selectbox(
                "Seleccione el diagrama que desea proyectar:",
                opciones_graficos
            )
            fig, ax = plt.subplots(figsize=(9.5, 4.8))
            mostrar_grafico = True

        if opciones_graficos and grafico == "Barras de Frecuencia Categórica":
            variable_cat = st.selectbox("Variable categórica:", cols_cat_disponibles, key="bar_cat")
            vc = df[variable_cat].astype("object").fillna("Sin dato").value_counts()
            ax.bar(vc.index.astype(str), vc.values, color="#4c78a8", edgecolor="black")
            ax.set_title("Frecuencia por categoría")
            ax.set_ylabel("Frecuencia absoluta")
            plt.xticks(rotation=25, ha="right")

        elif opciones_graficos and grafico == "Diagrama de Pareto":
            variable_cat = st.selectbox("Variable categórica:", cols_cat_disponibles, key="pareto_cat")
            vc = df[variable_cat].astype("object").fillna("Sin dato").value_counts()
            vc = vc.head(15)
            ax.bar(vc.index.astype(str), vc.values, color="#4c78a8", edgecolor="black")
            ax.set_title("Diagrama de Pareto")
            ax.set_ylabel("Frecuencia absoluta")
            ax.tick_params(axis="x", rotation=25)
            ax_pct = ax.twinx()
            acumulado_pct = vc.cumsum() / vc.sum() * 100
            ax_pct.plot(
                np.arange(len(vc)),
                acumulado_pct.values,
                color="#e45756",
                marker="o",
                linewidth=2
            )
            ax_pct.set_ylabel("Porcentaje acumulado (%)")
            ax_pct.set_ylim(0, 105)
            ax_pct.axhline(80, color="gray", linestyle="--", linewidth=1)

        elif opciones_graficos and grafico in ("Polígono de Frecuencias", "Ojiva (Frecuencia Acumulada)"):
            vx = st.selectbox("Variable numérica:", cols_num, key="poly_num")
            columnas_grupo_grafico = [
                columna for columna in cols_cat_disponibles if columna != vx
            ]
            grupo_columna_grafico = None
            grupo_seleccionado_grafico = None
            df_grafico = df
            if columnas_grupo_grafico:
                alcance_grafico = st.radio(
                    "Alcance del gráfico:",
                    ["Por muestra / grupo independiente", "Todas las observaciones combinadas (global)"],
                    index=0 if es_muestras_manuales else 1,
                    horizontal=True,
                    key="m1_alcance_poligono",
                )
                if alcance_grafico.startswith("Por muestra"):
                    grupo_columna_grafico = st.selectbox(
                        "Columna de muestra / grupo:",
                        columnas_grupo_grafico,
                        index=(
                            columnas_grupo_grafico.index("Muestra")
                            if es_muestras_manuales and "Muestra" in columnas_grupo_grafico
                            else 0
                        ),
                        key="m1_grupo_poligono",
                    )
                    grupos_grafico = df[grupo_columna_grafico].dropna().unique().tolist()
                    if grupos_grafico:
                        grupo_seleccionado_grafico = st.selectbox(
                            "Ver muestra / grupo:",
                            grupos_grafico,
                            format_func=str,
                            key="m1_grupo_actual_poligono",
                        )
                        df_grafico = df.loc[
                            df[grupo_columna_grafico] == grupo_seleccionado_grafico
                        ]
                    else:
                        df_grafico = df.iloc[0:0]
            valores = _serie_numerica_por_grupo(
                df_grafico,
                vx,
            ).to_numpy(dtype=float)
            if len(valores) < 2 or np.min(valores) == np.max(valores):
                st.warning("Se necesitan al menos dos valores numéricos distintos para construir este gráfico.")
                mostrar_grafico = False
            else:
                usa_intervalos_tabla = (
                    configuracion_intervalos is not None
                    and vx == configuracion_intervalos["variable"]
                    and grupo_columna_grafico == configuracion_intervalos.get("grupo_columna")
                    and grupo_seleccionado_grafico
                    == configuracion_intervalos.get("grupo_seleccionado")
                )
                if usa_intervalos_tabla:
                    conteos_g = configuracion_intervalos["conteos"]
                    bordes_g = configuracion_intervalos["bordes"]
                    st.caption("Se reutilizan los intervalos seleccionados en la tabla de frecuencias.")
                else:
                    k_sturges = max(2, round(1 + 3.322 * math.log10(len(valores))))
                    k_maximo = min(30, max(5, len(valores)))
                    nb = st.slider(
                        "Número de intervalos:",
                        2,
                        k_maximo,
                        min(k_sturges, k_maximo),
                        key="poly_bins"
                    )
                    conteos_g, bordes_g = np.histogram(valores, bins=nb)
                k_grafico = len(conteos_g)
                rango_grafico = float(np.max(valores) - np.min(valores))
                ancho_grafico = (
                    float(np.mean(np.diff(bordes_g)))
                    if len(bordes_g) > 1
                    else 0.0
                )
                m_n, m_rango, m_k, m_ancho = st.columns(4)
                m_n.metric("n (muestra)", len(valores))
                m_rango.metric("Rango", f"{rango_grafico:.4g}")
                m_k.metric(
                    "k (Sturges / usado)",
                    f"{max(2, round(1 + 3.322 * math.log10(len(valores))))} / {k_grafico}",
                )
                m_ancho.metric("Ancho de clase", f"{ancho_grafico:.4g}")
                marcas_g = (bordes_g[:-1] + bordes_g[1:]) / 2
                if grafico == "Polígono de Frecuencias":
                    ax.plot(marcas_g, conteos_g, marker="o", color="#4c78a8", linewidth=2)
                    ax.set_title(f"Polígono de frecuencias de {vx}")
                    ax.set_ylabel("Frecuencia absoluta")
                else:
                    acumulada_g = np.r_[0, np.cumsum(conteos_g)]
                    x_suave, acumulada_suave = _curva_ojiva_suavizada(bordes_g, conteos_g)
                    ax.plot(x_suave, acumulada_suave, color="#e45756", linewidth=2.5)
                    ax.scatter(bordes_g, acumulada_g, color="#e45756", s=24, zorder=3)
                    ax.set_title(f"Ojiva suavizada de {vx}")
                    ax.set_ylabel("Frecuencia acumulada")
                    st.caption(
                        "Curva interpolada de forma monótona entre los límites de clase; "
                        "los puntos muestran las frecuencias acumuladas observadas."
                    )
                ax.set_xlabel(vx)

        elif opciones_graficos and grafico == "Diagrama de Cajas Comparativo (Boxplot Simple o Agrupado)":
            c1, c2, c3 = st.columns(3)
            vy = c1.selectbox("Variable numérica (Y):", cols_num, key="bx_y")
            vx = c2.selectbox("Agrupar por (X):", ["Ninguna"] + cols_cat_disponibles, key="bx_x")
            vhue = c3.selectbox("Subdividir por color (opcional):", ["Ninguna"] + cols_cat_disponibles, key="bx_hue")

            if vx == "Ninguna":
                sns.boxplot(y=df[vy], color='#72b7b2', ax=ax, showmeans=True,
                            meanprops={"marker": "D", "markerfacecolor": "red", "markeredgecolor": "black"})
                ax.set_title(f"Boxplot de {vy} (Rombo rojo = Media)")
            else:
                top_x = df[vx].value_counts().head(10).index
                df_sub = df[df[vx].isin(top_x)]
                if vhue != "Ninguna" and vhue != vx:
                    top_h = df_sub[vhue].value_counts().head(5).index
                    df_sub = df_sub[df_sub[vhue].isin(top_h)]
                    sns.boxplot(data=df_sub, x=vx, y=vy, hue=vhue, palette='Set2', ax=ax)
                else:
                    sns.boxplot(data=df_sub, x=vx, y=vy, hue=vx, palette='Set2', legend=False, ax=ax, showmeans=True,
                                meanprops={"marker": "D", "markerfacecolor": "red", "markeredgecolor": "black"})
                ax.set_title(f"Comparación de {vy} por {vx}")
                plt.xticks(rotation=25)

        elif opciones_graficos and grafico == "Diagrama de Barras Agrupadas (Comparar 2 o más muestras/categorías)":
            modos_bar = []
            if len(cols_cat_disponibles) >= 2:
                modos_bar.append("Frecuencias de dos variables categóricas")
            if cols_num and cols_cat_disponibles:
                modos_bar.append("Promedio de una variable numérica agrupada por categorías")
            modo_bar = st.radio(
                "Tipo de comparación en barras agrupadas:",
                modos_bar,
                horizontal=True
            )
            if modo_bar == "Frecuencias de dos variables categóricas":
                c1, c2, c3 = st.columns(3)
                cat1 = c1.selectbox("Categoría principal (Eje X):", cols_cat_disponibles, index=0, key="bg_c1")
                cat2 = c2.selectbox("Subgrupo comparativo (Color):", [c for c in cols_cat_disponibles if c != cat1], key="bg_c2")
                apilado = c3.checkbox("Apilar barras (Stacked)", value=False)

                top1 = df[cat1].value_counts().head(8).index
                top2 = df[cat2].value_counts().head(5).index
                ct = pd.crosstab(df[df[cat1].isin(top1)][cat1], df[df[cat2].isin(top2)][cat2])
                ct.plot(kind='bar', stacked=apilado, ax=ax, colormap='Set2', edgecolor='black')
                ax.set_title(f"Diagrama de Barras Agrupadas: {cat1} vs. {cat2}")
                ax.set_ylabel("Frecuencia (n)")
                plt.xticks(rotation=25)
            else:
                c1, c2, c3 = st.columns(3)
                vy = c1.selectbox("Variable numérica (Promedio Y):", cols_num, key="bgm_y")
                cat1 = c2.selectbox("Categoría Eje X:", cols_cat_disponibles, key="bgm_x")
                cat2 = c3.selectbox("Subgrupo (Color - opcional):", ["Ninguna"] + [c for c in cols_cat_disponibles if c != cat1], key="bgm_h")

                top1 = df[cat1].value_counts().head(8).index
                df_sub = df[df[cat1].isin(top1)]
                if cat2 == "Ninguna":
                    sns.barplot(data=df_sub, x=cat1, y=vy, hue=cat1, palette='viridis', legend=False, errorbar=('ci', 95), ax=ax)
                else:
                    top2 = df_sub[cat2].value_counts().head(5).index
                    df_sub = df_sub[df_sub[cat2].isin(top2)]
                    sns.barplot(data=df_sub, x=cat1, y=vy, hue=cat2, palette='Set2', errorbar=('ci', 95), ax=ax)
                ax.set_title(f"Promedio de {vy} por {cat1} (Barras con IC 95%)")
                plt.xticks(rotation=25)

        elif opciones_graficos and grafico == "Histograma y Densidad (KDE)":
            comparar_muestras = st.radio(
                "Modo de visualización KDE:",
                ["Una sola variable", "Comparar muestras (2 o 3)"],
                horizontal=True,
                key="hk_mode_23"
            ) == "Comparar muestras (2 o 3)"
            datos_comparacion = None
            etiquetas_muestras = []
            grupo_columna_kde = None
            grupo_seleccionado_kde = None

            if comparar_muestras:
                n_comparaciones = st.radio(
                    "Número de muestras:",
                    [2, 3],
                    horizontal=True,
                    key="hk_n_comparisons_23",
                )
                origenes = [
                    "Una variable numérica + agrupación",
                    "Seleccionar columnas numéricas",
                    "Ingresar muestras manuales",
                ]
                origen = st.radio(
                    "¿Cómo vienen los grupos?",
                    origenes,
                    horizontal=True,
                    key="hk_source_format"
                )

                if origen == "Una variable numérica + agrupación":
                    if not cols_cat_disponibles:
                        vx = cols_num[0]
                        st.warning("El archivo no contiene una columna categórica de agrupación.")
                    else:
                        c_variable, c_grupo = st.columns(2)
                        vx = c_variable.selectbox(
                            "Variable numérica:",
                            cols_num,
                            key="hk_x_by_group",
                        )
                        variable_grupo = c_grupo.selectbox(
                            "Columna categórica de agrupación:",
                            cols_cat_disponibles,
                            key="hk_group_variable",
                        )
                        categorias = df[variable_grupo].dropna().unique().tolist()
                        if len(categorias) < n_comparaciones:
                            st.warning(
                                f"Se requieren al menos {n_comparaciones} categorías no vacías "
                                "para esta comparación."
                            )
                        else:
                            categorias_seleccionadas = st.multiselect(
                                "Grupos a comparar:",
                                categorias,
                                default=categorias[:n_comparaciones],
                                format_func=str,
                                key="hk_groups_selected",
                            )
                            if len(categorias_seleccionadas) != n_comparaciones:
                                st.info(f"Seleccione exactamente {n_comparaciones} grupos.")
                            else:
                                datos_comparacion = [
                                    df.loc[df[variable_grupo] == categoria, vx]
                                    .dropna().to_numpy(dtype=float)
                                    for categoria in categorias_seleccionadas
                                ]
                                datos_comparacion = [
                                    muestra[np.isfinite(muestra)]
                                    for muestra in datos_comparacion
                                ]
                                etiquetas_muestras = [
                                    f"{variable_grupo}: {categoria}"
                                    for categoria in categorias_seleccionadas
                                ]
                elif origen == "Seleccionar columnas numéricas":
                    columnas_seleccionadas = st.multiselect(
                        "Columnas numéricas (seleccione la cantidad indicada):",
                        cols_num,
                        default=cols_num[:n_comparaciones],
                        key="hk_numeric_columns",
                    )
                    if len(columnas_seleccionadas) != n_comparaciones:
                        st.info(f"Seleccione exactamente {n_comparaciones} columnas.")
                    else:
                        vx = columnas_seleccionadas[0]
                        datos_comparacion = [
                            df[columna].dropna().to_numpy(dtype=float)
                            for columna in columnas_seleccionadas
                        ]
                        datos_comparacion = [
                            muestra[np.isfinite(muestra)]
                            for muestra in datos_comparacion
                        ]
                        etiquetas_muestras = columnas_seleccionadas
                else:
                    columnas_muestras = st.columns(n_comparaciones)
                    datos_manuales = []
                    nombres_manuales = []
                    error_datos = False
                    for indice, columna in enumerate(columnas_muestras):
                        etiqueta = f"Muestra {chr(65 + indice)}"
                        texto = columna.text_area(
                            f"Datos de {etiqueta} (coma, espacio o punto y coma):",
                            placeholder="12, 15, 16, 18, 20",
                            key=f"hk_manual_{indice}"
                        )
                        nombres_manuales.append(etiqueta)
                        if texto.strip():
                            try:
                                datos_manuales.append(
                                    np.asarray(_parsear_datos_kde(texto), dtype=float)
                                )
                            except ValueError as exc:
                                st.error(f"{etiqueta}: {exc}")
                                error_datos = True
                        else:
                            error_datos = True
                    if not error_datos and len(datos_manuales) == n_comparaciones:
                        datos_comparacion = datos_manuales
                        etiquetas_muestras = nombres_manuales

                if datos_comparacion is not None:
                    valores = pd.Series(datos_comparacion[0], dtype=float)
                    if origen == "Ingresar muestras manuales":
                        vx = etiquetas_muestras[0]
                else:
                    valores = pd.Series(dtype=float)
                    vx = cols_num[0]
            else:
                vx = st.selectbox("Variable numérica:", cols_num, key="hk_x")
                columnas_grupo_kde = [
                    columna for columna in cols_cat_disponibles if columna != vx
                ]
                df_kde = df
                if columnas_grupo_kde:
                    alcance_kde = st.radio(
                        "Datos para el histograma y la densidad:",
                        ["Una muestra / grupo", "Todas las observaciones combinadas (global)"],
                        index=0 if es_muestras_manuales else 1,
                        horizontal=True,
                        key="hk_alcance_muestra",
                    )
                    if alcance_kde == "Una muestra / grupo":
                        grupo_columna_kde = st.selectbox(
                            "Columna de muestra / grupo:",
                            columnas_grupo_kde,
                            index=(
                                columnas_grupo_kde.index("Muestra")
                                if es_muestras_manuales and "Muestra" in columnas_grupo_kde
                                else 0
                            ),
                            key="hk_grupo_variable_individual",
                        )
                        categorias_kde = df[grupo_columna_kde].dropna().unique().tolist()
                        if categorias_kde:
                            grupo_seleccionado_kde = st.selectbox(
                                "Ver muestra / grupo:",
                                categorias_kde,
                                format_func=str,
                                key="hk_grupo_individual",
                            )
                            df_kde = df.loc[
                                df[grupo_columna_kde] == grupo_seleccionado_kde
                            ]
                        else:
                            df_kde = df.iloc[0:0]
                valores = _serie_numerica_por_grupo(
                    df_kde,
                    vx,
                )
                etiquetas_muestras = [vx]

            if comparar_muestras and datos_comparacion is not None:
                valores = pd.Series(datos_comparacion[0], dtype=float)

            if comparar_muestras and datos_comparacion is not None and not all(
                len(muestra) > 1 and np.unique(muestra).size > 1
                for muestra in datos_comparacion
            ):
                st.warning(
                    "Cada muestra necesita al menos dos valores numéricos distintos "
                    "para estimar y comparar densidades."
                )
                datos_comparacion = None
                valores = pd.Series(dtype=float)

            if valores.empty:
                if comparar_muestras and datos_comparacion is None:
                    st.info("Ingrese dos muestras o seleccione dos grupos para construir la comparación.")
                else:
                    st.warning(f"La variable {vx} no tiene valores numéricos válidos.")
                mostrar_grafico = False
            else:
                usa_intervalos_tabla = (
                    not comparar_muestras
                    and configuracion_intervalos is not None
                    and vx == configuracion_intervalos["variable"]
                    and grupo_columna_kde == configuracion_intervalos.get("grupo_columna")
                    and grupo_seleccionado_kde
                    == configuracion_intervalos.get("grupo_seleccionado")
                )
                if usa_intervalos_tabla:
                    bins_hist = configuracion_intervalos["bordes"]
                    st.caption("Se reutilizan los intervalos seleccionados en la tabla de frecuencias.")
                else:
                    nb = st.slider("Intervalos (bins):", 3, 40, 10, key="hk_b")
                    bins_hist = nb

                usar_kde = (
                    len(valores) > 1
                    and valores.nunique() > 1
                    and (
                        datos_comparacion is None
                        or all(
                            len(muestra) > 1 and np.unique(muestra).size > 1
                            for muestra in datos_comparacion
                        )
                    )
                )

                # --- NUEVOS CONTROLES DIDÁCTICOS PARA KDE ---
                c_eje, c_bw = st.columns(2)
                if datos_comparacion is None:
                    modo_eje = c_eje.radio(
                        "Escala del eje vertical (Y):",
                        ["Frecuencia (count)", "Densidad (density - área = 1)"],
                        horizontal=True,
                        key="hk_stat"
                    )
                    stat_param = "count" if modo_eje.startswith("Frecuencia") else "density"
                else:
                    stat_param = "density"
                    c_eje.info(
                        "Cada curva usa densidad (área = 1) y su propio ancho de banda "
                        "de Silverman, para comparar formas con la misma escala."
                    )

                muestras_kde = (
                    list(zip(etiquetas_muestras, datos_comparacion))
                    if datos_comparacion is not None
                    else [(vx, valores.to_numpy(dtype=float))]
                )
                estadisticos_bw = []
                for etiqueta, muestra in muestras_kde:
                    n_muestra = len(muestra)
                    s_muestra = float(np.std(muestra, ddof=1)) if n_muestra > 1 else 0.0
                    q1_muestra, q3_muestra = np.quantile(muestra, [0.25, 0.75])
                    iqr_muestra = float(q3_muestra - q1_muestra)
                    sigma_muestra = (
                        min(s_muestra, iqr_muestra / 1.34)
                        if iqr_muestra > 0
                        else s_muestra
                    )
                    h_silverman_muestra = (
                        0.9 * sigma_muestra * (n_muestra ** (-1 / 5))
                        if n_muestra > 0
                        else 0.0
                    )
                    estadisticos_bw.append({
                        "Muestra": etiqueta,
                        "n": n_muestra,
                        "s": s_muestra,
                        "Q1": float(q1_muestra),
                        "Q3": float(q3_muestra),
                        "IQR": iqr_muestra,
                        "sigma_eff": sigma_muestra,
                        "h_silverman": h_silverman_muestra,
                    })

                factor_bw = c_bw.slider(
                    "Ajuste de ancho de banda (multiplicador de h):",
                    min_value=0.2,
                    max_value=2.5,
                    value=1.0,
                    step=0.1,
                    help="1.0 = Regla de Silverman. < 1.0 muestra más detalle (picos); > 1.0 suaviza más.",
                    key="hk_bw"
                )
                h_actuales = [
                    dato["h_silverman"] * factor_bw
                    for dato in estadisticos_bw
                ]
                for dato, h_muestra in zip(estadisticos_bw, h_actuales):
                    dato["h_actual"] = h_muestra

                titulo_visualizador = (
                    "Ampliar comparación de densidades (Visualizador interactivo KDE)"
                    if comparar_muestras
                    else "Ampliar sobre la función de densidad (Visualizador interactivo KDE)"
                )
                with st.expander(titulo_visualizador):
                    if usar_kde:
                        colores_series = ["#2563eb", "#e11d48", "#059669", "#d97706"]
                        series_visualizador = [
                            {
                                "name": etiqueta,
                                "color": colores_series[indice % len(colores_series)],
                                "data": np.asarray(muestra, dtype=float).tolist(),
                            }
                            for indice, (etiqueta, muestra) in enumerate(muestras_kde)
                        ]
                        _renderizar_visualizador_kde(series=series_visualizador)
                    else:
                        st.info(
                            "Se necesitan al menos dos valores numéricos distintos "
                            "en cada muestra para visualizar las KDE."
                        )

                # Dibujar histograma y KDE con el ancho propio de cada muestra.
                colores_muestras = ["#2563eb", "#e11d48", "#059669", "#d97706"]
                colores_muestras = [
                    colores_muestras[indice % len(colores_muestras)]
                    for indice in range(len(muestras_kde))
                ]
                if mostrar_grafico:
                    if datos_comparacion is None:
                        sns.histplot(
                            x=valores,
                            bins=bins_hist,
                            stat=stat_param,
                            kde=False,
                            color=colores_muestras[0],
                            ax=ax
                        )
                    else:
                        ax.hist(
                            datos_comparacion,
                            bins=bins_hist,
                            density=True,
                            alpha=0.28,
                            label=etiquetas_muestras,
                            color=colores_muestras,
                            edgecolor="white"
                        )

                opciones_campanas = {}
                if usar_kde:
                    for indice_muestra, (etiqueta, muestra) in enumerate(muestras_kde):
                        for indice, xi in enumerate(muestra):
                            opcion = f"{etiqueta} · dato {indice + 1} ({xi:g})"
                            opciones_campanas[opcion] = (
                                muestra,
                                float(xi),
                                etiqueta,
                                indice_muestra,
                            )

                    mostrar_todas_campanas = st.checkbox(
                        "Mostrar todas las campanitas individuales",
                        value=False,
                        key="hk_show_all_bells"
                    )
                    campanas_seleccionadas = list(opciones_campanas)
                    if not mostrar_todas_campanas:
                        campanas_seleccionadas = st.multiselect(
                            "Elegir campanitas individuales para mostrar:",
                            options=list(opciones_campanas),
                            default=[],
                            key="hk_selected_bells"
                        )

                    datos_grafica = (
                        np.concatenate([muestra for _, muestra in muestras_kde])
                    )
                    h_max = max(h_actuales)
                    x_kde = np.linspace(
                        float(np.min(datos_grafica) - 3 * h_max),
                        float(np.max(datos_grafica) + 3 * h_max),
                        400
                    )

                    if datos_comparacion is None:
                        y_kde = _evaluar_kde_gaussiana(
                            valores.to_numpy(dtype=float),
                            x_kde,
                            h_actuales[0]
                        )
                        if stat_param == "count":
                            if isinstance(bins_hist, (int, np.integer)):
                                ancho_clase = (float(valores.max()) - float(valores.min())) / bins_hist
                            else:
                                ancho_clase = float(np.mean(np.diff(bins_hist)))
                            y_kde *= len(valores) * ancho_clase
                        ax.plot(
                            x_kde,
                            y_kde,
                            color=colores_muestras[0],
                            linewidth=2.2,
                            label=f"KDE (h={h_actuales[0]:.3g})",
                        )
                    else:
                        for indice_muestra, (etiqueta, muestra) in enumerate(muestras_kde):
                            y_kde = _evaluar_kde_gaussiana(
                                muestra,
                                x_kde,
                                h_actuales[indice_muestra],
                            )
                            ax.plot(
                                x_kde,
                                y_kde,
                                color=colores_muestras[indice_muestra],
                                linewidth=2.2,
                                label=(
                                    f"KDE · {etiqueta} (n={len(muestra)}, "
                                    f"h={h_actuales[indice_muestra]:.3g})"
                                )
                            )

                    etiquetas_con_linea = set()
                    for opcion in campanas_seleccionadas:
                        muestra, xi, etiqueta, indice_muestra = opciones_campanas[opcion]
                        h_muestra = h_actuales[indice_muestra]
                        aporte = np.exp(-0.5 * ((x_kde - xi) / h_muestra) ** 2)
                        aporte /= h_muestra * math.sqrt(2 * math.pi) * len(muestra)
                        nombre_linea = (
                            f"Campanitas · {etiqueta}"
                            if etiqueta not in etiquetas_con_linea
                            else "_nolegend_"
                        )
                        ax.plot(
                            x_kde,
                            aporte,
                            color=colores_muestras[indice_muestra],
                            alpha=0.35,
                            linewidth=1,
                            label=nombre_linea
                        )
                        etiquetas_con_linea.add(etiqueta)

                if usar_kde:
                    if datos_comparacion is None:
                        ax.axvline(valores.mean(), color='red', linestyle='--', label=f"Media = {valores.mean():.2f}")
                        ax.axvline(valores.median(), color='green', linestyle='-', label=f"Mediana = {valores.median():.2f}")
                    else:
                        ax.set_title("Comparación de densidades KDE con anchos propios")
                        ax.set_xlabel("Valor observado")
                        st.caption(
                            "Anchos de banda Silverman por muestra: "
                            + " · ".join(
                                f"{dato['Muestra']}: h={dato['h_silverman']:.4g}, "
                                f"h actual={dato['h_actual']:.4g}"
                                for dato in estadisticos_bw
                            )
                        )
                ax.set_ylabel("Frecuencia (Count)" if stat_param == "count" else "Densidad de Probabilidad")
                ax.legend()

                if usar_kde:
                    with st.expander("📐 Ver cálculo paso a paso del Ancho de Banda (h - Regla de Silverman)"):
                        st.dataframe(
                            pd.DataFrame(estadisticos_bw).rename(columns={
                                "Muestra": "Muestra",
                                "n": "Tamaño n",
                                "s": "Desviación estándar",
                                "Q1": "Q1",
                                "Q3": "Q3",
                                "IQR": "IQR",
                                "sigma_eff": "mín(s, IQR/1.34)",
                                "h_silverman": "h Silverman",
                                "h_actual": f"h actual (factor {factor_bw:.1f})",
                            }).round(4),
                            use_container_width=True,
                            hide_index=True,
                        )

                    with st.expander(
                        f"🧮 Matriz paso a paso de la curva KDE ({muestras_kde[0][0]})",
                        expanded=True
                    ):
                        st.markdown(
                            "Cada celda muestra el aporte gaussiano del dato $x_i$ en el punto $x$. "
                            "La columna KDE es el promedio de los aportes, igual que la curva graficada."
                        )
                        arr_vals = np.sort(valores.to_numpy(dtype=float))
                        x_grid = np.linspace(arr_vals.min(), arr_vals.max(), 8)
                        xi_muestra = arr_vals if len(arr_vals) <= 10 else arr_vals[:10]

                        filas_matriz = []
                        for x_pt in x_grid:
                            aportes_todos = (1.0 / (h_actuales[0] * math.sqrt(2 * math.pi))) * np.exp(
                                -0.5 * ((x_pt - arr_vals) / h_actuales[0]) ** 2
                            )
                            fila = {"x": round(x_pt, 2)}
                            for idx_xi, xi_val in enumerate(xi_muestra):
                                fila[f"xi={xi_val:g}"] = round(aportes_todos[idx_xi], 5)
                            if len(arr_vals) > 10:
                                fila["..."] = "..."
                            fila["Suma (todas las n campanas)"] = round(float(np.sum(aportes_todos)), 5)
                            fila["KDE = Suma / n"] = round(float(np.mean(aportes_todos)), 5)
                            filas_matriz.append(fila)

                        st.dataframe(pd.DataFrame(filas_matriz), use_container_width=True, hide_index=True)

                else:
                    st.caption("La densidad KDE requiere al menos dos valores distintos; se muestra el histograma.")

        elif opciones_graficos and grafico == "Diagrama Circular / Pastel":
            fuentes_pastel = []
            if cols_cat_disponibles:
                fuentes_pastel.append("Variable categórica")
            if configuracion_intervalos is not None:
                fuentes_pastel.append("Intervalos de la tabla de frecuencias")
            if len(fuentes_pastel) > 1:
                fuente_pastel = st.selectbox("Datos para las porciones:", fuentes_pastel, key="pie_tipo")
            else:
                fuente_pastel = fuentes_pastel[0]

            if fuente_pastel == "Variable categórica":
                vc = st.selectbox("Variable categórica:", cols_cat_disponibles, key="pie_c")
                conteos_pastel = df[vc].astype("object").fillna("Sin dato").value_counts()
                if len(conteos_pastel) > 8:
                    otras = conteos_pastel.iloc[7:].sum()
                    conteos_pastel = conteos_pastel.iloc[:7].copy()
                    conteos_pastel.loc["Otras categorías"] = otras
                etiquetas_pastel = conteos_pastel.index.astype(str)
                titulo_pastel = f"Composición porcentual de {vc}"
            else:
                conteos_pastel = configuracion_intervalos["conteos"]
                etiquetas_pastel = configuracion_intervalos["etiquetas"]
                titulo_pastel = (
                    f"Frecuencia por intervalos de {configuracion_intervalos['variable']}"
                )
                st.caption(
                    "Se usan los mismos intervalos y frecuencias de la tabla continua de frecuencias."
                )
                conteos_pastel = conteos_pastel[conteos_pastel > 0]
                etiquetas_pastel = np.asarray(etiquetas_pastel)[
                    np.asarray(configuracion_intervalos["conteos"]) > 0
                ]

            ax.pie(
                conteos_pastel,
                labels=etiquetas_pastel,
                autopct='%1.1f%%',
                startangle=90,
                colors=sns.color_palette('pastel', len(conteos_pastel))
            )
            ax.set_title(titulo_pastel)
            ax.axis("equal")

        elif opciones_graficos and grafico == "Diagrama de Dispersión (2 variables numéricas)":
            c1, c2, c3 = st.columns(3)
            vx = c1.selectbox("Eje X:", cols_num, index=0, key="sp_x")
            columnas_y = [columna for columna in cols_num if columna != vx]
            vy = c2.selectbox("Eje Y:", columnas_y, key="sp_y")
            vh = c3.selectbox("Color por grupo:", ["Ninguna"] + cols_cat_disponibles, key="sp_h")
            datos_dispersion = df[[vx, vy]].dropna()
            if datos_dispersion.empty:
                st.warning("No hay filas completas para las dos variables numéricas seleccionadas.")
                mostrar_grafico = False
            elif vh == "Ninguna":
                sns.scatterplot(data=datos_dispersion, x=vx, y=vy, alpha=0.7, ax=ax)
            else:
                datos_dispersion = df[[vx, vy, vh]].dropna(subset=[vx, vy])
                sns.scatterplot(data=datos_dispersion, x=vx, y=vy, hue=vh, alpha=0.8, ax=ax)
            if mostrar_grafico:
                ax.set_title(f"Dispersión: {vy} vs. {vx}")

        if opciones_graficos:
            if mostrar_grafico:
                if grafico != "Diagrama Circular / Pastel":
                    ax.grid(True, linestyle='--', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                plt.close(fig)


def mostrar_modulo_descriptiva(df: pd.DataFrame):
    st.title("📐 Módulo 1: Estadística Descriptiva y Visualización")
    renderizar_flujo_pedagogico(
        clave_modulo="m1_desc",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Identificar variables cualitativas y cuantitativas.",
            "Calcular medidas de tendencia central, posición y dispersión.",
            "Seleccionar gráficos apropiados para el tipo de datos.",
            "Interpretar los resultados sin confundir asociación con causalidad."
        ],
        errores_comunes=[
            "Usar la media con datos severamente sesgados sin revisar la mediana.",
            "Interpretar categorías como números solo por estar codificadas.",
            "Confundir frecuencia absoluta con frecuencia relativa.",
            "Elegir un gráfico por apariencia y no por el tipo de variable."
        ]
    )