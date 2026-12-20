import io

import pandas as pd
import streamlit as st
from docx import Document
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape


MODULOS_ANALISIS = [
    "1. Estadística Descriptiva y Visualización",
    "2. Probabilidad, Bayes y Distribuciones",
    "3. Inferencia, Intervalos y Pruebas de Hipótesis",
    "4. Tablas de Contingencia (Ji-Cuadrado)",
    "5. ANOVA (1, 2 y N Factores + Post-Hoc)",
    "6. Regresión Lineal Simple y Múltiple",
    "7. Regresión Logística Binaria",
    "8. Presentación Ejecutiva Airbnb & Video",
]


def _sincronizar_modulo_desde_practica():
    st.session_state["selector_principal_combo"] = st.session_state["selector_modulo_practica"]


GUIAS_RESOLUCION = {
    "m1_desc": [
        ("Definir la pregunta", "Aclare qué se desea describir y cuál es la unidad de análisis; por ejemplo, estudiantes y su nota final."),
        ("Clasificar las variables", "Determine si cada variable es cuantitativa discreta/continua o cualitativa nominal/ordinal. Los códigos de categorías son etiquetas."),
        ("Preparar y resumir", "Revise faltantes, duplicados y valores imposibles. Para cuantitativas, elija observaciones originales, tabla puntual o intervalos; para categorías use frecuencias y porcentajes."),
        ("Elegir medidas", "Seleccione centro y dispersión compatibles con la escala. La mediana y el rango intercuartílico son robustos; la media y desviación estándar usan distancias."),
        ("Elegir el gráfico", "Use barras para categorías/discretas, histograma y ojiva para cuantitativas agrupadas, caja para comparar distribuciones y dispersión para dos cuantitativas."),
        ("Interpretar y reportar", "Describa centro, variabilidad, forma y limitaciones. Las medidas desde intervalos son aproximadas y no deben reportarse como exactas.")
    ],
    "m2_prob": [
        ("Definir el experimento", "Especifique el proceso aleatorio, la unidad de ensayo y el evento de interés."),
        ("Definir eventos y espacio muestral", "Enumere resultados posibles o use conteo. Compruebe que los eventos sean mutuamente excluyentes cuando aplique."),
        ("Identificar la relación", "Decida si usa unión, intersección, probabilidad condicional, independencia, probabilidad total o Bayes."),
        ("Elegir el modelo", "Para variables discretas o continuas, verifique que la distribución y sus supuestos describan el mecanismo generador."),
        ("Calcular", "Sustituya los parámetros con sus unidades y compruebe que las probabilidades queden entre 0 y 1."),
        ("Interpretar", "Exprese el resultado como probabilidad o porcentaje condicionado al evento correcto; no confunda P(A|B) con P(B|A).")
    ],
    "m3_inf": [
        ("Definir población y diseño", "Identifique el parámetro, la muestra, la unidad de análisis y si los datos son independientes o pareados."),
        ("Seleccionar estimación o contraste", "Elija intervalo o prueba según el objetivo; formule H0 y H1 antes de mirar el resultado."),
        ("Revisar supuestos", "Considere aleatoriedad, independencia, forma de la distribución y tamaño muestral; para dos grupos distinga varianzas iguales y desiguales."),
        ("Fijar el criterio", "Declare alfa y el sentido unilateral/bilateral previamente. Si corresponde, escoja prueba paramétrica o alternativa no paramétrica."),
        ("Calcular e interpretar", "Reporte estadístico, grados de libertad, p-valor e intervalo cuando esté disponible. No interprete p como probabilidad de que H0 sea cierta."),
        ("Concluir con cautela", "Decida rechazar o no rechazar H0, describa magnitud e incertidumbre y evite atribuir causalidad sin diseño que la sustente.")
    ],
    "m4_chi2": [
        ("Identificar variables", "Asegúrese de que ambas variables sean categóricas y que cada observación contribuya a una sola celda."),
        ("Construir la tabla", "Obtenga frecuencias observadas y revise categorías vacías o muy escasas."),
        ("Formular hipótesis", "H0 plantea independencia; H1 plantea asociación. Fije alfa antes de calcular."),
        ("Verificar frecuencias esperadas", "Calcule Eij = total de fila × total de columna / N. Si las condiciones de aproximación fallan, considere Fisher para 2×2 o una alternativa apropiada."),
        ("Evaluar asociación", "Interprete χ² y p-valor junto con el tamaño de asociación (por ejemplo, V de Cramér), no solo la significancia."),
        ("Concluir", "Describa qué variables se asocian y la fuerza estimada; la prueba por sí sola no establece causalidad.")
    ],
    "m5_anova": [
        ("Definir respuesta y factores", "La respuesta debe ser cuantitativa; identifique grupos, factores y si el diseño es de uno o varios factores."),
        ("Plantear hipótesis", "H0 indica igualdad de medias; H1 indica que al menos una difiere. Defina alfa."),
        ("Revisar diseño y supuestos", "Verifique independencia, residuos aproximadamente normales y homogeneidad de varianzas; revise desequilibrio y valores atípicos."),
        ("Descomponer variación", "ANOVA compara variación entre grupos con variación residual mediante el estadístico F."),
        ("Interpretar y comparar", "Use el p-valor para la prueba global; si procede, aplique post-hoc con control de comparaciones y reporte tamaño del efecto."),
        ("Concluir", "Indique qué evidencia hay, qué grupos difieren solo con pruebas posteriores y qué limitaciones tiene el diseño.")
    ],
    "m6_reg_lineal": [
        ("Definir el objetivo", "Especifique respuesta Y y predictores X; distinga explicación asociativa de predicción."),
        ("Inspeccionar la relación", "Use gráficos y resúmenes para detectar no linealidad, valores extremos y rangos sin datos."),
        ("Ajustar el modelo", "Estime coeficientes por mínimos cuadrados y escriba la ecuación con unidades."),
        ("Interpretar coeficientes", "Interprete cada pendiente como cambio esperado en Y por unidad de X, manteniendo los demás predictores constantes."),
        ("Diagnosticar", "Revise residuos, varianza constante, independencia, colinealidad e influencia; R² no valida por sí solo el modelo."),
        ("Comunicar", "Reporte incertidumbre, significancia, ajuste y límites de extrapolación; no afirme causalidad por una regresión observacional.")
    ],
    "m7_logistica": [
        ("Definir el evento", "Codifique claramente el resultado binario y determine qué categoría representa Y=1."),
        ("Elegir predictores", "Seleccione variables justificadas y revise tamaño de muestra, datos faltantes y separación de clases."),
        ("Ajustar el logit", "El modelo relaciona predictores con el logaritmo de los odds; transforma el índice lineal en probabilidad."),
        ("Interpretar parámetros", "El exponencial de un coeficiente es un odds ratio por unidad, condicionado a los demás predictores; no es un cambio directo en probabilidad."),
        ("Evaluar predicción", "Revise calibración y métricas por clase; exactitud aislada puede engañar con clases desbalanceadas. El umbral depende del costo de errores."),
        ("Concluir", "Comunique odds ratios, intervalos, desempeño y limitaciones; una asociación predictiva no demuestra causalidad.")
    ]
}

COMPLEMENTOS_TEORICOS = {
    "m1_desc": {
        "pregunta": "¿Qué patrón describe mejor la distribución y qué diferencias existen entre grupos?",
        "supuestos": [
            "La unidad de análisis debe estar definida y cada registro debe representar una observación válida.",
            "La media y la desviación estándar requieren una variable cuantitativa; para distribuciones asimétricas complemente con mediana e IQR.",
            "Las frecuencias describen categorías; en variables nominales no se calculan medias ni acumulados con significado."
        ],
        "limites": "Agrupar en intervalos comprime la información: media, varianza y cuantiles interpolados son estimaciones. Informe el criterio de clases y prefiera los datos originales cuando requiera exactitud."
    },
    "m2_prob": {
        "pregunta": "¿Cuál es la probabilidad del evento y qué mecanismo aleatorio la genera?",
        "supuestos": [
            "Defina eventos y espacio muestral sin omitir resultados posibles.",
            "Independencia, probabilidad constante y reemplazo son propiedades del diseño; no deben suponerse por conveniencia.",
            "Seleccione la distribución según el mecanismo: ensayos fijos (binomial), muestreo sin reemplazo (hipergeométrica), conteos por tasa (Poisson) o magnitudes continuas."
        ],
        "limites": "Una probabilidad calculada bajo un modelo es condicional a sus supuestos. Indique la población, el intervalo de exposición y la condición del evento al comunicar probabilidades condicionales."
    },
    "m3_inf": {
        "pregunta": "¿Qué parámetro poblacional se estima o contrasta, y cuál es el diseño de muestreo?",
        "supuestos": [
            "La muestra debe representar la población objetivo; independencia se determina por el diseño, no por una prueba automática.",
            "Para pruebas t, evalúe la distribución de los datos o diferencias y el efecto de valores atípicos; Welch no requiere varianzas iguales.",
            "Fije hipótesis, dirección y alfa antes de analizar para evitar decisiones guiadas por los resultados."
        ],
        "limites": "El p-valor mide cuán incompatibles son los datos con H0 bajo el modelo, no la probabilidad de que H0 sea cierta. Reporte estimación e intervalo de confianza y evite concluir equivalencia por un resultado no significativo."
    },
    "m4_chi2": {
        "pregunta": "¿Son independientes dos variables categóricas o se ajustan las categorías a proporciones especificadas?",
        "supuestos": [
            "Las observaciones deben ser independientes y las categorías mutuamente excluyentes.",
            "La aproximación de Pearson requiere frecuencias esperadas adecuadas; inspeccione cada celda, no solo el total N.",
            "En tablas 2×2 pequeñas considere Fisher; agrupar categorías exige una justificación sustantiva y debe decidirse antes de interpretar."
        ],
        "limites": "La significancia no informa por sí sola la intensidad ni las celdas que explican la asociación. Añada V de Cramér y porcentajes condicionales; una asociación no demuestra causalidad."
    },
    "m5_anova": {
        "pregunta": "¿Hay evidencia de diferencias entre medias y, en un diseño factorial, de interacción entre factores?",
        "supuestos": [
            "La respuesta es cuantitativa; las observaciones son independientes y los residuos se revisan para normalidad y varianza constante.",
            "La prueba F global detecta si alguna media difiere, pero no identifica por sí sola qué grupos.",
            "En diseños factoriales interprete la interacción antes de resumir efectos principales y compruebe que haya replicación para estimar error."
        ],
        "limites": "Si el contraste global es significativo, use comparaciones post-hoc apropiadas y reporte tamaño del efecto. Un resultado no significativo no prueba que las medias sean idénticas."
    },
    "m6_reg_lineal": {
        "pregunta": "¿Cómo cambia la respuesta esperada con los predictores dentro del rango observado?",
        "supuestos": [
            "La forma condicional de la respuesta es aproximadamente lineal y los residuos no muestran patrones sistemáticos.",
            "Revise independencia, homocedasticidad, distribución residual para inferencia, multicolinealidad e influencia.",
            "En regresión múltiple, cada pendiente se interpreta manteniendo constantes los otros predictores."
        ],
        "limites": "R² describe variación explicada en la muestra y no valida supuestos ni causalidad. Evite extrapolar; use validación predictiva y describa la incertidumbre de coeficientes y predicciones."
    },
    "m7_logistica": {
        "pregunta": "¿Cómo se relacionan los predictores con la probabilidad de un evento binario?",
        "supuestos": [
            "La respuesta debe tener dos clases correctamente codificadas; revise separación, observaciones influyentes y tamaño de muestra por clase.",
            "La relación lineal se plantea entre predictores continuos y log-odds, no directamente entre predictor y probabilidad.",
            "Evalúe discriminación y calibración; umbral, sensibilidad y especificidad dependen del contexto y del costo de errores."
        ],
        "limites": "Un odds ratio no es una diferencia de probabilidad y depende de la unidad del predictor. Exactitud puede ser engañosa con clases desbalanceadas; reporte métricas por clase e intervalos."
    }
}


def registrar_resultado_analisis(
    clave_modulo: str,
    titulo: str,
    indicadores: dict,
    interpretacion: str
) -> None:
    """Conserva resultados del laboratorio para incorporarlos a los informes exportables."""
    if not st.session_state.get(f"activo_{clave_modulo}", False):
        return
    resultado = {
        "titulo": titulo,
        "indicadores": {
            str(etiqueta): str(valor)
            for etiqueta, valor in indicadores.items()
        },
        "interpretacion": interpretacion
    }
    st.session_state[f"resultado_informe_{clave_modulo}"] = resultado


def diagnosticar_dataframe(df: pd.DataFrame) -> dict:
    """Resume la calidad y los tipos de datos antes de iniciar un análisis."""
    numericas = df.select_dtypes(include="number").columns.tolist()
    categoricas = [
        c for c in df.columns
        if c not in numericas
    ]
    faltantes = df.isna().sum()
    duplicados = int(df.duplicated().sum())
    return {
        "filas": int(df.shape[0]),
        "columnas": int(df.shape[1]),
        "numericas": numericas,
        "categoricas": categoricas,
        "faltantes": int(faltantes.sum()),
        "faltantes_por_columna": faltantes[faltantes > 0].to_dict(),
        "duplicados": duplicados,
        "dimensiones": (int(df.shape[0]), int(df.shape[1]))
    }


def exportar_dataframe_excel(
    df: pd.DataFrame,
    nombre: str = "datos_limpios.xlsx",
    resultado: dict | None = None
) -> bytes:
    """Exporta datos, calidad de datos y el análisis reciente a un libro Excel."""
    diagnostico = diagnosticar_dataframe(df)
    resumen = pd.DataFrame([
        ("Filas", diagnostico["filas"]),
        ("Variables", diagnostico["columnas"]),
        ("Variables numéricas", ", ".join(diagnostico["numericas"]) or "Ninguna"),
        ("Variables categóricas", ", ".join(diagnostico["categoricas"]) or "Ninguna"),
        ("Valores faltantes", diagnostico["faltantes"]),
        ("Filas duplicadas", diagnostico["duplicados"]),
    ], columns=["Indicador", "Valor"])

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Datos", index=False)
        resumen.to_excel(writer, sheet_name="Resumen", index=False)

        faltantes = pd.DataFrame(
            list(diagnostico["faltantes_por_columna"].items()),
            columns=["Variable", "Valores faltantes"]
        )
        if not faltantes.empty:
            faltantes.to_excel(writer, sheet_name="Datos faltantes", index=False)
        if resultado:
            filas_resultado = [
                ("Análisis", resultado["titulo"]),
                *resultado["indicadores"].items(),
                ("Interpretación", resultado["interpretacion"])
            ]
            pd.DataFrame(
                filas_resultado,
                columns=["Indicador", "Resultado"]
            ).to_excel(writer, sheet_name="Análisis", index=False)
    return buffer.getvalue()


def exportar_informe_word(
    df: pd.DataFrame,
    titulo: str = "Reporte estadístico",
    resultado: dict | None = None
) -> bytes:
    """Genera un informe Word con diagnóstico y resultados estadísticos disponibles."""
    diagnostico = diagnosticar_dataframe(df)
    documento = Document()
    documento.add_heading(titulo, level=0)
    documento.add_heading("Resumen del conjunto de datos", level=1)
    documento.add_paragraph(
        f"El conjunto contiene {diagnostico['filas']} registros y "
        f"{diagnostico['columnas']} variables."
    )

    tabla = documento.add_table(rows=1, cols=2)
    tabla.style = "Table Grid"
    tabla.rows[0].cells[0].text = "Indicador"
    tabla.rows[0].cells[1].text = "Resultado"
    indicadores = [
        ("Variables numéricas", ", ".join(diagnostico["numericas"]) or "Ninguna"),
        ("Variables categóricas", ", ".join(diagnostico["categoricas"]) or "Ninguna"),
        ("Valores faltantes", str(diagnostico["faltantes"])),
        ("Filas duplicadas", str(diagnostico["duplicados"]))
    ]
    for indicador, valor in indicadores:
        fila = tabla.add_row().cells
        fila[0].text = indicador
        fila[1].text = valor

    if resultado:
        documento.add_heading(resultado["titulo"], level=1)
        tabla_resultado = documento.add_table(rows=1, cols=2)
        tabla_resultado.style = "Table Grid"
        tabla_resultado.rows[0].cells[0].text = "Indicador"
        tabla_resultado.rows[0].cells[1].text = "Resultado"
        for indicador, valor in resultado["indicadores"].items():
            fila = tabla_resultado.add_row().cells
            fila[0].text = indicador
            fila[1].text = valor
        documento.add_paragraph(resultado["interpretacion"])

    documento.add_heading("Consideraciones pedagógicas", level=1)
    documento.add_paragraph(
        "Verifique los supuestos del método, documente el nivel de significancia "
        "utilizado y diferencie la significancia estadística de la importancia práctica."
    )

    buffer = io.BytesIO()
    documento.save(buffer)
    return buffer.getvalue()


def exportar_informe_pdf(
    df: pd.DataFrame,
    titulo: str = "Reporte estadístico",
    resultado: dict | None = None
) -> bytes:
    """Genera un informe PDF con diagnóstico y resultados estadísticos disponibles."""
    diagnostico = diagnosticar_dataframe(df)
    buffer = io.BytesIO()
    documento = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        title=titulo,
        rightMargin=48,
        leftMargin=48,
        topMargin=48,
        bottomMargin=48
    )
    estilos = getSampleStyleSheet()
    contenido = [
        Paragraph(titulo, estilos["Title"]),
        Spacer(1, 12),
        Paragraph("Resumen del conjunto de datos", estilos["Heading2"]),
        Paragraph(
            f"El conjunto contiene {diagnostico['filas']} registros y "
            f"{diagnostico['columnas']} variables.",
            estilos["BodyText"]
        ),
        Spacer(1, 12)
    ]

    filas = [
        ["Indicador", "Resultado"],
        ["Variables numéricas", ", ".join(diagnostico["numericas"]) or "Ninguna"],
        ["Variables categóricas", ", ".join(diagnostico["categoricas"]) or "Ninguna"],
        ["Valores faltantes", str(diagnostico["faltantes"])],
        ["Filas duplicadas", str(diagnostico["duplicados"])]
    ]
    tabla = Table(filas, colWidths=[180, 300])
    tabla.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C78A8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F8")])
    ]))
    contenido.extend([
        tabla,
        Spacer(1, 14),
        Paragraph("Consideraciones pedagógicas", estilos["Heading2"]),
        Paragraph(
            "Verifique los supuestos del método, documente el nivel de significancia "
            "utilizado y diferencie la significancia estadística de la importancia práctica.",
            estilos["BodyText"]
        )
    ])
    if resultado:
        filas_resultado = [["Indicador", "Resultado"]]
        filas_resultado.extend([
            [Paragraph(escape(str(indicador)), estilos["BodyText"]),
             Paragraph(escape(str(valor)), estilos["BodyText"])]
            for indicador, valor in resultado["indicadores"].items()
        ])
        tabla_resultado = Table(filas_resultado, colWidths=[180, 300], repeatRows=1)
        tabla_resultado.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C78A8")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("VALIGN", (0, 0), (-1, -1), "TOP")
        ]))
        contenido.extend([
            Spacer(1, 14),
            Paragraph(escape(resultado["titulo"]), estilos["Heading2"]),
            tabla_resultado,
            Spacer(1, 8),
            Paragraph(escape(resultado["interpretacion"]), estilos["BodyText"])
        ])
    documento.build(contenido)
    return buffer.getvalue()


def renderizar_flujo_pedagogico(
    clave_modulo: str,
    funcion_teoria,
    funcion_ejemplo,
    funcion_practica,
    df,
    objetivos=None,
    errores_comunes=None
):
    """
    Estructura cada módulo en 3 etapas pedagógicas:
    1. Fundamento Teórico y Fórmulas
    2. Ejemplo Resuelto Paso a Paso
    3. ¡Manos a la Obra! (Laboratorio interactivo habilitado mediante botón)
    """
    estado_key = f"activo_{clave_modulo}"
    if estado_key not in st.session_state:
        st.session_state[estado_key] = False

    tab_teoria, tab_ejemplo, tab_practica, tab_informe = st.tabs(
        [
            "📖 1. Fundamento Teórico y Fórmulas",
            "✍️ 2. Ejemplo Resuelto Paso a Paso",
            "🚀 3. ¡Manos a la Obra!",
            "📄 4. Informe y Exportación",
        ],
        key=f"flujo_pedagogico_{clave_modulo}",
        on_change="rerun",
    )

    with tab_teoria:
        if objetivos:
            st.markdown("### 🎯 Objetivos de aprendizaje")
            for objetivo in objetivos:
                st.markdown(f"- {objetivo}")
        if tab_teoria.open:
            funcion_teoria()
        complemento = COMPLEMENTOS_TEORICOS.get(clave_modulo)
        if complemento:
            st.markdown("---")
            st.subheader("Complemento: selección, supuestos e interpretación")
            st.markdown(f"**Pregunta que responde:** {complemento['pregunta']}")
            st.markdown("**Condiciones que conviene verificar:**")
            for supuesto in complemento["supuestos"]:
                st.markdown(f"- {supuesto}")
            st.info(complemento["limites"])
        renderizar_videos_apoyo_modulo(clave_modulo)

    with tab_ejemplo:
        if tab_ejemplo.open:
            funcion_ejemplo()
        pasos = GUIAS_RESOLUCION.get(clave_modulo, [])
        if pasos:
            st.markdown("---")
            st.markdown("### 🧭 Ejercicio guiado por etapas")
            st.caption(
                "Resuelva cada etapa antes de continuar. La guía se revela progresivamente."
            )
            paso_key = f"paso_guiado_{clave_modulo}"
            if paso_key not in st.session_state:
                st.session_state[paso_key] = 0
            botones_paso = st.columns(2)
            if botones_paso[0].button(
                "← Etapa anterior",
                key=f"paso_anterior_{clave_modulo}",
                disabled=st.session_state[paso_key] == 0
            ):
                st.session_state[paso_key] -= 1
            if botones_paso[1].button(
                "Siguiente etapa →",
                key=f"paso_siguiente_{clave_modulo}",
                disabled=st.session_state[paso_key] == len(pasos) - 1
            ):
                st.session_state[paso_key] += 1
            paso_elegido = st.session_state[paso_key]
            st.progress(
                (paso_elegido + 1) / len(pasos),
                text=f"Etapa {paso_elegido + 1} de {len(pasos)}"
            )
            titulo_paso, guia_paso = pasos[paso_elegido]
            st.markdown(f"#### {titulo_paso}")
            st.write(guia_paso)
            reflexion = st.radio(
                "Autoevaluación de esta etapa:",
                ["Ya puedo explicarla", "Necesito repasar la guía"],
                horizontal=True,
                key=f"auto_{clave_modulo}_{paso_elegido}"
            )
            if reflexion == "Necesito repasar la guía":
                st.info(guia_paso)
        st.info("💡 Cuando termine de explicar el ejemplo en clase, pase a la pestaña **'🚀 3. ¡Manos a la Obra!'** para analizar sus propios datos.")
        if errores_comunes:
            with st.expander("⚠️ Errores comunes y cómo evitarlos"):
                for error in errores_comunes:
                    st.markdown(f"- {error}")

    with tab_practica:
        if "selector_modulo_practica" not in st.session_state:
            st.session_state["selector_modulo_practica"] = st.session_state.get(
                "selector_principal_combo",
                MODULOS_ANALISIS[0],
            )
        st.selectbox(
            "¿Qué área desea trabajar con los datos activos?",
            MODULOS_ANALISIS,
            key="selector_modulo_practica",
            on_change=_sincronizar_modulo_desde_practica,
        )
        if not st.session_state[estado_key]:
            st.markdown("### Laboratorio Interactivo de Análisis")
            st.write(
                "Siga el laboratorio: primero prepare los datos, después revise el diagnóstico "
                "y finalmente ejecute el análisis sobre su tabla activa."
            )
            if df is not None and tab_practica.open:
                diagnostico = diagnosticar_dataframe(df)
                c1, c2, c3 = st.columns(3)
                c1.metric("Filas", diagnostico["filas"])
                c2.metric("Variables", diagnostico["columnas"])
                c3.metric("Valores faltantes", diagnostico["faltantes"])

                if diagnostico["faltantes"] > 0:
                    st.warning(
                        "Hay valores faltantes. Identifique si deben excluirse, imputarse "
                        "o tratarse según el diseño del análisis."
                    )
                st.caption(
                    f"Numéricas: {', '.join(diagnostico['numericas']) or 'ninguna'} | "
                    f"Categóricas: {', '.join(diagnostico['categoricas']) or 'ninguna'}"
                )
            elif df is None:
                st.warning("👈 Seleccione una fuente de datos en el panel izquierdo.")
            if st.button("🚀 ¡Manos a la obra! Iniciar análisis con mis datos", key=f"btn_{clave_modulo}", type="primary"):
                st.session_state[estado_key] = True
                st.rerun()
        else:
            if df is None:
                st.warning("👈 Aún no ha cargado ningún conjunto de datos. Seleccione una fuente en el panel izquierdo.")
            elif tab_practica.open:
                diagnostico = diagnosticar_dataframe(df)
                etapas_laboratorio = [
                    ("1. Preparar", "Confirme la unidad de análisis, los tipos de variable, los valores faltantes y los posibles duplicados."),
                    ("2. Elegir método", "Seleccione la herramienta compatible con la pregunta, el diseño y la escala de medición."),
                    ("3. Revisar resultados", "Compruebe supuestos, tamaño de muestra, advertencias y magnitud del resultado; no se limite al p-valor."),
                    ("4. Interpretar y reportar", "Escriba una conclusión en contexto, reconozca limitaciones y exporte el resultado del análisis.")
                ]
                etapas_etiquetas = [etapa[0] for etapa in etapas_laboratorio]
                etapa_seleccionada = st.selectbox(
                    "Ruta del laboratorio:",
                    options=etapas_etiquetas,
                    key=f"etapa_laboratorio_{clave_modulo}"
                )
                etapa_actual = etapas_etiquetas.index(etapa_seleccionada)
                st.progress(
                    (etapa_actual + 1) / len(etapas_laboratorio),
                    text=etapas_laboratorio[etapa_actual][0]
                )
                st.caption(etapas_laboratorio[etapa_actual][1])
                st.caption(
                    f"{diagnostico['filas']} registros · "
                    f"{diagnostico['columnas']} variables · "
                    f"{diagnostico['faltantes']} valores faltantes"
                )
                if tab_practica.open:
                    funcion_practica(df)

    with tab_informe:
        st.markdown("### 📄 Informe del análisis")
        if df is None:
            st.warning("Cargue datos antes de generar el informe.")
        elif tab_informe.open:
            diagnostico = diagnosticar_dataframe(df)
            resultado = st.session_state.get(f"resultado_informe_{clave_modulo}")
            st.markdown(
                f"Se analizará una tabla con **{diagnostico['filas']} registros** "
                f"y **{diagnostico['columnas']} variables**."
            )
            if resultado:
                st.success(f"Se incluirá el resultado más reciente: **{resultado['titulo']}**.")
                st.write(resultado["interpretacion"])
            else:
                st.info(
                    "Ejecute un análisis en la pestaña de laboratorio; su último resultado "
                    "se incorporará aquí y en las descargas."
                )
            st.markdown(
                "Conserve junto al reporte el nivel de significancia utilizado, "
                "los supuestos revisados y las limitaciones del conjunto de datos."
            )
            if tab_informe.open:
                excel = exportar_dataframe_excel(df, resultado=resultado)
                st.download_button(
                    "⬇️ Descargar datos y resumen en Excel",
                    data=excel,
                    file_name="reporte_estadistico.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"informe_excel_{clave_modulo}"
                )
                word = exportar_informe_word(df, resultado=resultado)
                st.download_button(
                    "⬇️ Descargar informe en Word",
                    data=word,
                    file_name="reporte_estadistico.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"informe_word_{clave_modulo}"
                )
                pdf = exportar_informe_pdf(df, resultado=resultado)
                st.download_button(
                    "⬇️ Descargar informe en PDF",
                    data=pdf,
                    file_name="reporte_estadistico.pdf",
                    mime="application/pdf",
                    key=f"informe_pdf_{clave_modulo}"
                )

def renderizar_boton_paso_a_paso(
    titulo_paso: str,
    hipotesis_o_modelo: str,
    formula_latex: str,
    sustitucion_markdown: str,
    conclusion_texto: str,
    key_boton: str,
    expanded_default: bool = False,
) -> None:
    """
    Muestra un botón/desplegable de solución paso a paso con fórmulas,
    cálculos sustituidos y conclusión aplicable a cualquier ejemplo o análisis.
    """
    with st.expander(f"🧮 Ver solución paso a paso: {titulo_paso}", expanded=expanded_default):
        st.markdown(f"**1. Planteamiento / Modelo:** {hipotesis_o_modelo}")
        st.markdown("**2. Fórmula general:**")
        st.latex(formula_latex)
        st.markdown("**3. Sustitución y cálculo paso a paso:**")
        st.markdown(sustitucion_markdown)
        st.success(f"**4. Decisión y conclusión:** {conclusion_texto}")


VIDEOS_APOYO_YOUTUBE = {
    "m1_desc": [
        ("Estadística Descriptiva: Media, Mediana, Moda, Varianza y Rango Intercuartílico", "https://www.youtube.com/results?search_query=estadistica+descriptiva+media+mediana+varianza+rango+intercuartilico"),
        ("Histogramas, Ojivas y Diagramas de Caja (Boxplot) paso a paso", "https://www.youtube.com/results?search_query=histograma+ojiva+diagrama+de+caja+boxplot+estadistica"),
    ],
    "m2_prob": [
        ("Teorema de Bayes y Probabilidad Condicional con ejercicios resueltos", "https://www.youtube.com/results?search_query=teorema+de+bayes+probabilidad+condicional+ejercicios+resueltos"),
        ("Distribuciones Binomial, Poisson y Normal paso a paso", "https://www.youtube.com/results?search_query=distribucion+binomial+poisson+normal+ejercicios+resueltos"),
    ],
    "m3_inf": [
        ("Intervalos de Confianza (Z y t de Student) y Pruebas de Hipótesis", "https://www.youtube.com/results?search_query=intervalos+de+confianza+y+pruebas+de+hipotesis+z+t+student"),
        ("Pruebas No Paramétricas: U de Mann-Whitney y Wilcoxon paso a paso", "https://www.youtube.com/results?search_query=prueba+mann+whitney+y+wilcoxon+paso+a+paso"),
    ],
    "m4_chi2": [
        ("Prueba Chi-Cuadrado de Independencia y Bondad de Ajuste paso a paso", "https://www.youtube.com/results?search_query=prueba+chi+cuadrado+independencia+y+bondad+de+ajuste+paso+a+paso"),
        ("Prueba Exacta de Fisher en tablas 2x2 con muestras pequeñas", "https://www.youtube.com/results?search_query=prueba+exacta+de+fisher+tabla+2x2+ejemplo"),
    ],
    "m5_anova": [
        ("ANOVA de un factor (Diseño Completamente al Azar) y comparaciones Tukey", "https://www.youtube.com/results?search_query=anova+de+un+factor+diseno+experimental+tukey+paso+a+paso"),
        ("Diseño Factorial de 2 Factores (ANOVA Multifactorial e Interacción)", "https://www.youtube.com/results?search_query=anova+dos+factores+diseno+factorial+interaccion+paso+a+paso"),
    ],
    "m6_reg_lineal": [
        ("Regresión Lineal Simple y Múltiple + Tabla ANOVA (F) y Supuestos", "https://www.youtube.com/results?search_query=regresion+lineal+simple+y+multiple+tabla+anova+normalidad+homocedasticidad"),
    ],
    "m7_logistica": [
        ("Regresión Logística Binaria, Odds Ratios y Matriz de Confusión", "https://www.youtube.com/results?search_query=regresion+logistica+binaria+odds+ratio+interpretacion"),
    ],
}


def renderizar_videos_apoyo_modulo(clave_modulo: str) -> None:
    """Muestra enlaces directos de apoyo audiovisual en YouTube para repaso en clase."""
    recursos = VIDEOS_APOYO_YOUTUBE.get(clave_modulo, [])
    if not recursos:
        return
    with st.expander("🎥 Videos de Apoyo en YouTube sobre este Tema", expanded=False):
        st.caption("Seleccione un tema para abrir tutoriales y ejercicios explicados en YouTube:")
        for titulo_v, url_v in recursos:
            st.markdown(f"- [{titulo_v}]({url_v})")
