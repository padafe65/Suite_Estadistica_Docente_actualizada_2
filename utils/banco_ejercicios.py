"""Banco pedagógico ampliado (M1-M8), guía de supuestos y casos resueltos paso a paso para M3."""

GUIA_SUPUESTOS = {
    "Normalidad (Shapiro-Wilk)": {
        "autores": "Shapiro & Wilk (1965)",
        "cuando_aplicar": "Antes de pruebas paramétricas de medias (Z/t, ANOVA) o varianzas (chi-cuadrado, F, Bartlett).",
        "regla": "Si p > 0.05 se mantiene el supuesto normal; si p <= 0.05 priorice Mann-Whitney, Wilcoxon, Kruskal-Wallis o Levene (mediana).",
    },
    "Homocedasticidad (Levene / Brown-Forsythe / Bartlett)": {
        "autores": "Levene (1960); Brown & Forsythe (1974); Bartlett (1937)",
        "cuando_aplicar": "Al comparar 2 o más grupos independientes (t-Student pooled vs. t-Welch; ANOVA clásico vs. Welch).",
        "regla": "Levene/Brown-Forsythe (centrado en mediana) es robusta sin normalidad; Bartlett exige normalidad estricta.",
    },
    "Independencia (Chi-cuadrado / Fisher)": {
        "autores": "Pearson (1900); Fisher (1922)",
        "cuando_aplicar": "Tablas de contingencia categóricas o verificación de independencia entre muestras.",
        "regla": "Si alguna frecuencia esperada E_ij < 5 en tabla 2x2, use la Prueba Exacta de Fisher.",
    },
}

TEMAS_INFERENCIA_30 = [
    "1. Media de 1 Población (σ conocida — Prueba Z e IC)",
    "2. Media de 1 Población (σ desconocida — Prueba t e IC)",
    "3. Proporción de 1 Población (Prueba Z e IC)",
    "4. Varianza de 1 Población (Prueba χ² e IC)",
    "5. Diferencia de Medias Independientes (t-Student / t-Welch)",
    "6. Diferencia de Proporciones (p₁ - p₂)",
    "7. Comparación de 2 Varianzas (Prueba F e IC)",
    "8. Homogeneidad de Varianzas en k ≥ 2 Grupos (Levene / Bartlett)",
    "9. Muestras Pareadas: Antes vs. Después (t-Pareada y Wilcoxon)",
    "10. Pruebas No Paramétricas Independientes (Mann-Whitney / Kruskal-Wallis)",
]

# 10 temas x 3 niveles = 30 ejercicios completos (Bioestadística e Ingeniería)
BANCO_INFERENCIA_30 = [
    # --- TEMA 1: MEDIA CON SIGMA CONOCIDA (Z) ---
    {
        "id": 1, "tema": TEMAS_INFERENCIA_30[0], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "1_media_z",
        "enunciado": "La presión arterial sistólica (PAS) en adultos sanos tiene σ = 12 mmHg. En una muestra de n = 36 pacientes tras dieta hiposódica se obtuvo x̄ = 116 mmHg. Construya el IC del 95% y contraste H₀: μ = 120 vs. H₁: μ < 120 (α = 0.05).",
        "params": {"xbar": 116.0, "sigma": 12.0, "n": 36, "mu0": 120.0, "alfa": 0.05, "alt": "less"},
        "supuestos": "Muestra aleatoria, σ poblacional conocida y n = 36 ≥ 30 (Teorema Central del Límite).",
    },
    {
        "id": 2, "tema": TEMAS_INFERENCIA_30[0], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "1_media_z",
        "enunciado": "Una extrusora produce tubos con diámetro nominal μ₀ = 50.0 mm y σ = 0.40 mm conocida. Se miden n = 25 tubos obteniendo x̄ = 50.18 mm. Calcule el IC del 95% y pruebe H₀: μ = 50.0 vs. H₁: μ ≠ 50.0 (α = 0.05).",
        "params": {"xbar": 50.18, "sigma": 0.40, "n": 25, "mu0": 50.0, "alfa": 0.05, "alt": "two-sided"},
        "supuestos": "Proceso bajo control histórico con σ conocida y distribución normal de diámetros.",
    },
    {
        "id": 3, "tema": TEMAS_INFERENCIA_30[0], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "1_media_z",
        "enunciado": "En un ensayo clínico de glucosa basal (σ = 14 mg/dL), una muestra de n = 49 pacientes tratados registró x̄ = 94.5 mg/dL. Evalúe al 99% (α = 0.01) si la media difiere de μ₀ = 100 mg/dL.",
        "params": {"xbar": 94.5, "sigma": 14.0, "n": 49, "mu0": 100.0, "alfa": 0.01, "alt": "two-sided"},
        "supuestos": "Nivel de exigencia α = 0.01 para minimizar falsos positivos clínicos; n = 49.",
    },

    # --- TEMA 2: MEDIA CON SIGMA DESCONOCIDA (t) ---
    {
        "id": 4, "tema": TEMAS_INFERENCIA_30[1], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "1_media_t",
        "enunciado": "Se midió la hemoglobina (g/dL) en n = 10 pacientes con anemia leve tras suplemento: [11.8, 12.4, 12.1, 11.9, 12.6, 12.3, 11.7, 12.5, 12.2, 12.0]. Construya el IC 95% y pruebe H₀: μ = 11.5 vs. H₁: μ > 11.5 (α = 0.05).",
        "params": {"datos": [11.8, 12.4, 12.1, 11.9, 12.6, 12.3, 11.7, 12.5, 12.2, 12.0], "mu0": 11.5, "alfa": 0.05, "alt": "greater"},
        "supuestos": "σ desconocida y n = 10 < 30: verificar normalidad con Shapiro-Wilk antes de aplicar t-Student.",
    },
    {
        "id": 5, "tema": TEMAS_INFERENCIA_30[1], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "1_media_t",
        "enunciado": "La resistencia a la tracción (MPa) de n = 12 soldaduras fue: [412, 418, 405, 421, 415, 409, 417, 420, 411, 416, 414, 419]. Verifique si cumple el estándar μ₀ = 420 MPa (bilateral, α = 0.05).",
        "params": {"datos": [412, 418, 405, 421, 415, 409, 417, 420, 411, 416, 414, 419], "mu0": 420.0, "alfa": 0.05, "alt": "two-sided"},
        "supuestos": "Muestra pequeña (n = 12), σ desconocida; se usa distribución t con gl = 11.",
    },
    {
        "id": 6, "tema": TEMAS_INFERENCIA_30[1], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "1_media_t",
        "enunciado": "Tiempo de hospitalización (días) en n = 15 pacientes post-cirugía laparoscópica: [3.2, 2.8, 3.5, 3.0, 2.9, 3.4, 3.1, 2.7, 3.3, 3.6, 3.0, 2.9, 3.2, 3.1, 3.3]. Contraste H₀: μ = 3.5 vs. H₁: μ < 3.5 (α = 0.01).",
        "params": {"datos": [3.2, 2.8, 3.5, 3.0, 2.9, 3.4, 3.1, 2.7, 3.3, 3.6, 3.0, 2.9, 3.2, 3.1, 3.3], "mu0": 3.5, "alfa": 0.01, "alt": "less"},
        "supuestos": "Validar normalidad (Shapiro-Wilk) y ausencia de atípicos severos antes de concluir al 99%.",
    },

    # --- TEMA 3: PROPORCIÓN DE 1 POBLACIÓN ---
    {
        "id": 7, "tema": TEMAS_INFERENCIA_30[2], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "1_prop",
        "enunciado": "En un tamizaje de n = 200 adultos mayores, x = 54 presentaron hipertensión no diagnosticada. Calcule el IC 95% para la prevalencia p y pruebe H₀: p = 0.20 vs. H₁: p > 0.20 (α = 0.05).",
        "params": {"x": 54, "n": 200, "p0": 0.20, "alfa": 0.05, "alt": "greater"},
        "supuestos": "n·p₀ = 40 ≥ 5 y n(1 - p₀) = 160 ≥ 5: aproximación normal Z válida.",
    },
    {
        "id": 8, "tema": TEMAS_INFERENCIA_30[2], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "1_prop",
        "enunciado": "De un lote inspeccionado de n = 500 microchips, x = 18 resultaron defectuosos. Construya el IC 95% y evalúe si la tasa de defecto difiere de p₀ = 0.05 (bilateral, α = 0.05).",
        "params": {"x": 18, "n": 500, "p0": 0.05, "alfa": 0.05, "alt": "two-sided"},
        "supuestos": "Muestra grande (n = 500) con éxitos y fracasos esperados > 5.",
    },
    {
        "id": 9, "tema": TEMAS_INFERENCIA_30[2], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "1_prop",
        "enunciado": "Un protocolo de vacunación busca alcanzar cobertura mínima p₀ = 0.85. En una encuesta aleatoria a n = 320 niños se hallaron x = 262 vacunados. Pruebe H₀: p = 0.85 vs. H₁: p < 0.85 (α = 0.05).",
        "params": {"x": 262, "n": 320, "p0": 0.85, "alfa": 0.05, "alt": "less"},
        "supuestos": "Muestreo aleatorio simple y np₀ = 272 ≥ 5, n(1-p₀) = 48 ≥ 5.",
    },

    # --- TEMA 4: VARIANZA DE 1 POBLACIÓN (CHI-CUADRADO) ---
    {
        "id": 10, "tema": TEMAS_INFERENCIA_30[3], "nivel": "Básico", "area": "Ingeniería",
        "tipo": "1_var",
        "enunciado": "Una llenadora automática exige varianza máxima σ₀² = 0.04 mL². En n = 10 botellas se midió: [500.2, 499.8, 500.4, 499.7, 500.1, 499.9, 500.3, 499.6, 500.2, 499.8]. Calcule el IC 95% para σ² y pruebe H₀: σ² = 0.04 vs. H₁: σ² > 0.04 (α = 0.05).",
        "params": {"datos": [500.2, 499.8, 500.4, 499.7, 500.1, 499.9, 500.3, 499.6, 500.2, 499.8], "var0": 0.04, "alfa": 0.05, "alt": "greater"},
        "supuestos": "La prueba χ² para σ² es muy sensible a la no normalidad: verificar Shapiro-Wilk.",
    },
    {
        "id": 11, "tema": TEMAS_INFERENCIA_30[3], "nivel": "Intermedio", "area": "Bioestadística",
        "tipo": "1_var",
        "enunciado": "La variabilidad permitida en la dosificación de un fármaco es σ₀² = 2.25 mg². En n = 12 cápsulas se obtuvo: [49.5, 51.2, 48.8, 50.4, 51.8, 49.0, 50.9, 48.5, 51.0, 49.7, 50.2, 49.1]. Evalúe H₀: σ² = 2.25 vs. H₁: σ² ≠ 2.25 (α = 0.05).",
        "params": {"datos": [49.5, 51.2, 48.8, 50.4, 51.8, 49.0, 50.9, 48.5, 51.0, 49.7, 50.2, 49.1], "var0": 2.25, "alfa": 0.05, "alt": "two-sided"},
        "supuestos": "Distribución normal de las dosis (Shapiro-Wilk p > 0.05).",
    },
    {
        "id": 12, "tema": TEMAS_INFERENCIA_30[3], "nivel": "Avanzado", "area": "Ingeniería",
        "tipo": "1_var",
        "enunciado": "Tras recalibrar un sensor térmico cuya varianza histórica era σ₀² = 1.50 °C², se tomaron n = 14 lecturas: [24.8, 25.1, 25.0, 24.9, 25.2, 24.7, 25.0, 25.1, 24.8, 25.0, 24.9, 25.1, 25.0, 24.9]. Pruebe si la varianza se redujo (H₁: σ² < 1.50, α = 0.05).",
        "params": {"datos": [24.8, 25.1, 25.0, 24.9, 25.2, 24.7, 25.0, 25.1, 24.8, 25.0, 24.9, 25.1, 25.0, 24.9], "var0": 1.50, "alfa": 0.05, "alt": "less"},
        "supuestos": "Normalidad requerida para exactitud de los cuantiles χ²_{(n-1)}.",
    },

    # --- TEMA 5: DIFERENCIA DE MEDIAS INDEPENDIENTES ---
    {
        "id": 13, "tema": TEMAS_INFERENCIA_30[4], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "2_medias",
        "enunciado": "Se compara el colesterol LDL (mg/dL) entre Dieta Mediterránea y Dieta Control en muestras independientes. Calcule IC 95%, t-Student (varianzas iguales) y t-Welch (varianzas desiguales).",
        "params": {"g1": [118, 124, 115, 121, 119, 122, 116, 120], "g2": [134, 140, 129, 138, 135, 142, 131, 137], "n1_lbl": "Dieta_Med", "n2_lbl": "Control", "alfa": 0.05},
        "supuestos": "Independencia entre grupos, normalidad en ambos y verificación de homocedasticidad (Levene).",
    },
    {
        "id": 14, "tema": TEMAS_INFERENCIA_30[4], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "2_medias",
        "enunciado": "Tiempo de respuesta (ms) de dos servidores web (Servidor A vs. Servidor B) con dispersión desigual. Compare t-pooled frente a t-Welch (α = 0.05).",
        "params": {"g1": [42, 45, 41, 44, 43, 46, 42, 44], "g2": [55, 72, 48, 68, 51, 75, 49, 64], "n1_lbl": "Servidor_A", "n2_lbl": "Servidor_B", "alfa": 0.05},
        "supuestos": "Cuando Levene detecta varianzas distintas, debe reportarse t de Welch con grados de libertad de Satterthwaite.",
    },
    {
        "id": 15, "tema": TEMAS_INFERENCIA_30[4], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "2_medias",
        "enunciado": "Capacidad pulmonar FEV1 (L) en pacientes asmáticos tratados con Broncodilatador X vs. Placebo (α = 0.01).",
        "params": {"g1": [2.85, 3.10, 2.95, 3.20, 3.05, 2.90, 3.15, 3.00, 3.12], "g2": [2.45, 2.60, 2.50, 2.40, 2.55, 2.62, 2.48, 2.52, 2.46], "n1_lbl": "Tratamiento_X", "n2_lbl": "Placebo", "alfa": 0.01},
        "supuestos": "Verificar Shapiro-Wilk por grupo y Levene antes de interpretar el intervalo al 99%.",
    },

    # --- TEMA 6: DIFERENCIA DE PROPORCIONES ---
    {
        "id": 16, "tema": TEMAS_INFERENCIA_30[5], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "2_prop",
        "enunciado": "En un ensayo clínico, 48 de 80 pacientes con Fármaco Nuevo mejoraron, frente a 30 de 75 con Terapia Estándar. Construya el IC 95% para p₁ - p₂ y pruebe H₀: p₁ = p₂ (α = 0.05).",
        "params": {"x1": 48, "n1": 80, "x2": 30, "n2": 75, "alfa": 0.05},
        "supuestos": "Muestras independientes y al menos 5 éxitos y 5 fracasos en cada grupo.",
    },
    {
        "id": 17, "tema": TEMAS_INFERENCIA_30[5], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "2_prop",
        "enunciado": "La Línea 1 produjo 14 piezas defectuosas de 250 inspeccionadas, y la Línea 2 produjo 27 de 250. Evalúe si existe diferencia significativa en proporción de defectos (α = 0.05).",
        "params": {"x1": 14, "n1": 250, "x2": 27, "n2": 250, "alfa": 0.05},
        "supuestos": "Uso de proporción combinada p̂ para el error estándar bajo H₀.",
    },
    {
        "id": 18, "tema": TEMAS_INFERENCIA_30[5], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "2_prop",
        "enunciado": "Incidencia de infección postoperatoria con antibiótico profiláctico (9/180) vs. sin profilaxis (24/175) al nivel α = 0.01.",
        "params": {"x1": 9, "n1": 180, "x2": 24, "n2": 175, "alfa": 0.01},
        "supuestos": "Verificar si el IC 99% excluye el cero (equivalente a rechazar H₀ bilateral al 1%).",
    },

    # --- TEMA 7: COMPARACIÓN DE 2 VARIANZAS (PRUEBA F) ---
    {
        "id": 19, "tema": TEMAS_INFERENCIA_30[6], "nivel": "Básico", "area": "Ingeniería",
        "tipo": "2_var_f",
        "enunciado": "Se compara la precisión (varianza) de llenado entre Máquina A y Máquina B. Calcule s₁², s₂², estadístico F, IC 95% para σ₁²/σ₂² y p-valor (α = 0.05).",
        "params": {"g1": [10.4, 9.6, 10.5, 9.5, 10.3, 9.7, 10.6, 9.4], "g2": [10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 9.9, 10.0], "n1_lbl": "Maquina_A", "n2_lbl": "Maquina_B", "alfa": 0.05},
        "supuestos": "La prueba F exige normalidad en ambos grupos; si falla normalidad, usar Levene/Brown-Forsythe.",
    },
    {
        "id": 20, "tema": TEMAS_INFERENCIA_30[6], "nivel": "Intermedio", "area": "Bioestadística",
        "tipo": "2_var_f",
        "enunciado": "Variabilidad en el tiempo de coagulación (segundos) entre dos reactivos de laboratorio (Reactivo 1 vs. Reactivo 2) con α = 0.05.",
        "params": {"g1": [12.1, 13.8, 11.5, 14.2, 12.9, 13.5, 11.8], "g2": [12.6, 12.9, 12.4, 13.0, 12.7, 12.8, 12.5], "n1_lbl": "Reactivo_1", "n2_lbl": "Reactivo_2", "alfa": 0.05},
        "supuestos": "Si el IC para σ₁²/σ₂² no contiene el 1, se rechaza igualdad de varianzas.",
    },
    {
        "id": 21, "tema": TEMAS_INFERENCIA_30[6], "nivel": "Avanzado", "area": "Ingeniería",
        "tipo": "2_var_f",
        "enunciado": "Dispersión de rugosidad superficial (µm) en piezas mecanizadas con herramienta nueva vs. desgastada (α = 0.01).",
        "params": {"g1": [1.12, 1.18, 1.15, 1.14, 1.16, 1.13, 1.17, 1.15], "g2": [1.05, 1.32, 0.98, 1.40, 1.10, 1.35, 0.95, 1.28], "n1_lbl": "Herr_Nueva", "n2_lbl": "Herr_Desgastada", "alfa": 0.01},
        "supuestos": "Diagnóstico previo a elegir entre ANOVA/t-Student clásico o corrección de Welch.",
    },

    # --- TEMA 8: HOMOGENEIDAD DE VARIANZAS (LEVENE / BARTLETT) ---
    {
        "id": 22, "tema": TEMAS_INFERENCIA_30[7], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "levene_k",
        "enunciado": "Evaluar homocedasticidad de respuesta glucémica entre 3 tratamientos (Placebo, Dosis Baja, Dosis Alta) construyendo paso a paso la tabla de desviaciones absolutas Z_ij = |y_ij - mediana_i|.",
        "params": {"grupos": {"Placebo": [12, 15, 14, 10, 13, 14], "Dosis_Baja": [10, 22, 8, 25, 15, 29], "Dosis_Alta": [14, 16, 15, 13, 15, 17]}, "alfa": 0.05},
        "supuestos": "Levene centrado en la mediana (Brown-Forsythe) no requiere normalidad y es el estándar previo al ANOVA.",
    },
    {
        "id": 23, "tema": TEMAS_INFERENCIA_30[7], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "levene_k",
        "enunciado": "Comparar la estabilidad (varianza) de espesor en 3 turnos de producción (Mañana, Tarde, Noche) mediante Levene y Bartlett.",
        "params": {"grupos": {"Manana": [2.01, 1.99, 2.00, 2.02, 1.98], "Tarde": [2.05, 1.94, 2.08, 1.92, 2.04], "Noche": [2.15, 1.82, 2.20, 1.78, 2.12]}, "alfa": 0.05},
        "supuestos": "Si p <= 0.05 en Levene, se debe usar ANOVA de Welch o Kruskal-Wallis en lugar del ANOVA tradicional.",
    },
    {
        "id": 24, "tema": TEMAS_INFERENCIA_30[7], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "levene_k",
        "enunciado": "Dispersión de biomarcadores inflamatorios en 4 hospitales con tamaños muestrales distintos (n desbalanceado).",
        "params": {"grupos": {"Hosp_A": [18, 20, 19, 21, 19], "Hosp_B": [15, 28, 12, 31, 17, 26], "Hosp_C": [19, 21, 20, 18], "Hosp_D": [14, 25, 16, 29, 22]}, "alfa": 0.05},
        "supuestos": "Levene maneja grupos desbalanceados directamente mediante ANOVA unidireccional sobre Z_ij.",
    },

    # --- TEMA 9: MUESTRAS PAREADAS ---
    {
        "id": 25, "tema": TEMAS_INFERENCIA_30[8], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "pareadas",
        "enunciado": "Presión arterial diastólica (mmHg) en n = 8 pacientes Antes y Después de 4 semanas de ejercicio aeróbico. Resuelva t-Pareada y Wilcoxon con rangos con signo paso a paso.",
        "params": {"pre": [92, 88, 95, 90, 86, 94, 89, 91], "post": [84, 82, 87, 85, 81, 86, 84, 83], "alfa": 0.05},
        "supuestos": "La normalidad se evalúa sobre las diferencias d_i = Post - Pre; si falla, se usa Wilcoxon.",
    },
    {
        "id": 26, "tema": TEMAS_INFERENCIA_30[8], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "pareadas",
        "enunciado": "Consumo energético (kWh/día) de n = 8 máquinas antes y después de mantenimiento preventivo.",
        "params": {"pre": [145, 152, 138, 160, 149, 155, 142, 158], "post": [139, 144, 135, 150, 143, 147, 138, 149], "alfa": 0.05},
        "supuestos": "Observaciones emparejadas por unidad experimental para eliminar variabilidad entre máquinas.",
    },
    {
        "id": 27, "tema": TEMAS_INFERENCIA_30[8], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "pareadas",
        "enunciado": "Escala de dolor (0-10) en n = 9 pacientes antes y después de fisioterapia (variable ordinal/asimétrica: priorizar Wilcoxon).",
        "params": {"pre": [8, 7, 9, 6, 8, 9, 7, 8, 9], "post": [4, 5, 4, 5, 3, 5, 4, 6, 4], "alfa": 0.01},
        "supuestos": "En escalas ordinales o diferencias asimétricas, Wilcoxon de rangos con signo es la prueba indicada.",
    },

    # --- TEMA 10: PRUEBAS NO PARAMÉTRICAS INDEPENDIENTES ---
    {
        "id": 28, "tema": TEMAS_INFERENCIA_30[9], "nivel": "Básico", "area": "Bioestadística",
        "tipo": "mann_whitney",
        "enunciado": "Días de recuperación post-infección con atípicos (asimetría fuerte) entre Terapia A y Terapia B. Construya la tabla ordenada de rangos paso a paso y calcule U de Mann-Whitney.",
        "params": {"g1": [5, 7, 6, 18, 8, 6], "g2": [3, 4, 5, 4, 3, 6], "n1_lbl": "Terapia_A", "n2_lbl": "Terapia_B", "alfa": 0.05},
        "supuestos": "No requiere normalidad; evalúa desplazamiento de distribuciones/medianas mediante suma de rangos.",
    },
    {
        "id": 29, "tema": TEMAS_INFERENCIA_30[9], "nivel": "Intermedio", "area": "Ingeniería",
        "tipo": "mann_whitney",
        "enunciado": "Tiempo hasta fallo (horas) con colas pesadas entre Componente Proveedor 1 y Proveedor 2.",
        "params": {"g1": [120, 135, 128, 310, 140, 125, 132], "g2": [95, 102, 98, 110, 92, 105, 99], "n1_lbl": "Proveedor_1", "n2_lbl": "Proveedor_2", "alfa": 0.05},
        "supuestos": "Robusta frente a valores extremos donde t-Student pierde potencia.",
    },
    {
        "id": 30, "tema": TEMAS_INFERENCIA_30[9], "nivel": "Avanzado", "area": "Bioestadística",
        "tipo": "kruskal_3",
        "enunciado": "Comparación no paramétrica de 3 grupos independientes (Kruskal-Wallis) para carga viral (copias/mL) con distribución fuertemente sesgada.",
        "params": {"grupos": {"Esquema_1": [450, 520, 490, 1800, 510], "Esquema_2": [210, 240, 195, 260, 225], "Esquema_3": [340, 390, 360, 410, 375]}, "alfa": 0.05},
        "supuestos": "Extensión de Mann-Whitney a k ≥ 3 grupos independientes mediante rangos conjuntos (estadístico H).",
    },
]

BANCO_POR_MODULO = {
    "m1_descriptiva": [
        {"nivel": "Básico", "area": "Bioestadística", "enunciado": "Presión arterial sistólica en 8 pacientes: media, mediana, desv. estándar e IQR."},
        {"nivel": "Intermedio", "area": "Ingeniería", "enunciado": "Resistencia de concreto con dato atípico: impacto en media vs. mediana."},
        {"nivel": "Avanzado", "area": "Bioestadística", "enunciado": "Tiempos de coagulación sesgados: justificación de medidas robustas."},
    ],
    "m2_probabilidades": [
        {"nivel": "Básico", "area": "Bioestadística", "enunciado": "Sensibilidad, especificidad, VPP y VPN con prevalencia del 5%."},
        {"nivel": "Intermedio", "area": "Ingeniería", "enunciado": "Confiabilidad de sistemas en serie vs. paralelo."},
        {"nivel": "Avanzado", "area": "Bioestadística", "enunciado": "Distribución de Poisson para eventos adversos por 1,000 paciente-días."},
    ],
    "m3_inferencia": BANCO_INFERENCIA_30,
    "m4_contingencia": [
        {"nivel": "Básico", "area": "Bioestadística", "enunciado": "Tabaquismo y EPOC: OR, RR y prueba Chi-cuadrado."},
        {"nivel": "Intermedio", "area": "Bioestadística", "enunciado": "Tabla 2x2 con frecuencia esperada < 5: Prueba Exacta de Fisher."},
        {"nivel": "Avanzado", "area": "Ingeniería", "enunciado": "Turno de operación vs. tipo de falla en tabla r x c."},
    ],
    "m5_anova": [
        {"nivel": "Básico", "area": "Bioestadística", "enunciado": "3 dosis de fármaco: Shapiro-Wilk, Levene y ANOVA de 1 vía."},
        {"nivel": "Intermedio", "area": "Ingeniería", "enunciado": "4 líneas de ensamblaje sin normalidad: Kruskal-Wallis."},
        {"nivel": "Avanzado", "area": "Ingeniería", "enunciado": "Diseño factorial temperatura x catalizador con interacción."},
    ],
    "m6_regresion_lineal": [
        {"nivel": "Básico", "area": "Bioestadística", "enunciado": "IMC vs. triglicéridos: pendiente, R² e IC de predicción."},
        {"nivel": "Intermedio", "area": "Ingeniería", "enunciado": "Diagnóstico de residuos: linealidad, normalidad y homocedasticidad."},
        {"nivel": "Avanzado", "area": "Ingeniería", "enunciado": "Regresión múltiple con VIF y selección de variables."},
    ],
    "m7_regresion_logistica": [
        {"nivel": "Básico", "area": "Bioestadística", "enunciado": "Reingreso hospitalario y Odds Ratios ajustados."},
        {"nivel": "Intermedio", "area": "Bioestadística", "enunciado": "Curva ROC, AUC y punto de corte óptimo."},
        {"nivel": "Avanzado", "area": "Ingeniería", "enunciado": "Detección de lotes defectuosos y calibración."},
    ],
    "m8_ejecutiva": [
        {"nivel": "Básico", "area": "Bioestadística", "enunciado": "Resumen ejecutivo clínico con tamaño de efecto e IC."},
        {"nivel": "Intermedio", "area": "Ingeniería", "enunciado": "Tablero de control Cp/Cpk y alertas de deriva."},
        {"nivel": "Avanzado", "area": "Bioestadística", "enunciado": "Costo-efectividad y limitaciones metodológicas."},
    ],
}

CASOS_EXCEL_M3 = [
    {
        "id": 101,
        "tema": "10. Pruebas No Paramétricas Independientes (Mann-Whitney / Kruskal-Wallis)",
        "nivel": "Excel — U de Mann-Whitney",
        "area": "Ingeniería / Educación",
        "tipo": "mann_whitney",
        "enunciado": (
            "Se han recolectado los tiempos (horas) por semana que dedican a navegar en buscadores "
            "académicos en internet dos grupos de estudiantes (Rural vs. Urbano). ¿Existe diferencia "
            "entre los tiempos en ambos grupos? (α = 0.05, bilateral)."
        ),
        "supuestos": "Muestras independientes sin exigir normalidad; se ordenan conjuntamente y se asignan rangos promedio.",
        "params": {
            "g1": [1.1, 3.4, 4.3, 2.1, 7.0, 2.5, 2.2, 3.0, 2.9, 3.5, 4.0, 9.0, 10.0],
            "g2": [7.0, 8.0, 3.0, 5.0, 6.2, 4.4, 8.5, 5.1, 5.8, 4.7, 10.0],
            "n1_lbl": "Rural",
            "n2_lbl": "Urbano",
            "alfa": 0.05,
        },
    },
    {
        "id": 102,
        "tema": "8. Homogeneidad de Varianzas en k ≥ 2 Grupos (Levene / Bartlett)",
        "nivel": "Excel — Test de Levene",
        "area": "Ingeniería / Educación",
        "tipo": "levene_k",
        "enunciado": (
            "Con los mismos grupos Rural (n=13, mediana=3.4) y Urbano (n=11, mediana=5.8), "
            "calcule Z1j = |X1j - Me1|, Z2j = |X2j - Me2| y el estadístico W de Levene (α = 0.05)."
        ),
        "supuestos": "Levene centrado en la mediana es robusto frente a asimetría antes de decidir entre t-pooled y t-Welch.",
        "params": {
            "grupos": {
                "Rural": [1.1, 3.4, 4.3, 2.1, 7.0, 2.5, 2.2, 3.0, 2.9, 3.5, 4.0, 9.0, 10.0],
                "Urbano": [7.0, 8.0, 3.0, 5.0, 6.2, 4.4, 8.5, 5.1, 5.8, 4.7, 10.0],
            },
            "alfa": 0.05,
        },
    },
    {
        "id": 103,
        "tema": "9. Muestras Pareadas / Mediana (Prueba de Signos)",
        "nivel": "Excel — Prueba de Signos (Bilateral)",
        "area": "Ingeniería",
        "tipo": "prueba_signos",
        "enunciado": (
            "Resistencia al esfuerzo cortante (psi) en n = 20 observaciones. "
            "Contraste H₀: Me = 2000 vs. H₁: Me ≠ 2000 (α = 0.05, bilateral)."
        ),
        "supuestos": "Solo utiliza el signo de d_i = X_i - Me₀ (r+ positivos, r- negativos) bajo Binomial(n, 0.5).",
        "params": {
            "datos": [
                2158.7, 1678.15, 2316.0, 2061.3, 2207.5, 1708.3, 1784.7, 2575.1, 2357.9, 2256.7,
                2165.2, 2399.55, 1779.8, 2336.75, 1765.3, 2053.5, 2414.4, 2200.5, 2654.2, 1753.7,
            ],
            "me0": 2000.0,
            "alfa": 0.05,
            "alt": "two-sided",
        },
    },
    {
        "id": 104,
        "tema": "9. Muestras Pareadas / Mediana (Prueba de Signos)",
        "nivel": "Excel — Prueba de Signos (Cola Derecha)",
        "area": "Educación",
        "tipo": "prueba_signos",
        "enunciado": (
            "Notas del último examen parcial de n = 10 estudiantes: [9, 12, 8, 8, 15, 11, 8, 11, 13, 15]. "
            "Pruebe si la mediana poblacional es mayor que 13 (H₁: Me > 13, α = 0.05)."
        ),
        "supuestos": "Prueba unilateral superior: p-valor = P(R+ ≥ r+). Se descarta el empate (13).",
        "params": {
            "datos": [9, 12, 8, 8, 15, 11, 8, 11, 13, 15],
            "me0": 13.0,
            "alfa": 0.05,
            "alt": "greater",
        },
    },
    {
        "id": 105,
        "tema": "9. Muestras Pareadas / Mediana (Prueba de Signos)",
        "nivel": "Excel — Prueba de Signos (Tiendas, Bilateral)",
        "area": "Ingeniería / Comercio",
        "tipo": "prueba_signos",
        "enunciado": (
            "Unidades vendidas en n = 13 tiendas: [15, 25, 32, 20, 34, 30, 31, 16, 28, 22, 36, 23, 24]. "
            "Contraste H₀: Me = 20 vs. H₁: Me ≠ 20 (α = 0.05)."
        ),
        "supuestos": "Bilateral: se descarta el empate (20), quedando n = 12, r+ = 10, p-valor = 2·P(R+ ≥ 10).",
        "params": {
            "datos": [15, 25, 32, 20, 34, 30, 31, 16, 28, 22, 36, 23, 24],
            "me0": 20.0,
            "alfa": 0.05,
            "alt": "two-sided",
        },
    },
    {
        "id": 106,
        "tema": "10. Pruebas No Paramétricas (Prueba de Rachas)",
        "nivel": "Excel — Prueba de Rachas (Aleatoria)",
        "area": "Ingeniería",
        "tipo": "prueba_rachas",
        "enunciado": (
            "Secuencia en orden temporal de 12 observaciones: [18, 21, 24, 19, 15, 25, 28, 14, 12, 22, 26, 20]. "
            "Evalúe si la muestra es aleatoria mediante la Prueba de Rachas (α = 0.05)."
        ),
        "supuestos": "Corte en la mediana muestral (Me = 20.5). Aproximación normal Z.",
        "params": {
            "datos": [18, 21, 24, 19, 15, 25, 28, 14, 12, 22, 26, 20],
            "alfa": 0.05,
        },
    },
    {
        "id": 107,
        "tema": "10. Pruebas No Paramétricas (Prueba de Rachas)",
        "nivel": "Excel — Prueba de Rachas (Tendencia)",
        "area": "Ingeniería",
        "tipo": "prueba_rachas",
        "enunciado": (
            "Secuencia temporal con posible tendencia creciente: [10, 11, 13, 12, 14, 15, 22, 24, 25, 28, 27, 30]. "
            "Evalúe aleatoriedad con la Prueba de Rachas (α = 0.05)."
        ),
        "supuestos": "Muy pocas rachas (R = 2) producen un Z muy negativo indicando no aleatoriedad.",
        "params": {
            "datos": [10, 11, 13, 12, 14, 15, 22, 24, 25, 28, 27, 30],
            "alfa": 0.05,
        },
    },
]
