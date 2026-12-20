import hashlib
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats


_ALTERNATIVAS = {
    "Bilateral (≠)": "two-sided",
    "Cola derecha (>)": "greater",
    "Cola izquierda (<)": "less",
}


def _muestra(valores, minimo=2):
    serie = pd.to_numeric(pd.Series(valores), errors="coerce")
    arreglo = serie.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(arreglo) < minimo:
        raise ValueError(f"Se requieren al menos {minimo} observaciones válidas.")
    return arreglo


def _diagnostico_shapiro(valores):
    valores = _muestra(valores, minimo=3)
    if len(valores) > 5000:
        indices = np.linspace(0, len(valores) - 1, 5000, dtype=int)
        valores = valores[indices]
    with np.errstate(all="ignore"):
        prueba = stats.shapiro(valores)
    return {"W": float(prueba.statistic), "pvalor": float(prueba.pvalue)}


def _validar_alfa(alfa, confianza):
    if not 0 < alfa < 1:
        raise ValueError("α debe estar entre 0 y 1.")
    if not 0 < confianza < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")


def _colas_criticas(distribucion, alfa, alternativa, args=()):
    if alternativa == "two-sided":
        return (
            float(distribucion.ppf(alfa / 2, *args)),
            float(distribucion.ppf(1 - alfa / 2, *args)),
        )
    if alternativa == "greater":
        return (float(distribucion.ppf(1 - alfa, *args)), None)
    return (None, float(distribucion.ppf(alfa, *args)))


def _pvalor_continuo(distribucion, estadistico, alternativa, args=()):
    cdf = float(distribucion.cdf(estadistico, *args))
    sf = float(distribucion.sf(estadistico, *args))
    if alternativa == "two-sided":
        return min(1.0, 2 * min(cdf, sf))
    return sf if alternativa == "greater" else cdf


def _resultado_base(nombre, estadistico, pvalor, alfa, alternativa, pasos, formula, hipotesis):
    return {
        "nombre": nombre,
        "estadistico": float(estadistico),
        "pvalor": float(pvalor),
        "alfa": float(alfa),
        "alternativa": alternativa,
        "pasos": pasos,
        "formula": formula,
        "hipotesis": hipotesis,
        "rechaza": bool(pvalor <= alfa),
    }


def _intervalo_muestra(valores, estimando, confianza, categoria_exito=None):
    alfa = 1 - confianza
    z = float(stats.norm.ppf(1 - alfa / 2))
    n = len(valores)

    if estimando == "Media":
        if n < 2:
            raise ValueError("El intervalo t para la media requiere al menos dos datos.")
        media = float(np.mean(valores))
        s = float(np.std(valores, ddof=1))
        t_crit = float(stats.t.ppf(1 - alfa / 2, n - 1))
        ee = s / math.sqrt(n)
        return {
            "estimacion": media,
            "inferior": media - t_crit * ee,
            "superior": media + t_crit * ee,
            "metodo": "t de Student",
            "cobertura": confianza,
            "pasos": [
                {"Paso": "n", "Valor": n, "Fórmula equivalente": "=CONTAR(rango)"},
                {"Paso": "Media muestral", "Valor": media, "Fórmula equivalente": "=PROMEDIO(rango)"},
                {"Paso": "Desviación estándar muestral", "Valor": s, "Fórmula equivalente": "=DESVEST.M(rango)"},
                {"Paso": "Error estándar", "Valor": ee, "Fórmula equivalente": "=s/RAIZ(n)"},
                {"Paso": "t crítico", "Valor": t_crit, "Fórmula equivalente": "=INV.T.2C(1-confianza;n-1)"},
            ],
        }

    if estimando == "Mediana":
        ordenados = np.sort(valores)
        candidatos = []
        for r in range(1, n // 2 + 2):
            cobertura_real = 1 - 2 * stats.binom.cdf(r - 1, n, 0.5)
            if cobertura_real >= confianza:
                candidatos.append((r, float(cobertura_real)))
        r, cobertura_real = candidatos[-1] if candidatos else (1, float(1 - 2 * 0.5**n))
        return {
            "estimacion": float(np.median(ordenados)),
            "inferior": float(ordenados[r - 1]),
            "superior": float(ordenados[n - r]),
            "metodo": "Intervalo exacto por estadísticos de orden (prueba de signos)",
            "cobertura": cobertura_real,
            "pasos": [
                {"Paso": "Mediana muestral", "Valor": float(np.median(ordenados)), "Fórmula equivalente": "=MEDIANA(rango)"},
                {"Paso": "Orden estadístico r", "Valor": r, "Fórmula equivalente": "r elegido para la cobertura binomial"},
                {"Paso": "Límite inferior", "Valor": float(ordenados[r - 1]), "Fórmula equivalente": "=K.ESIMO.MENOR(rango;r)"},
                {"Paso": "Límite superior", "Valor": float(ordenados[n - r]), "Fórmula equivalente": "=K.ESIMO.MAYOR(rango;r)"},
                {"Paso": "Cobertura alcanzada", "Valor": cobertura_real, "Fórmula equivalente": "=1-2*DISTR.BINOM(r-1;n;0,5;VERDADERO)"},
            ],
        }

    if estimando == "Varianza":
        if n < 2:
            raise ValueError("El intervalo para la varianza requiere al menos dos datos.")
        varianza = float(np.var(valores, ddof=1))
        if varianza <= 0:
            raise ValueError("La varianza muestral es cero; no se puede formar el intervalo χ² usual.")
        gl = n - 1
        inferior = gl * varianza / stats.chi2.ppf(1 - alfa / 2, gl)
        superior = gl * varianza / stats.chi2.ppf(alfa / 2, gl)
        return {
            "estimacion": varianza,
            "inferior": float(inferior),
            "superior": float(superior),
            "metodo": "χ² (requiere población aproximadamente normal)",
            "cobertura": confianza,
            "pasos": [
                {"Paso": "Varianza muestral s²", "Valor": varianza, "Fórmula equivalente": "=VAR.S(rango)"},
                {"Paso": "Grados de libertad", "Valor": gl, "Fórmula equivalente": "=n-1"},
                {"Paso": "χ² inferior", "Valor": float(stats.chi2.ppf(alfa / 2, gl)), "Fórmula equivalente": "=INV.CHICUAD(α/2;gl)"},
                {"Paso": "χ² superior", "Valor": float(stats.chi2.ppf(1 - alfa / 2, gl)), "Fórmula equivalente": "=INV.CHICUAD(1-α/2;gl)"},
            ],
        }

    if estimando == "Proporción":
        exitos = int(np.sum(valores))
        phat = exitos / n
        denominador = 1 + z**2 / n
        centro = (phat + z**2 / (2 * n)) / denominador
        margen = z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denominador
        return {
            "estimacion": phat,
            "inferior": max(0.0, centro - margen),
            "superior": min(1.0, centro + margen),
            "metodo": "Wilson score",
            "cobertura": confianza,
            "pasos": [
                {"Paso": "Éxitos x / tamaño n", "Valor": f"{exitos} / {n}", "Fórmula equivalente": "=CONTAR.SI(rango;éxito); =CONTAR(rango)"},
                {"Paso": "Proporción muestral p̂", "Valor": phat, "Fórmula equivalente": "=x/n"},
                {"Paso": "z crítico", "Valor": z, "Fórmula equivalente": "=INV.NORM.ESTAND(1-α/2)"},
                {"Paso": "Intervalo", "Valor": f"[{max(0.0, centro - margen):.6g}, {min(1.0, centro + margen):.6g}]", "Fórmula equivalente": "Wilson score"},
            ],
        }

    raise ValueError("Estimando no reconocido.")


def _exacta_discreta(observado, valores, masas, alfa, alternativa):
    valores = np.asarray(valores, dtype=int)
    masas = np.asarray(masas, dtype=float)
    masas = np.nan_to_num(masas, nan=0.0, posinf=0.0, neginf=0.0)
    total = masas.sum()
    if total <= 0:
        raise ValueError("No se pudo construir la distribución exacta bajo H₀.")
    masas /= total
    idx = int(np.flatnonzero(valores == observado)[0])

    if alternativa == "less":
        pvalor = float(masas[:idx + 1].sum())
        criticos = np.cumsum(masas) <= alfa + 1e-12
    elif alternativa == "greater":
        pvalor = float(masas[idx:].sum())
        criticos = np.cumsum(masas[::-1])[::-1] <= alfa + 1e-12
    else:
        masas_ordenadas = np.sort(masas)
        acumulada = np.cumsum(masas_ordenadas)
        indices = np.searchsorted(
            masas_ordenadas,
            masas + 1e-12 * max(1.0, float(np.max(masas))),
            side="right",
        ) - 1
        pporvalor = acumulada[indices]
        pvalor = float(pporvalor[idx])
        criticos = pporvalor <= alfa + 1e-12

    return min(1.0, pvalor), masas, criticos


def _resultado_discreto(nombre, observado, valores, masas, alfa, alternativa, pasos, formula, hipotesis):
    pvalor, masas_norm, criticos = _exacta_discreta(observado, valores, masas, alfa, alternativa)
    criticos_observados = np.asarray(valores, dtype=int)[criticos]
    resumen_criticos = (
        ", ".join(map(str, criticos_observados.tolist()))
        if len(criticos_observados) <= 20
        else f"{criticos_observados[0]} … {criticos_observados[-1]} ({len(criticos_observados)} valores)"
    )
    pasos.append({
        "Paso": "Región crítica exacta",
        "Valor": resumen_criticos or "No hay valores críticos para este α",
        "Fórmula equivalente": "Probabilidad exacta acumulada ≤ α",
    })
    resultado = _resultado_base(nombre, observado, pvalor, alfa, alternativa, pasos, formula, hipotesis)
    resultado["discreta"] = {
        "valores": np.asarray(valores, dtype=int),
        "masas": masas_norm,
        "criticos": criticos,
        "observado": int(observado),
    }
    return resultado


def prueba_una_muestra(valores, estimando, alfa, confianza, alternativa, referencia, metodo=""):
    _validar_alfa(alfa, confianza)
    minimo = 1 if estimando == "Proporción" else 2
    x = _muestra(valores, minimo=minimo)
    if estimando == "Proporción" and not np.isin(x, [0, 1]).all():
        raise ValueError("Para proporciones, codifique la categoría elegida como 1 y las demás como 0.")

    intervalo = _intervalo_muestra(x, estimando, confianza)
    if estimando == "Media":
        n = len(x)
        media = float(np.mean(x))
        s = float(np.std(x, ddof=1))
        if metodo == "Z (σ poblacional conocida)":
            sigma = float(referencia["sigma"])
            if sigma <= 0:
                raise ValueError("σ debe ser mayor que cero.")
            estadistico = (media - referencia["valor"]) / (sigma / math.sqrt(n))
            criticos = _colas_criticas(stats.norm, alfa, alternativa)
            pvalor = _pvalor_continuo(stats.norm, estadistico, alternativa)
            dist, args = "norm", ()
            z_critico_ic = float(stats.norm.ppf(1 - (1 - confianza) / 2))
            ic_inferior_z = media - z_critico_ic * sigma / math.sqrt(n)
            ic_superior_z = media + z_critico_ic * sigma / math.sqrt(n)
            intervalo = {
                **intervalo,
                "inferior": ic_inferior_z,
                "superior": ic_superior_z,
                "metodo": "Z (σ poblacional conocida)",
                "pasos": [
                    {"Paso": "Media muestral", "Valor": media, "Fórmula equivalente": "=PROMEDIO(rango)"},
                    {"Paso": "Error estándar con σ conocida", "Valor": sigma / math.sqrt(n), "Fórmula equivalente": "=σ/RAIZ(n)"},
                    {"Paso": "z crítico", "Valor": z_critico_ic, "Fórmula equivalente": "=INV.NORM.ESTAND(1-α/2)"},
                    {"Paso": "Límites del intervalo", "Valor": f"[{ic_inferior_z:.6g}, {ic_superior_z:.6g}]", "Fórmula equivalente": "=x̄ ± z crítico × σ/RAIZ(n)"},
                ],
            }
            nombre = "Prueba Z de una media"
            formula = "Z = (x̄ − μ₀) / (σ / √n)"
            pasos = [
                {"Paso": "Media x̄", "Valor": media, "Fórmula equivalente": "=PROMEDIO(rango)"},
                {"Paso": "Error estándar", "Valor": sigma / math.sqrt(n), "Fórmula equivalente": "=σ/RAIZ(n)"},
                {"Paso": "Z calculado", "Valor": estadistico, "Fórmula equivalente": "=(x̄-μ₀)/(σ/RAIZ(n))"},
                {"Paso": "Z crítico(s)", "Valor": str(criticos), "Fórmula equivalente": "=INV.NORM.ESTAND(1-α/2)"},
            ]
        else:
            gl = n - 1
            ee = s / math.sqrt(n)
            estadistico = (media - referencia["valor"]) / ee if ee > 0 else (0.0 if media == referencia["valor"] else math.copysign(math.inf, media - referencia["valor"]))
            criticos = _colas_criticas(stats.t, alfa, alternativa, (gl,))
            pvalor = _pvalor_continuo(stats.t, estadistico, alternativa, (gl,))
            dist, args = "t", (gl,)
            nombre = "Prueba t de una media"
            formula = "t = (x̄ − μ₀) / (s / √n), gl = n − 1"
            pasos = [
                {"Paso": "n, x̄, s", "Valor": f"{n}, {media:.6g}, {s:.6g}", "Fórmula equivalente": "=CONTAR(rango); =PROMEDIO(rango); =DESVEST.M(rango)"},
                {"Paso": "Error estándar", "Valor": ee, "Fórmula equivalente": "=s/RAIZ(n)"},
                {"Paso": "t calculado", "Valor": estadistico, "Fórmula equivalente": "=(x̄-μ₀)/(s/RAIZ(n))"},
                {"Paso": "gl; t crítico(s)", "Valor": f"{gl}; {criticos}", "Fórmula equivalente": "=n-1; =INV.T(1-α/2;gl)"},
            ]
        resultado = _resultado_base(nombre, estadistico, pvalor, alfa, alternativa, pasos, formula, "H₀: μ = μ₀")
        resultado["distribucion"] = (dist, args, criticos)
        if metodo != "Z (σ poblacional conocida)":
            resultado["advertencia_metodo"] = "La prueba t supone observaciones independientes y normalidad aproximada (o tamaño muestral suficiente)."
        if n >= 3:
            resultado["diagnosticos"] = {"Shapiro–Wilk (muestra)": _diagnostico_shapiro(x)}

    elif estimando == "Mediana":
        n = len(x)
        diferencias = x - float(referencia["valor"])
        signos = diferencias[diferencias != 0]
        r_pos = int(np.sum(signos > 0))
        n_sin_empates = len(signos)
        if metodo == "Wilcoxon (requiere simetría)":
            if n_sin_empates == 0:
                raise ValueError("Todas las diferencias son cero; Wilcoxon no tiene rangos para contrastar.")
            prueba = stats.wilcoxon(diferencias, alternative=alternativa, method="auto")
            pvalor = float(prueba.pvalue)
            if alternativa == "two-sided":
                signo_z = np.sign(np.median(diferencias)) if np.median(diferencias) else np.sign(np.mean(diferencias))
                z_calc = float(signo_z * stats.norm.isf(pvalor / 2))
            elif alternativa == "greater":
                z_calc = float(stats.norm.isf(pvalor))
            else:
                z_calc = float(stats.norm.ppf(pvalor))
            criticos = _colas_criticas(stats.norm, alfa, alternativa)
            resultado = _resultado_base(
                "Wilcoxon de rangos con signo (aproximación normal)",
                float(prueba.statistic),
                pvalor,
                alfa,
                alternativa,
                [
                    {"Paso": "Pares no nulos", "Valor": n_sin_empates, "Fórmula equivalente": "Excluir diferencias iguales a cero"},
                    {"Paso": "Suma de rangos con signo", "Valor": float(prueba.statistic), "Fórmula equivalente": "Rangos promedio de |dᵢ|"},
                    {"Paso": "Z aproximado; crítico(s)", "Valor": f"{z_calc:.6g}; {criticos}", "Fórmula equivalente": "Aproximación normal de Wilcoxon"},
                ],
                "Rangos de |dᵢ|; estadístico W = min(W⁺, W⁻) según convención.",
                "H₀: mediana = m₀; la interpretación de Wilcoxon supone simetría de las diferencias.",
            )
            resultado["distribucion"] = ("norm", (), criticos)
            resultado["estadistico_grafico"] = z_calc
            resultado["nombre_estadistico_grafico"] = "Z aproximado"
        else:
            valores = np.arange(n_sin_empates + 1)
            masas = stats.binom.pmf(valores, n_sin_empates, 0.5)
            resultado = _resultado_discreto(
                "Prueba exacta de signos para una mediana",
                r_pos,
                valores,
                masas,
                alfa,
                alternativa,
                [
                    {"Paso": "Diferencias dᵢ = xᵢ − m₀", "Valor": f"{int(np.sum(diferencias > 0))} positivas; {int(np.sum(diferencias < 0))} negativas; {int(np.sum(diferencias == 0))} empates", "Fórmula equivalente": "=SIGNO(xᵢ-m₀)"},
                    {"Paso": "n efectivo sin empates", "Valor": n_sin_empates, "Fórmula equivalente": "Excluir dᵢ = 0"},
                    {"Paso": "Rangos positivos r⁺", "Valor": r_pos, "Fórmula equivalente": "=CONTAR.SI(rango_signos;\"+\")"},
                    {"Paso": "p-valor exacto", "Valor": "Ver distribución binomial y región crítica", "Fórmula equivalente": "X ~ Binomial(n efectivo; 0,5)"},
                ],
                "X = número de signos positivos ~ Binomial(n efectivo, 0,5).",
                "H₀: mediana = m₀",
            )
        resultado["intervalo"] = intervalo
        resultado["tabla_datos"] = pd.DataFrame({
            "Observación": np.arange(1, n + 1),
            "Dato": x,
            "Diferencia respecto a m₀": diferencias,
            "Signo": np.where(diferencias > 0, "+", np.where(diferencias < 0, "−", "0")),
        })

    elif estimando == "Varianza":
        n = len(x)
        s2 = float(np.var(x, ddof=1))
        sigma0 = float(referencia["valor"])
        if s2 <= 0 or sigma0 <= 0:
            raise ValueError("La varianza muestral y la varianza hipotética deben ser mayores que cero.")
        gl = n - 1
        estadistico = gl * s2 / sigma0
        criticos = _colas_criticas(stats.chi2, alfa, alternativa, (gl,))
        pvalor = _pvalor_continuo(stats.chi2, estadistico, alternativa, (gl,))
        resultado = _resultado_base(
            "Prueba χ² de una varianza",
            estadistico,
            pvalor,
            alfa,
            alternativa,
            [
                {"Paso": "Varianza muestral s²", "Valor": s2, "Fórmula equivalente": "=VAR.S(rango)"},
                {"Paso": "Grados de libertad", "Valor": gl, "Fórmula equivalente": "=n-1"},
                {"Paso": "χ² calculado", "Valor": estadistico, "Fórmula equivalente": "=(n-1)*s²/σ₀²"},
                {"Paso": "χ² crítico(s)", "Valor": str(criticos), "Fórmula equivalente": "=INV.CHICUAD(1-α;gl)"},
            ],
            "χ² = (n − 1)s² / σ₀²",
            "H₀: σ² = σ₀²; requiere normalidad poblacional.",
        )
        resultado["distribucion"] = ("chi2", (gl,), criticos)
        resultado["advertencia_metodo"] = "El intervalo y la prueba χ² para varianza requieren una población aproximadamente normal."
        if n >= 3:
            resultado["diagnosticos"] = {"Shapiro–Wilk (muestra)": _diagnostico_shapiro(x)}

    else:
        n = len(x)
        exitos = int(np.sum(x))
        p0 = float(referencia["valor"])
        if not 0 <= p0 <= 1:
            raise ValueError("La proporción hipotética p₀ debe estar entre 0 y 1.")
        valores = np.arange(n + 1)
        masas = stats.binom.pmf(valores, n, p0)
        resultado = _resultado_discreto(
            "Prueba binomial exacta de una proporción",
            exitos,
            valores,
            masas,
            alfa,
            alternativa,
            [
                {"Paso": "Éxitos x / tamaño n", "Valor": f"{exitos} / {n}", "Fórmula equivalente": "=CONTAR.SI(rango;éxito); =CONTAR(rango)"},
                {"Paso": "Proporción muestral p̂", "Valor": exitos / n, "Fórmula equivalente": "=x/n"},
                {"Paso": "Distribución bajo H₀", "Valor": f"Binomial(n={n}, p₀={p0:g})", "Fórmula equivalente": "X ~ Binomial(n,p₀)"},
                {"Paso": "p-valor exacto", "Valor": "Ver tabla de probabilidades y región crítica", "Fórmula equivalente": "=DISTR.BINOM(x;n;p₀;FALSO)"},
            ],
            "X = número de éxitos ~ Binomial(n, p₀)",
            "H₀: p = p₀",
        )
        resultado["intervalo"] = intervalo

    resultado["intervalo"] = resultado.get("intervalo", intervalo)
    resultado["alternativa_texto"] = next((k for k, v in _ALTERNATIVAS.items() if v == alternativa), alternativa)
    return resultado


def _intervalo_diferencia_medias(a, b, confianza):
    n1, n2 = len(a), len(b)
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1, v2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    ee = math.sqrt(v1 / n1 + v2 / n2)
    gl = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    critico = float(stats.t.ppf(1 - (1 - confianza) / 2, gl))
    diferencia = m1 - m2
    return diferencia, diferencia - critico * ee, diferencia + critico * ee, ee, gl


def _intervalo_newcombe(x1, n1, x2, n2, confianza):
    z = float(stats.norm.ppf(1 - (1 - confianza) / 2))

    def wilson(x, n):
        p = x / n
        d = 1 + z**2 / n
        c = (p + z**2 / (2 * n)) / d
        m = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
        return max(0.0, c - m), min(1.0, c + m)

    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1)
    l2, u2 = wilson(x2, n2)
    dif = p1 - p2
    bajo = dif - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    alto = dif + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return dif, max(-1.0, bajo), min(1.0, alto)


def _bootstrap_diferencia_mediana(a, b, confianza):
    rng = np.random.default_rng(20261218)
    max_n = max(len(a), len(b))
    repeticiones = max(1000, min(5000, 4_000_000 // max_n))
    lote = max(1, min(32, 500_000 // max_n))
    medianas_diferencia = []
    for inicio in range(0, repeticiones, lote):
        cantidad = min(lote, repeticiones - inicio)
        medianas_a = np.median(rng.choice(a, size=(cantidad, len(a)), replace=True), axis=1)
        medianas_b = np.median(rng.choice(b, size=(cantidad, len(b)), replace=True), axis=1)
        medianas_diferencia.extend(medianas_a - medianas_b)
    alfa = 1 - confianza
    medianas_diferencia = np.asarray(medianas_diferencia)
    return (
        float(np.median(a) - np.median(b)),
        float(np.quantile(medianas_diferencia, alfa / 2)),
        float(np.quantile(medianas_diferencia, 1 - alfa / 2)),
        repeticiones,
    )


def prueba_dos_muestras(a, b, estimando, alfa, confianza, alternativa, metodo=""):
    _validar_alfa(alfa, confianza)
    if estimando == "Proporción":
        a = _muestra(a, 1)
        b = _muestra(b, 1)
        x1 = int(np.sum(a))
        x2 = int(np.sum(b))
        n1, n2 = len(a), len(b)
        if not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
            raise ValueError("Para proporciones, codifique la categoría de interés como 1 y las demás como 0.")
        p1, p2 = x1 / n1, x2 / n2
        tabla = np.array([[x1, n1 - x1], [x2, n2 - x2]])
        esperados = np.outer(tabla.sum(axis=1), tabla.sum(axis=0)) / tabla.sum()
        usar_fisher = metodo == "Fisher exacta" or (metodo == "Automática" and np.any(esperados < 5))
        diferencia, ic_bajo, ic_alto = _intervalo_newcombe(x1, n1, x2, n2, confianza)
        if usar_fisher:
            total_exitos = x1 + x2
            posibles = np.arange(max(0, total_exitos - n2), min(n1, total_exitos) + 1)
            masas = stats.hypergeom.pmf(posibles, n1 + n2, total_exitos, n1)
            resultado = _resultado_discreto(
                "Prueba exacta de Fisher (comparación de proporciones)",
                x1,
                posibles,
                masas,
                alfa,
                alternativa,
                [
                    {"Paso": "Éxitos / n en grupo 1", "Valor": f"{x1}/{n1} = {p1:.6g}", "Fórmula equivalente": "=éxitos₁/n₁"},
                    {"Paso": "Éxitos / n en grupo 2", "Valor": f"{x2}/{n2} = {p2:.6g}", "Fórmula equivalente": "=éxitos₂/n₂"},
                    {"Paso": "Tabla 2×2", "Valor": str(tabla.tolist()), "Fórmula equivalente": "CONTAR.SI por grupo y resultado"},
                    {"Paso": "p-valor exacto", "Valor": "Distribución hipergeométrica condicionada a márgenes", "Fórmula equivalente": "PRUEBA.EXACTA.FISHER(tabla)"},
                ],
                "Prueba exacta condicionada a los márgenes de la tabla 2×2.",
                "H₀: p₁ = p₂",
            )
        else:
            combinada = (x1 + x2) / (n1 + n2)
            ee = math.sqrt(combinada * (1 - combinada) * (1 / n1 + 1 / n2))
            if ee <= 0:
                raise ValueError("El error estándar es cero; use Fisher exacta para esta tabla.")
            z_calc = diferencia / ee
            criticos = _colas_criticas(stats.norm, alfa, alternativa)
            resultado = _resultado_base(
                "Prueba Z de dos proporciones",
                z_calc,
                _pvalor_continuo(stats.norm, z_calc, alternativa),
                alfa,
                alternativa,
                [
                    {"Paso": "p̂₁, p̂₂", "Valor": f"{p1:.6g}, {p2:.6g}", "Fórmula equivalente": "=x₁/n₁; =x₂/n₂"},
                    {"Paso": "Diferencia p̂₁ − p̂₂", "Valor": diferencia, "Fórmula equivalente": "=p̂₁-p̂₂"},
                    {"Paso": "Proporción combinada bajo H₀", "Valor": combinada, "Fórmula equivalente": "=(x₁+x₂)/(n₁+n₂)"},
                    {"Paso": "Z calculado; crítico(s)", "Valor": f"{z_calc:.6g}; {criticos}", "Fórmula equivalente": "=(p̂₁-p̂₂)/EE₀"},
                ],
                "Z = (p̂₁ − p̂₂) / √[p̂(1−p̂)(1/n₁+1/n₂)]",
                "H₀: p₁ = p₂",
            )
            resultado["distribucion"] = ("norm", (), criticos)
        resultado["intervalo"] = {
            "estimacion": diferencia,
            "inferior": ic_bajo,
            "superior": ic_alto,
            "metodo": "Newcombe basado en Wilson",
            "cobertura": confianza,
            "pasos": [
                {"Paso": "Proporciones muestrales", "Valor": f"{p1:.6g}; {p2:.6g}", "Fórmula equivalente": "=x₁/n₁; =x₂/n₂"},
                {"Paso": "Diferencia", "Valor": diferencia, "Fórmula equivalente": "=p̂₁-p̂₂"},
                {"Paso": "Método de intervalo", "Valor": "Wilson por grupo + combinación Newcombe", "Fórmula equivalente": "Combina las distancias de los límites Wilson"},
                {"Paso": "IC de diferencia", "Valor": f"[{ic_bajo:.6g}, {ic_alto:.6g}]", "Fórmula equivalente": "Newcombe: combina distancias de límites Wilson"},
            ],
        }
        resultado["tabla_datos"] = pd.DataFrame(tabla, index=["Grupo 1", "Grupo 2"], columns=["Éxitos", "No éxitos"])
        return resultado

    x, y = _muestra(a), _muestra(b)
    if estimando == "Media":
        n1, n2 = len(x), len(y)
        m1, m2 = float(np.mean(x)), float(np.mean(y))
        diferencia, ic_bajo, ic_alto, ee, gl = _intervalo_diferencia_medias(x, y, confianza)
        estadistico = diferencia / ee if ee > 0 else (0.0 if diferencia == 0 else math.copysign(math.inf, diferencia))
        criticos = _colas_criticas(stats.t, alfa, alternativa, (gl,))
        resultado = _resultado_base(
            "t de Welch para dos medias independientes",
            estadistico,
            _pvalor_continuo(stats.t, estadistico, alternativa, (gl,)),
            alfa,
            alternativa,
            [
                {"Paso": "n₁, x̄₁, s₁²", "Valor": f"{n1}, {m1:.6g}, {np.var(x, ddof=1):.6g}", "Fórmula equivalente": "=CONTAR; =PROMEDIO; =VAR.S"},
                {"Paso": "n₂, x̄₂, s₂²", "Valor": f"{n2}, {m2:.6g}, {np.var(y, ddof=1):.6g}", "Fórmula equivalente": "=CONTAR; =PROMEDIO; =VAR.S"},
                {"Paso": "Diferencia de medias", "Valor": diferencia, "Fórmula equivalente": "=x̄₁-x̄₂"},
                {"Paso": "EE y grados de libertad", "Valor": f"{ee:.6g}; {gl:.6g}", "Fórmula equivalente": "Welch-Satterthwaite"},
                {"Paso": "t calculado; crítico(s)", "Valor": f"{estadistico:.6g}; {criticos}", "Fórmula equivalente": "=diferencia/EE"},
            ],
            "t = (x̄₁ − x̄₂) / √(s₁²/n₁ + s₂²/n₂)",
            "H₀: μ₁ − μ₂ = 0",
        )
        resultado["distribucion"] = ("t", (gl,), criticos)
        resultado["advertencia_metodo"] = "Welch no exige varianzas iguales; requiere independencia y normalidad aproximada o muestras suficientemente grandes."
        prueba_levene = stats.levene(x, y, center="median")
        resultado["diagnosticos"] = {
            "Shapiro–Wilk grupo 1": _diagnostico_shapiro(x) if len(x) >= 3 else None,
            "Shapiro–Wilk grupo 2": _diagnostico_shapiro(y) if len(y) >= 3 else None,
            "Levene/Brown–Forsythe": {
                "F": float(prueba_levene.statistic),
                "pvalor": float(prueba_levene.pvalue),
            },
        }
        resultado["intervalo"] = {
            "estimacion": diferencia, "inferior": ic_bajo, "superior": ic_alto,
            "metodo": "Welch-Satterthwaite", "cobertura": confianza,
            "pasos": [
                {"Paso": "Diferencia de medias", "Valor": diferencia, "Fórmula equivalente": "=x̄₁-x̄₂"},
                {"Paso": "Error estándar Welch", "Valor": ee, "Fórmula equivalente": "=RAIZ(s₁²/n₁+s₂²/n₂)"},
                {"Paso": "gl Welch; t crítico", "Valor": f"{gl:.6g}; {stats.t.ppf(1-(1-confianza)/2, gl):.6g}", "Fórmula equivalente": "Welch-Satterthwaite; =INV.T(1-α/2;gl)"},
                {"Paso": "Límites del intervalo", "Valor": f"[{ic_bajo:.6g}, {ic_alto:.6g}]", "Fórmula equivalente": "=diferencia ± t crítico × EE"},
            ],
        }
    elif estimando == "Mediana":
        n1, n2 = len(x), len(y)
        tabla_rangos = pd.DataFrame({
            "Grupo": ["Grupo 1"] * n1 + ["Grupo 2"] * n2,
            "Dato": np.concatenate([x, y]),
        }).sort_values("Dato", kind="mergesort").reset_index(drop=True)
        tabla_rangos["Rango"] = tabla_rangos["Dato"].rank(method="average")
        suma_rangos_1 = float(tabla_rangos.loc[tabla_rangos["Grupo"] == "Grupo 1", "Rango"].sum())
        u1 = suma_rangos_1 - n1 * (n1 + 1) / 2
        unidos = np.concatenate([x, y])
        _, cuentas = np.unique(unidos, return_counts=True)
        total = n1 + n2
        correccion_empates = float(np.sum(cuentas**3 - cuentas) / (total * (total - 1)))
        var_u = n1 * n2 / 12 * (total + 1 - correccion_empates)
        if var_u <= 0:
            raise ValueError("No hay variación suficiente para calcular Mann–Whitney.")
        z_calc = (u1 - n1 * n2 / 2) / math.sqrt(var_u)
        criticos = _colas_criticas(stats.norm, alfa, alternativa)
        _, pvalor = stats.mannwhitneyu(x, y, alternative=alternativa, method="asymptotic", use_continuity=False)
        resultado = _resultado_base(
            "U de Mann–Whitney (aproximación normal con corrección de empates)",
            u1,
            float(pvalor),
            alfa,
            alternativa,
            [
                {"Paso": "Rangos combinados", "Valor": f"n₁={n1}, n₂={n2}", "Fórmula equivalente": "ORDENAR ambos grupos y asignar RANGO.PROMEDIO"},
                {"Paso": "Suma de rangos R₁", "Valor": suma_rangos_1, "Fórmula equivalente": "=SUMAR.SI(grupo;grupo₁;rango)"},
                {"Paso": "U₁", "Valor": u1, "Fórmula equivalente": "=R₁-n₁(n₁+1)/2"},
                {"Paso": "Z aproximado; crítico(s)", "Valor": f"{z_calc:.6g}; {criticos}", "Fórmula equivalente": "E[U]=n₁n₂/2; varianza ajustada por empates"},
                {"Paso": "p-valor asintótico", "Valor": float(pvalor), "Fórmula equivalente": "Aproximación normal de U"},
            ],
            "U₁ = R₁ − n₁(n₁ + 1)/2; H₀: distribuciones iguales.",
            "Mann–Whitney compara distribuciones; interpretar como diferencia de medianas requiere formas de distribución comparables.",
        )
        resultado["distribucion"] = ("norm", (), criticos)
        resultado["estadistico_grafico"] = z_calc
        resultado["nombre_estadistico_grafico"] = "Z aproximado"
        resultado["advertencia_metodo"] = "La aproximación normal de Mann–Whitney corrige empates; compara distribuciones, no solo medianas."
        resultado["intervalo"] = {
            "estimacion": 0.0,
            "inferior": 0.0,
            "superior": 0.0,
            "metodo": "Bootstrap percentil para diferencia de medianas",
            "cobertura": confianza,
        }
        estimacion, inferior, superior, repeticiones = _bootstrap_diferencia_mediana(x, y, confianza)
        resultado["intervalo"]["metodo"] = (
            f"Bootstrap percentil para diferencia de medianas ({repeticiones:,} remuestras)"
        )
        resultado["intervalo"].update({
            "estimacion": estimacion,
            "inferior": inferior,
            "superior": superior,
            "pasos": [
                {"Paso": "Diferencia de medianas observada", "Valor": estimacion, "Fórmula equivalente": "=MEDIANA(grupo₁)-MEDIANA(grupo₂)"},
                {"Paso": "Remuestras bootstrap", "Valor": repeticiones, "Fórmula equivalente": "Remuestreo con reemplazo dentro de cada grupo"},
                {"Paso": "Límites percentiles", "Valor": f"[{inferior:.6g}, {superior:.6g}]", "Fórmula equivalente": "=PERCENTIL(diferencias bootstrap; α/2 y 1-α/2)"},
            ],
        })
        resultado["tabla_datos"] = tabla_rangos
    else:
        n1, n2 = len(x), len(y)
        v1, v2 = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
        if v1 <= 0 or v2 <= 0:
            raise ValueError("Las dos varianzas muestrales deben ser mayores que cero.")
        gl1, gl2 = n1 - 1, n2 - 1
        estadistico = v1 / v2
        criticos = _colas_criticas(stats.f, alfa, alternativa, (gl1, gl2))
        resultado = _resultado_base(
            "Prueba F para cociente de dos varianzas",
            estadistico,
            _pvalor_continuo(stats.f, estadistico, alternativa, (gl1, gl2)),
            alfa,
            alternativa,
            [
                {"Paso": "Varianzas s₁², s₂²", "Valor": f"{v1:.6g}, {v2:.6g}", "Fórmula equivalente": "=VAR.S(grupo₁); =VAR.S(grupo₂)"},
                {"Paso": "Grados de libertad", "Valor": f"{gl1}, {gl2}", "Fórmula equivalente": "=n₁-1; =n₂-1"},
                {"Paso": "F calculado; crítico(s)", "Valor": f"{estadistico:.6g}; {criticos}", "Fórmula equivalente": "=s₁²/s₂²"},
            ],
            "F = s₁²/s₂²",
            "H₀: σ₁² / σ₂² = 1; sensible a falta de normalidad.",
        )
        resultado["distribucion"] = ("f", (gl1, gl2), criticos)
        alfa_ic = 1 - confianza
        resultado["intervalo"] = {
            "estimacion": estadistico,
            "inferior": float(estadistico / stats.f.ppf(1 - alfa_ic / 2, gl1, gl2)),
            "superior": float(estadistico / stats.f.ppf(alfa_ic / 2, gl1, gl2)),
            "metodo": "Intervalo F para cociente de varianzas",
            "cobertura": confianza,
            "pasos": [
                {"Paso": "Cociente de varianzas", "Valor": estadistico, "Fórmula equivalente": "=s₁²/s₂²"},
                {"Paso": "Grados de libertad", "Valor": f"{gl1}, {gl2}", "Fórmula equivalente": "=n₁-1; =n₂-1"},
                {"Paso": "Límites del IC", "Valor": f"[{estadistico / stats.f.ppf(1-alfa_ic/2, gl1, gl2):.6g}, {estadistico / stats.f.ppf(alfa_ic/2, gl1, gl2):.6g}]", "Fórmula equivalente": "=Fcalc/INV.F(1-α/2); =Fcalc/INV.F(α/2)"},
            ],
        }
        levene = stats.levene(x, y, center="median")
        resultado["diagnostico_levene"] = {"estadistico": float(levene.statistic), "pvalor": float(levene.pvalue)}
        resultado["advertencia_metodo"] = "La prueba F para varianzas es sensible a falta de normalidad; revise también Levene/Brown–Forsythe."
    resultado["alternativa_texto"] = next((k for k, v in _ALTERNATIVAS.items() if v == alternativa), alternativa)
    return resultado


def prueba_pareada(antes, despues, estimando, alfa, confianza, alternativa, metodo=""):
    pares = pd.DataFrame({
        "antes": pd.to_numeric(pd.Series(antes), errors="coerce"),
        "despues": pd.to_numeric(pd.Series(despues), errors="coerce"),
    }).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pares) < 2:
        raise ValueError("Se requieren al menos dos pares completos.")
    diferencias = pares["despues"].to_numpy() - pares["antes"].to_numpy()
    if estimando == "Media":
        resultado = prueba_una_muestra(diferencias, "Media", alfa, confianza, alternativa, {"valor": 0.0})
        resultado["nombre"] = "t pareada sobre diferencias"
        resultado["formula"] = "dᵢ = despuésᵢ − antesᵢ; t = d̄ / (s_d / √n)"
        resultado["hipotesis"] = "H₀: μ_d = 0"
        resultado["advertencia_metodo"] = "La t pareada requiere pares independientes entre sujetos y normalidad aproximada de las diferencias."
        resultado["tabla_datos"] = pd.DataFrame({
            "Par": np.arange(1, len(pares) + 1),
            "Antes": pares["antes"].to_numpy(),
            "Después": pares["despues"].to_numpy(),
            "Diferencia": diferencias,
        })
        return resultado
    if estimando == "Mediana":
        resultado = prueba_una_muestra(
            diferencias, "Mediana", alfa, confianza, alternativa,
            {"valor": 0.0}, metodo=metodo,
        )
        resultado["nombre"] = "Prueba pareada de signos" if "Wilcoxon" not in metodo else "Wilcoxon pareada"
        resultado["hipotesis"] = "H₀: mediana de (después − antes) = 0"
        resultado["tabla_datos"] = pd.DataFrame({
            "Par": np.arange(1, len(pares) + 1),
            "Antes": pares["antes"].to_numpy(),
            "Después": pares["despues"].to_numpy(),
            "Diferencia": diferencias,
        })
        return resultado
    raise ValueError("Para medidas pareadas, seleccione Media o Mediana.")


def prueba_pareada_proporcion(antes, despues, categoria_exito, alfa, confianza, alternativa):
    _validar_alfa(alfa, confianza)
    pares = pd.DataFrame({
        "antes": pd.Series(antes),
        "despues": pd.Series(despues),
    }).dropna()
    if len(pares) < 2:
        raise ValueError("Se requieren al menos dos pares completos.")
    pre = (pares["antes"] == categoria_exito).astype(int).to_numpy()
    post = (pares["despues"] == categoria_exito).astype(int).to_numpy()
    discordantes = (pre == 0) & (post == 1)
    b = int(np.sum(discordantes))
    c = int(np.sum((pre == 1) & (post == 0)))
    n_discordantes = b + c
    valores = np.arange(n_discordantes + 1)
    masas = stats.binom.pmf(valores, n_discordantes, 0.5)
    p_antes, p_despues = float(np.mean(pre)), float(np.mean(post))
    diferencia = p_despues - p_antes
    var_d = float(np.var(post - pre, ddof=1))
    ee = math.sqrt(var_d / len(pares))
    z = float(stats.norm.ppf(1 - (1 - confianza) / 2))
    resultado = _resultado_discreto(
        "Prueba exacta de McNemar (proporciones pareadas)",
        b,
        valores,
        masas,
        alfa,
        alternativa,
        [
            {"Paso": "n pares completos", "Valor": len(pares), "Fórmula equivalente": "=CONTAR.PARES(antes;después)"},
            {"Paso": "Discordancias 0→1 y 1→0", "Valor": f"{b}, {c}", "Fórmula equivalente": "Contar pares discordantes"},
            {"Paso": "Diferencia de proporciones", "Valor": diferencia, "Fórmula equivalente": "=p̂_después-p̂_antes"},
            {"Paso": "Distribución exacta", "Valor": f"Binomial(n={n_discordantes}, p=0,5)", "Fórmula equivalente": "B | discordancias ~ Binomial(n_discordantes;0,5)"},
        ],
        "McNemar exacta: entre pares discordantes, B ~ Binomial(b+c, 0,5).",
        "H₀: las proporciones marginales antes y después son iguales.",
    )
    resultado["intervalo"] = {
        "estimacion": diferencia,
        "inferior": max(-1.0, diferencia - z * ee),
        "superior": min(1.0, diferencia + z * ee),
        "metodo": "Wald pareado sobre diferencias binarias (aproximado)",
        "cobertura": confianza,
        "pasos": [
            {"Paso": "Proporciones marginales", "Valor": f"{p_antes:.6g}; {p_despues:.6g}", "Fórmula equivalente": "=éxitos_antes/n; =éxitos_después/n"},
            {"Paso": "Diferencia pareada", "Valor": diferencia, "Fórmula equivalente": "=p̂_después-p̂_antes"},
            {"Paso": "Error estándar de diferencias", "Valor": ee, "Fórmula equivalente": "=DESVEST.M(dᵢ)/RAIZ(n)"},
            {"Paso": "Límites del IC", "Valor": f"[{max(-1.0, diferencia-z*ee):.6g}, {min(1.0, diferencia+z*ee):.6g}]", "Fórmula equivalente": "=diferencia ± z × EE; acotado a [-1,1]"},
        ],
    }
    resultado["tabla_datos"] = pd.crosstab(
        pd.Series(pre, name="Antes: éxito"),
        pd.Series(post, name="Después: éxito"),
    ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    resultado["tabla_datos"].index = ["Antes: no", "Antes: sí"]
    resultado["tabla_datos"].columns = ["Después: no", "Después: sí"]
    return resultado


def prueba_k_grupos(datos_por_grupo, estimando, alfa, confianza, metodo=""):
    _validar_alfa(alfa, confianza)
    grupos = {str(nombre): _muestra(valores, minimo=2) for nombre, valores in datos_por_grupo.items()}
    if len(grupos) < 3:
        raise ValueError("Este análisis requiere al menos tres grupos.")
    arrays = list(grupos.values())
    nombres = list(grupos)
    if estimando == "Media":
        if metodo == "Kruskal–Wallis":
            prueba = stats.kruskal(*arrays)
            nombre = "Kruskal–Wallis para k grupos"
            dist, args = stats.chi2, (len(arrays) - 1,)
            formula = "H = (12/[N(N+1)]) Σ(Rᵢ²/nᵢ) − 3(N+1)"
        else:
            prueba = stats.f_oneway(*arrays)
            nombre = "ANOVA de un factor para k medias"
            dist, args = stats.f, (len(arrays) - 1, sum(map(len, arrays)) - len(arrays))
            formula = "F = CM entre grupos / CM dentro de grupos"
    elif estimando == "Mediana":
        prueba = stats.kruskal(*arrays)
        nombre = "Kruskal–Wallis para k grupos (rangos)"
        dist, args = stats.chi2, (len(arrays) - 1,)
        formula = "H = (12/[N(N+1)]) Σ(Rᵢ²/nᵢ) − 3(N+1)"
    elif estimando == "Varianza":
        if metodo == "Bartlett (normalidad estricta)":
            prueba = stats.bartlett(*arrays)
            nombre = "Bartlett para homogeneidad de varianzas"
            dist, args = stats.chi2, (len(arrays) - 1,)
            formula = "χ² de Bartlett; H₀: σ₁² = ··· = σₖ²"
        else:
            prueba = stats.levene(*arrays, center="median")
            nombre = "Levene / Brown–Forsythe para k varianzas"
            dist, args = stats.f, (len(arrays) - 1, sum(map(len, arrays)) - len(arrays))
            formula = "Zᵢⱼ = |Yᵢⱼ − medianaᵢ|; F = CM entre Z / CM dentro Z"
    else:
        raise ValueError("La comparación de k grupos admite Media, Mediana o Varianza.")

    estadistico, pvalor = float(prueba.statistic), float(prueba.pvalue)
    criticos = (float(dist.ppf(1 - alfa, *args)), None)
    pasos = [
        {"Paso": "Número de grupos k", "Valor": len(arrays), "Fórmula equivalente": "=CONTARA(grupos)"},
        {"Paso": "Tamaños muestrales", "Valor": ", ".join(str(len(a)) for a in arrays), "Fórmula equivalente": "=CONTAR(rangoᵢ)"},
        {"Paso": f"{nombre}: estadístico", "Valor": estadistico, "Fórmula equivalente": formula},
        {"Paso": "Valor crítico; p-valor", "Valor": f"{criticos[0]:.6g}; {pvalor:.6g}", "Fórmula equivalente": "Cuantil de referencia bajo H₀"},
    ]
    resultado = _resultado_base(
        nombre, estadistico, pvalor, alfa, "greater", pasos, formula,
        "H₀: no hay diferencias entre los grupos",
    )
    resultado["distribucion"] = ("f" if dist is stats.f else "chi2", args, criticos)
    resumen = []
    for nombre_grupo, arr in grupos.items():
        fila = {
            "Grupo": nombre_grupo,
            "n": len(arr),
            "Media": float(np.mean(arr)),
            "Mediana": float(np.median(arr)),
            "Varianza": float(np.var(arr, ddof=1)),
        }
        for parametro in ("Media", "Mediana", "Varianza"):
            try:
                ic = _intervalo_muestra(arr, parametro, confianza)
                fila[f"IC {confianza:.0%} {parametro.lower()}"] = (
                    f"[{ic['inferior']:.6g}, {ic['superior']:.6g}]"
                )
            except ValueError:
                fila[f"IC {confianza:.0%} {parametro.lower()}"] = "No disponible"
        resumen.append(fila)
    resultado["resumen_grupos"] = pd.DataFrame(resumen)
    resultado["advertencia_metodo"] = (
        "ANOVA supone independencia, normalidad de residuos y varianzas comparables."
        if estimando == "Media" and metodo == "ANOVA de un factor"
        else "Kruskal–Wallis contrasta distribuciones; para interpretarlo como diferencia de medianas, las formas deben ser comparables."
        if estimando in ("Media", "Mediana") and metodo == "Kruskal–Wallis"
        else "Bartlett requiere normalidad; Levene/Brown–Forsythe es más robusta ante desviaciones."
        if estimando == "Varianza"
        else resultado.get("advertencia_metodo", "")
    )
    if estimando in ("Media", "Varianza"):
        resultado["diagnosticos"] = {
            f"Shapiro–Wilk {nombre_grupo}": _diagnostico_shapiro(arr) if len(arr) >= 3 else None
            for nombre_grupo, arr in grupos.items()
        }
        levene = stats.levene(*arrays, center="median")
        resultado["diagnosticos"]["Levene/Brown–Forsythe"] = {
            "F": float(levene.statistic),
            "pvalor": float(levene.pvalue),
        }
    return resultado


def prueba_k_proporciones(df, variable_grupo, variable_respuesta, categoria_exito, alfa, confianza):
    _validar_alfa(alfa, confianza)
    observaciones = df[[variable_grupo, variable_respuesta]].dropna()
    tabla_binaria = pd.DataFrame({
        "grupo": observaciones[variable_grupo],
        "exito": (observaciones[variable_respuesta] == categoria_exito),
    })
    if tabla_binaria["exito"].nunique() < 2:
        raise ValueError("La respuesta necesita observaciones de éxito y no éxito.")
    tabla = pd.crosstab(tabla_binaria["grupo"], tabla_binaria["exito"]).reindex(
        columns=[False, True], fill_value=0
    )
    if tabla.shape[0] < 2 or tabla.shape[1] < 2:
        raise ValueError("La tabla requiere al menos dos grupos y dos categorías de respuesta.")
    prueba = stats.chi2_contingency(tabla, correction=False)
    gl = int(prueba.dof)
    critico = float(stats.chi2.ppf(1 - alfa, gl))
    resultado = _resultado_base(
        "Chi-cuadrado de homogeneidad de proporciones",
        float(prueba.statistic),
        float(prueba.pvalue),
        alfa,
        "greater",
        [
            {"Paso": "Tabla de contingencia", "Valor": f"{tabla.shape[0]} × {tabla.shape[1]}", "Fórmula equivalente": "=CONTAR.SI.CONJUNTO(grupo;categoría)"},
            {"Paso": "Grados de libertad", "Valor": gl, "Fórmula equivalente": "=(filas-1)*(columnas-1)"},
            {"Paso": "χ² calculado; crítico", "Valor": f"{prueba.statistic:.6g}; {critico:.6g}", "Fórmula equivalente": "=Σ((observado-esperado)²/esperado)"},
            {"Paso": "Frecuencias esperadas mínimas", "Valor": float(np.min(prueba.expected_freq)), "Fórmula equivalente": "=(total_fila*total_columna)/total"},
        ],
        "χ² = Σ (Oᵢⱼ − Eᵢⱼ)² / Eᵢⱼ",
        "H₀: la distribución de proporciones es igual en todos los grupos.",
    )
    resultado["distribucion"] = ("chi2", (gl,), (critico, None))
    resultado["tabla_datos"] = tabla
    z = float(stats.norm.ppf(1 - (1 - confianza) / 2))
    filas = []
    for grupo, conteos in tabla.iterrows():
        n = int(conteos.sum())
        exitos = int(conteos.iloc[-1])
        phat = exitos / n
        denominador = 1 + z**2 / n
        centro = (phat + z**2 / (2 * n)) / denominador
        margen = z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denominador
        filas.append({
            "Grupo": str(grupo),
            "Éxitos": exitos,
            "n": n,
            "Proporción": phat,
            f"IC {confianza:.0%} Wilson": f"[{max(0.0, centro-margen):.6g}, {min(1.0, centro+margen):.6g}]",
        })
    resultado["resumen_grupos"] = pd.DataFrame(filas)
    if np.min(prueba.expected_freq) < 5:
        resultado["advertencia"] = "Hay frecuencias esperadas menores que 5; considere una prueba exacta o agrupar categorías con criterio sustantivo."
    return resultado


def _dibujar_distribucion(resultado):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    if "discreta" in resultado:
        datos = resultado["discreta"]
        valores, masas, criticos = datos["valores"], datos["masas"], datos["criticos"]
        if len(valores) <= 200:
            colores = np.where(criticos, "#e45756", "#4c78a8")
            ax.bar(valores, masas, color=colores, alpha=0.8, width=0.85)
        else:
            ax.plot(valores, masas, color="#4c78a8", linewidth=1.2, label="Probabilidad bajo H₀")
            ax.fill_between(valores, 0, masas, where=criticos, color="#e45756", alpha=0.55, label="Región crítica exacta")
            ax.fill_between(valores, 0, masas, where=~criticos, color="#4c78a8", alpha=0.2, label="Región de no rechazo")
        ax.axvline(datos["observado"], color="#222222", linestyle="--", linewidth=2, label=f"Calculado = {datos['observado']}")
        ax.set_xlabel("Estadístico discreto bajo H₀")
        ax.set_ylabel("Probabilidad")
        ax.set_title("Región crítica exacta (rojo) y región de no rechazo (azul)")
        ax.legend()
    else:
        nombre_dist, args, criticos = resultado["distribucion"]
        distribucion = {
            "norm": stats.norm,
            "t": stats.t,
            "chi2": stats.chi2,
            "f": stats.f,
        }[nombre_dist]
        if nombre_dist in ("chi2", "f"):
            xmin = max(0.0, float(distribucion.ppf(0.001, *args)))
            xmax = float(distribucion.ppf(0.999, *args))
        else:
            xmin = float(distribucion.ppf(0.001, *args))
            xmax = float(distribucion.ppf(0.999, *args))
        if not np.isfinite(xmin) or not np.isfinite(xmax) or xmin == xmax:
            xmin, xmax = -5.0, 5.0
        puntos = np.linspace(xmin, xmax, 700)
        densidad = distribucion.pdf(puntos, *args)
        ax.plot(puntos, densidad, color="#1b365d", linewidth=2, label="Distribución bajo H₀")
        inferior, superior = criticos
        if resultado["alternativa"] == "two-sided":
            if inferior is not None:
                ax.fill_between(puntos, 0, densidad, where=puntos <= inferior, color="#e45756", alpha=0.55, label="Región de rechazo")
                ax.axvline(inferior, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Crítico inferior = {inferior:.4g}")
            if superior is not None:
                ax.fill_between(puntos, 0, densidad, where=puntos >= superior, color="#e45756", alpha=0.55, label="Región de rechazo")
                ax.axvline(superior, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Crítico superior = {superior:.4g}")
        elif resultado["alternativa"] == "greater":
            critico = inferior
            ax.fill_between(puntos, 0, densidad, where=puntos >= critico, color="#e45756", alpha=0.55, label="Región de rechazo")
            ax.axvline(critico, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Crítico derecho = {critico:.4g}")
        else:
            critico = superior
            ax.fill_between(puntos, 0, densidad, where=puntos <= critico, color="#e45756", alpha=0.55, label="Región de rechazo")
            ax.axvline(critico, color="#c0392b", linestyle=":", linewidth=1.5, label=f"Crítico izquierdo = {critico:.4g}")
        estadistico_grafico = resultado.get("estadistico_grafico", resultado["estadistico"])
        etiqueta_grafico = resultado.get("nombre_estadistico_grafico", "Estadístico calculado")
        ax.axvline(estadistico_grafico, color="#111111", linestyle="--", linewidth=2, label=f"{etiqueta_grafico} = {estadistico_grafico:.4g}")
        ax.set_xlabel("Estadístico de prueba")
        ax.set_ylabel("Densidad")
        ax.set_title("Zonas de rechazo y no rechazo bajo H₀")
        ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


def _mostrar_resultado(resultado):
    st.markdown(f"#### {resultado['nombre']}")
    st.markdown(f"**Hipótesis:** {resultado['hipotesis']}")
    st.latex(resultado["formula"])
    st.caption(f"Supuesto/alcance: {resultado.get('advertencia_metodo', 'Interprete el resultado junto con el diseño muestral y los supuestos.')}")
    pasos = pd.DataFrame(resultado["pasos"])
    if "Valor" in pasos:
        pasos["Valor"] = pasos["Valor"].astype(str)
    st.dataframe(pasos, width="stretch", hide_index=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Estadístico calculado", f"{resultado['estadistico']:.6g}")
    col2.metric("p-valor", f"{resultado['pvalor']:.6g}")
    col3.metric("Nivel α", f"{resultado['alfa']:.4g}")
    if resultado["rechaza"]:
        st.error(f"**Decisión:** se rechaza H₀ porque p = {resultado['pvalor']:.6g} ≤ α = {resultado['alfa']:.4g}.")
    else:
        st.info(f"**Decisión:** no se rechaza H₀ porque p = {resultado['pvalor']:.6g} > α = {resultado['alfa']:.4g}.")

    if "intervalo" in resultado:
        ic = resultado["intervalo"]
        st.info(
            f"**IC {ic.get('cobertura', 0):.0%} de {ic.get('metodo', 'estimación')}:** "
            f"[{ic['inferior']:.6g}, {ic['superior']:.6g}] · estimación = {ic['estimacion']:.6g}"
        )
        if ic.get("pasos"):
            pasos_ic = pd.DataFrame(ic["pasos"])
            if "Valor" in pasos_ic:
                pasos_ic["Valor"] = pasos_ic["Valor"].astype(str)
            st.markdown("**Cálculo paso a paso del intervalo**")
            st.dataframe(pasos_ic, width="stretch", hide_index=True)
    if "diagnostico_levene" in resultado:
        lev = resultado["diagnostico_levene"]
        st.caption(f"Diagnóstico complementario Levene/Brown–Forsythe: F = {lev['estadistico']:.5g}, p = {lev['pvalor']:.5g}.")
    if resultado.get("diagnosticos"):
        filas_diagnostico = []
        for nombre, datos in resultado["diagnosticos"].items():
            if datos is None:
                filas_diagnostico.append({"Diagnóstico": nombre, "Estadístico": "No calculable", "p-valor": "—"})
            elif "W" in datos:
                filas_diagnostico.append({"Diagnóstico": nombre, "Estadístico": f"W = {datos['W']:.5g}", "p-valor": f"{datos['pvalor']:.5g}"})
            else:
                filas_diagnostico.append({"Diagnóstico": nombre, "Estadístico": f"F = {datos['F']:.5g}", "p-valor": f"{datos['pvalor']:.5g}"})
        st.markdown("**Revisión de supuestos (orientativa; no sustituye el análisis del diseño):**")
        st.dataframe(pd.DataFrame(filas_diagnostico), width="stretch", hide_index=True)
    if "advertencia" in resultado:
        st.warning(resultado["advertencia"])
    if "tabla_datos" in resultado:
        st.markdown("**Hoja de cálculo del procedimiento**")
        st.dataframe(resultado["tabla_datos"], width="stretch", hide_index=True)
    if "resumen_grupos" in resultado:
        st.markdown("**Resumen por grupo**")
        st.dataframe(resultado["resumen_grupos"], width="stretch", hide_index=True)

    st.pyplot(_dibujar_distribucion(resultado))


def _columnas_numericas(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def renderizar_asistente_inferencial(df):
    st.subheader("🧪 Asistente inferencial · hoja de cálculo editable")
    st.caption(
        "Edite esta copia de trabajo: los cambios se recalculan aquí y no se escriben en el archivo original. "
        "Se muestran los pasos, fórmulas equivalentes, valores críticos y regiones de decisión."
    )
    st.session_state.pop("resultado_informe_m3_inferencia", None)
    if df is None or df.empty:
        st.warning("Cargue o ingrese datos para iniciar un análisis inferencial.")
        return

    huella = hashlib.sha1(
        pd.util.hash_pandas_object(df.astype(str), index=True).values.tobytes()
    ).hexdigest()[:10]
    editable = st.data_editor(
        df.copy(deep=True),
        num_rows="dynamic",
        width="stretch",
        height=250,
        key=f"editor_inferencia_{huella}",
    )
    columnas_num = _columnas_numericas(editable)
    columnas = editable.columns.tolist()
    if not columnas:
        st.warning("La tabla no tiene columnas para analizar.")
        return

    c_diseno, c_estimando, c_alpha, c_conf = st.columns([1.5, 1.3, 0.8, 1])
    diseno = c_diseno.selectbox(
        "Diseño del análisis:",
        ["Una muestra", "Dos grupos independientes", "Dos mediciones pareadas", "Tres o más grupos independientes"],
        key="asistente_inf_diseno",
    )
    estimando = c_estimando.selectbox(
        "Parámetro / respuesta:",
        ["Media", "Mediana", "Varianza", "Proporción"],
        key="asistente_inf_estimando",
    )
    alfa = c_alpha.selectbox("Significancia α:", [0.10, 0.05, 0.01], index=1, key="asistente_inf_alfa")
    confianza = c_conf.selectbox("Confianza IC:", [0.90, 0.95, 0.99], index=1, key="asistente_inf_conf")
    if diseno == "Tres o más grupos independientes":
        st.caption("El contraste omnibus de k grupos evalúa diferencias globales; no requiere elegir una cola.")
        alternativa = "greater"
    else:
        alternativa_texto = st.selectbox("Hipótesis alternativa:", list(_ALTERNATIVAS), key="asistente_inf_alternativa")
        alternativa = _ALTERNATIVAS[alternativa_texto]

    resultado = None
    try:
        if diseno == "Una muestra":
            if estimando == "Proporción":
                variable = st.selectbox("Variable categórica:", columnas, key="asistente_inf_prop_col")
                niveles = editable[variable].dropna().unique().tolist()
                if not niveles:
                    st.warning("La variable seleccionada no contiene categorías observadas.")
                    return
                exito = st.selectbox("Categoría considerada éxito:", niveles, key="asistente_inf_prop_success")
                respuesta = editable[variable].dropna()
                valores = respuesta.eq(exito).astype(int).to_numpy()
                p0 = st.number_input("Proporción hipotética p₀:", min_value=0.0, max_value=1.0, value=0.5, step=0.05, key="asistente_inf_prop_p0")
                resultado = prueba_una_muestra(
                    valores, estimando, alfa, confianza, alternativa, {"valor": p0}
                )
            else:
                if not columnas_num:
                    st.warning("Se requiere al menos una variable numérica.")
                    return
                variable = st.selectbox("Variable numérica:", columnas_num, key="asistente_inf_1_var")
                valores = pd.to_numeric(editable[variable], errors="coerce").to_numpy()
                valores_validos = _muestra(valores, minimo=2)
                default_ref = float(np.mean(valores_validos)) if estimando == "Media" else float(np.median(valores_validos))
                if estimando == "Varianza":
                    default_ref = max(float(np.var(valores_validos, ddof=1)), 0.01)
                referencia = st.number_input(
                    "Valor bajo H₀:",
                    value=default_ref,
                    key=f"asistente_inf_ref_1_{estimando}",
                )
                opciones_metodo = []
                if estimando == "Media":
                    opciones_metodo = ["t de Student (σ desconocida)", "Z (σ poblacional conocida)"]
                elif estimando == "Mediana":
                    opciones_metodo = ["Prueba exacta de signos", "Wilcoxon (requiere simetría)"]
                metodo = st.selectbox("Método:", opciones_metodo, key=f"asistente_inf_metodo_1_{estimando}") if opciones_metodo else ""
                referencia_calc = {"valor": referencia}
                if metodo == "Z (σ poblacional conocida)":
                    referencia_calc["sigma"] = st.number_input("Desviación poblacional conocida σ:", min_value=0.000001, value=max(float(np.nanstd(valores, ddof=1)), 0.01), key="asistente_inf_sigma")
                resultado = prueba_una_muestra(
                    valores, estimando, alfa, confianza, alternativa, referencia_calc, metodo
                )

        elif diseno == "Dos grupos independientes":
            columnas_grupo = [c for c in columnas if editable[c].nunique(dropna=True) >= 2]
            if not columnas_grupo:
                st.warning("Se requiere una variable categórica que identifique al menos dos grupos.")
                return
            c1, c2, c3 = st.columns(3)
            variable_grupo = c1.selectbox("Variable de grupo:", columnas_grupo, key="asistente_inf_g_var")
            grupos = editable[variable_grupo].dropna().unique().tolist()
            if len(grupos) < 2:
                st.warning("Seleccione una columna con dos o más grupos.")
                return
            grupo_1 = c2.selectbox("Grupo 1:", grupos, index=0, key="asistente_inf_g1")
            grupo_2 = c3.selectbox("Grupo 2:", [g for g in grupos if g != grupo_1], index=0, key="asistente_inf_g2")
            filas_1, filas_2 = editable[editable[variable_grupo] == grupo_1], editable[editable[variable_grupo] == grupo_2]
            if estimando == "Proporción":
                respuestas = [
                    c for c in columnas
                    if c != variable_grupo and 2 <= editable[c].nunique(dropna=True) <= 20
                ]
                if not respuestas:
                    st.warning("Se requiere otra variable categórica (2–20 categorías) para definir el éxito.")
                    return
                variable = st.selectbox("Variable de respuesta:", respuestas, key="asistente_inf_prop_y")
                niveles = editable[variable].dropna().unique().tolist()
                if not niveles:
                    st.warning("La respuesta no contiene categorías observadas.")
                    return
                exito = st.selectbox("Categoría de éxito:", niveles, key="asistente_inf_prop_exito_2")
                datos_1 = filas_1[variable].dropna().eq(exito).astype(int).to_numpy()
                datos_2 = filas_2[variable].dropna().eq(exito).astype(int).to_numpy()
                metodo = st.selectbox("Prueba:", ["Automática", "Z de dos proporciones", "Fisher exacta"], key="asistente_inf_prop_method_2")
                resultado = prueba_dos_muestras(datos_1, datos_2, estimando, alfa, confianza, alternativa, metodo)
            else:
                columnas_respuesta_num = [c for c in columnas_num if c != variable_grupo]
                if not columnas_respuesta_num:
                    st.warning("Se requiere una variable numérica.")
                    return
                variable = st.selectbox("Variable numérica:", columnas_respuesta_num, key="asistente_inf_2_var")
                datos_1 = pd.to_numeric(filas_1[variable], errors="coerce").dropna().to_numpy()
                datos_2 = pd.to_numeric(filas_2[variable], errors="coerce").dropna().to_numpy()
                if estimando == "Varianza":
                    st.caption("El contraste F supone normalidad; se muestra Levene/Brown–Forsythe como diagnóstico robusto complementario.")
                resultado = prueba_dos_muestras(datos_1, datos_2, estimando, alfa, confianza, alternativa)

        elif diseno == "Dos mediciones pareadas":
            if estimando == "Proporción":
                columnas_pareadas = [
                    c for c in columnas
                    if 2 <= editable[c].nunique(dropna=True) <= 20
                ]
                if len(columnas_pareadas) < 2:
                    st.warning("Se requieren dos columnas categóricas pareadas.")
                    return
                c1, c2 = st.columns(2)
                antes = c1.selectbox("Categoría antes:", columnas_pareadas, key="asistente_inf_prop_pareada_a")
                despues = c2.selectbox("Categoría después:", [c for c in columnas_pareadas if c != antes], key="asistente_inf_prop_pareada_b")
                categorias_exito = pd.concat([editable[antes], editable[despues]]).dropna().unique().tolist()
                exito = st.selectbox("Categoría considerada éxito:", categorias_exito, key="asistente_inf_prop_pareada_success")
                resultado = prueba_pareada_proporcion(
                    editable[antes], editable[despues], exito, alfa, confianza, alternativa
                )
            elif estimando not in ("Media", "Mediana"):
                st.info("Para mediciones pareadas, el asistente ofrece medias, medianas o proporciones marginales.")
                return
            else:
                if len(columnas_num) < 2:
                    st.warning("Se requieren dos columnas numéricas con mediciones pareadas.")
                    return
                c1, c2 = st.columns(2)
                antes = c1.selectbox("Medición antes:", columnas_num, key="asistente_inf_pareada_a")
                despues = c2.selectbox("Medición después:", [c for c in columnas_num if c != antes], key="asistente_inf_pareada_b")
                metodo = ""
                if estimando == "Mediana":
                    metodo = st.selectbox("Método:", ["Prueba exacta de signos", "Wilcoxon (requiere simetría)"], key="asistente_inf_pareada_metodo")
                resultado = prueba_pareada(
                    editable[antes], editable[despues], estimando, alfa, confianza, alternativa, metodo
                )

        else:
            if estimando == "Proporción":
                columnas_grupo = [c for c in columnas if editable[c].nunique(dropna=True) >= 3]
                if not columnas_grupo:
                    st.warning("Se requiere una variable con tres o más grupos.")
                    return
                c1, c2 = st.columns(2)
                variable_grupo = c1.selectbox("Variable de grupo:", columnas_grupo, key="asistente_inf_k_g")
                respuestas = [
                    c for c in columnas
                    if c != variable_grupo and 2 <= editable[c].nunique(dropna=True) <= 20
                ]
                if not respuestas:
                    st.warning("Se requiere una respuesta categórica con 2–20 categorías.")
                    return
                variable_respuesta = c2.selectbox("Variable de respuesta:", respuestas, key="asistente_inf_k_prop_y")
                categorias_exito = editable[variable_respuesta].dropna().unique().tolist()
                categoria_exito = st.selectbox("Categoría considerada éxito:", categorias_exito, key="asistente_inf_k_prop_success")
                resultado = prueba_k_proporciones(
                    editable, variable_grupo, variable_respuesta, categoria_exito, alfa, confianza
                )
            else:
                if not columnas_num:
                    st.warning("Se requiere una variable numérica.")
                    return
                c1, c2 = st.columns(2)
                opciones_grupo = [c for c in columnas if editable[c].nunique(dropna=True) >= 3]
                if not opciones_grupo:
                    st.warning("Se requiere una variable de grupo con al menos tres categorías.")
                    return
                variable_grupo = c2.selectbox("Variable de grupo:", opciones_grupo, key="asistente_inf_k_grupo")
                columnas_respuesta_num = [c for c in columnas_num if c != variable_grupo]
                if not columnas_respuesta_num:
                    st.warning("Se requiere una variable numérica distinta de la variable de grupo.")
                    return
                variable = c1.selectbox("Variable numérica:", columnas_respuesta_num, key="asistente_inf_k_y")
                grupos = editable[variable_grupo].dropna().unique().tolist()
                datos_por_grupo = {
                    str(grupo): pd.to_numeric(
                        editable.loc[editable[variable_grupo] == grupo, variable],
                        errors="coerce",
                    ).dropna().to_numpy()
                    for grupo in grupos
                }
                metodos = {
                    "Media": ["ANOVA de un factor", "Kruskal–Wallis"],
                    "Mediana": ["Kruskal–Wallis"],
                    "Varianza": ["Levene / Brown–Forsythe", "Bartlett (normalidad estricta)"],
                }[estimando]
                metodo = st.selectbox("Método:", metodos, key=f"asistente_inf_k_metodo_{estimando}")
                resultado = prueba_k_grupos(datos_por_grupo, estimando, alfa, confianza, metodo)

        if resultado:
            _mostrar_resultado(resultado)
            registrar = {
                "Estadístico": f"{resultado['estadistico']:.6g}",
                "p-valor": f"{resultado['pvalor']:.6g}",
                "α": f"{alfa:g}",
                "Decisión": "Rechazar H₀" if resultado["rechaza"] else "No rechazar H₀",
            }
            if resultado.get("intervalo"):
                ic = resultado["intervalo"]
                registrar[f"IC {confianza:.0%}"] = f"[{ic['inferior']:.6g}, {ic['superior']:.6g}]"
            st.session_state["resultado_informe_m3_inferencia"] = {
                "titulo": resultado["nombre"],
                "indicadores": registrar,
                "interpretacion": (
                    "Se rechaza H₀." if resultado["rechaza"]
                    else "No se rechaza H₀; la evidencia no permite descartar H₀."
                ),
            }
    except (ValueError, FloatingPointError, ZeroDivisionError) as error:
        st.warning(f"No se pudo completar este análisis: {error}")
