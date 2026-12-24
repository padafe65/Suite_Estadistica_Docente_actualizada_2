import numpy as np
import pandas as pd

from modulos.m7_regresion_logistica import (
    _calcular_logistica_binaria,
    _calcular_logistica_multinomial,
)


def _datos_logisticos(seed=48, n=500):
    rng = np.random.default_rng(seed)
    horas = rng.normal(5, 1.5, n)
    becado = rng.choice(["No", "Sí"], size=n)
    modalidad = rng.choice(["A", "B", "C"], size=n)
    logit = (
        -1.5
        + 0.35 * horas
        + 0.55 * (becado == "Sí")
        + 0.4 * (modalidad == "B")
        - 0.3 * (modalidad == "C")
    )
    probabilidad = 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "Horas": horas,
        "Becado": becado,
        "Modalidad": modalidad,
        "Aprueba": rng.binomial(1, probabilidad),
    })


def test_logistica_codifica_predictores_categoricos_dicotomicos_y_politomicos():
    df = _datos_logisticos()

    res = _calcular_logistica_binaria(
        df,
        "Aprueba",
        ["Horas"],
        cols_x_categoricas=["Becado", "Modalidad"],
    )

    assert "error" not in res
    assert res["k"] == 4
    assert res["cols_x_original"] == ["Horas", "Becado", "Modalidad"]
    assert res["predictor_specs"][1]["reference"] == "No"
    assert res["predictor_specs"][2]["reference"] == "A"
    assert len(res["df_coef"]) == 5
    assert all(np.isfinite(res["params"]))


def test_logistica_rechaza_predictor_categorico_de_un_solo_nivel():
    df = _datos_logisticos()
    df["Grupo_constante"] = "Único"

    res = _calcular_logistica_binaria(
        df,
        "Aprueba",
        ["Horas"],
        cols_x_categoricas=["Grupo_constante"],
    )

    assert res["error"] == (
        "El predictor categórico 'Grupo_constante' debe tener al menos dos categorías observadas."
    )


def test_logistica_multinomial_ajusta_tres_clases_y_predictores_categoricos():
    rng = np.random.default_rng(20261223)
    n = 600
    horas = rng.normal(5, 1.5, n)
    modalidad = rng.choice(["A", "B", "C"], size=n)
    logits = np.column_stack([
        0.3 - 0.2 * horas + 0.4 * (modalidad == "A"),
        -0.1 + 0.25 * horas + 0.5 * (modalidad == "B"),
        0.2 + 0.1 * horas - 0.3 * (modalidad == "C"),
    ])
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    response = [
        rng.choice(["Baja", "Media", "Alta"], p=row)
        for row in probabilities
    ]
    df = pd.DataFrame({
        "Horas": horas,
        "Modalidad": modalidad,
        "Resultado": response,
    })

    res = _calcular_logistica_multinomial(
        df,
        "Resultado",
        ["Horas"],
        clase_referencia="Media",
        cols_x_categoricas=["Modalidad"],
    )

    assert "error" not in res, res.get("error")
    assert res["clases"] == ["Media", "Alta", "Baja"]
    assert res["probabilidades"].shape == (n, 3)
    assert np.allclose(res["probabilidades"].sum(axis=1), 1)
    assert res["df_confusion"].shape == (3, 3)
    assert set(res["df_coef"]["Comparación (clase vs. referencia)"]) == {
        "Alta vs. Media",
        "Baja vs. Media",
    }


def test_logistica_multinomial_rechaza_respuesta_con_solo_dos_clases():
    df = _datos_logisticos()
    res = _calcular_logistica_multinomial(
        df,
        "Aprueba",
        ["Horas"],
    )

    assert "error" in res
    assert "al menos 3 categorías" in res["error"]
