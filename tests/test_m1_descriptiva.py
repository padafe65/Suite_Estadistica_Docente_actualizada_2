import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from modulos.m1_descriptiva import (
    _curva_ojiva_suavizada,
    _evaluar_kde_gaussiana,
    _parsear_datos_kde,
    _renderizar_visualizador_kde,
    _serie_numerica_por_grupo,
)


class DatosKDETests(unittest.TestCase):
    def test_parsea_datos_separados_por_comas_espacios_y_punto_y_coma(self):
        self.assertEqual(_parsear_datos_kde("1, 2.5; 3\n4"), [1.0, 2.5, 3.0, 4.0])

    def test_rechaza_datos_no_numericos_y_no_finitos(self):
        for texto in ("1, dos, 3", "1, inf", " ; \n "):
            with self.subTest(texto=texto), self.assertRaises(ValueError):
                _parsear_datos_kde(texto)

    def test_visualizador_usa_datos_y_tamano_de_muestra_dinamicos(self):
        with patch("modulos.m1_descriptiva.components.html") as html_component:
            _renderizar_visualizador_kde(
                series=[
                    {"name": "Control", "color": "#2563eb", "data": [3.0, 4.0, 9.0]},
                    {"name": "Tratamiento", "color": "#e11d48", "data": [5.0, 7.0, 10.0]},
                    {"name": "Seguimiento", "color": "#059669", "data": [6.0, 8.0, 11.0]},
                ]
            )

        codigo_html = html_component.call_args.args[0]
        self.assertIn(
            'const SERIES = [{"name": "Control", "color": "#2563eb", "data": [3.0, 4.0, 9.0]}',
            codigo_html,
        )
        self.assertIn('"name": "Seguimiento", "color": "#059669", "data": [6.0, 8.0, 11.0]', codigo_html)
        self.assertIn("const STATS = SERIES.map", codigo_html)
        self.assertIn("datasetSummary.textContent = SERIES.map", codigo_html)
        self.assertEqual(
            html_component.call_args.kwargs,
            {"height": 850, "scrolling": True}
        )

    def test_visualizador_inyecta_una_serie_para_el_modo_teorico(self):
        with patch("modulos.m1_descriptiva.components.html") as html_component:
            _renderizar_visualizador_kde(
                series=[{
                    "name": "Ejemplo",
                    "color": "#2563eb",
                    "data": [12.0, 20.0, 35.0],
                }]
            )

        codigo_html = html_component.call_args.args[0]
        self.assertIn(
            'const SERIES = [{"name": "Ejemplo", "color": "#2563eb", "data": [12.0, 20.0, 35.0]}];',
            codigo_html,
        )
        self.assertIn("SERIES.length === 1", codigo_html)


class FrecuenciasPorGrupoTests(unittest.TestCase):
    def test_separa_muestras_y_conserva_el_modo_global(self):
        df = pd.DataFrame({
            "Muestra": ["A"] * 7 + ["B"] * 10,
            "Valor": [1, 2, 2, 3, 4, 5, 6, 10, 11, 12, 12, 13, 14, 14, 15, 16, 17],
        })

        muestra_a = _serie_numerica_por_grupo(df, "Valor", "Muestra", "A")
        muestra_b = _serie_numerica_por_grupo(df, "Valor", "Muestra", "B")
        combinado = _serie_numerica_por_grupo(df, "Valor")
        muestra_inexistente = _serie_numerica_por_grupo(df, "Valor", "Muestra", "C")

        self.assertEqual(len(muestra_a), 7)
        self.assertEqual(len(muestra_b), 10)
        self.assertEqual(len(combinado), 17)
        self.assertTrue(muestra_inexistente.empty)
        self.assertEqual(muestra_a.max(), 6)
        self.assertEqual(muestra_b.min(), 10)


class OjivaSuavizadaTests(unittest.TestCase):
    def test_curva_es_monotona_y_conserva_frecuencias_acumuladas(self):
        bordes = np.array([0.0, 1.0, 2.0, 3.0])
        conteos = np.array([2, 0, 4])

        x_suave, y_suave = _curva_ojiva_suavizada(bordes, conteos)

        self.assertTrue(np.all(np.diff(x_suave) > 0))
        self.assertTrue(np.all(np.diff(y_suave) >= -1e-10))
        np.testing.assert_allclose(
            np.interp(bordes, x_suave, y_suave),
            np.r_[0, np.cumsum(conteos)]
        )

    def test_kde_usa_el_ancho_de_banda_absoluto_de_la_formula_gaussiana(self):
        valores = np.array([0.0, 1.0, 2.0])
        puntos = np.array([0.25, 1.4])
        ancho_banda = 0.7

        observado = _evaluar_kde_gaussiana(valores, puntos, ancho_banda)
        aportes = np.exp(
            -0.5 * ((puntos[:, None] - valores[None, :]) / ancho_banda) ** 2
        ) / (ancho_banda * np.sqrt(2 * np.pi))
        esperado = aportes.mean(axis=1)

        np.testing.assert_allclose(observado, esperado)
