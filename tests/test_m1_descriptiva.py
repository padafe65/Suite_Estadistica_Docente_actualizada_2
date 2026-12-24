import unittest
from unittest.mock import patch

import numpy as np

from modulos.m1_descriptiva import (
    _curva_ojiva_suavizada,
    _evaluar_kde_gaussiana,
    _parsear_datos_kde,
    _renderizar_visualizador_kde,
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
                [3.0, 4.0, 9.0],
                [[3.0, 4.0, 9.0], [5.0, 7.0, 10.0]],
                ["Control", "Tratamiento"]
            )

        codigo_html = html_component.call_args.args[0]
        self.assertIn("const DATA = [3.0, 4.0, 9.0];", codigo_html)
        self.assertIn("const COMPARISON_DATA = [[5.0, 7.0, 10.0]];", codigo_html)
        self.assertIn('const SERIES_LABELS = ["Control", "Tratamiento"];', codigo_html)
        self.assertIn("datasetSummary.textContent = SERIES.map", codigo_html)
        self.assertEqual(
            html_component.call_args.kwargs,
            {"height": 850, "scrolling": True}
        )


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
