import unittest

import numpy as np
import pandas as pd
from scipy import stats

from modulos.inferencia_interactiva import (
    _dibujar_distribucion,
    prueba_dos_muestras,
    prueba_k_grupos,
    prueba_k_proporciones,
    prueba_pareada,
    prueba_pareada_proporcion,
    prueba_una_muestra,
)


class InferenciaInteractivaTests(unittest.TestCase):
    def test_exact_sign_test_matches_binomial_test(self):
        datos = [8, 11, 12, 9, 15, 13, 10, 14]
        resultado = prueba_una_muestra(
            datos, "Mediana", 0.05, 0.95, "two-sided", {"valor": 10}
        )
        esperados = stats.binomtest(5, 7, 0.5, alternative="two-sided").pvalue
        self.assertAlmostEqual(resultado["pvalor"], esperados)
        self.assertIn("Región crítica exacta", [paso["Paso"] for paso in resultado["pasos"]])

    def test_one_sample_proportion_returns_wilson_interval(self):
        datos = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]
        resultado = prueba_una_muestra(
            datos, "Proporción", 0.05, 0.95, "two-sided", {"valor": 0.5}
        )
        self.assertAlmostEqual(
            resultado["pvalor"],
            stats.binomtest(6, 10, 0.5, alternative="two-sided").pvalue,
        )
        self.assertEqual(resultado["intervalo"]["metodo"], "Wilson score")
        self.assertLessEqual(resultado["intervalo"]["inferior"], 0.6)
        self.assertGreaterEqual(resultado["intervalo"]["superior"], 0.6)

    def test_welch_matches_scipy_and_returns_difference_interval(self):
        grupo_1 = np.array([4.1, 5.2, 4.8, 6.0, 5.1])
        grupo_2 = np.array([3.2, 3.8, 4.0, 3.5, 4.1, 3.7])
        resultado = prueba_dos_muestras(
            grupo_1, grupo_2, "Media", 0.05, 0.95, "two-sided"
        )
        esperado = stats.ttest_ind(grupo_1, grupo_2, equal_var=False)
        self.assertAlmostEqual(resultado["estadistico"], esperado.statistic)
        self.assertAlmostEqual(resultado["pvalor"], esperado.pvalue)
        self.assertLess(
            resultado["intervalo"]["inferior"],
            resultado["intervalo"]["superior"],
        )

    def test_fisher_exact_matches_scipy_for_small_two_group_proportions(self):
        resultado = prueba_dos_muestras(
            [1, 1, 1, 0, 0],
            [1, 0, 0, 0, 0],
            "Proporción",
            0.05,
            0.95,
            "two-sided",
            "Fisher exacta",
        )
        esperado = stats.fisher_exact([[3, 2], [1, 4]]).pvalue
        self.assertAlmostEqual(resultado["pvalor"], esperado)

    def test_mann_whitney_retains_rank_table_and_uses_z_for_plot(self):
        grupo_1 = np.array([2, 3, 3, 5, 7])
        grupo_2 = np.array([4, 6, 8, 9])
        resultado = prueba_dos_muestras(
            grupo_1, grupo_2, "Mediana", 0.05, 0.95, "two-sided"
        )
        esperado = stats.mannwhitneyu(
            grupo_1, grupo_2, alternative="two-sided",
            method="asymptotic", use_continuity=False,
        )
        self.assertAlmostEqual(resultado["estadistico"], esperado.statistic)
        self.assertAlmostEqual(resultado["pvalor"], esperado.pvalue)
        self.assertEqual(len(resultado["tabla_datos"]), len(grupo_1) + len(grupo_2))
        self.assertIn("estadistico_grafico", resultado)

    def test_paired_t_uses_complete_pairs_only(self):
        antes = pd.Series([10, 12, np.nan, 14, 16])
        despues = pd.Series([11, 12, 13, 16, 17])
        resultado = prueba_pareada(
            antes, despues, "Media", 0.05, 0.95, "two-sided"
        )
        diferencias = np.array([1, 0, 2, 1])
        esperado = stats.ttest_1samp(diferencias, 0)
        self.assertAlmostEqual(resultado["estadistico"], esperado.statistic)
        self.assertAlmostEqual(resultado["pvalor"], esperado.pvalue)

    def test_k_group_anova_and_proportion_table(self):
        resultado = prueba_k_grupos(
            {
                "A": [1, 2, 3, 4],
                "B": [3, 4, 5, 6],
                "C": [7, 8, 9, 10],
            },
            "Media", 0.05, 0.95, "ANOVA de un factor",
        )
        self.assertAlmostEqual(
            resultado["estadistico"],
            stats.f_oneway([1, 2, 3, 4], [3, 4, 5, 6], [7, 8, 9, 10]).statistic,
        )
        self.assertIn("IC 95% media", resultado["resumen_grupos"].columns)

        datos = pd.DataFrame({
            "grupo": ["A", "A", "B", "B", "C", "C", "C"],
            "respuesta": ["sí", "no", "sí", "sí", "no", "no", "sí"],
        })
        proporciones = prueba_k_proporciones(
            datos, "grupo", "respuesta", "sí", 0.05, 0.95
        )
        self.assertEqual(proporciones["tabla_datos"].loc["A", True], 1)
        self.assertIn("IC 95% Wilson", proporciones["resumen_grupos"].columns)

    def test_paired_proportion_uses_exact_mcnemar_and_keeps_pairs(self):
        antes = ["no", "sí", "no", "sí", "no", None]
        despues = ["sí", "sí", "no", "no", "sí", "sí"]
        resultado = prueba_pareada_proporcion(
            antes, despues, "sí", 0.05, 0.95, "two-sided"
        )
        self.assertEqual(resultado["tabla_datos"].to_numpy().sum(), 5)
        self.assertGreaterEqual(resultado["pvalor"], 0)
        self.assertLessEqual(resultado["pvalor"], 1)
        self.assertLessEqual(
            resultado["intervalo"]["inferior"],
            resultado["intervalo"]["estimacion"],
        )

    def test_proportion_rejects_non_binary_values(self):
        with self.assertRaises(ValueError):
            prueba_una_muestra(
                [0, 1, 2], "Proporción", 0.05, 0.95, "two-sided", {"valor": 0.5}
            )

    def test_one_sided_plot_shades_the_correct_rejection_tail(self):
        resultado = prueba_una_muestra(
            [2, 3, 4, 5, 6, 7],
            "Media",
            0.05,
            0.95,
            "greater",
            {"valor": 0},
        )
        figura = _dibujar_distribucion(resultado)
        critico = next(line for line in figura.axes[0].lines if "Crítico derecho" in line.get_label())
        umbral = float(critico.get_xdata()[0])
        vertices = figura.axes[0].collections[0].get_paths()[0].vertices[:, 0]
        self.assertGreaterEqual(float(np.min(vertices)), umbral - 1e-8)


if __name__ == "__main__":
    unittest.main()
