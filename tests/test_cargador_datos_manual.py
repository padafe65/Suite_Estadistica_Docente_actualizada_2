import unittest

import numpy as np

from modulos.m6_regresion_lineal import _calcular_regresion_lineal
from utils.cargador_datos import (
    construir_dataframe_muestras,
    construir_dataframe_variables,
    parsear_lista_numerica,
)


class CargaManualDatosTests(unittest.TestCase):
    def test_parsea_listas_con_separadores_comunes_y_rechaza_valores_invalidos(self):
        self.assertEqual(parsear_lista_numerica("1, 2.5; 3\n4"), [1.0, 2.5, 3.0, 4.0])
        for texto in ("1, dos", "1, inf", " ; "):
            with self.subTest(texto=texto), self.assertRaises(ValueError):
                parsear_lista_numerica(texto)

    def test_construye_muestras_independientes_en_formato_largo(self):
        datos = construir_dataframe_muestras({
            "Control": [1.0, 2.0],
            "Tratamiento A": [3.0, 4.0, 5.0],
            "Tratamiento B": [6.0, 7.0],
        })

        self.assertEqual(list(datos.columns), ["Muestra", "Valor"])
        self.assertEqual(datos["Muestra"].value_counts().to_dict(), {
            "Control": 2,
            "Tratamiento A": 3,
            "Tratamiento B": 2,
        })

    def test_construye_variables_emparejadas_y_admite_regresion_simple_y_multiple(self):
        x1 = list(range(1, 9))
        x2 = [1, 4, 2, 7, 3, 9, 5, 11]
        y = [4 + 2 * a + 3 * b for a, b in zip(x1, x2)]
        y_simple = [5 + 2 * a for a in x1]
        datos = construir_dataframe_variables({
            "X1": x1,
            "X2": x2,
            "Y": y,
            "Y_simple": y_simple,
        })

        simple = _calcular_regresion_lineal(datos, "Y_simple", ["X1"])
        multiple = _calcular_regresion_lineal(datos, "Y", ["X1", "X2"])

        np.testing.assert_allclose(simple["beta_hat"], [5, 2], atol=1e-10)
        np.testing.assert_allclose(multiple["beta_hat"], [4, 2, 3], atol=1e-10)

    def test_variables_de_longitud_distinta_se_alinean_por_posicion(self):
        datos = construir_dataframe_variables({"X": [1, 2, 3], "Y": [4, 5]})

        self.assertEqual(len(datos), 3)
        self.assertTrue(np.isnan(datos.loc[2, "Y"]))

    def test_rechaza_nombres_duplicados_y_cantidades_fuera_de_rango(self):
        with self.assertRaises(ValueError):
            construir_dataframe_muestras({"Grupo": [1], "grupo": [2]})
        with self.assertRaises(ValueError):
            construir_dataframe_variables({"Solo": [1]})


if __name__ == "__main__":
    unittest.main()
