import random
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from streamlit.testing.v1 import AppTest

from corte import agrupar, alocar, minimo_teorico, ocupado, otimizar


class TestCorte(unittest.TestCase):
    def test_nenhuma_barra_passa_do_limite(self):
        for semente in range(1000):
            random.seed(semente)
            disco = random.choice([0, 1.6, 3, 5.5])
            pecas = [random.randint(200, 6000) for _ in range(random.randint(1, 40))]
            barras = alocar(pecas, 6000, disco)
            self.assertEqual(sorted(sum(barras, [])), sorted(pecas))
            self.assertTrue(all(ocupado(b, disco) <= 6000 + 1e-6 for b in barras))
            self.assertGreaterEqual(len(barras), minimo_teorico(pecas, 6000, disco))

    def test_disco_muda_o_plano(self):
        self.assertEqual(len(alocar([3000, 3000], 6000, 0)), 1)
        self.assertEqual(len(alocar([3000, 3000], 6000, 3)), 2)
        self.assertEqual(len(alocar([6000], 6000, 3)), 1)

    def test_exemplo_atinge_o_minimo(self):
        demandas = {1350: 15, 2100: 12, 850: 20}
        for disco in (0, 3):
            r = otimizar(demandas, 6000, disco)
            self.assertEqual((r["ffd"], len(r["barras"]), r["minimo"]), (12, 11, 11))
            for medida, qtd in demandas.items():
                self.assertEqual(sum(b.count(medida) for b in r["barras"]), qtd)
            self.assertEqual(sum(q for _, q in agrupar(r["barras"])), 11)

    def test_nunca_pior_que_ffd(self):
        for semente in range(4):
            random.seed(semente)
            demandas = {random.randint(300, 3200): random.randint(3, 9) for _ in range(6)}
            r = otimizar(demandas, 6000, 3, geracoes=20, populacao=40)
            self.assertLessEqual(len(r["barras"]), r["ffd"])

    def test_peca_maior_que_a_barra(self):
        with self.assertRaises(ValueError):
            otimizar({7000: 1}, 6000)


class TestTela(unittest.TestCase):
    def setUp(self):
        self.at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=120).run()

    def botao(self, texto):
        return next(b for b in self.at.button if b.label == texto)

    def test_fluxo_completo(self):
        self.botao("Ver um exemplo").click().run()
        self.botao("Calcular cortes").click().run()
        self.assertFalse(self.at.exception)
        self.assertIn("11 barras", self.at.subheader[-1].value)
        self.at.number_input[1].set_value(5.0).run()
        self.assertIn("Calcule de novo", self.at.warning[0].value)

    def test_adicionar_e_remover(self):
        self.at.number_input[2].set_value(1000)
        self.at.number_input[3].set_value(3)
        self.botao("Adicionar peça").click().run()
        self.assertEqual(self.at.session_state["pecas"], {1000: 3})
        self.botao("Remover").click().run()
        self.assertEqual(self.at.session_state["pecas"], {})

    def test_recusa_peca_maior(self):
        self.at.number_input[2].set_value(7000)
        self.botao("Adicionar peça").click().run()
        self.assertIn("maior que a barra", self.at.error[0].value)
        self.assertEqual(self.at.session_state["pecas"], {})

    def test_barra_reduzida_bloqueia_calculo(self):
        self.botao("Ver um exemplo").click().run()
        self.at.number_input[0].set_value(2000).run()
        self.assertTrue(self.botao("Calcular cortes").disabled)


if __name__ == "__main__":
    unittest.main()
