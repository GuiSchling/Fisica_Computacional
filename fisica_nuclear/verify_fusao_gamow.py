import json
import os
from pathlib import Path
import unittest


NOTEBOOK_PATH = Path(__file__).resolve().parent / "simulacao_fusao_gamow.ipynb"
FIG_DIR = Path(__file__).resolve().parent / "figuras"


class TestGamowFusionNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["MPLBACKEND"] = "Agg"
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cls.ns: dict = {}
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                exec(compile(code, f"cell_{idx}", "exec"), cls.ns)

    def test_gamow_energy_and_peak(self) -> None:
        pp = self.ns["pp_reaction"]
        eg = pp.gamow_energy_kev
        self.assertAlmostEqual(eg, 493.1, delta=1.5)

        kt, e0, de0 = pp.gamow_peak_kev(1.5e7)
        self.assertGreater(e0, kt)
        self.assertAlmostEqual(e0, 5.91, delta=0.15)
        self.assertGreater(de0, 0.0)

    def test_monte_carlo_matches_analytical_peak(self) -> None:
        e0_sol = self.ns["e0_sol"]
        e_peak_mc = self.ns["e_peak_mc"]
        self.assertAlmostEqual(e_peak_mc, e0_sol, delta=0.6)

    def test_monotonicity_with_temperature_and_charge(self) -> None:
        rel_rate = self.ns["rel_rate"]
        self.assertTrue(all(rel_rate[i + 1] > rel_rate[i] for i in range(len(rel_rate) - 1)))

        e0_vals = self.ns["e0_vals"]
        # p+12C (Z1*Z2=6) deve ter pico E0 maior que p+p (Z1*Z2=1)
        self.assertGreater(e0_vals[2], e0_vals[0])

    def test_figures_generated(self) -> None:
        expected = [
            "01_janela_de_gamow.png",
            "02_barreira_coulomb_tunelamento.png",
            "03_taxa_fusao_vs_temperatura.png",
            "04_comparacao_reacoes_estelares.png",
        ]
        for name in expected:
            fig_path = FIG_DIR / name
            self.assertTrue(fig_path.exists(), f"Figura ausente: {fig_path}")
            self.assertGreater(fig_path.stat().st_size, 10_000, f"Figura muito pequena: {fig_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
