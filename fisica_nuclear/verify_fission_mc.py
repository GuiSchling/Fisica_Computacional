import json
import os
from pathlib import Path
import unittest


NOTEBOOK_PATH = Path(__file__).resolve().parent / "simulacao_fissao_mc.ipynb"
FIG_DIR = Path(__file__).resolve().parent / "figuras"


class TestFissionMonteCarloNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["MPLBACKEND"] = "Agg"
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cls.ns: dict = {}
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                exec(compile(code, f"cell_{idx}", "exec"), cls.ns)

    def test_conservation_of_neutrons(self) -> None:
        import numpy as np

        rng = np.random.default_rng(123)
        mat = self.ns["u235_puro"]
        n0 = 1000
        pos = self.ns["sample_uniform_sphere_positions"](n0, 8.5, rng)
        res = self.ns["transport_generation"](pos, 8.5, mat, rng)
        total_terminated = res["fissions"] + res["captures"] + res["escapes"]
        self.assertEqual(total_terminated, n0)

    def test_monotonicity_with_radius_and_enrichment(self) -> None:
        mat = self.ns["u235_puro"]
        k_small = self.ns["estimate_keff"](5.0, mat, n_per_gen=1200, n_discard=5, n_active=15, seed=11)["k_eff"]
        k_large = self.ns["estimate_keff"](11.0, mat, n_per_gen=1200, n_discard=5, n_active=15, seed=12)["k_eff"]
        self.assertGreater(k_large, k_small)
        self.assertLess(k_small, 1.0)
        self.assertGreater(k_large, 1.0)
        self.assertLess(k_large, mat.k_infinity)

        low_enr = self.ns["FissileMaterial"](enrichment=0.20)
        high_enr = self.ns["FissileMaterial"](enrichment=0.90)
        k_low = self.ns["estimate_keff"](10.0, low_enr, n_per_gen=1000, n_discard=5, n_active=15, seed=21)["k_eff"]
        k_high = self.ns["estimate_keff"](10.0, high_enr, n_per_gen=1000, n_discard=5, n_active=15, seed=22)["k_eff"]
        self.assertGreater(k_high, k_low)

    def test_figures_generated(self) -> None:
        expected = [
            "01_regimes_reacao_cadeia.png",
            "02_visualizacao_3d_trajetorias.png",
            "03_curva_criticidade.png",
            "04_balanco_e_enriquecimento.png",
        ]
        for name in expected:
            fig_path = FIG_DIR / name
            self.assertTrue(fig_path.exists(), f"Figura ausente: {fig_path}")
            self.assertGreater(fig_path.stat().st_size, 10_000, f"Figura muito pequena: {fig_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
