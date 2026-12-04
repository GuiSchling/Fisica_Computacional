import json
import os
from pathlib import Path
import unittest


NOTEBOOK_PATH = Path(__file__).resolve().parent / "simulacao_cadeia_pp.ipynb"
FIG_DIR = Path(__file__).resolve().parent / "figuras"


class TestProtonProtonChainNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["MPLBACKEND"] = "Agg"
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cls.ns: dict = {}
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                code = "".join(cell["source"])
                exec(compile(code, f"cell_{idx}", "exec"), cls.ns)

    def test_baryon_number_conservation(self) -> None:
        res = self.ns["res_pp"]
        baryons = res["p"] + 2 * res["D"] + 3 * res["He3"] + 4 * res["He4"]
        self.assertTrue((baryons == 10_000).all())

    def test_stoichiometry_and_energy(self) -> None:
        res = self.ns["res_pp"]
        counts = res["counts"]
        self.assertGreater(counts["he3_he3"], 1500)
        # D+p deve acompanhar quase 1:1 os eventos p+p
        self.assertAlmostEqual(counts["dp"], counts["pp"], delta=5)
        # Razão energia neutrinos / energia total ~ 2%
        e_th = res["E_thermal"][-1]
        e_nu = res["E_neutrino"][-1]
        frac_nu = e_nu / (e_th + e_nu)
        self.assertGreater(frac_nu, 0.015)
        self.assertLess(frac_nu, 0.030)

    def test_figures_and_animation_generated(self) -> None:
        expected = [
            "05_cadeia_pp_evolucao.png",
            "06_cadeia_pp_energia_e_fluxo.png",
            "animacao_fissao_cadeia.gif",
        ]
        for name in expected:
            fig_path = FIG_DIR / name
            self.assertTrue(fig_path.exists(), f"Arquivo ausente: {fig_path}")
            self.assertGreater(fig_path.stat().st_size, 20_000, f"Arquivo muito pequeno: {fig_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
