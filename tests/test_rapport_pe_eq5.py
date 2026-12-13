"""Tests unitaires de l'analyse harmonique, ablation causale et export LaTeX (Article 2)."""

import json
import os
import tempfile
import unittest

import numpy as np

from graviton_planetaire.banc_pe_eq5 import (
    PERIODE_VIS_EQ5_S,
    ParametresEQ5Sim,
    generer_erreur_periodique_eq5,
)
from graviton_planetaire.rapport_pe_eq5 import (
    decomposer_harmoniques_vis,
    etude_ablation_harmoniques,
    generer_rapport_complet_pe,
    main as cli_main,
)


class TestRapportPEEQ5(unittest.TestCase):
    def test_decomposition_harmonique_retrouve_amplitudes_et_derive_polaire(self):
        params = ParametresEQ5Sim(
            amplitude_h1_arcsec=15.0,
            amplitude_h2_arcsec=6.0,
            amplitude_h3_arcsec=2.5,
            amplitude_h4_arcsec=1.0,
            derive_polaire_arcsec_s=0.01,  # 0.60 "/min
            seeing_sigma_arcsec=0.0,
        )
        t = np.arange(0.0, 2.0 * PERIODE_VIS_EQ5_S, 2.0)
        _, y, _ = generer_erreur_periodique_eq5(t, params, graine=7)

        spectre = decomposer_harmoniques_vis(t, y, origine="simulation")
        self.assertEqual(spectre.origine, "simulation")
        self.assertAlmostEqual(spectre.derive_polaire_arcsec_min, 0.60, places=3)
        self.assertGreater(spectre.r2_harmonique, 0.999)
        amps = {c.ordre: c.amplitude_arcsec for c in spectre.composantes}
        self.assertAlmostEqual(amps[1], 15.0, delta=0.05)
        self.assertAlmostEqual(amps[2], 6.0, delta=0.05)
        self.assertAlmostEqual(amps[3], 2.5, delta=0.05)
        self.assertAlmostEqual(amps[4], 1.0, delta=0.05)
        # H1 domine la variance
        self.assertGreater(spectre.composantes[0].part_variance_pct, 75.0)

    def test_ablation_harmoniques_ameliore_monotonement_jusqu_a_h3_h4_et_exporte_latex(self):
        params = ParametresEQ5Sim(
            amplitude_h1_arcsec=18.0,
            amplitude_h2_arcsec=6.5,
            amplitude_h3_arcsec=3.0,
            amplitude_h4_arcsec=1.5,
            seeing_sigma_arcsec=0.35,
        )
        t = np.arange(0.0, 4.0 * PERIODE_VIS_EQ5_S, 4.0)
        _, y, _ = generer_erreur_periodique_eq5(t, params, graine=11)

        with tempfile.TemporaryDirectory() as tmp:
            res = generer_rapport_complet_pe(t, y, n_cycles_train=2, origine="simulation", dossier_sortie=tmp)
            self.assertEqual(res["origine"], "simulation")
            self.assertLess(res["ecart_periode_pct"], 0.5)

            abl = {r["regime"]: r for r in res["ablation_hors_echantillon"]}
            self.assertLess(abl["Prédictif :Tc# (H1..H4)"]["rms_arcsec"], abl["Prédictif :Tc# (H1..H1)"]["rms_arcsec"])
            self.assertLess(abl["Prédictif :Tc# (H1..H4)"]["rms_arcsec"], abl["Guidage réactif PI"]["rms_arcsec"])

            tex_path = os.path.join(tmp, "tableau_ablation_pe_eq5.tex")
            json_path = os.path.join(tmp, "rapport_pe_eq5.json")
            self.assertTrue(os.path.isfile(tex_path))
            self.assertTrue(os.path.isfile(json_path))
            with open(tex_path, encoding="utf-8") as fh:
                tex = fh.read()
            self.assertIn(r"\begin{table}", tex)
            self.assertIn("origine=simulation", tex)
            with open(json_path, encoding="utf-8") as fh:
                charge = json.load(fh)
            self.assertEqual(len(charge["ablation_hors_echantillon"]), 6)

    def test_cli_simulation_et_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(["--sortie", tmp])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "rapport_pe_eq5.json")))


if __name__ == "__main__":
    unittest.main()
