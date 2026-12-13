"""Tests unitaires en simulation du banc d'erreur périodique EQ5 (`banc_pe_eq5.py`, Article 2)."""

import json
import os
import tempfile
import unittest

import numpy as np

from graviton_planetaire.banc_pe_eq5 import (
    LIMITE_RATE_TC_ARCSEC_S,
    PERIODE_VIS_EQ5_S,
    ParametresEQ5Sim,
    PredicteurPEHarmonique,
    _simuler_boucle_suivi,
    analyser_serie_observee,
    charger_csv_erreur_ra,
    estimer_periode_vis_autocorrelation,
    executer_banc_comparatif,
    generer_erreur_periodique_eq5,
)


class TestBancErreurPeriodiqueEQ5(unittest.TestCase):
    def test_periode_vis_eq5_et_exigence_deux_tours_train(self):
        # 86164.0905 / 144 = 598.3617 s
        self.assertAlmostEqual(PERIODE_VIS_EQ5_S, 598.3617, places=3)
        with self.assertRaises(ValueError):
            executer_banc_comparatif(n_cycles_train=1, n_cycles_test=1)

    def test_predictif_tc_surpasse_brut_et_reactif_sur_poses_longues_hors_echantillon(self):
        # Cadence longue pose 5 s : le retard d'une pose pénalise le guidage purement réactif
        params = ParametresEQ5Sim(
            amplitude_h1_arcsec=18.0,
            amplitude_h2_arcsec=6.0,
            amplitude_h3_arcsec=3.0,
            seeing_sigma_arcsec=0.45,
        )
        rep = executer_banc_comparatif(params, cadence_s=5.0, n_cycles_train=2, n_cycles_test=2, graine=123)
        self.assertEqual(rep.origine, "simulation")
        self.assertLess(rep.predictif_tc.rms_arcsec, rep.brut.rms_arcsec * 0.20)
        self.assertLess(rep.predictif_tc.rms_arcsec, rep.reactif_pi.rms_arcsec)
        self.assertGreater(rep.gain_rms_predictif_vs_brut_pct, 80.0)
        self.assertGreater(rep.gain_rms_predictif_vs_reactif_pct, 10.0)

        # Export JSON propre et balisé "simulation"
        charge = json.loads(rep.en_json())
        self.assertEqual(charge["origine"], "simulation")
        self.assertEqual(charge["n_cycles_train"], 2)

    def test_saturation_commande_tc_respecte_plafond_firmware_20_arcsec_s(self):
        t = np.arange(0.0, 40.0, 1.0)
        err = np.zeros_like(t)
        bruit = np.zeros_like(t)
        # Commande feed-forward volontairement excessive (100"/s) -> doit être bornée à ±20"/s
        v_excessive = np.full_like(t, 100.0)
        res, taux_sat = _simuler_boucle_suivi(t, err, bruit, v_excessive, kp=0.0, ki=0.0)
        self.assertEqual(taux_sat, 1.0)
        # Pas de temps 1 s -> incrément borné exactement à LIMITE_RATE_TC_ARCSEC_S (20"/s)
        diffs = np.diff(res)
        self.assertTrue(np.allclose(diffs, LIMITE_RATE_TC_ARCSEC_S, atol=1e-6))

    def test_predicteur_harmonique_retrouve_derivee_analytique_sans_bruit(self):
        params = ParametresEQ5Sim(seeing_sigma_arcsec=0.0, derive_polaire_arcsec_s=0.01)
        t_train = np.arange(0.0, 2.0 * PERIODE_VIS_EQ5_S, 2.0)
        t_test = np.arange(2.0 * PERIODE_VIS_EQ5_S, 3.0 * PERIODE_VIS_EQ5_S, 2.0)
        _, y_train, _ = generer_erreur_periodique_eq5(t_train, params, graine=1)
        _, _, v_test_vraie = generer_erreur_periodique_eq5(t_test, params, graine=2)

        pred = PredicteurPEHarmonique(harmoniques=(1, 2, 3, 4), ridge=1e-6)
        pred.entrainer(t_train, y_train)
        v_pred = pred.predire_vitesse_arcsec_s(t_test)
        self.assertLess(float(np.max(np.abs(v_pred - v_test_vraie))), 1e-3)

    def test_autocorrelation_periode_et_ingestion_csv_enregistre(self):
        params = ParametresEQ5Sim(seeing_sigma_arcsec=0.35, derive_polaire_arcsec_s=0.012)
        t = np.arange(0.0, 3.2 * PERIODE_VIS_EQ5_S, 2.0)
        _, y_mes, _ = generer_erreur_periodique_eq5(t, params, graine=99)

        # Estimation de période par autocorrélation (précision < 1 s sur 598,36 s)
        p_est = estimer_periode_vis_autocorrelation(t, y_mes)
        self.assertAlmostEqual(p_est, PERIODE_VIS_EQ5_S, delta=1.5)

        # Écriture puis relecture CSV -> analyse causale complète
        with tempfile.TemporaryDirectory() as tmp:
            chemin = os.path.join(tmp, "pe_sim.csv")
            with open(chemin, "w", encoding="utf-8") as fh:
                fh.write("# origine=simulation\nt_s,erreur_ra_arcsec\n")
                for ti, yi in zip(t, y_mes):
                    fh.write(f"{ti:.2f},{yi:.4f}\n")
            t_lu, y_lu = charger_csv_erreur_ra(chemin)

        rep = analyser_serie_observee(t_lu, y_lu, n_cycles_train=2, periode_vis_s=p_est, origine="simulation")
        self.assertEqual(rep.origine, "simulation")
        self.assertLess(rep.predictif_tc.rms_arcsec, rep.brut.rms_arcsec * 0.20)
        self.assertLess(rep.predictif_tc.rms_arcsec, rep.reactif_pi.rms_arcsec)


if __name__ == "__main__":
    unittest.main()
