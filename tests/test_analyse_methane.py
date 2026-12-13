"""Tests unitaires en simulation du prototype photométrique CH4 (889 nm) / IR685 (`analyse_methane.py`)."""

import json
import unittest

import numpy as np

from graviton_planetaire.analyse_methane import (
    VITESSE_ROTATION_SYS2_DEG_H,
    calculer_rapport_ch4_ir,
    estimer_disque_planetaire,
    exporter_profil_csv,
    generer_paire_jupiter_synthetique,
    suivre_sequence_rotation_jupiter,
)


class TestAnalyseMethaneSimulation(unittest.TestCase):
    def test_geometrie_disque_et_recalage_sous_pixellique(self):
        img_ir, img_ch4 = generer_paire_jupiter_synthetique(
            taille=256, r_eq=72.0, decalage_ch4_px=(2.4, -1.7), bruit_sigma=0.4, graine=7
        )
        d = estimer_disque_planetaire(img_ir)
        self.assertAlmostEqual(d.cx, 128.0, delta=0.5)
        self.assertAlmostEqual(d.cy, 128.0, delta=0.5)
        self.assertAlmostEqual(d.r_eq, 72.0, delta=1.5)

        res = calculer_rapport_ch4_ir(img_ir, img_ch4, origine="simulation")
        self.assertEqual(res.origine, "simulation")
        # Le décalage appliqué pour ramener CH4 sur IR685 doit être proche de (-2.4, +1.7) px
        self.assertAlmostEqual(res.decalage_dx_px, -2.4, delta=0.6)
        self.assertAlmostEqual(res.decalage_dy_px, +1.7, delta=0.6)

    def test_invariance_transparence_entre_filtres(self):
        img_ir1, img_ch4_1 = generer_paire_jupiter_synthetique(
            facteur_transparence_ch4=1.0, decalage_ch4_px=(0.0, 0.0), bruit_sigma=0.0, graine=11
        )
        img_ir2, img_ch4_2 = generer_paire_jupiter_synthetique(
            facteur_transparence_ch4=0.55, decalage_ch4_px=(0.0, 0.0), bruit_sigma=0.0, graine=11
        )
        r1 = calculer_rapport_ch4_ir(img_ir1, img_ch4_1, origine="simulation")
        r2 = calculer_rapport_ch4_ir(img_ir2, img_ch4_2, origine="simulation")

        self.assertEqual(len(r1.profil_meridien), len(r2.profil_meridien))
        for b1, b2 in zip(r1.profil_meridien, r2.profil_meridien):
            self.assertAlmostEqual(b1.ratio_median, b2.ratio_median, places=2)

    def test_detection_capuchons_polaires_et_grande_tache_rouge(self):
        img_ir, img_ch4 = generer_paire_jupiter_synthetique(
            taille=256, r_eq=72.0, decalage_ch4_px=(1.5, -1.0), gtr_lat_deg=-22.0, gtr_lon_deg=12.0, bruit_sigma=0.3
        )
        res = calculer_rapport_ch4_ir(img_ir, img_ch4, origine="simulation", seuil_sigma_anomalie=3.5)

        # Capuchons polaires (|lat| >= 60°) nettement plus brillants en CH4/IR685 que les ceintures (~±15°)
        polaires = [b.ratio_median for b in res.profil_meridien if abs(b.lat_deg) >= 58.0]
        ceintures = [b.ratio_median for b in res.profil_meridien if 10.0 <= abs(b.lat_deg) <= 20.0]
        self.assertTrue(len(polaires) >= 2 and len(ceintures) >= 2)
        self.assertGreater(float(np.mean(polaires)), float(np.mean(ceintures)) * 1.35)

        # Grande Tache Rouge détectée autour de (-22°, +12°)
        self.assertGreaterEqual(len(res.anomalies), 1)
        pic = res.anomalies[0]
        self.assertAlmostEqual(pic.lat_deg, -22.0, delta=4.0)
        self.assertAlmostEqual(pic.lon_rel_deg, 12.0, delta=5.0)
        self.assertGreater(pic.sigma_zonal, 3.5)

    def test_rejet_origine_invalide(self):
        img_ir, img_ch4 = generer_paire_jupiter_synthetique(bruit_sigma=0.0)
        with self.assertRaises(ValueError):
            calculer_rapport_ch4_ir(img_ir, img_ch4, origine="inconnu")

    def test_suivi_rotation_jupiter_multi_heures_et_exports(self):
        # Séquence simulée de 2,2 h autour du méridien central (-40° -> +40° à 36,26°/h)
        temps_h = [0.0, 0.55, 1.10, 1.65, 2.20]
        paires = []
        for idx, t_h in enumerate(temps_h):
            lon = -40.0 + t_h * VITESSE_ROTATION_SYS2_DEG_H
            ir, ch4 = generer_paire_jupiter_synthetique(
                taille=256,
                r_eq=72.0,
                decalage_ch4_px=(1.2, -0.8),
                gtr_lat_deg=-22.0,
                gtr_lon_deg=lon,
                bruit_sigma=0.35,
                graine=100 + idx,
            )
            paires.append((t_h, ir, ch4))

        seq = suivre_sequence_rotation_jupiter(paires, origine="simulation", lat_cible_deg=-22.0)
        self.assertEqual(seq.origine, "simulation")
        self.assertEqual(len(seq.points), 5)
        self.assertIsNotNone(seq.vitesse_rotation_estimee_deg_h)
        self.assertAlmostEqual(seq.vitesse_rotation_estimee_deg_h, VITESSE_ROTATION_SYS2_DEG_H, delta=3.0)
        # mu maximal au passage au méridien central (point central idx=2)
        self.assertGreater(seq.points[2].mu, seq.points[0].mu)
        self.assertGreater(seq.points[2].mu, seq.points[-1].mu)

        # Vérifie exports CSV et JSON balisés "simulation"
        res0 = calculer_rapport_ch4_ir(paires[2][1], paires[2][2], origine="simulation")
        csv_txt = exporter_profil_csv(res0)
        self.assertTrue(csv_txt.startswith("# origine=simulation\n"))
        self.assertIn("lat_deg,ratio_median,dispersion_mad,n_pixels", csv_txt)
        self.assertEqual(json.loads(seq.en_json())["origine"], "simulation")


if __name__ == "__main__":
    unittest.main()
