"""Tests unitaires de l'évaluateur de qualité de pose (`qualite_pose.py`)."""

from pathlib import Path
import tempfile
import unittest

from graviton_planetaire.qualite_pose import (
    evaluer_pose_etoiles,
    exporter_journal_qualite_csv,
    generer_champ_etoiles_synthetique,
)


class TestQualitePose(unittest.TestCase):
    def test_pose_nominale_vent_defocalisation_et_nuages(self):
        # 1. Pose de référence nette et ronde
        img_ref = generer_champ_etoiles_synthetique(sigma_x_px=1.6, sigma_y_px=1.6, graine=1)
        m_ref = evaluer_pose_etoiles(img_ref, origine="simulation")
        self.assertEqual(m_ref.origine, "simulation")
        self.assertEqual(m_ref.verdict, "ACCEPTER")
        self.assertFalse(m_ref.refocus_requis)
        self.assertGreaterEqual(m_ref.nb_etoiles, 8)
        self.assertLess(m_ref.ellipticite_mediane, 0.15)

        # 2. Rafale de vent / erreur de suivi (étoiles allongées 3,4 × 1,5 px)
        img_vent = generer_champ_etoiles_synthetique(sigma_x_px=3.6, sigma_y_px=1.4, graine=2)
        m_vent = evaluer_pose_etoiles(
            img_vent, origine="simulation", hfr_ref_px=m_ref.hfr_median_px, flux_ref=m_ref.flux_median
        )
        self.assertEqual(m_vent.verdict, "REJETER_VENT_SUIVI")
        self.assertGreater(m_vent.ellipticite_mediane, 0.35)

        # 3. Dérive thermique de mise au point (étoiles rondes mais HFR fortement élargi)
        img_defoc = generer_champ_etoiles_synthetique(sigma_x_px=3.4, sigma_y_px=3.4, graine=3)
        m_defoc = evaluer_pose_etoiles(
            img_defoc, origine="simulation", hfr_ref_px=m_ref.hfr_median_px, flux_ref=m_ref.flux_median
        )
        self.assertEqual(m_defoc.verdict, "REJETER_DEFOCALISE")
        self.assertTrue(m_defoc.refocus_requis)

        # 4. Passage nuageux dense (chute de flux de 80 %)
        img_nuage = generer_champ_etoiles_synthetique(
            sigma_x_px=1.6, sigma_y_px=1.6, facteur_flux=0.20, graine=4
        )
        m_nuage = evaluer_pose_etoiles(
            img_nuage, origine="simulation", hfr_ref_px=m_ref.hfr_median_px, flux_ref=m_ref.flux_median
        )
        self.assertEqual(m_nuage.verdict, "REJETER_NUAGES")

        # 5. Export CSV du journal qualité
        with tempfile.TemporaryDirectory() as tmp:
            p = exporter_journal_qualite_csv([m_ref, m_vent, m_defoc, m_nuage], Path(tmp) / "qualite.csv")
            txt = p.read_text(encoding="utf-8")
            self.assertIn("REJETER_VENT_SUIVI", txt)
            self.assertIn("REJETER_DEFOCALISE", txt)
            self.assertIn("REJETER_NUAGES", txt)


if __name__ == "__main__":
    unittest.main()
