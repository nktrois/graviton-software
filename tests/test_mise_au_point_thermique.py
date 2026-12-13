"""Mise au point prédite par la température : pente apprise par nuit, focuser qui suit le refroidissement."""

import os
import tempfile
import unittest

from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.mise_au_point_thermique import CompensateurThermique, ModeleThermique


class CameraTiede:
    def __init__(self):
        self.temperature = 15.0

    def temperature_c(self):
        return self.temperature


class TestModele(unittest.TestCase):
    def test_pente_par_nuit(self):
        m = ModeleThermique(chemin=os.devnull)
        # deux nuits, -40 pas par °C, mais 600 pas d'écart d'une nuit à l'autre (tube démonté)
        for t in (14, 12, 10, 8):
            m.ajouter(t, 21000 - 40 * (t - 14), nuit="2026-11-20")
        for t in (6, 4.5, 3):
            m.ajouter(t, 21600 - 40 * (t - 6), nuit="2026-11-24")
        pente, n = m.pente()
        self.assertAlmostEqual(pente, -40.0, places=6)
        self.assertEqual(n, 7)
        self.assertIn("-40.0 pas par °C", m.resume())

    def test_pas_assez_de_mesures(self):
        m = ModeleThermique(chemin=os.devnull)
        m.ajouter(10, 21000, nuit="a")
        m.ajouter(9.8, 21010, nuit="a")
        self.assertIsNone(m.pente())
        self.assertIn("pas encore", m.resume())

    def test_sauver_charger(self):
        with tempfile.TemporaryDirectory() as d:
            m = ModeleThermique(chemin=os.path.join(d, "m.json"))
            m.ajouter(10, 21000, "L", "n")
            m.sauver()
            self.assertEqual(ModeleThermique.charger(os.path.join(d, "m.json")).points, m.points)


class TestCompensateur(unittest.TestCase):
    def test_le_focuser_suit_le_refroidissement(self):
        m = ModeleThermique(chemin=os.devnull)
        for t in (14, 12, 10, 8):
            m.ajouter(t, 21000 - 40 * (t - 14), nuit="n")
        cam, f = CameraTiede(), FocuserSimule(21000, vitesse=40000)
        c = CompensateurThermique(m, f, cam)
        c.apres_autofocus(21000)
        self.assertEqual(c.avant_pose(), 0)        # même température
        cam.temperature = 14.8
        self.assertEqual(c.avant_pose(), 0)        # sous le seuil d'un demi-degré
        cam.temperature = 13.0                     # -2 °C : +80 pas
        self.assertEqual(c.avant_pose(), 80)
        self.assertEqual(f.position(), 21080)
        self.assertEqual(c.corrections, 1)
        self.assertEqual(c.avant_pose(), 0)        # déjà à la bonne position

    def test_sans_temperature_rien_ne_bouge(self):
        m = ModeleThermique(chemin=os.devnull)
        f = FocuserSimule(21000)
        c = CompensateurThermique(m, f, object())
        c.apres_autofocus(21000)
        self.assertEqual(c.avant_pose(), 0)
        self.assertEqual(m.points, [])



class TestSequenceThermique(unittest.TestCase):
    def test_la_sequence_suit_la_temperature(self):
        from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
        from graviton_planetaire.ephemerides import coordonnees_cible
        from graviton_planetaire.monture import MontureSimulee
        from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur
        ra, dec = coordonnees_cible("M51")
        mt = MontureSimulee(ra, dec, amplitude_ep_arcsec=0.0)
        cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
        f = FocuserSimule(21350, vitesse=40000)
        cam = CameraSimulee(f, monture=mt, cible="M51", catalogue_etoiles=cat, cible_ra_deg=ra, cible_dec_deg=dec)
        cam.temperature = 12.0
        cam.temperature_c = lambda: cam.temperature
        modele = ModeleThermique(chemin=os.devnull)
        for t in (14, 12, 10, 8):
            modele.ajouter(t, 21350 - 40 * (t - 12), nuit="n")
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(cam, f, mt, dossier_sortie=d)
            seq.compensation_thermique = CompensateurThermique(modele, f, cam)
            seq.compensation_thermique.apres_autofocus(21350)

            def refroidir(chemin, im, k, n):
                cam.temperature -= 1.0               # la nuit fraîchit d'un degré par pose
                cam.meilleur += 40                   # et le foyer bouge de 40 pas par degré
            seq.apres_pose = refroidir
            et = EtapeSequence(nom="M51", mode="fits", nb_poses=4, exposition_ms=2000, autofocus_debut=False,
                               empiler_apres=False)
            seq.executer([et])
        self.assertEqual(seq.compensation_thermique.corrections, 3)
        self.assertLess(abs(f.position() - (cam.meilleur - 40)), 3)   # suivi jusqu'à la dernière pose


if __name__ == "__main__":
    unittest.main()
