"""Test des moteurs : aller-retour de chaque axe, détection d'un axe qui ne bouge pas."""

import threading
import unittest

from graviton_planetaire.essai_moteurs import resume, tester_moteurs
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import MontureSimulee


class MontureBloquee(MontureSimulee):
    """La DEC ne bouge pas (moteur débranché, driver coupé)."""

    def vitesse_manuelle(self, ra_x, dec_x):
        super().vitesse_manuelle(ra_x, 0.0)


class TestEssaiMoteurs(unittest.TestCase):
    def test_tout_tourne(self):
        m = MontureSimulee(100.0, 30.0, amplitude_ep_arcsec=0.0)
        f = FocuserSimule(20000, vitesse=40000)
        res = tester_moteurs(m, f, amplitude_deg=1.0)
        self.assertEqual([r["axe"] for r in res], ["AD", "DEC", "Focuser"])
        self.assertTrue(all(r["ok"] for r in res), resume(res))
        self.assertAlmostEqual(res[0]["aller"], -1.0, delta=0.15)   # « ouest » : l'AD visée baisse
        self.assertAlmostEqual(res[1]["aller"], -1.0, delta=0.15)     # Déc +30° : on part vers le sud
        self.assertAlmostEqual(res[1]["retour"], 1.0, delta=0.15)
        self.assertEqual(f.position(), 20000)

    def test_axe_qui_ne_bouge_pas(self):
        m = MontureBloquee(100.0, 30.0, amplitude_ep_arcsec=0.0)
        res = tester_moteurs(m, None, amplitude_deg=1.0)
        self.assertTrue(res[0]["ok"])
        self.assertFalse(res[1]["ok"])
        self.assertIn("DEC", resume(res))
        self.assertIn("à vérifier", resume(res))

    def test_dec_depuis_le_pole(self):
        m = MontureSimulee(100.0, 90.0, amplitude_ep_arcsec=0.0)
        res = tester_moteurs(m, None, amplitude_deg=1.0)
        self.assertTrue(res[1]["ok"], resume(res))

    def test_stop(self):
        stop = threading.Event()
        stop.set()
        res = tester_moteurs(MontureSimulee(100.0, 30.0), FocuserSimule(20000), stop=stop)
        self.assertEqual(res, [])


if __name__ == "__main__":
    unittest.main()
