"""Relevé des butées contre le firmware monture compilé pour PC : angles, et surtout arrêts.

Après l'incident des câbles arrachés et la relecture de Gemini : un mouvement ne doit durer
que tant qu'une seule touche est tenue, et l'outil figé doit laisser le firmware s'arrêter seul.
"""

import os
import sys
import time
import unittest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "outils"))
sys.path.insert(0, os.path.join(RACINE, "tests"))

from firmware_pc import FirmwareIndisponible, MonturePC  # noqa: E402

from graviton_planetaire.monture import MontureLX200  # noqa: E402
from releve_butees import ReleveButees, choisir  # noqa: E402

V_64X_DEG_S = 64 * 360.0 / 86164.0905


class TestReleveButees(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.pc = MonturePC()
        except FirmwareIndisponible as e:
            raise unittest.SkipTest(str(e))
        cls.m = MontureLX200(cls.pc.url)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()
        cls.pc.arreter()

    def tearDown(self):
        self.m.arreter()

    def _tenir(self, r, tenues, duree):
        fin = time.monotonic() + duree
        while time.monotonic() < fin:
            r.piloter(tenues)
            time.sleep(0.03)

    def _immobile(self, r, attente=0.6, duree=1.5):
        time.sleep(attente)
        a1, d1 = r.angles()
        time.sleep(duree)
        a2, d2 = r.angles()
        return abs(a2 - a1) < 0.01 and abs(d2 - d1) < 0.01

    def test_relacher_arrete(self):
        r = ReleveButees(self.m)
        self._tenir(r, {"o"}, 1.0)
        self.assertEqual(r.touche_en_cours, "o")
        self.assertFalse(r.piloter(set()))
        self.assertTrue(self._immobile(r))
        self.assertGreater(r.angles()[0], 0.02)

    def test_outil_fige_le_firmware_s_arrete_seul(self):
        """Gemini n°1 : la boucle ne tourne plus (terminal figé), aucune reconfirmation en arrière-plan."""
        r = ReleveButees(self.m)
        self._tenir(r, {"o"}, 0.6)
        self.assertEqual(r.touche_en_cours, "o")
        self.assertTrue(self._immobile(r, attente=1.0))      # plus aucun appel à piloter

    def test_stop_operateur_touche_encore_tenue(self):
        """Gemini n°3 : ESPACE en tenant « o » ne doit pas relancer ; il faut tout relâcher."""
        r = ReleveButees(self.m)
        self._tenir(r, {"o"}, 0.5)
        r.arret_operateur()
        self._tenir(r, {"o"}, 1.0)
        self.assertIsNone(r.touche_en_cours)
        self.assertTrue(self._immobile(r, attente=0.2))
        r.piloter(set())
        self.assertTrue(r.piloter({"o"}))
        r.stop()

    def test_deux_touches_arretent(self):
        """Gemini n°4 : une deuxième direction tenue = STOP, puis tout relâcher."""
        r = ReleveButees(self.m)
        self._tenir(r, {"o"}, 0.5)
        self.assertFalse(r.piloter({"o", "e"}))
        self._tenir(r, {"e"}, 0.8)
        self.assertIsNone(r.touche_en_cours)
        self.assertTrue(self._immobile(r, attente=0.2))

    def test_mouvement_limite_dans_le_temps(self):
        r = ReleveButees(self.m)
        r.MOUVEMENT_MAX_S = 1.0
        self._tenir(r, {"e"}, 1.6)
        self.assertIsNone(r.touche_en_cours)
        self.assertTrue(r.verrou)
        self.assertTrue(self._immobile(r, attente=0.2))

    def test_vitesse_par_defaut_16x(self):
        self.assertEqual(ReleveButees(self.m).vitesse_x, 16)

    def test_ad_immobile_suivi_coupe(self):
        """Suivi coupé, moteur arrêté : l'angle AD mécanique ne bouge pas, même si la coordonnée défile."""
        r = ReleveButees(self.m)
        self.assertTrue(self._immobile(r, attente=0.0, duree=3.0))

    def test_ad_ouest_puis_est_revient(self):
        r = ReleveButees(self.m)
        r.vitesse_x = 64
        self._tenir(r, {"o"}, 2.0)
        r.piloter(set())
        time.sleep(0.3)
        ouest, _ = r.angles()
        self.assertAlmostEqual(ouest, V_64X_DEG_S * 2.0, delta=0.3 * V_64X_DEG_S * 2.0)
        self._tenir(r, {"e"}, 4.0)
        r.piloter(set())
        time.sleep(0.3)
        self.assertLess(r.angles()[0], 0.0)
        self.assertEqual(r.marquer("essai")["direction"], "AD est")

    def test_dec_ancree_au_pole_et_passe_au_dela(self):
        """Sans heure ni lieu, le firmware ne s'arrête pas au pôle : l'outil doit afficher plus de 90°."""
        r = ReleveButees(self.m)
        self.assertAlmostEqual(r.angles()[1], 90.0, delta=0.01)
        r.vitesse_x = 64
        self._tenir(r, {"n"}, 1.5)
        r.piloter(set())
        time.sleep(0.3)
        self.assertGreater(r.angles()[1], 90.2)
        self._tenir(r, {"s"}, 3.0)
        r.piloter(set())
        time.sleep(0.3)
        self.assertLess(r.angles()[1], 89.8)


class TestClavier(unittest.TestCase):
    def test_stop_jamais_ecrase_par_la_repetition(self):
        """Gemini n°2."""
        self.assertEqual(choisir(["o", "o", " ", "o", "o"]), " ")
        self.assertEqual(choisir(["e", "q", "e"]), "q")
        self.assertEqual(choisir(["o", "m", " "]), " ")
        self.assertIsNone(choisir(["o", "o", "n"]))


if __name__ == "__main__":
    unittest.main()
