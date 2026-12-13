"""Relevé assisté des zones interdites : logique rapide sur une fausse monture, puis une passe complète
contre le firmware monture compilé pour PC, avec un obstacle simulé (l'opérateur tape c au bon endroit)."""

import os
import sys
import time
import unittest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RACINE, "outils"))
sys.path.insert(0, os.path.join(RACINE, "tests"))

from explorer_zones import Explorateur, Zone, bornes_ad_depuis_releve, planifier, zones_depuis_releve  # noqa: E402

RELEVE_13_12 = os.path.join(RACINE, "docs", "donnees_terrain", "2026-12-13", "butees", "butees_2026-12-13_1500.json")


class ReleveFaux:
    """Monture idéale : la touche tenue fait avancer l'axe de `v` degrés par tour."""

    def __init__(self, v=0.2):
        self.ad, self.dec, self.v = 0.0, 90.0, v
        self.touche_en_cours, self.verrou, self.vitesse_x = None, False, 16
        self.arrets = 0

    def angles(self):
        return self.ad, self.dec

    def arret_operateur(self):
        self.touche_en_cours, self.verrou = None, True
        self.arrets += 1

    def piloter(self, tenues):
        tenues = set(tenues)
        if self.verrou:
            if not tenues:
                self.verrou = False
            self.touche_en_cours = None
            return False
        if len(tenues) != 1:
            self.touche_en_cours = None
            return False
        t = next(iter(tenues))
        self.touche_en_cours = t
        d = {"o": (self.v, 0), "e": (-self.v, 0), "n": (0, self.v), "s": (0, -self.v)}[t]
        self.ad += d[0]
        self.dec += d[1]
        return True


def faire_tourner(e, r, obstacle=None, tours=20000):
    """Opérateur simulé : tient g, relâche quand l'outil le demande, tape c quand l'obstacle est atteint.
    Renvoie la trace des positions."""
    trace = []
    for _ in range(tours):
        if e.fini:
            return trace
        if obstacle and obstacle(r.ad, r.dec) and not e.en_retour:
            e.contact()
            e.noter("obstacle simulé")
            continue
        e.tour(not r.verrou)
        trace.append((r.ad, r.dec))
    raise AssertionError("l'exploration ne s'est pas terminée")


class TestLogique(unittest.TestCase):
    def test_deux_bords_d_un_obstacle_et_retour_au_pole(self):
        r = ReleveFaux()
        obstacle = lambda ad, dec: dec < 82 and -50 <= ad <= -35  # noqa: E731
        e = Explorateur(r, planifier([80], ad_est=-70), pas_max_deg=3)
        faire_tourner(e, r, obstacle)
        contacts = [p for p in e.points if p["type"] == "contact"]
        self.assertEqual(len(contacts), 2)
        self.assertAlmostEqual(contacts[0]["ad_meca_deg"], -35, delta=0.5)   # depuis le centre
        self.assertAlmostEqual(contacts[1]["ad_meca_deg"], -50, delta=0.5)   # depuis l'est
        self.assertEqual(contacts[0]["note"], "obstacle simulé")
        z = e.zones_proposees(marge=5)[0]
        self.assertAlmostEqual(z.ad_min, -55, delta=0.6)
        self.assertAlmostEqual(z.ad_max, -30, delta=0.6)
        self.assertAlmostEqual(r.dec, 90.0, delta=0.1)
        self.assertAlmostEqual(r.ad, 0.0, delta=0.1)

    def test_libre_si_aucun_obstacle(self):
        r = ReleveFaux()
        e = Explorateur(r, planifier([85], ad_est=-20), pas_max_deg=3)
        faire_tourner(e, r)
        self.assertEqual([p["type"] for p in e.points], ["libre", "libre"])
        self.assertAlmostEqual(r.dec, 90.0, delta=0.1)
        self.assertAlmostEqual(r.ad, 0.0, delta=0.1)

    def test_retour_uniquement_par_le_chemin_de_l_aller(self):
        """Gemini n°2 : chaque position du retour est sur un segment déjà parcouru à l'aller."""
        r = ReleveFaux(v=0.1)
        obstacle = lambda ad, dec: dec < 82 and ad <= -35  # noqa: E731
        e = Explorateur(r, planifier([80], ad_est=-70), pas_max_deg=3)
        trace = []
        while e.k_passe == 0 and not e.fini:
            if obstacle(r.ad, r.dec) and not e.en_retour:
                e.contact()
                continue
            e.tour(not r.verrou)
            trace.append((r.ad, r.dec))
        self.assertIn("contact", [p["type"] for p in e.points])
        # Passe 1 : aller = (AD 0, DEC 90→80) puis (DEC 80, AD 0→-35). Aucun point hors de ces deux segments.
        for ad, dec in trace:
            sur_dec = abs(ad) < 0.15 and 79.9 <= dec <= 90.05
            sur_ad = abs(dec - 80) < 0.15 and -35.2 <= ad <= 0.05
            self.assertTrue(sur_dec or sur_ad, (ad, dec))

    def test_contact_en_descente_ne_passe_jamais_le_pole(self):
        """Gemini n°2B : un contact tôt en DEC ne fait jamais remonter au-delà de 90°."""
        r = ReleveFaux()
        e = Explorateur(r, planifier([80], ad_est=-70), pas_max_deg=3)
        trace = faire_tourner(e, r, obstacle=lambda ad, dec: 86.5 < dec < 87 and abs(ad) < 0.1)
        self.assertLessEqual(max(d for _, d in trace), 90.05)

    def test_contact_pendant_un_retour_arrete_tout(self):
        r = ReleveFaux()
        e = Explorateur(r, planifier([80], ad_est=-70), pas_max_deg=3)
        for _ in range(5000):
            if e.en_retour:
                break
            if r.ad <= -10:
                e.contact()
                continue
            e.tour(not r.verrou)
        for _ in range(30):
            e.tour(not r.verrou)
        e.contact()
        self.assertTrue(e.fini)
        self.assertIn("retour", e.message)

    def test_stop_avant_la_note(self):
        """Gemini n°3 : contact() arrête la monture ; la note vient après, sur le dernier point."""
        r = ReleveFaux()
        e = Explorateur(r, planifier([80], ad_est=-70), pas_max_deg=3)
        for _ in range(20):
            e.tour(not r.verrou)
        arrets = r.arrets
        e.contact()
        self.assertGreater(r.arrets, arrets)
        e.noter("moteur DEC")
        self.assertEqual(e.points[-1]["note"], "moteur DEC")

    def test_relacher_g_a_chaque_fin_d_etape(self):
        """Gemini n°4 : g tenue sans relâche ne fait jamais changer d'axe ni repartir après un STOP."""
        r = ReleveFaux()
        e = Explorateur(r, planifier([80], ad_est=-70), pas_max_deg=100)
        for _ in range(2000):
            e.tour(True)
        self.assertAlmostEqual(r.ad, 0.0, delta=0.01)           # jamais passé à l'étape AD
        self.assertTrue(r.verrou)
        r2 = ReleveFaux()
        e2 = Explorateur(r2, planifier([80], ad_est=-70), pas_max_deg=100)
        e2.tour(False)
        e2.tour(False)
        e2.tour(False)
        r2.arret_operateur()                                   # ESPACE
        d = r2.dec
        for _ in range(50):
            e2.tour(True)
        self.assertEqual(r2.dec, d)

    def test_pas_maximal_par_appui(self):
        r = ReleveFaux()
        e = Explorateur(r, planifier([80], ad_est=-70), pas_max_deg=3)
        e.tour(False)
        e.tour(False)
        for _ in range(200):
            e.tour(True)
        self.assertLessEqual(90.0 - r.dec, 3.0 + 2 * r.v)
        self.assertTrue(r.verrou)

    def test_zone_connue_jamais_traversee(self):
        r = ReleveFaux()
        zone = Zone(-60, -26, -90, 86.5, "connue")
        e = Explorateur(r, planifier([80, 70], ad_est=-70), zones=[zone], pas_max_deg=3)
        trace = faire_tourner(e, r)
        self.assertFalse(any(zone.contient(a, d) for a, d in trace))
        self.assertIn("zone connue", [p["type"] for p in e.points])
        self.assertAlmostEqual(r.dec, 90.0, delta=0.1)

    def test_zone_fine_detectee_sur_le_segment(self):
        """Gemini n°5 : le test couvre tout le segment anticipé, pas seulement son bout."""
        r = ReleveFaux(v=0.01)
        r.dec = 80.0
        zone = Zone(-0.12, -0.08, 0, 100, "fine")
        e = Explorateur(r, [dict(dec=80, cote="test", etapes=[("ad", -5.0, "exploration")])], zones=[zone])
        trace = faire_tourner(e, r)
        self.assertFalse(any(zone.contient(a, d) for a, d in trace))

    def test_dans_une_zone_plus_rien_ne_bouge(self):
        r = ReleveFaux()
        r.ad, r.dec = -40.0, 80.0
        e = Explorateur(r, planifier([80], ad_est=-70), zones=[Zone(-60, -26, -90, 86.5)])
        e.tour(True)
        self.assertTrue(e.fini)
        self.assertEqual((r.ad, r.dec), (-40.0, 80.0))

    def test_bornes_ad_jamais_depassees(self):
        r = ReleveFaux()
        e = Explorateur(r, planifier([85], ad_est=-90), bornes_ad=(-75.79, 60.0))
        trace = faire_tourner(e, r)
        self.assertGreaterEqual(min(a for a, _ in trace), -75.79 - 0.01)

    @unittest.skipUnless(os.path.exists(RELEVE_13_12), "relevé du 13/12 absent")
    def test_releve_du_13_12_zone_prolongee_jusqu_en_bas(self):
        """Gemini n°1 : bord bas non relevé = zone prolongée ; les passes à 70° et 65° ne la traversent pas."""
        z = zones_depuis_releve(RELEVE_13_12, marge=5.0)[0]
        self.assertAlmostEqual(z.ad_min, -59.91, delta=0.01)
        self.assertAlmostEqual(z.ad_max, -25.72, delta=0.01)
        self.assertAlmostEqual(z.dec_max, 86.49, delta=0.01)
        self.assertLessEqual(z.dec_min, -90.0)
        self.assertTrue(z.contient(-42, 65))
        est, ouest = bornes_ad_depuis_releve(RELEVE_13_12, marge=5.0)
        self.assertAlmostEqual(est, -75.79, delta=0.01)
        self.assertAlmostEqual(ouest, 60.0, delta=0.01)
        r = ReleveFaux()
        e = Explorateur(r, planifier([70, 65], ad_est=-75), zones=[z], bornes_ad=(est, ouest))
        trace = faire_tourner(e, r)
        self.assertFalse(any(z.contient(a, d) for a, d in trace))


class TestFirmwarePC(unittest.TestCase):
    """Une passe réelle sur le firmware compilé pour PC : petite grille, 64×, obstacle simulé."""

    @classmethod
    def setUpClass(cls):
        from firmware_pc import FirmwareIndisponible, MonturePC
        from graviton_planetaire.monture import MontureLX200
        try:
            cls.pc = MonturePC()
        except FirmwareIndisponible as ex:
            raise unittest.SkipTest(str(ex))
        cls.m = MontureLX200(cls.pc.url)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()
        cls.pc.arreter()

    def test_passe_avec_obstacle(self):
        from releve_butees import ReleveButees
        r = ReleveButees(self.m)
        r.vitesse_x = 64
        e = Explorateur(r, planifier([89.4], ad_est=-1.2), pas_max_deg=0.8)
        fin = time.monotonic() + 120
        relache = False
        while not e.fini and time.monotonic() < fin:
            ad, dec = r.angles()
            if not e.en_retour and ad <= -0.6 and e.k_passe == 0:
                e.contact()
                continue
            if r.verrou:
                relache = True
            e.tour(not relache)
            relache = False
            time.sleep(0.03)
        self.assertTrue(e.fini, "passe non terminée en 2 min")
        types = [p["type"] for p in e.points]
        self.assertEqual(types, ["contact", "libre"])
        self.assertAlmostEqual(e.points[0]["ad_meca_deg"], -0.6, delta=0.15)
        ad, dec = r.angles()
        self.assertAlmostEqual(dec, 90.0, delta=0.1)
        self.assertAlmostEqual(ad, 0.0, delta=0.1)
        time.sleep(0.8)                                   # plus rien ne bouge à la fin
        self.assertAlmostEqual(r.angles()[0], ad, delta=0.01)


if __name__ == "__main__":
    unittest.main()
