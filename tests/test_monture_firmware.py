"""Graviton et le vrai firmware de la monture ensemble (firmware compilé pour PC, voir firmware_pc.py).

Ce que la monture simulée en Python ne peut pas attraper : un désaccord de signe ou de protocole entre le
pilote LX200 de Graviton et le firmware. Sautés si le dépôt matériel ou g++ manquent.
"""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from firmware_pc import FirmwareIndisponible, MonturePC  # noqa: E402

from graviton_planetaire.catalogue_ciel import temps_sideral_local_deg  # noqa: E402
from graviton_planetaire.monture import MontureLX200  # noqa: E402

LAT, LON = 45.0, 5.0


def angle_horaire_h(ra_deg):
    return ((temps_sideral_local_deg(LON) - ra_deg + 540.0) % 360.0 - 180.0) / 15.0


class MontureConnectee:
    ACCELERATION = 1.0

    @classmethod
    def setUpClass(cls):
        try:
            cls.pc = MonturePC(cls.ACCELERATION)
        except FirmwareIndisponible as e:
            raise unittest.SkipTest(str(e))
        cls.m = MontureLX200(cls.pc.url)
        cls.m.definir_site_heure(LAT, LON)
        cls._xi_boot = None
        try:
            rep = cls.m._cmd("XI", "#")
            if rep.startswith("OK"):
                cls._xi_boot = rep
                # Active les 3 capteurs INA219 simulés et réarme afin que les tests LX200 génériques puissent tourner
                for cfg_cmd in ("XS40,12400,900", "XS45,12400,600", "XS44,12400,400"):
                    cls.m._cmd(cfg_cmd, "#")
                time.sleep(0.30)
                cls.m._cmd("XR", "#")
        except IOError:
            pass
        if cls.m.vitesse_max is not None:
            cls.m.regler_vitesse_max(360)   # firmware PC : pas de vrai moteur, GOTO rapides pour les délais des essais

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()
        cls.pc.arreter()

    def setUp(self):
        self.m.vitesse_manuelle(0.0, 0.0)
        self.m.suivi("sidereal")


class TestMontureFirmware(MontureConnectee, unittest.TestCase):
    def _bouton(self, ra_x, dec_x, duree=1.0):
        self.m.vitesse_manuelle(ra_x, dec_x)
        time.sleep(duree)
        self.m.vitesse_manuelle(0.0, 0.0)
        time.sleep(0.15)

    def test_vitesse_max_reglable(self):
        """Firmware 0.3.5+ : :XV# règle la vitesse max, le choix « rapide » la suit."""
        if self.m.vitesse_max is None:
            self.skipTest("firmware sans :XV# (avant 0.3.5)")
        try:
            self.assertEqual(self.m.regler_vitesse_max(128), 128)
            self.assertEqual(self.m.VITESSES_MANUELLES, (1.0, 16.0, 64.0, 128.0))
            self.assertEqual(self.m.regler_vitesse_max(999), 360)
            self.assertEqual(self.m.regler_vitesse_max(32), 32)
            self.assertEqual(self.m.VITESSES_MANUELLES, (1.0, 16.0, 32.0))
        finally:
            self.m.regler_vitesse_max(360)

    def test_sens_des_boutons_vu_du_ciel(self):
        """O emmène le tube vers l'ouest (angle horaire qui augmente), E vers l'est, N monte, S descend."""
        self.m.synchroniser(temps_sideral_local_deg(LON) - 15.0, 30.0)      # 1 h après le méridien
        for nom, (a, b), (s_ah, s_dec) in (("O", (16, 0), (1, 0)), ("E", (-16, 0), (-1, 0)),
                                           ("N", (0, 16), (0, 1)), ("S", (0, -16), (0, -1))):
            ra0, dec0 = self.m.position()
            self._bouton(a, b)
            ra1, dec1 = self.m.position()
            d_ah = angle_horaire_h(ra1) - angle_horaire_h(ra0) - 1.15 / 3600.0   # moins le temps qui passe
            if s_ah:
                self.assertGreater(d_ah * s_ah, 0.002, f"{nom} : angle horaire {d_ah * 60:+.2f} min")
            if s_dec:
                self.assertGreater((dec1 - dec0) * s_dec, 0.03, f"{nom} : Déc {dec1 - dec0:+.3f}°")

    def test_arret_au_pole(self):
        self.m.synchroniser(temps_sideral_local_deg(LON) + 90.0, 89.5)
        self._bouton(0, 360, duree=1.5)                            # N au rapide : franchirait le pôle
        self.assertAlmostEqual(self.m.position()[1], 90.0, delta=0.01)
        self.assertEqual(self.m.cote_pilier(), "ouest")
        self._bouton(0, 360, duree=0.5)                            # encore N : ne repart pas à l'envers
        self.assertAlmostEqual(self.m.position()[1], 90.0, delta=0.01)
        self._bouton(0, -360, duree=0.5)
        self.assertLess(self.m.position()[1], 89.9)

    def test_essai_des_moteurs(self):
        from graviton_planetaire.essai_moteurs import tester_axe
        self.m.position_depart(LON)
        for axe in ("AD", "DEC"):
            r = tester_axe(self.m, axe, amplitude_deg=1.0)
            self.assertTrue(r["ok"], f"{axe} : {r}")

    def test_homme_mort_bouton_tenu_et_stop(self):
        self.assertTrue(self.m.homme_mort, "firmware 0.3.3+ : l'homme mort doit être actif")
        self.m.synchroniser(temps_sideral_local_deg(LON) + 15.0, 30.0)
        d0 = self.m.position()[1]
        self.m.vitesse_manuelle(0.0, -16.0)        # bouton S tenu 3 s, plus que le délai de 1,5 s
        time.sleep(3.0)
        d1 = self.m.position()[1]
        self.assertLess(d1 - d0, -2.5 * 16 * 15.041 / 3600 * 0.8, "le mouvement s'est arrêté trop tôt")
        self.m.arreter()                           # STOP pendant l'appui : arrêt, sans reprise
        time.sleep(0.2)
        d2 = self.m.position()[1]
        time.sleep(1.0)
        self.assertAlmostEqual(self.m.position()[1], d2, delta=2 / 3600)

    def test_guidage_nord(self):
        self.m.synchroniser(temps_sideral_local_deg(LON) + 15.0, 30.0)
        d0 = self.m.position()[1]
        self.m.impulsion_guidage("n", 2000)
        time.sleep(2.3)
        self.assertGreater(self.m.position()[1] - d0, 10 / 3600)


class TestGotoFirmware(MontureConnectee, unittest.TestCase):
    """Grands déplacements : l'horloge du firmware va 10 fois plus vite, sinon un retournement prend deux minutes."""
    ACCELERATION = 10.0

    def test_goto_et_cote_du_pilier(self):
        tsl = temps_sideral_local_deg(LON)
        self.m.synchroniser(tsl + 30.0, 20.0)                      # 2 h à l'est, tube côté ouest
        self.assertEqual(self.m.cote_pilier(), "ouest")
        cible = ((tsl + 10.0) % 360.0, 35.0)                       # 40 min à l'est du méridien
        self.m.aller_a(*cible)
        self.m.attendre(60)
        ra, dec = self.m.position()
        self.assertAlmostEqual(((ra - cible[0] + 180) % 360) - 180, 0.0, delta=10 / 3600 * 15)
        self.assertAlmostEqual(dec, cible[1], delta=10 / 3600)
        self.assertEqual(self.m.cote_pilier(), "ouest")
        cible = ((tsl - 10.0) % 360.0, 35.0)                       # 40 min après le méridien : retournement
        self.m.aller_a(*cible)
        self.m.attendre(120)
        self.assertEqual(self.m.cote_pilier(), "est")
        self.assertAlmostEqual(self.m.position()[1], 35.0, delta=10 / 3600)

    def test_depart_et_parcage(self):
        self.m.position_depart(LON)
        self.assertAlmostEqual(self.m.position()[1], 90.0, delta=0.01)
        self.m.aller_a((temps_sideral_local_deg(LON) + 20.0) % 360.0, 50.0)
        self.m.attendre(120)
        coupe_seule = self.m.parquer(LON)
        self.m.attendre(120)
        self.assertAlmostEqual(self.m.position()[1], 90.0, delta=0.01)
        self.assertEqual(self.m.cote_pilier(), "ouest")
        self.assertTrue(coupe_seule)


class TestButeesDansLaCarte(unittest.TestCase):
    """Le firmware avec ses vraies butées (courses.h) : rien sans position de départ, puis refus et arrêts expliqués."""

    def setUp(self):
        try:
            self.pc = MonturePC(30.0, options=())
        except FirmwareIndisponible as e:
            self.skipTest(str(e))
        self.addCleanup(self.pc.arreter)
        self.m = MontureLX200(self.pc.url)
        self.addCleanup(self.m.fermer)
        self.m._cmd("hW10000", "1char")                            # l'horloge de la carte va 30 fois plus vite
        b = self.m.etat_butees()
        if not b or not b["actives"]:
            self.skipTest("firmware sans butées")

    def test_position_de_depart(self):
        self.assertEqual(self.m.etat_butees()["origine"], 0)
        with self.assertRaisesRegex(IOError, "position de départ à confirmer"):
            self.m.suivi("sidereal")
        self.m._cmd("Mw")
        time.sleep(0.3)
        self.assertEqual(self.m.etat_butees()["ad_deg"], 0.0)
        with self.assertRaisesRegex(RuntimeError, "position de départ à confirmer"):
            self.m.aller_a(100.0, 50.0)
        self.m.confirmer_origine()
        self.assertEqual(self.m.etat_butees()["origine"], 1)
        with self.assertRaises(IOError):
            self.m.confirmer_origine()                             # une seule fois par allumage

    def test_refus_puis_retour(self):
        self.m.confirmer_origine()
        self.m.synchroniser(180.0, 90.0)
        with self.assertRaisesRegex(RuntimeError, "zone interdite"):
            self.m.aller_a(120.0, 45.0)                            # 60° à l'ouest : l'escalier s'arrête à 47,5°
        self.assertEqual(self.m.etat_butees()["ad_deg"], 0.0)
        self.m.aller_a(150.0, 45.0)
        self.m.attendre(60)
        self.assertAlmostEqual(self.m.etat_butees()["dec_deg"], 45.0, delta=0.05)
        self.assertTrue(self.m.parquer(LON))
        self.m.attendre(60)
        b = self.m.etat_butees()
        self.assertAlmostEqual(b["ad_deg"], 0.0, delta=0.01)
        self.assertAlmostEqual(b["dec_deg"], 90.0, delta=0.01)


class TestHommeMortPlantage(unittest.TestCase):
    def test_graviton_plante_en_plein_mouvement(self):
        """Plus de reconfirmation (Graviton planté, USB débranché) : la monture s'arrête seule."""
        try:
            pc = MonturePC()
        except FirmwareIndisponible as e:
            self.skipTest(str(e))
        m = MontureLX200(pc.url)
        try:
            m.synchroniser(100.0, 30.0)
            m.vitesse_manuelle(0.0, -16.0)
            time.sleep(0.5)
            m._fin.set()                           # le fil qui reconfirme s'arrête, comme si Graviton plantait
            time.sleep(2.5)                        # > 1,5 s de délai + une période
            d1 = m.position()[1]
            time.sleep(1.0)
            self.assertAlmostEqual(m.position()[1], d1, delta=2 / 3600, msg="la monture tourne encore")
        finally:
            m.fermer()
            pc.arreter()


if __name__ == "__main__":
    unittest.main()
