"""Refroidissement d'une ASI Pro (faux SDK) : descente et remontée par paliers, consigne dans le FITS, darks
à la même température, profils et filtres ajoutés."""

import sys
import unittest

import numpy as np

from graviton_planetaire.calibration import Calibration
from graviton_planetaire.refroidissement import RampeRefroidissement
from tests.test_camera_zwo import faux_zwoasi


def faux_zwoasi_refroidi():
    m = faux_zwoasi()
    m.ASI_COOLER_POWER_PERC, m.ASI_TARGET_TEMP, m.ASI_COOLER_ON = 15, 16, 17
    Camera = m.Camera

    class CameraPro(Camera):
        def __init__(self, index):
            super().__init__(index)
            self.reglages = {16: 0, 17: 0}
            self.anti_buee = 0

        def get_camera_property(self):
            p = super().get_camera_property()
            p.update({"Name": "ZWO ASI294MC Pro", "MaxWidth": 4144, "MaxHeight": 2822, "PixelSize": 4.63,
                      "IsCoolerCam": True})
            return p

        def get_controls(self):
            c = super().get_controls()
            c["AntiDewHeater"] = {"ControlType": 21}
            return c

        def set_control_value(self, c, v, auto=False):
            super().set_control_value(c, v, auto)
            if c in (16, 17):
                self.reglages[c] = v
            if c == 21:
                self.anti_buee = v

        def get_control_value(self, c):
            if c == m.ASI_TEMPERATURE:
                return (self.reglages[16] * 10 if self.reglages[17] else 215, False)
            if c == 15:
                return (45 if self.reglages[17] else 0, False)
            if c in (16, 17):
                return (self.reglages[c], False)
            return super().get_control_value(c)
    m.Camera = CameraPro
    return m


class Horloge:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TestRefroidissement(unittest.TestCase):
    def setUp(self):
        sys.modules["zwoasi"] = faux_zwoasi_refroidi()
        from graviton_planetaire.camera import CameraZWO
        self.cam = CameraZWO("ASICamera2.dll", couleur=True)

    def tearDown(self):
        sys.modules.pop("zwoasi", None)

    def test_paliers(self):
        cam = self.cam
        self.assertTrue(cam.refroidie)
        h = Horloge()
        r = RampeRefroidissement(cam, pas_c=2.0, intervalle_s=60.0, horloge=h)
        cam.regler_refroidissement(True, anti_buee=True)
        self.assertEqual(cam._cam.anti_buee, 1)
        r.refroidir(-4.0)                                  # départ à 21,5 °C
        consignes = [cam.refroidissement()["consigne"]]
        for _ in range(20):
            h.t += 60.0
            r.tic()
            consignes.append(cam.refroidissement()["consigne"])
        self.assertEqual(r.mode, "stable")
        self.assertEqual(consignes[-1], -4)
        pas = np.diff([c for c in consignes])
        self.assertTrue(all(-2.01 <= p <= 0 for p in pas))  # jamais plus de 2 °C d'un coup
        self.assertIn("à la consigne", r.texte())
        r.rechauffer(ambiante_c=10.0)
        for _ in range(20):
            h.t += 60.0
            r.tic()
        self.assertEqual(r.mode, "arret")
        self.assertFalse(cam.refroidissement()["actif"])

    def test_consigne_dans_le_fits(self):
        import tempfile
        from graviton_planetaire.capture import lire_fits
        from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur
        cam = self.cam
        cam.regler_refroidissement(True, -10)
        with tempfile.TemporaryDirectory() as d:
            res = Sequenceur(cam, None, None, dossier_sortie=d).executer(
                [EtapeSequence(nom="M42", mode="fits", nb_poses=1, exposition_ms=1000, autofocus_debut=False,
                               empiler_apres=False)])
            hdr = lire_fits(res.fichiers[0])[1]
        self.assertEqual(hdr["SET-TEMP"], -10.0)
        self.assertEqual(hdr["CCD-TEMP"], -10.0)


class TestDarkTemperature(unittest.TestCase):
    def test_dark_d_une_autre_temperature(self):
        dark = np.full((4, 4), 100.0, np.float32)
        cal = Calibration(dark, None, {"EXPTIME": 60.0, "CCD-TEMP": -10.0})
        brute = np.full((4, 4), 1000, np.uint16)
        self.assertEqual(int(cal.appliquer(brute, {"EXPTIME": 60.0, "CCD-TEMP": -9.0})[0, 0]), 900)
        self.assertEqual(int(cal.appliquer(brute, {"EXPTIME": 60.0, "CCD-TEMP": 5.0})[0, 0]), 1000)
        self.assertTrue(cal.avertissements)


class TestProfilsEtFiltres(unittest.TestCase):
    def test_294_et_filtres(self):
        from graviton_planetaire.roue_filtres import charger_profils_filtres
        from graviton_planetaire.station_ui import profil_depuis_camera
        sys.modules["zwoasi"] = faux_zwoasi_refroidi()
        try:
            from graviton_planetaire.camera import CameraZWO
            newton = profil_depuis_camera(CameraZWO("ASICamera2.dll"), 1000, 200, "ciel_profond")
        finally:
            sys.modules.pop("zwoasi", None)
        self.assertEqual((newton.pixel_um, newton.largeur_px, newton.hauteur_px), (4.63, 4144, 2822))
        self.assertAlmostEqual(newton.echelle_arcsec_px, 0.955, places=2)
        self.assertIn("ASI294MC Pro", newton.nom)
        filtres = charger_profils_filtres(chemin=None)
        self.assertIn("L-Quad", filtres)
        self.assertIn("CLS-CCD", filtres)


if __name__ == "__main__":
    unittest.main()
