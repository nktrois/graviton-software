"""Retournement au méridien : choix du côté, calibration inversée, séquence qui continue après le méridien."""

import datetime
import tempfile
import unittest

import numpy as np

from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
from graviton_planetaire.capture import lire_fits
from graviton_planetaire.catalogue_ciel import temps_sideral_local_deg
from graviton_planetaire.ephemerides import coordonnees_cible
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import Autoguideur, MontureLX200, MontureSimulee
from graviton_planetaire.nettete import centroide_planete, zone_planete
from graviton_planetaire.retournement import Retournement, angle_horaire_deg, doit_retourner
from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur

LON = 2.0


class Horloge:
    """Heure UTC choisie pour que la cible soit à `ah_deg` du méridien, avançable à la main."""

    def __init__(self, ra_deg, ah_deg):
        t = datetime.datetime(2026, 4, 15, 0, 0, tzinfo=datetime.timezone.utc)
        ecart = ((ra_deg + ah_deg - temps_sideral_local_deg(LON, t) + 180.0) % 360.0) - 180.0
        self.t = t + datetime.timedelta(seconds=ecart / 360.98564736629 * 86400.0)

    def __call__(self):
        return self.t

    def avancer(self, minutes):
        self.t += datetime.timedelta(minutes=minutes)


class TestRetournement(unittest.TestCase):
    def test_angle_horaire_et_decision(self):
        h = Horloge(200.0, -3.0)
        self.assertAlmostEqual(angle_horaire_deg(200.0, LON, h()), -3.0, places=2)
        self.assertFalse(doit_retourner(200.0, LON, "ouest", 5.0, h()))
        h.avancer(30)     # 7,5° à l'ouest
        self.assertTrue(doit_retourner(200.0, LON, "ouest", 5.0, h()))
        self.assertFalse(doit_retourner(200.0, LON, "est", 5.0, h()))
        self.assertFalse(doit_retourner(200.0, LON, None, 5.0, h()))

    def test_monture_simulee_garde_son_cote_jusqua_la_limite(self):
        ra, dec = 200.0, 40.0
        h = Horloge(ra, -10.0)
        m = MontureSimulee(ra, dec, longitude_deg=LON, limite_meridien_deg=2.0, horloge=h)
        m.aller_a(ra, dec)
        self.assertEqual(m.cote_pilier(), "ouest")
        h.avancer(4 * 11)      # 1° à l'ouest : sous la limite, pas de retournement
        m.aller_a(ra, dec)
        self.assertEqual(m.cote_pilier(), "ouest")
        h.avancer(4 * 3)       # 4° à l'ouest
        m.aller_a(ra, dec)
        self.assertEqual(m.cote_pilier(), "est")
        self.assertIsNone(MontureSimulee(ra, dec).cote_pilier())

    def test_retournement_inverse_la_calibration(self):
        ra, dec = 200.0, 40.0
        h = Horloge(ra, -2.0)
        m = MontureSimulee(ra, dec, vitesse_slew_deg_s=500.0, longitude_deg=LON, horloge=h)
        g = Autoguideur()
        g.definir_calibration_manuelle(30.0, 0.8)
        avant = g.matrice_inv.copy()
        centres = []
        r = Retournement(m, ra, dec, LON, guideur=g, centrer=lambda: centres.append(1), horloge=h)
        self.assertTrue(r.disponible)
        self.assertIsNone(r.appeler())
        h.avancer(40)
        self.assertIs(r.appeler(), True)
        self.assertEqual(m.cote_pilier(), "est")
        np.testing.assert_allclose(g.matrice_inv, -avant)
        self.assertEqual(centres, [1])
        h.avancer(40)
        self.assertIsNone(r.appeler())
        self.assertEqual(r.nb, 1)

    def test_monture_sans_cote_ne_retourne_rien(self):
        m = MontureSimulee(200.0, 40.0)
        r = Retournement(m, 200.0, 40.0, LON, horloge=Horloge(200.0, 30.0))
        self.assertFalse(r.disponible)
        self.assertIsNone(r.appeler())

    def test_retournement_refuse(self):
        ra, dec = 200.0, 40.0
        h = Horloge(ra, 10.0)
        m = MontureSimulee(ra, dec, vitesse_slew_deg_s=500.0, longitude_deg=LON, limite_meridien_deg=20.0,
                           horloge=h)
        r = Retournement(m, ra, dec, LON, horloge=h)
        self.assertIsInstance(r.appeler(), str)

    def test_lx200_gm(self):
        m = MontureLX200.__new__(MontureLX200)
        m._gm_connu = None
        reponses = iter(["W", "E"])
        m._cmd = lambda texte, attente="": next(reponses)
        self.assertEqual(m.cote_pilier(), "ouest")
        self.assertEqual(m.cote_pilier(), "est")

        def muet(texte, attente=""):
            raise IOError("pas de réponse")
        m2 = MontureLX200.__new__(MontureLX200)
        m2._gm_connu = None
        m2._cmd = muet
        self.assertIsNone(m2.cote_pilier())
        m2._cmd = lambda texte, attente="": "W"
        self.assertIsNone(m2.cote_pilier())      # pas redemandé

    def test_lx200_heure_et_site(self):
        m = MontureLX200.__new__(MontureLX200)
        envoyes = []

        def cmd(texte, attente=""):
            envoyes.append(texte)
            return "1"
        m._cmd = cmd
        t = datetime.datetime(2026, 11, 28, 21, 5, 9, tzinfo=datetime.timezone.utc)
        self.assertEqual(m.definir_site_heure(48.85, 2.35, t), 5)
        # Longitude LX200 positive vers l'ouest : 2,35° E -> 357° 39'
        self.assertEqual(envoyes, ["SG+00", "SC11/28/26", "SL21:05:09", "Sg357*39", "St+48*51"])
        envoyes.clear()
        m.definir_site_heure(-33.9, -70.65, t)
        self.assertEqual(envoyes[3:], ["Sg070*39", "St-33*54"])

    def test_guidage_juste_apres_retournement(self):
        """Calibration mesurée côté ouest, retournement, puis nouvelle calibration côté est :
        elle doit être l'opposée de la première, et la correction ramener la planète."""
        ra, dec = coordonnees_cible("Jupiter")
        h = Horloge(ra, -2.0)
        m = MontureSimulee(ra, dec, vitesse_slew_deg_s=500.0, amplitude_ep_arcsec=0.0, longitude_deg=LON,
                           horloge=h)
        f = FocuserSimule(21350, vitesse=40000)
        cam = CameraSimulee(f, monture=m, cible="Jupiter", cible_ra_deg=ra, cible_dec_deg=dec,
                            echelle_arcsec_px=0.4, angle_cam_deg=25.0)
        cam.seeing = 0.2

        def xy():
            im = cam.image()
            return centroide_planete(im, zone_planete(im))

        g = Autoguideur()
        g.calibrer(m, xy, duree_impulsion_ms=800)
        ouest = g.matrice_inv.copy()
        h.avancer(40)
        r = Retournement(m, ra, dec, LON, guideur=g, horloge=h)
        r.cote = "ouest"
        self.assertIs(r.appeler(), True)
        g2 = Autoguideur()
        g2.calibrer(m, xy, duree_impulsion_ms=800)
        np.testing.assert_allclose(g.matrice_inv, g2.matrice_inv, atol=0.25 * np.abs(ouest).max())
        np.testing.assert_allclose(g.matrice_inv, -ouest, atol=0.25 * np.abs(ouest).max())


class TestSequenceRetournement(unittest.TestCase):
    def test_nuit_qui_passe_le_meridien(self):
        cible = "M51"
        ra, dec = coordonnees_cible(cible)
        h = Horloge(ra, -1.5)
        m = MontureSimulee(ra, dec, vitesse_slew_deg_s=500.0, longitude_deg=LON, horloge=h)
        m.aller_a(ra, dec)
        m.attendre()
        f = FocuserSimule(21350, vitesse=40000)
        cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
        cam = CameraSimulee(f, monture=m, cible=cible, catalogue_etoiles=cat, cible_ra_deg=ra, cible_dec_deg=dec)
        g = Autoguideur()
        g.definir_calibration_manuelle(0.0, cam.echelle_arcsec_px)
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(cam, f, m, guideur=g, dossier_sortie=d)
            seq.af_etoiles = True
            seq.retournement = Retournement(m, ra, dec, LON, guideur=g, horloge=h).appeler
            seq.apres_pose = lambda chemin, im, k, n: h.avancer(10)
            et = EtapeSequence(nom=cible, mode="fits", nb_poses=4, exposition_ms=2000, autofocus_debut=False,
                               empiler_apres=True)
            res = seq.executer([et], reglage_af=dict(amplitude=600, pas=100))
            self.assertEqual(res.retournements, 1)
            self.assertEqual(len(res.fichiers), 4)
            cotes = [lire_fits(p)[1]["PIERSIDE"] for p in res.fichiers]
            self.assertEqual(cotes, ["WEST", "WEST", "EAST", "EAST"])
            self.assertEqual(len(res.stacks), 1)
            self.assertLess(abs(f.position() - cam.meilleur), 150)


if __name__ == "__main__":
    unittest.main()
