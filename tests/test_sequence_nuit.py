"""Séquence de ciel profond : arrêt automatique, autofocus quand le HFR grossit, en-têtes FITS relus."""

import os
import tempfile
import unittest

import numpy as np

from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
from graviton_planetaire.capture import ecrire_fits, lire_fits
from graviton_planetaire.catalogue_ciel import verifier_pointage
from graviton_planetaire.ephemerides import coordonnees_cible
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import Autoguideur, MontureSimulee
from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur


def station(cible="M51"):
    ra, dec = coordonnees_cible(cible)
    m = MontureSimulee(ra, dec)
    f = FocuserSimule(21350, vitesse=40000)
    cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
    cam = CameraSimulee(f, monture=m, cible=cible, catalogue_etoiles=cat, cible_ra_deg=ra, cible_dec_deg=dec)
    return cam, f, m


class CameraCapricieuse:
    """Caméra simulée dont certaines poses échouent, comme un câble USB qui décroche."""

    def __init__(self, cam, echecs):
        self.cam, self.echecs = cam, set(echecs)
        self.appels, self.reconnexions = 0, 0

    def __getattr__(self, nom):
        return getattr(self.cam, nom)

    def pose_longue(self, exposition_ms, stop=None):
        self.appels += 1
        if self.appels in self.echecs or "toujours" in self.echecs and self.appels > 2:
            raise TimeoutError("la caméra n'a pas rendu la pose")
        return self.cam.pose_longue(exposition_ms, stop)

    def reconnecter(self):
        self.reconnexions += 1


class TestSequenceNuit(unittest.TestCase):
    def test_reprise_apres_erreur_camera(self):
        cam, f, m = station()
        capr = CameraCapricieuse(cam, {2})
        incidents = []
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(capr, f, m, dossier_sortie=d)
            seq.attente_reprise_s = 0.01
            seq.incident = incidents.append
            et = EtapeSequence(nom="M51", mode="fits", nb_poses=4, exposition_ms=2000, autofocus_debut=False,
                               empiler_apres=False)
            res = seq.executer([et])
            self.assertEqual(len(res.fichiers), 4)
            self.assertEqual(res.arret, "")
            self.assertEqual(capr.reconnexions, 1)
            self.assertEqual(len(incidents), 1)

    def test_erreur_serie_monture_ne_coupe_pas_la_nuit(self):
        cam, f, m = station()
        guideur = Autoguideur()
        guideur.definir_calibration_manuelle(0.0, cam.echelle_arcsec_px)
        compte = {"n": 0}
        vraie = m.impulsion_guidage

        def capricieuse(direction, duree_ms):
            compte["n"] += 1
            if compte["n"] % 2:
                raise IOError("pas de réponse à Mg")
            vraie(direction, duree_ms)
        m.impulsion_guidage = capricieuse
        incidents = []
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(cam, f, m, guideur=guideur, dossier_sortie=d)
            seq.af_etoiles = True
            seq.incident = incidents.append
            et = EtapeSequence(nom="M51", mode="fits", nb_poses=5, exposition_ms=2000, autofocus_debut=False,
                               dither_toutes=1, empiler_apres=False)
            res = seq.executer([et])
            self.assertEqual(len(res.fichiers), 5)
            self.assertTrue(any(i.startswith("monture") for i in incidents))

    def test_panne_camera_arrete_proprement(self):
        cam, f, m = station()
        capr = CameraCapricieuse(cam, {"toujours"})
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(capr, f, m, dossier_sortie=d)
            seq.attente_reprise_s = 0.01
            et = EtapeSequence(nom="M51", mode="fits", nb_poses=6, exposition_ms=2000, autofocus_debut=False,
                               empiler_apres=True)
            res = seq.executer([et, et])
            self.assertEqual(len(res.fichiers), 2)
            self.assertTrue(res.arret.startswith("caméra en panne"))
            self.assertEqual(capr.reconnexions, 3)
            self.assertEqual(len(res.stacks), 1)      # les poses déjà faites sont empilées

    def test_arret_automatique(self):
        cam, f, m = station()
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(cam, f, m, dossier_sortie=d)
            compte = {"n": 0}

            def arret():
                compte["n"] += 1
                return "aube" if compte["n"] > 2 else None
            seq.condition_arret = arret
            et = EtapeSequence(nom="M51", mode="fits", nb_poses=10, exposition_ms=2000, autofocus_debut=False,
                               empiler_apres=False)
            res = seq.executer([et, et])
            self.assertEqual(len(res.fichiers), 2)
            self.assertEqual(res.arret, "aube")

    def test_autofocus_quand_le_foyer_derive(self):
        cam, f, m = station()
        guideur = Autoguideur()
        guideur.definir_calibration_manuelle(0.0, cam.echelle_arcsec_px)
        with tempfile.TemporaryDirectory() as d:
            seq = Sequenceur(cam, f, m, guideur=guideur, dossier_sortie=d)
            seq.af_etoiles = True

            def derive(chemin, im, k, n):
                if k == 2:
                    cam.meilleur += 220      # la température baisse, le foyer bouge
            seq.apres_pose = derive
            et = EtapeSequence(nom="M51", mode="fits", nb_poses=6, exposition_ms=2000, autofocus_debut=False,
                               refocus_si_hfr_pct=15, empiler_apres=False)
            res = seq.executer([et], reglage_af=dict(amplitude=800, pas=100))
            self.assertGreaterEqual(res.autofocus, 1)
            self.assertLess(abs(f.position() - cam.meilleur), 120)
            img, hdr = lire_fits(res.fichiers[0])
            self.assertIn("HFR", hdr)
            self.assertGreater(int(hdr["STARS"]), 3)

    def test_entete_texte_avec_barre(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.fits")
            ecrire_fits(p, np.zeros((4, 8), np.uint16),
                        {"TELESCOP": "Mak 150/1800 · ciel profond", "FILTER": "UV/IR-Cut", "HFR": np.float32(2.5)})
            hdr = lire_fits(p)[1]
            self.assertEqual(hdr["TELESCOP"], "Mak 150/1800 - ciel profond")
            self.assertEqual(hdr["FILTER"], "UV/IR-Cut")
            self.assertAlmostEqual(hdr["HFR"], 2.5)

    def test_securite_soleil(self):
        from datetime import datetime, timezone
        t = datetime(2026, 6, 21, 12, 0, tzinfo=timezone.utc)
        ra_s, dec_s = coordonnees_cible("Soleil", t)
        self.assertEqual(verifier_pointage(ra_s + 3.0, dec_s, 45.0, 2.0, t)[0], "refus")
        self.assertEqual(verifier_pointage(ra_s + 15.0, dec_s, 45.0, 2.0, t)[0], "confirmer")
        # cible sous l'horizon : la Polaire vue depuis l'hémisphère sud
        ra_p, dec_p = coordonnees_cible("Polaris", t)
        self.assertEqual(verifier_pointage(ra_p, dec_p, -30.0, 2.0, t)[0], "refus")


if __name__ == "__main__":
    unittest.main()
