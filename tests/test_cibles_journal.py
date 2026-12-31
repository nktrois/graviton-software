"""Catalogue du ciel profond (précession, visibilité), autofocus sur étoiles et journal de nuit."""

import csv
import os
import tempfile
import unittest
from datetime import datetime, timezone

from graviton_planetaire.autofocus import autofocus_etoiles
from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
from graviton_planetaire.catalogue_ciel import (adapte_au_champ, cibles_ce_soir, hauteur_azimut, lire_coordonnees,
                                                precesser, trouver_objet)
from graviton_planetaire.ciel_profond import CentreChamp, hfr_etoiles
from graviton_planetaire.ephemerides import coordonnees_cible, toutes_cibles
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.journal_nuit import JournalNuit
from graviton_planetaire.monture import MontureSimulee


class TestCatalogue(unittest.TestCase):
    def test_precession_meeus(self):
        # Meeus, Astronomical Algorithms, ex. 21.b : thêta Persée (position J2000 déjà corrigée du
        # mouvement propre) amenée au 13,19 novembre 2028.
        ra, dec = precesser(41.054063, 49.227750, datetime(2028, 11, 13, 4, 33, tzinfo=timezone.utc))
        self.assertAlmostEqual(ra, 41.547214, delta=0.0005)
        self.assertAlmostEqual(dec, 49.348483, delta=0.0005)

    def test_noms_et_coordonnees(self):
        for texte in ("M31", "m 31", "Messier 31", "M31 · Galaxie d'Andromède", "andromède"):
            self.assertEqual(trouver_objet(texte).ident, "M31")
        self.assertEqual(trouver_objet("NGC891").ident, "NGC 891")
        self.assertIsNone(trouver_objet("Jupiter"))
        ra, dec = lire_coordonnees("05h35m17 -05°23'28")
        self.assertAlmostEqual(ra, 5.588, places=3)
        self.assertAlmostEqual(dec, -5.391, places=3)
        self.assertIsNone(lire_coordonnees("pas des coordonnées"))

    def test_goto_possible_sur_toutes_les_cibles(self):
        t = datetime(2026, 11, 28, 21, tzinfo=timezone.utc)
        for nom in toutes_cibles():
            ra, dec = coordonnees_cible(nom, t)
            self.assertTrue(0 <= ra < 360 and -90 <= dec <= 90, nom)

    def test_visibilite(self):
        # Polaris reste à la hauteur de la latitude, à mieux d'un degré.
        ra, dec = coordonnees_cible("Polaris")
        h, _ = hauteur_azimut(ra, dec, 45.0, 2.0)
        self.assertAlmostEqual(h, 45.0, delta=1.0)
        lignes = cibles_ce_soir(45.0, 2.0, moment=datetime(2026, 11, 28, 21, tzinfo=timezone.utc))
        self.assertEqual(lignes[0]["hauteur"], max(l["hauteur"] for l in lignes))
        m57 = trouver_objet("M57")
        self.assertEqual(adapte_au_champ(m57, (0.18, 0.10)), "bien cadré")
        self.assertEqual(adapte_au_champ(trouver_objet("M31"), (0.18, 0.10)), "mosaïque")


class TestAutofocusEtoiles(unittest.TestCase):
    def test_trouve_le_foyer(self):
        ra, dec = coordonnees_cible("M51")
        m = MontureSimulee(ra, dec)
        f = FocuserSimule(20000, vitesse=40000)
        cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
        cam = CameraSimulee(f, monture=m, cible="M51", catalogue_etoiles=cat, cible_ra_deg=ra, cible_dec_deg=dec)
        cam.regler(exposition_ms=2000)
        r = autofocus_etoiles(f, cam, amplitude=1500, pas=150)
        self.assertFalse(r.plat)
        self.assertLess(abs(r.meilleur - 21350), 120)
        hfr_net, n = hfr_etoiles(cam.image())
        self.assertGreaterEqual(n, 5)
        # En ciel profond, le centre suivi vient des étoiles même si un objet ressemble à un disque.
        self.assertIsNotNone(CentreChamp(etoiles_seulement=True)(cam.image()))


class TestJournal(unittest.TestCase):
    def test_fichiers_ecrits_en_direct(self):
        with tempfile.TemporaryDirectory() as d:
            j = JournalNuit(d, infos={"cible": "M51"})
            try:
                j.image("M51", "ciel_profond", 2000, 120, 21350, 4.1, etoiles=12, fwhm_px=3.0, echelle=0.33,
                        hfr_px=1.8, allongement=1.05)
                j.guidage("étoiles", 0.4, -0.2, 0.1, -0.05, impulsion=(0.08, 0.0))
                j.debut_autofocus("HFR étoiles")
                j.point_autofocus(21300, -2.1)
                j.fin_autofocus(21350)
                j.evenement("goto", "M51")
                # lisible avant la fermeture : chaque ligne est déjà sur le disque
                with open(os.path.join(j.dossier, "guidage.csv"), encoding="utf-8") as f:
                    self.assertEqual(len(list(csv.reader(f))), 2)
            finally:
                j.fermer()             # même si une ligne échoue : Windows refuse d'effacer un fichier ouvert
            with open(os.path.join(j.dossier, "images.csv"), encoding="utf-8") as f:
                ligne = list(csv.DictReader(f))[0]
            self.assertAlmostEqual(float(ligne["fwhm_arcsec"]), 0.99, places=2)
            with open(os.path.join(j.dossier, "autofocus.csv"), encoding="utf-8") as f:
                self.assertEqual(len(list(csv.reader(f))), 3)
            self.assertTrue(os.path.isfile(os.path.join(j.dossier, "session.json")))


if __name__ == "__main__":
    unittest.main()
