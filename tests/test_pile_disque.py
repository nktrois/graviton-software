"""Empilement ciel profond relu depuis le disque en deux passes, comparé à l'empilement en mémoire."""

import tempfile
import unittest

import numpy as np

from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
from graviton_planetaire.ephemerides import coordonnees_cible
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import MontureSimulee
from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur
from graviton_planetaire.stacking import charger_pose_fits, empiler_fits_disque, empiler_poses_longues


def nuit(d, budget_mo, nb=8):
    ra, dec = coordonnees_cible("M51")
    m = MontureSimulee(ra, dec, amplitude_ep_arcsec=0.0)
    f = FocuserSimule(21350, vitesse=40000)
    cat = generer_catalogue_local(ra, dec, rayon_deg=1.0, nb_etoiles=3000, graine=42)
    cam = CameraSimulee(f, monture=m, cible="M51", catalogue_etoiles=cat, cible_ra_deg=ra, cible_dec_deg=dec)
    seq = Sequenceur(cam, f, m, dossier_sortie=d)
    seq.budget_empilement_mo = budget_mo
    incidents = []
    seq.incident = incidents.append
    et = EtapeSequence(nom="M51", mode="fits", nb_poses=nb, exposition_ms=2000, autofocus_debut=False,
                       empiler_apres=True)
    return seq.executer([et]), incidents


class TestPileDisque(unittest.TestCase):
    def test_meme_resultat_qu_en_memoire(self):
        with tempfile.TemporaryDirectory() as d:
            res, _ = nuit(d, budget_mo=1e6)
            poses = [charger_pose_fits(c)[0] for c in res.fichiers]
            memoire = empiler_poses_longues(poses)
            disque = empiler_fits_disque(res.fichiers)
            self.assertEqual(disque.shape, memoire.shape)
            r = np.corrcoef(disque.ravel(), memoire.ravel())[0, 1]
            self.assertGreater(r, 0.995)
            self.assertLess(np.median(np.abs(disque - memoire)), 0.02 * float(np.percentile(memoire, 99)))

    def test_rejet_d_un_satellite(self):
        with tempfile.TemporaryDirectory() as d:
            res, _ = nuit(d, budget_mo=1e6)
            from graviton_planetaire.capture import ecrire_fits, lire_fits
            brut, hdr = lire_fits(res.fichiers[3])
            brut = brut.copy()
            brut[200:203, :] = 60000                     # traînée de satellite sur une pose
            ecrire_fits(res.fichiers[3], brut, hdr)
            pile = empiler_fits_disque(res.fichiers)
            fond = float(np.median(pile))
            self.assertLess(float(np.median(pile[200:203, 50:-50])), fond + 0.1 * (60000 / 257.0))

    def test_bascule_sur_le_disque_quand_la_memoire_manque(self):
        with tempfile.TemporaryDirectory() as d:
            res, incidents = nuit(d, budget_mo=3.0, nb=6)
            self.assertEqual(len(res.stacks), 1)
            self.assertTrue(any("disque" in i for i in incidents))


if __name__ == "__main__":
    unittest.main()
