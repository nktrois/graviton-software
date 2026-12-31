import math
import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from graviton_planetaire.astrometrie import (
    centrer_cible,
    detecter_etoiles,
    recentrer_planete_direct,
    rechercher_et_centrer_spirale,
    resoudre_champ_local,
)
from graviton_planetaire.autofocus import autofocus_complet
from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local, planete_modele
from graviton_planetaire.capture import EnregistreurSER, ecrire_fits, lire_fits, lire_ser
from graviton_planetaire.ephemerides import coordonnees_cible, separation_deg
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import Autoguideur, MontureSimulee
from graviton_planetaire.mosaique import executer_mosaique
from graviton_planetaire.nettete import centroide_planete, nettete, zone_planete
from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur, conseiller_reglages, tester_apercu_etape
from graviton_planetaire.recalage import _decalage_subpixel
from graviton_planetaire.stacking import empiler_planetaire, empiler_poses_longues
from graviton_planetaire.traitement import (
    aligner_rvb,
    deconvoluer_richardson_lucy,
    ondelettes,
)


def ecart_rouge_bleu(img):
    """Écart entre le rouge et le bleu sur le disque, en pixels."""
    x, y, w, h = zone_planete(img, marge=16)
    patch = img[y:y + h, x:x + w]
    return math.hypot(*_decalage_subpixel(patch[..., 2], patch[..., 0]))


class TestEphemeridesEtMonture(unittest.TestCase):
    def test_ephemerides_valides(self):
        for nom in ("Jupiter", "Saturne", "Mars", "Lune", "Uranus", "Neptune", "Véga"):
            ra, dec = coordonnees_cible(nom)
            self.assertTrue(0.0 <= ra < 360.0)
            self.assertTrue(-90.0 <= dec <= 90.0)

    def test_calibration_et_guidage_boucle_fermee(self):
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, vitesse_slew_deg_s=20.0,
                           amplitude_ep_arcsec=0.0, derive_ra_arcsec_s=0.0)
        f = FocuserSimule(21350, vitesse=1e7, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.05, graine=1,
                            monture=m, cible_ra_deg=83.8, cible_dec_deg=-5.4,
                            echelle_arcsec_px=0.5, angle_cam_deg=25.0)
        guideur = Autoguideur(gain_p=0.9, zone_morte_px=0.2)

        def det():
            im = cam.image()
            return centroide_planete(im)

        cal = guideur.calibrer(m, det, duree_impulsion_ms=400, attente_s=0.45)
        self.assertAlmostEqual(cal["arcsec_par_px"], 0.5, delta=0.12)

        # Décale la monture de +8 arcsec RA et -6 arcsec DEC (~16 et 12 px)
        m.synchroniser(83.8 + 8.0 / 3600.0, -5.4 - 6.0 / 3600.0)
        for _ in range(5):
            cx, cy = det()
            dx, dy = cx - cam.largeur / 2.0, cy - cam.hauteur / 2.0
            guideur.corriger(m, dx, dy)
            import time
            time.sleep(0.35)
        cx, cy = det()
        self.assertLess(math.hypot(cx - cam.largeur / 2.0, cy - cam.hauteur / 2.0), 3.0)


class TestAstrometrie(unittest.TestCase):
    def test_resolution_et_centrage(self):
        ra0, dec0 = 83.8, -5.4
        cat = generer_catalogue_local(ra0, dec0, rayon_deg=1.5, nb_etoiles=220, graine=12)
        # Simule un télescope pointé 0.08° à côté et tourné de 37°, sans planète pour lire le champ stellaire
        m = MontureSimulee(ra_deg=ra0 + 0.08, dec_deg=dec0 - 0.06, vitesse_slew_deg_s=20.0,
                           amplitude_ep_arcsec=0.0)
        f = FocuserSimule(21350, vitesse=1e7, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.15, graine=2,
                            monture=m, cible_ra_deg=ra0, cible_dec_deg=dec0,
                            echelle_arcsec_px=3.0, angle_cam_deg=37.0,
                            catalogue_etoiles=cat)
        cam.regler(exposition_ms=120.0, gain=500)

        im = cam.image()
        etoiles = detecter_etoiles(im)
        self.assertGreaterEqual(len(etoiles), 5)

        res = resoudre_champ_local(im, cat, ra0 + 0.05, dec0 - 0.04, echelle_init_arcsec_px=3.0)
        self.assertTrue(res.reussi, res.erreur)
        self.assertLess(separation_deg(res.ra_deg, res.dec_deg, ra0 + 0.08, dec0 - 0.06), 0.015)

        # Le centrage itératif (avec modèle monture biaisé) corrige par Sync + GoTo
        m.synchroniser(ra0 + 0.02, dec0 - 0.02)
        centrer_cible(m, cam, ra0, dec0, catalogue_etoiles=cat,
                      echelle_init_arcsec_px=3.0, tolerance_arcmin=0.3, essais_max=3)
        cx, cy = centroide_planete(cam.image())
        self.assertLess(math.hypot(cx - cam.largeur / 2.0, cy - cam.hauteur / 2.0), 4.0)


class TestDispersion(unittest.TestCase):
    def test_mesure_du_decalage_rouge_bleu(self):
        f = FocuserSimule(21350, vitesse=1e7, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.4, couleur=True, dispersion_px=2.0, graine=3)
        self.assertGreater(ecart_rouge_bleu(cam.image()), 2.5)
        cam.dispersion_px = 0.0
        self.assertLess(ecart_rouge_bleu(cam.image()), 0.35)


class TestCaptureStackingTraitement(unittest.TestCase):
    def test_ser_et_fits_roundtrip(self):
        f = FocuserSimule(21350, vitesse=1e7, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.5, couleur=True, graine=4)
        with tempfile.TemporaryDirectory() as tmp:
            ser_path = os.path.join(tmp, "jupiter.ser")
            with EnregistreurSER(ser_path, cam.largeur, cam.hauteur, couleur=True,
                                 suivi_roi=True, roi_taille=(256, 256)) as ser:
                for _ in range(5):
                    ser.ajouter(cam.image())
            frames, infos = lire_ser(ser_path)
            self.assertEqual(infos["nb_frames"], 5)
            self.assertEqual(frames[0].shape, (256, 256, 3))

            fits_path = os.path.join(tmp, "pose.fits")
            im0 = cam.image()
            ecrire_fits(fits_path, im0, {"OBJECT": "Jupiter", "EXPTIME": 120.0})
            im_lue, hdr = lire_fits(fits_path)
            np.testing.assert_array_equal(im_lue, im0)
            self.assertEqual(hdr["OBJECT"], "Jupiter")
            self.assertAlmostEqual(float(hdr["EXPTIME"]), 120.0, delta=1e-4)

    def test_empilement_planetaire_et_ondelettes(self):
        f = FocuserSimule(21350, vitesse=1e7, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.9, couleur=True, dispersion_px=1.5, graine=7)
        frames = [cam.image()[110:370, 190:450] for _ in range(18)]
        st = empiler_planetaire(frames, garder=0.5, taille_ap=48, drizzle=1.5)
        self.assertEqual(st.image.shape, (390, 390, 3))
        self.assertGreater(st.nb_ap, 1)

        recal = aligner_rvb(st.image)
        apres = ecart_rouge_bleu(np.clip(recal, 0, 255).astype(np.uint8))
        # Selon les images gardées, il reste de 0 à 1,6 px sur les 5 de départ (simulation) : limite notée dans CHANGELOG.md.
        avant = ecart_rouge_bleu(np.clip(st.image, 0, 255).astype(np.uint8))
        self.assertLess(apres, avant / 3)

        net_avant = nettete(np.clip(recal, 0, 255).astype(np.uint8))
        net_onde = ondelettes(recal, gains=(1.8, 1.4, 1.2, 1.0, 1.0, 1.0))
        net_apres = nettete(np.clip(net_onde, 0, 255).astype(np.uint8))
        self.assertGreater(net_apres, net_avant)

    def test_empilement_sigma_clip_rejette_satellite(self):
        base = (planete_modele(200) * 180 + 10).astype(np.float32)
        frames = [base.copy() for _ in range(6)]
        # Ajoute une trace brillante (avion/satellite) sur une seule frame
        cv2.line(frames[2], (10, 10), (190, 190), 255.0, 3)
        pile = empiler_poses_longues(frames, kappa=2.2, iterations=3)
        self.assertLess(float(np.abs(pile[15, 15] - base[15, 15])), 2.0)


class TestSequenceur(unittest.TestCase):
    def test_sequence_video_puis_poses_longues(self):
        f = FocuserSimule(21350, vitesse=1e7, jeu=20)
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, vitesse_slew_deg_s=20.0, amplitude_ep_arcsec=0.0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.6, couleur=False, monture=m, graine=9)
        guideur = Autoguideur()
        guideur.definir_calibration_manuelle(0.0, 0.8)

        with tempfile.TemporaryDirectory() as tmp:
            seq = Sequenceur(cam, f, m, guideur, dossier_sortie=tmp)
            etapes = [
                EtapeSequence(nom="Jupiter", mode="ser", nb_poses=8,
                              exposition_ms=8.0, autofocus_debut=False, empiler_apres=True),
                EtapeSequence(nom="PoseLongue", mode="fits", nb_poses=4,
                              exposition_ms=20.0, autofocus_debut=True, refocus_toutes=2,
                              dither_toutes=2, empiler_apres=True),
            ]
            res = seq.executer(etapes, reglage_af=dict(amplitude=600, pas=150, images=4))
            self.assertFalse(res.annulee)
            self.assertEqual(len(res.stacks), 2)
            self.assertLess(abs(f.position_optique() - 21350), 90)

    def test_toutes_planetes_distinctes_en_simu(self):
        modeles = {
            nom: planete_modele(180, couleur=True, cible=nom)
            for nom in ("Jupiter", "Saturne", "Mars", "Lune", "Uranus", "Neptune", "Albiréo")
        }
        # Chaque planète a une géométrie / signature bien distincte
        self.assertGreater(float(np.mean(np.abs(modeles["Jupiter"] - modeles["Saturne"]))), 0.05)
        self.assertGreater(float(np.mean(np.abs(modeles["Mars"] - modeles["Uranus"]))), 0.05)
        # Changement de cible dynamique sur CameraSimulee
        cam = CameraSimulee(FocuserSimule(21350, jeu=0), couleur=True)
        cam.changer_cible("Saturne", 20.0, 5.0)
        self.assertEqual(cam.cible_nom, "Saturne")
        im = cam.image()
        self.assertEqual(im.shape, (480, 640, 3))

    def test_autoguideur_erreur_arcsec_axes(self):
        g = Autoguideur()
        g.definir_calibration_manuelle(0.0, 0.8)
        era, edec = g.erreur_arcsec(5.0, -2.5)
        self.assertAlmostEqual(era, 4.0, delta=0.1)     # une impulsion W décale l'astre vers +X capteur
        self.assertAlmostEqual(edec, -2.0, delta=0.1)

    def test_recentrer_planete_direct(self):
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, vitesse_slew_deg_s=20.0, amplitude_ep_arcsec=0.0)
        cam = CameraSimulee(FocuserSimule(21350, jeu=0), seeing=0.05, monture=m,
                            cible_ra_deg=83.8, cible_dec_deg=-5.4, echelle_arcsec_px=0.8)
        m.synchroniser(83.82, -5.385)   # décalé dans le capteur
        ok = recentrer_planete_direct(m, cam, 83.8, -5.4, angle_deg=0.0, echelle_arcsec_px=0.8)
        self.assertTrue(ok)
        self.assertLess(separation_deg(*m.position(), 83.8, -5.4) * 3600.0, 5.0)

    def test_recherche_spirale_et_sync_sans_demontage(self):
        # Planète totalement hors champ du capteur étroit (0.8"/px), retrouvée par spirale sans catalogue ni ASTAP
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, vitesse_slew_deg_s=20.0, amplitude_ep_arcsec=0.0)
        cam = CameraSimulee(FocuserSimule(21350, jeu=0), seeing=0.05, monture=m,
                            cible_ra_deg=83.8, cible_dec_deg=-5.4, echelle_arcsec_px=0.8)
        m.synchroniser(83.8 - 0.08, -5.4 + 0.06)   # complètement hors écran (~4,8' x 3,6')
        ok, cases = rechercher_et_centrer_spirale(m, cam, 83.8, -5.4, echelle_arcsec_px=0.8, anneaux_max=3)
        self.assertTrue(ok)
        self.assertLessEqual(cases, 12)
        self.assertLess(separation_deg(*m.position(), 83.8, -5.4) * 3600.0, 5.0)

    def test_mosaique_lunaire_2x2_automatique(self):
        ra, dec = coordonnees_cible("Lune")
        m = MontureSimulee(ra_deg=ra, dec_deg=dec, vitesse_slew_deg_s=20.0, amplitude_ep_arcsec=0.0)
        cam = CameraSimulee(FocuserSimule(21350, jeu=0), seeing=0.4, couleur=False,
                            monture=m, cible_ra_deg=ra, cible_dec_deg=dec,
                            echelle_arcsec_px=0.8, angle_cam_deg=12.0, cible="Lune")
        with tempfile.TemporaryDirectory() as tmp:
            res = executer_mosaique(
                cam, m, ra, dec, cols=2, lignes=2, chevauchement=0.30,
                frames_par_tuile=6, garder=0.6, echelle_arcsec_px=0.8, angle_cam_deg=12.0,
                stabilisation_s=0.01, dossier_sortie=tmp,
            )
            self.assertFalse(res.annulee)
            self.assertEqual(len(res.tuiles), 4)
            self.assertGreaterEqual(res.nb_paires_recalées, 2)
            # La mosaïque 2x2 avec 30 % de recouvrement est nettement plus grande qu'une seule tuile (640x480)
            self.assertGreater(res.image.shape[1], 950)
            self.assertGreater(res.image.shape[0], 720)
            self.assertGreater(nettete(np.clip(res.image, 0, 255).astype(np.uint8)), 1.0)

    def test_autofocus_maintient_suivi_centre(self):
        # Dérive forte pendant l'autofocus : le suivi intégré garde la planète au centre et converge au foyer
        f = FocuserSimule(20700, vitesse=1e7, jeu=40)
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, amplitude_ep_arcsec=0.0, derive_ra_arcsec_s=2.0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.5, monture=m, cible_ra_deg=83.8,
                            cible_dec_deg=-5.4, echelle_arcsec_px=0.8, graine=11)
        g = Autoguideur(gain_p=0.9)
        g.definir_calibration_manuelle(0.0, 0.8)
        ref = [None]

        def garder(im):
            c = centroide_planete(im)
            if c is None:
                return
            if ref[0] is None:
                ref[0] = c
            else:
                g.corriger(m, c[0] - ref[0][0], c[1] - ref[0][1])

        res = autofocus_complet(f, cam, amplitude=1000, pas=200, images=4, guider_fn=garder)
        self.assertLess(abs(res.meilleur - 21350), 90)
        c_fin = centroide_planete(cam.image())
        self.assertLess(math.hypot(c_fin[0] - ref[0][0], c_fin[1] - ref[0][1]), 5.0)

    def test_conseiller_reglages_et_apercu_etape(self):
        self.assertEqual(conseiller_reglages("Jupiter")["mode"], "ser")
        self.assertEqual(conseiller_reglages("Neptune")["mode"], "fits")

        f = FocuserSimule(21350, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.5, couleur=True, graine=4)
        et = EtapeSequence(nom="Test_Vis", mode="ser", exposition_ms=8.0, gain=280)
        img, diag = tester_apercu_etape(cam, et)
        self.assertEqual(diag["niveau"], "vert")
        self.assertGreater(diag["nettete"], 1.0)

    def test_deconvolution_rl_sans_ringing(self):
        ref = np.clip(planete_modele(220, couleur=True, cible="Jupiter") * 220.0, 0, 255).astype(np.float32)
        floue = cv2.GaussianBlur(ref, (7, 7), 1.4)
        net = deconvoluer_richardson_lucy(floue, sigma_psf=1.4, iterations=12, protection_limbe=True)
        self.assertEqual(net.shape, ref.shape)
        self.assertGreater(nettete(net), nettete(floue))
        # Vérifie le piqué récupéré sur l'intérieur du disque (ceintures) sans overshoot au bord
        lap_f = float(cv2.Laplacian(floue[65:155, 65:155], cv2.CV_32F).var())
        lap_n = float(cv2.Laplacian(net[65:155, 65:155], cv2.CV_32F).var())
        self.assertGreater(lap_n, lap_f * 1.08)
        self.assertLessEqual(float(net.max()), 255.0)
        self.assertLess(float(net[:15, :15].max()), 2.0)

if __name__ == "__main__":
    unittest.main()
