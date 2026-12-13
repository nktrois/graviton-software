import math
import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from graviton_planetaire.adc import mesurer_dispersion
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
from graviton_planetaire.nettete import centroide_planete, nettete
from graviton_planetaire.roue_filtres import (
    GestFiltres,
    ProfilFiltre,
    RoueFiltresSimulee,
    charger_profils_filtres,
    sauver_profils_filtres,
)
from graviton_planetaire.sequenceur import EtapeSequence, Sequenceur, conseiller_reglages, tester_apercu_etape
from graviton_planetaire.stacking import empiler_planetaire, empiler_poses_longues
from graviton_planetaire.traitement import (
    aligner_rvb,
    carte_indice_methane,
    deconvoluer_richardson_lucy,
    deroter_planete,
    fusionner_multibandes,
    ondelettes,
    super_resoudre_guide,
    tomographie_3d_nuageuse,
)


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


class TestADC(unittest.TestCase):
    def test_detection_dispersion(self):
        f = FocuserSimule(21350, vitesse=1e7, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.4, couleur=True, dispersion_adc=2.0, graine=3)
        m_haut = mesurer_dispersion(cam.image())
        self.assertGreater(m_haut.dispersion_px, 2.5)
        self.assertEqual(m_haut.qualite, "Élevée")

        cam.dispersion_adc = 0.0
        m_ok = mesurer_dispersion(cam.image())
        self.assertLess(m_ok.dispersion_px, 0.35)
        self.assertEqual(m_ok.qualite, "Optimal")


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
        cam = CameraSimulee(f, meilleur=21350, seeing=0.9, couleur=True, dispersion_adc=1.5, graine=7)
        frames = [cam.image()[110:370, 190:450] for _ in range(18)]
        st = empiler_planetaire(frames, garder=0.5, taille_ap=48, drizzle=1.5)
        self.assertEqual(st.image.shape, (390, 390, 3))
        self.assertGreater(st.nb_ap, 1)

        recal = aligner_rvb(st.image)
        disp = mesurer_dispersion(np.clip(recal, 0, 255).astype(np.uint8))
        self.assertLess(disp.dispersion_px, 0.45)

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


class TestSequenceurEtFiltres(unittest.TestCase):
    def test_sequence_multi_filtres_et_poses_longues(self):
        f = FocuserSimule(21350, vitesse=1e7, jeu=20)
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, vitesse_slew_deg_s=20.0, amplitude_ep_arcsec=0.0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.6, couleur=False, monture=m, graine=9)
        roue = RoueFiltresSimulee(["L", "R"], camera=cam, offsets={"L": 0, "R": 120})
        gf = GestFiltres(roue, {
            "L": ProfilFiltre("L", offset_pas=0),
            "R": ProfilFiltre("R", offset_pas=120),
        })
        guideur = Autoguideur()
        guideur.definir_calibration_manuelle(0.0, 0.8)

        with tempfile.TemporaryDirectory() as tmp:
            seq = Sequenceur(cam, f, m, guideur, gf, dossier_sortie=tmp)
            etapes = [
                EtapeSequence(nom="Jupiter_L", filtre="L", mode="ser", nb_poses=8,
                              exposition_ms=8.0, autofocus_debut=False, empiler_apres=True),
                EtapeSequence(nom="LonguePose_R", filtre="R", mode="fits", nb_poses=4,
                              exposition_ms=20.0, autofocus_debut=True, refocus_toutes=2,
                              dither_toutes=2, empiler_apres=True),
            ]
            res = seq.executer(etapes, reglage_af=dict(amplitude=600, pas=150, images=4))
            self.assertFalse(res.annulee)
            self.assertEqual(len(res.stacks), 2)
            # Après étape R, l'autofocus a bien convergé vers meilleur + offset R (21350 + 120 = 21470)
            self.assertLess(abs(f.position_optique() - 21470), 90)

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

    def test_filtres_personnalises_et_ch4(self):
        with tempfile.TemporaryDirectory() as tmp:
            chemin = os.path.join(tmp, "filtres.json")
            roue = RoueFiltresSimulee()
            gf = GestFiltres(roue, charger_profils_filtres(chemin), chemin_sauvegarde=chemin)
            self.assertIn("CH4", gf.roue.filtres())
            gf.ajouter_filtre("UV_Venus", offset_pas=-140)
            self.assertIn("UV_Venus", gf.roue.filtres())
            relus = charger_profils_filtres(chemin)
            self.assertEqual(relus["UV_Venus"].offset_pas, -140)
            gf.supprimer_filtre("UV_Venus")
            self.assertNotIn("UV_Venus", gf.roue.filtres())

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

    def test_apprentissage_derive_predictive_1_camera(self):
        # Dérive polaire / planétaire constante sans EP : 1 seule caméra mesure la vitesse puis compense en aveugle
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, amplitude_ep_arcsec=0.0,
                           derive_ra_arcsec_s=1.2, derive_dec_arcsec_s=-0.6)
        cam = CameraSimulee(FocuserSimule(21350, jeu=0), seeing=0.02, monture=m,
                            cible_ra_deg=83.8, cible_dec_deg=-5.4, echelle_arcsec_px=0.8, angle_cam_deg=15.0)
        g = Autoguideur()
        g.definir_calibration_manuelle(15.0, 0.8)

        def det():
            return centroide_planete(cam.image())

        res = g.apprendre_derive(m, det, duree_s=1.8, intervalle_s=0.15)
        # Compensation dans le repère des impulsions (W = moteur dans le sens du suivi, AD visée qui baisse) :
        # une dérive de +1,2"/s en AD se compense par +1,2"/s vers l'ouest.
        self.assertAlmostEqual(res["v_ra_arcsec_s"], 1.2, delta=0.25)
        self.assertAlmostEqual(res["v_dec_arcsec_s"], 0.6, delta=0.25)

        # Pose aveugle de 1.5 s sans aucune impulsion de guidage : la planète reste immobile !
        c0 = det()
        time.sleep(1.5)
        c1 = det()
        self.assertLess(math.hypot(c1[0] - c0[0], c1[1] - c0[1]), 0.8)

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

    def test_loi_derive_harmonique_et_prediction(self):
        # Modèle complet linéaire + harmonique de vis sans fin EQ5 sur 12 s
        m = MontureSimulee(ra_deg=83.8, dec_deg=-5.4, amplitude_ep_arcsec=4.0,
                           periode_vis_s=28.0, derive_ra_arcsec_s=0.6, derive_dec_arcsec_s=-0.2)
        cam = CameraSimulee(FocuserSimule(21350, jeu=0), seeing=0.05, monture=m,
                            cible_ra_deg=83.8, cible_dec_deg=-5.4, echelle_arcsec_px=0.8)
        g = Autoguideur()
        g.definir_calibration_manuelle(0.0, 0.8)
        res = g.apprendre_derive(m, lambda: centroide_planete(cam.image()),
                                 duree_s=11.0, intervalle_s=0.2, periode_vis_s=28.0)
        self.assertIn("Harmonique", res["modele"])
        self.assertGreater(res["r2"], 0.85)
        cra, cdec = g.predire_compensation_a(time.monotonic() + 2.0)
        self.assertTrue(-5.0 < cra < 5.0 and -2.0 < cdec < 2.0)

    def test_fusion_multibandes_ch4_ir_rgb(self):
        rgb = np.clip(planete_modele(220, couleur=True, cible="Jupiter") * 200.0, 0, 255).astype(np.float32)
        ir_base = np.clip(planete_modele(220, couleur=False, cible="Jupiter") * 220.0, 0, 255).astype(np.float32)
        ch4_base = np.clip(planete_modele(220, couleur=False, cible="Jupiter") * 160.0, 0, 255).astype(np.float32)
        # Décale volontairement IR et CH4 de plusieurs pixels pour vérifier le recalage sub-pixel FFT
        ir_dec = cv2.warpAffine(ir_base, np.float32([[1, 0, 3.2], [0, 1, -1.8]]), (220, 220))
        ch4_dec = cv2.warpAffine(ch4_base, np.float32([[1, 0, -2.5], [0, 1, 2.0]]), (220, 220))

        for mode in ("ir_rgb", "ch4_rehausse", "ch4_ir_rgb"):
            out = fusionner_multibandes(rgb, ir_dec, ch4_dec, mode=mode)
            self.assertEqual(out.shape, (220, 220, 3))
            self.assertGreater(float(out.max()), 120.0)

    def test_conseiller_reglages_et_apercu_etape(self):
        reg_ch4 = conseiller_reglages("Jupiter", "CH4")
        self.assertGreaterEqual(reg_ch4["exposition_ms"], 300.0)
        self.assertGreaterEqual(reg_ch4["gain"], 400)

        f = FocuserSimule(21350, jeu=0)
        cam = CameraSimulee(f, meilleur=21350, seeing=0.5, couleur=True, graine=4)
        et = EtapeSequence(nom="Test_Vis", filtre="UV/IR-Cut", mode="ser", exposition_ms=8.0, gain=280)
        img, diag = tester_apercu_etape(cam, et, focuser=f)
        self.assertEqual(diag["niveau"], "vert")
        self.assertGreater(diag["nettete"], 1.0)

    def test_reseau_neurones_vis_non_sinusoidale(self):
        m = MontureSimulee(
            ra_deg=83.8, dec_deg=-5.4,
            amplitude_ep_arcsec=4.5,
            # Harmoniques 6 et 9 : au-delà des 4 harmoniques ajustées directement, c'est le réseau qui les apprend.
            harmoniques_ep=((2.0, 2.2, 0.3), (3.0, 1.3, -0.5), (6.0, 1.4, 0.2), (9.0, 1.0, -0.4)),
            periode_vis_s=14.0,
            derive_ra_arcsec_s=0.5, derive_dec_arcsec_s=-0.15,
        )
        cam = CameraSimulee(
            FocuserSimule(21350, jeu=0), seeing=0.05, monture=m,
            cible_ra_deg=83.8, cible_dec_deg=-5.4, echelle_arcsec_px=0.8,
        )
        g = Autoguideur()
        g.definir_calibration_manuelle(0.0, 0.8)
        res = g.apprendre_derive(
            m, lambda: centroide_planete(cam.image()),
            duree_s=15.0, intervalle_s=0.18, periode_vis_s=14.0, neuronal=True,
        )
        self.assertIn("Neuronal", res["modele"])
        self.assertGreater(res["r2"], 0.88)

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "pec.json")
            g.sauver_loi(p)
            g2 = Autoguideur()
            self.assertTrue(g2.charger_loi(p))
            c1 = g.predire_compensation_a(g.loi_suivi["t0"] + 14.0)
            c2 = g2.predire_compensation_a(g2.loi_suivi["t0"] + 14.0)
            self.assertAlmostEqual(c1[0], c2[0], delta=0.15)
            self.assertAlmostEqual(c1[1], c2[1], delta=0.15)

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

    def test_derotation_spherique_jupiter(self):
        jup = np.clip(planete_modele(220, couleur=True, cible="Jupiter") * 220.0, 0, 255).astype(np.float32)
        rot = deroter_planete(jup, dt_minutes=15.0, periode_rotation_h=9.925)
        retour = deroter_planete(rot, dt_minutes=-15.0, periode_rotation_h=9.925)
        coeur_orig = jup[75:145, 75:145]
        coeur_rot = rot[75:145, 75:145]
        coeur_retour = retour[75:145, 75:145]
        self.assertGreater(float(np.mean(np.abs(coeur_rot - coeur_orig))), 2.5)
        self.assertLess(float(np.mean(np.abs(coeur_retour - coeur_orig))), 8.0)
        self.assertLess(float(rot[:15, :15].max()), 1.0)

    def test_carte_indice_methane_minnaert(self):
        rgb = np.clip(planete_modele(220, couleur=True, cible="Jupiter") * 220.0, 0, 255).astype(np.float32)
        ir = np.clip(planete_modele(220, couleur=False, cible="Jupiter") * 210.0, 0, 255).astype(np.float32)
        yy, xx = np.mgrid[0:220, 0:220].astype(np.float32)
        tache_haute = 75.0 * np.exp(-((xx - 118.0) ** 2 + (yy - 115.0) ** 2) / (2.0 * 11.0 ** 2))
        ch4 = np.clip(ir * 0.65 + tache_haute, 0, 255).astype(np.float32)

        carte, stats = carte_indice_methane(ch4, ir, corriger_limbe=True)
        self.assertEqual(carte.shape, (220, 220, 3))
        self.assertTrue(0.0 <= stats["k_ir"] <= 1.4 and 0.0 <= stats["k_ch4"] <= 1.4)
        self.assertGreater(stats["ratio_p95"], stats["ratio_moyen"])

        fused = fusionner_multibandes(
            rgb, ir, ch4, mode="altitude_ch4",
            dt_ir_min=2.0, dt_ch4_min=4.5, periode_rot_h=9.925,
        )
        self.assertEqual(fused.shape, (220, 220, 3))
        self.assertGreater(float(fused.max()), 150.0)

    def test_alignement_saturne_anneaux_et_fusion_lab(self):
        sat_rgb = np.clip(planete_modele(220, couleur=True, cible="Saturne") * 220.0, 0, 255).astype(np.float32)
        sat_blur = cv2.GaussianBlur(sat_rgb, (5, 5), 1.1)
        sat_ir = np.clip(planete_modele(220, couleur=False, cible="Saturne") * 230.0, 0, 255).astype(np.float32)
        sat_ir_dec = cv2.warpAffine(sat_ir, np.float32([[1, 0, 3.0], [0, 1, -2.0]]), (220, 220))

        # Vérifie que deroter_planete détecte les anneaux (ratio > 1.32) et préserve la géométrie rigide
        anneaux_preserves = deroter_planete(sat_ir, dt_minutes=12.0, periode_rotation_h=10.66)
        self.assertLess(float(np.mean(np.abs(anneaux_preserves - sat_ir))), 0.05)

        # Fusion Lab haute fréquence IR685 -> nettete supérieure au RVB seul tout en préservant les couleurs
        fused = fusionner_multibandes(sat_blur, sat_ir_dec, None, mode="ir_rgb", poids_ir=0.75, dt_ir_min=8.0, periode_rot_h=10.66)
        self.assertEqual(fused.shape, (220, 220, 3))
        self.assertGreater(nettete(fused), nettete(sat_blur) * 1.10)

    def test_resynchroniser_phase_pec_et_derive_en_ligne(self):
        # Apprend sur une session, puis déphase volontairement et resynchronise en 6 s + recalage en ligne
        m = MontureSimulee(
            ra_deg=83.8, dec_deg=-5.4,
            amplitude_ep_arcsec=4.5,
            harmoniques_ep=((2.0, 2.0, 0.2),),
            periode_vis_s=12.0, derive_ra_arcsec_s=0.4, derive_dec_arcsec_s=-0.1,
        )
        cam = CameraSimulee(
            FocuserSimule(21350, jeu=0), seeing=0.05, monture=m,
            cible_ra_deg=83.8, cible_dec_deg=-5.4, echelle_arcsec_px=0.8,
        )
        g = Autoguideur()
        g.definir_calibration_manuelle(0.0, 0.8)
        g.apprendre_derive(m, lambda: centroide_planete(cam.image()),
                           duree_s=12.5, intervalle_s=0.18, periode_vis_s=12.0, neuronal=True)

        # Simule une nouvelle cible/nuit déphasée en re-calant rapidement la phase + pente
        m.synchroniser(140.0, 12.0)
        cam.changer_cible("Saturne", 140.0, 12.0)
        res = g.resynchroniser_phase(m, lambda: centroide_planete(cam.image()), duree_s=6.0, intervalle_s=0.18)
        self.assertLess(res["rms_res_arcsec"], 1.8)
        v_avant = g.loi_suivi["coeffs_ra"][1]
        g.actualiser_derive_en_ligne(1.0, -0.5, dt_s=2.0, alpha=0.2)
        self.assertNotAlmostEqual(g.loi_suivi["coeffs_ra"][1], v_avant, places=3)

    def test_apprentissage_pec_boucle_fermee_cible_centree(self):
        # Forte dérive (1,6"/s) + erreur périodique sur 13 s : en boucle ouverte Jupiter dériverait de >22",
        # mais maintien_centre=True doit la garder à <10 px du centre tout en reconstruisant la loi exacte !
        m = MontureSimulee(
            ra_deg=83.8, dec_deg=-5.4,
            amplitude_ep_arcsec=4.0,
            harmoniques_ep=((2.0, 1.8, 0.3),),
            periode_vis_s=12.0, derive_ra_arcsec_s=1.6, derive_dec_arcsec_s=-0.4,
        )
        cam = CameraSimulee(
            FocuserSimule(21350, jeu=0), seeing=0.05, monture=m,
            cible_ra_deg=83.8, cible_dec_deg=-5.4, echelle_arcsec_px=0.8,
        )
        g = Autoguideur()
        g.definir_calibration_manuelle(0.0, 0.8)
        res = g.apprendre_derive(
            m, lambda: centroide_planete(cam.image()),
            duree_s=13.0, intervalle_s=0.20, periode_vis_s=12.0,
            neuronal=True, maintenir_centre=True,
        )
        self.assertLess(res["max_excursion_px"], 10.0)
        self.assertGreater(res["r2"], 0.85)
        # Pente dans le repère des impulsions (W = AD visée qui baisse) : la dérive de +1,6"/s vaut -1,6.
        self.assertLess(abs(g.loi_suivi["coeffs_ra"][1] + 1.6), 0.35)

    def test_super_resolution_guidee_ameliore_psnr_ch4(self):
        rng = np.random.default_rng(12)
        ir_net = np.clip(planete_modele(220, couleur=False, cible="Jupiter") * 220.0, 0, 255).astype(np.float32)
        yy, xx = np.mgrid[0:220, 0:220].astype(np.float32)
        temp = 85.0 * np.exp(-((xx - 118.0) ** 2 + (yy - 115.0) ** 2) / (2.0 * 9.0 ** 2))
        # Contraste en partie inversé sur les bandes + tempête brillante + flou + fort bruit CH4
        ch4_ref = np.clip(0.55 * (220.0 - ir_net) * (ir_net > 15.0) + temp, 0, 255).astype(np.float32)
        ch4_bruit = np.clip(cv2.GaussianBlur(ch4_ref, (7, 7), 2.1) + rng.normal(0.0, 9.0, ch4_ref.shape), 0, 255).astype(np.float32)

        ch4_sr = super_resoudre_guide(ch4_bruit, ir_net, force=0.90)
        masque = ir_net > 20.0
        mse_in = float(np.mean((ch4_ref[masque] - ch4_bruit[masque]) ** 2))
        mse_sr = float(np.mean((ch4_ref[masque] - ch4_sr[masque]) ** 2))
        self.assertLess(mse_sr, mse_in * 0.72)

    def test_tomographie_3d_ombres_directionnelles(self):
        rgb = np.clip(planete_modele(220, couleur=True, cible="Jupiter") * 215.0, 0, 255).astype(np.float32)
        ir = np.clip(planete_modele(220, couleur=False, cible="Jupiter") * 220.0, 0, 255).astype(np.float32)
        yy, xx = np.mgrid[0:220, 0:220].astype(np.float32)
        ch4 = np.clip(ir * 0.55 + 110.0 * np.exp(-((xx - 110.0) ** 2 + (yy - 110.0) ** 2) / (2.0 * 10.0 ** 2)), 0, 255).astype(np.float32)

        r_coul, h_map, st = tomographie_3d_nuageuse(rgb, ir, ch4, relief=2.5, azimut_deg=-45.0, mode="couleur")
        r_alt1 = fusionner_multibandes(rgb, ir, ch4, mode="tomo_3d_altitude", relief_3d=2.5, azimut_soleil=-45.0)
        r_alt2 = fusionner_multibandes(rgb, ir, ch4, mode="tomo_3d_altitude", relief_3d=2.5, azimut_soleil=135.0)
        self.assertEqual(r_coul.shape, (220, 220, 3))
        self.assertGreater(st["altitude_p95"], 0.4)
        # Inverser l'angle du Soleil de 180° inverse nettement l'ombrage des reliefs
        self.assertGreater(float(np.mean(np.abs(r_alt1 - r_alt2))), 3.0)


if __name__ == "__main__":
    unittest.main()
