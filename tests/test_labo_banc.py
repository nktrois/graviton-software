"""Tests de la télémétrie moteurs, des 5 bancs modulaires et de l'interface dédiée Graviton Lab."""

import csv
import json
import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from graviton_planetaire.app import Fenetre
from graviton_planetaire.banc_essais import ConfigBanc, executer_banc_essais
from graviton_planetaire.camera import CameraSimulee, generer_catalogue_local
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.labo import FenetreLabo
from graviton_planetaire.monture import Autoguideur, MontureSimulee
from graviton_planetaire.roue_filtres import GestFiltres, ProfilFiltre, RoueFiltresManuelle, RoueFiltresSimulee


class TestGravitonLabBanc(unittest.TestCase):
    def test_banc1_focuser_et_banc2_sans_camera_et_banc5(self):
        foc = FocuserSimule(20200, vitesse=4500.0, jeu=35)
        mnt = MontureSimulee(ra_deg=88.0, dec_deg=22.5, amplitude_ep_arcsec=4.0, derive_ra_arcsec_s=0.4)
        cam = CameraSimulee(foc, meilleur=21100, seeing=0.30, graine=5, couleur=True, monture=mnt, cible="Jupiter")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = ConfigBanc(
                cible="Jupiter",
                mode_rapide=True,
                nb_passes_af=2,
                reglage_af=dict(amplitude=1400, pas=200, images=4),
                dossier_sortie=tmp,
            )
            res = executer_banc_essais(["focuser", "cinematique", "generalisation"],
                                       camera=cam, focuser=foc, monture=mnt, guideur=Autoguideur(), cfg=cfg)
            self.assertFalse(res.annulee)
            self.assertEqual(res.parties_executees, ["focuser", "cinematique", "generalisation"])
            self.assertLessEqual(res.focuser_stats["ecart_pas"], 150)
            self.assertGreater(res.focuser_stats["vitesse_mesuree_pas_s"], 500.0)
            self.assertGreaterEqual(len(res.focuser_stats["paraboles"]), 2)
            self.assertGreater(res.cinematique_stats["linearite_tc_r2"], 0.90)
            self.assertGreater(res.cinematique_stats["delta_pg_500ms_steps_ra"], 0)
            self.assertEqual(len(res.generalisation_stats["regimes"]), 3)
            for r in res.generalisation_stats["regimes"][1:]:
                self.assertGreater(r["gain_mlp_pct"], 25.0)

            for p in (
                res.lois_json,
                res.rapport_redaction_md,
                res.tableaux_tex,
                res.figures_png["focuser"],
                res.figures_png["cinematique"],
                res.figures_png["generalisation"],
                os.path.join(res.dossier, "telemetrie_moteurs.csv"),
                os.path.join(res.dossier, "commandes_moteurs.csv"),
                os.path.join(res.dossier, "focuser_rampe.csv"),
                os.path.join(res.dossier, "monture_rampe_tc.csv"),
            ):
                self.assertTrue(os.path.isfile(p), f"Fichier manquant : {p}")

            with open(res.lois_json, "r", encoding="utf-8") as fj:
                lois = json.load(fj)
            self.assertGreater(lois["nb_echantillons_moteurs"], 3)
            self.assertGreater(lois["nb_commandes_envoyees"], 5)

            with open(os.path.join(res.dossier, "commandes_moteurs.csv"), "r", encoding="utf-8") as fc:
                cmds = [row[4] for row in csv.reader(fc)][1:]
            self.assertIn("SN_FG", cmds)
            self.assertIn("Tc", cmds)

    def test_banc2_bureau_sans_camera_et_banc3_stellaire(self):
        # 1) Test bureau pur : monture seule, 0 caméra
        mnt_b = MontureSimulee(ra_deg=101.0, dec_deg=-16.0, amplitude_ep_arcsec=0.0, derive_ra_arcsec_s=0.1)
        with tempfile.TemporaryDirectory() as tmp_b:
            res_b = executer_banc_essais(["cinematique"], monture=mnt_b,
                                         cfg=ConfigBanc(mode_rapide=True, dossier_sortie=tmp_b))
            self.assertFalse(res_b.annulee)
            self.assertGreater(res_b.cinematique_stats["linearite_tc_r2"], 0.95)
            self.assertGreater(res_b.cinematique_stats["delta_pg_500ms_steps_ra"], 0)

        # 2) Banc 3 sur étoile brillante (Sirius) : apprentissage PEC + Re-sync + pose longue + export poids NN
        foc = FocuserSimule(21350)
        mnt = MontureSimulee(
            ra_deg=101.29, dec_deg=-16.72, amplitude_ep_arcsec=4.5,
            harmoniques_ep=((2.0, 1.4, 0.4), (3.0, 0.7, -0.3)),
            periode_vis_s=22.0, derive_ra_arcsec_s=0.55, derive_dec_arcsec_s=-0.15,
        )
        cat = generer_catalogue_local(101.29, -16.72, rayon_deg=0.45, nb_etoiles=200, graine=9)
        cam = CameraSimulee(foc, meilleur=21350, seeing=0.30, graine=3, couleur=True, monture=mnt,
                            cible_ra_deg=101.29, cible_dec_deg=-16.72, catalogue_etoiles=cat, cible="Sirius")
        with tempfile.TemporaryDirectory() as tmp_s:
            cfg_s = ConfigBanc(
                cible="Sirius", mode_rapide=True, periode_vis_s=22.0, duree_pec_s=23.0,
                duree_eval_s=22.0, intervalle_suivi_s=0.22, faire_pose_longue=True,
                duree_pose_longue_s=6.0, dossier_sortie=tmp_s,
            )
            res_s = executer_banc_essais(["pec"], camera=cam, focuser=foc, monture=mnt,
                                         guideur=Autoguideur(), cfg=cfg_s)
            self.assertFalse(res_s.annulee)
            self.assertGreater(res_s.suivi_stats["gain_rms_ra_pct"], 50.0)
            self.assertIn("phase_s", res_s.suivi_stats["resync"])
            self.assertTrue(os.path.isfile(res_s.pec_courbe_csv))
            self.assertTrue(os.path.isfile(res_s.figures_png["pec_decomposition"]))
            self.assertTrue(os.path.isfile(res_s.figures_png["pose_longue"]))

            with open(res_s.lois_json, "r", encoding="utf-8") as fj:
                lois = json.load(fj)
            self.assertIn("loi_pec_apprise", lois)
            # Erreur = harmoniques 1 à 3 : les harmoniques suffisent, le réseau peut être écarté (None).
            self.assertIn("reseau_pec_ra", lois["loi_pec_apprise"])
            self.assertGreater(len(lois["loi_pec_apprise"]["axe_ra"]["harmoniques"]), 0)

    def test_interface_labo_et_bouton_principal(self):
        app = QApplication.instance() or QApplication([])
        fen_main = Fenetre()
        labo = FenetreLabo()
        try:
            self.assertTrue(hasattr(fen_main, "bt_ouvrir_labo"))
            self.assertTrue(labo.bt_banc5.isEnabled())
            self.assertFalse(labo.bt_banc1.isEnabled())
            self.assertTrue(labo.chk_confirm_filtres.isChecked())
            self.assertTrue(labo.chk_refocus_filtre.isChecked())
            self.assertEqual(labo.sp_nb_ser.value(), 60)
            self.assertEqual(labo.sp_nb_ch4.value(), 15)
            labo._connecter()
            self.assertTrue(labo.bt_banc1.isEnabled())
            self.assertTrue(labo.bt_banc2.isEnabled())
            self.assertTrue(labo.bt_banc3.isEnabled())
            self.assertTrue(labo.bt_banc4.isEnabled())
            labo._tic_telemetrie()
            self.assertIn("stepRA=", labo.l_tel_mnt.text())
        finally:
            labo.close()
            fen_main.close()
            app.processEvents()

    def test_banc4_confirme_chaque_filtre_et_multi_images(self):
        foc = FocuserSimule(21350, vitesse=1e6, jeu=25)
        mnt = MontureSimulee(ra_deg=88.0, dec_deg=22.5, amplitude_ep_arcsec=1.0, periode_vis_s=60.0)
        cam = CameraSimulee(foc, meilleur=21350, seeing=0.35, graine=4, couleur=True, monture=mnt, cible="Jupiter")
        profils = {
            "UV/IR-Cut": ProfilFiltre("UV/IR-Cut", 0, 8.0, 280),
            "IR685": ProfilFiltre("IR685", 30, 16.0, 330),
            "CH4": ProfilFiltre("CH4", 60, 45.0, 430),
        }
        appels_sim = []
        roue_sim = RoueFiltresSimulee(
            list(profils.keys()), camera=cam,
            offsets={k: v.offset_pas for k, v in profils.items()},
            demander_callback=lambda nom: appels_sim.append(nom),
        )
        gest = GestFiltres(roue_sim, profils)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ConfigBanc(
                cible="Jupiter", mode_rapide=True,
                nb_frames_ser=14, nb_frames_ir=16, nb_poses_ch4=8,
                refocus_par_filtre=True, confirmer_filtres_manuels=True,
                reglage_af=dict(amplitude=900, pas=150, images=4),
                dossier_sortie=tmp,
            )
            res = executer_banc_essais(["multibandes"], camera=cam, focuser=foc, monture=mnt,
                                       guideur=Autoguideur(), gest_filtres=gest, cfg=cfg)
            self.assertFalse(res.annulee)
            self.assertEqual(appels_sim, ["UV/IR-Cut", "IR685", "CH4"])
            self.assertEqual(res.multibandes_stats["nb_images_par_bande"], {"rgb": 14, "ir": 16, "ch4": 8})
            self.assertTrue(os.path.isfile(res.figures_png["multibandes"]))

        appels_man = []
        roue_man = RoueFiltresManuelle(["UV/IR-Cut", "IR685", "CH4"], demander_callback=lambda n: appels_man.append(n))
        roue_man.aller_a(0, forcer_confirmation=True)
        roue_man.aller_a(1, forcer_confirmation=True)
        self.assertEqual(appels_man, ["UV/IR-Cut", "IR685"])


if __name__ == "__main__":
    unittest.main()
