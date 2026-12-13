"""Test bout en bout de la campagne automatisée Benchmark Jupiter en simulation."""

import json
import os
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from graviton_planetaire.app import Fenetre
from graviton_planetaire.benchmark import BenchmarkConfig, executer_benchmark_jupiter
from graviton_planetaire.camera import CameraSimulee
from graviton_planetaire.focuser import FocuserSimule
from graviton_planetaire.monture import Autoguideur, MontureSimulee
from graviton_planetaire.roue_filtres import GestFiltres, ProfilFiltre, RoueFiltresSimulee


class TestBenchmarkJupiter(unittest.TestCase):
    def test_campagne_jupiter_simulation_complete(self):
        focuser = FocuserSimule(20200)
        monture = MontureSimulee(
            ra_deg=88.0,
            dec_deg=22.5,
            amplitude_ep_arcsec=3.2,
            harmoniques_ep=((2.0, 1.3, 0.4), (3.0, 0.7, -0.3)),
            periode_vis_s=24.0,
            derive_ra_arcsec_s=0.45,
            derive_dec_arcsec_s=-0.10,
        )
        camera = CameraSimulee(
            focuser,
            meilleur=21350,
            seeing=0.20,
            graine=7,
            couleur=True,
            monture=monture,
            cible_ra_deg=88.0,
            cible_dec_deg=22.5,
            echelle_arcsec_px=0.8,
            angle_cam_deg=15.0,
            cible="Jupiter",
        )
        profils = {
            "UV/IR-Cut": ProfilFiltre("UV/IR-Cut", 0, 8.0, 280),
            "IR685": ProfilFiltre("IR685", 20, 16.0, 330),
            "CH4": ProfilFiltre("CH4", 40, 40.0, 430),
        }
        roue = RoueFiltresSimulee(list(profils.keys()), camera=camera, offsets={k: v.offset_pas for k, v in profils.items()})
        gest = GestFiltres(roue, profils)
        guideur = Autoguideur()

        logs = []
        with tempfile.TemporaryDirectory() as tmp:
            cfg = BenchmarkConfig(
                cible="Jupiter",
                mode_rapide=True,
                periode_vis_s=24.0,
                duree_pec_s=25.0,
                duree_eval_s=24.0,
                intervalle_suivi_s=0.22,
                nb_frames_ser=16,
                nb_poses_ch4=10,
                faire_pose_longue=True,
                duree_pose_longue_s=8.0,
                dossier_sortie=tmp,
            )
            res = executer_benchmark_jupiter(
                camera,
                focuser=focuser,
                monture=monture,
                guideur=guideur,
                gest_filtres=gest,
                config=cfg,
                reglage_af=dict(amplitude=1500, pas=200, images=4),
                rappel=lambda pct, msg: logs.append((pct, msg)),
            )

            self.assertFalse(res.annulee)
            self.assertTrue(os.path.isdir(res.dossier))
            self.assertLessEqual(res.focuser_stats["ecart_pas"], 120)
            self.assertLess(
                res.suivi_stats["avec_pec_tc"]["rms_ra_arcsec"],
                res.suivi_stats["sans_pec"]["rms_ra_arcsec"] * 0.5,
                msg=f"suivi_stats={res.suivi_stats}, cal={res.calibration_stats}",
            )
            self.assertGreater(res.suivi_stats["gain_rms_ra_pct"], 50.0)
            self.assertGreaterEqual(res.multibandes_stats["nettete_ch4_sr"], res.multibandes_stats["nettete_ch4_brute"] * 0.95)
            self.assertGreater(res.multibandes_stats["graviton_tomo3d_m42"]["altitude_p95"], 0.2)
            self.assertTrue(os.path.isfile(res.pose_longue_png))
            self.assertGreaterEqual(res.pose_longue_stats["nettete_avec_pec"], res.pose_longue_stats["nettete_sans_pec"] * 0.95)
            self.assertLessEqual(res.pose_longue_stats["allongement_avec_pec"], res.pose_longue_stats["allongement_sans_pec"] + 0.05)

            for p in (
                res.rapport_json,
                res.rapport_md,
                res.pec_png,
                res.pose_longue_png,
                res.planche_png,
                os.path.join(res.dossier, "focuser_af.csv"),
                os.path.join(res.dossier, "tracking_comparatif.csv"),
            ):
                self.assertTrue(os.path.isfile(p), f"Fichier manquant : {p}")

            with open(res.rapport_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["auteur"], "Hugo Lefer")
            self.assertEqual(logs[-1][0], 100)

    def test_interface_contient_controles_benchmark(self):
        app = QApplication.instance() or QApplication([])
        fen = Fenetre()
        try:
            self.assertTrue(hasattr(fen, "bt_benchmark"))
            self.assertEqual(fen.cb_bench_mode.count(), 2)
            self.assertFalse(fen.bt_benchmark.isEnabled())
            self.assertTrue(fen.chk_bench_af.isChecked())
            self.assertTrue(fen.chk_bench_pec.isChecked())
            self.assertTrue(fen.chk_bench_pl.isChecked())
            self.assertEqual(fen.sp_bench_pl_s.value(), 12)
            self.assertTrue(fen.chk_bench_mb.isChecked())
        finally:
            fen.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
