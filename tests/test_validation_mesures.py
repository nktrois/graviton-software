"""Tests unitaires des outils de caractérisation HardwareX (banc focuser HFR + suivi EQ5 FFT/prédictif)."""

import csv
import datetime as _dt
import json
import math
import os
import tempfile
import unittest
import warnings

import numpy as np

from graviton_planetaire.capture import EnregistreurSER, ecrire_fits
from graviton_planetaire.monture import PERIODE_VIS_EQ5_S
from graviton_planetaire.validation_focuser import (
    analyser_filtres_images,
    analyser_jeu_images,
    analyser_repetabilite_images,
    exporter_validation_focuser,
    main as main_focuser,
    simuler_focuser_complet,
)
from graviton_planetaire.validation_suivi import (
    ARCSEC_TO_URAD,
    MIN_PERIODES_FFT,
    ajuster_harmonique_ep,
    analyser_fft_ep,
    comparer_suivi_predictif,
    main as main_suivi,
    mesurer_derive_images,
    simuler_suivi_eq5,
)


def _generer_image_source(cx: float, cy: float, sigma: float, taille: tuple[int, int] = (96, 128), ser8: bool = False) -> np.ndarray:
    H, W = taille
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    spot = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2)))
    if ser8:
        img = 15.0 + 210.0 * spot
        return np.clip(img, 0, 255).astype(np.uint8)
    img = 600.0 + 35000.0 * spot
    return np.clip(img, 0, 65535).astype(np.uint16)


class TestValidationFocuser(unittest.TestCase):
    def test_simulation_complete_et_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = main_focuser(["--sim", "--n-cycles", "5", "--jeu-sim", "50", "--sortie", tmp])
            self.assertEqual(rc, 0)
            csv_p = os.path.join(tmp, "focuser_validation.csv")
            json_p = os.path.join(tmp, "focuser_resume.json")
            fig_p = os.path.join(tmp, "fig_focuser_caracterisation.png")
            for p in (csv_p, json_p, fig_p):
                self.assertTrue(os.path.isfile(p))
                self.assertGreater(os.path.getsize(p), 100)

            with open(json_p, encoding="utf-8") as f:
                resume = json.load(f)
            self.assertEqual(resume["origine"], "simulation")
            self.assertIsNone(resume["calibration_pas_um"])
            self.assertEqual(resume["unite_focuser"], "pas")
            self.assertEqual(resume["repetabilite"]["n_cycles"], 5)
            self.assertLess(abs(resume["jeu"]["jeu_pas"] - 50), 20)
            self.assertNotIn("jeu_um", resume["jeu"])
            self.assertGreater(resume["filtres"]["CH4"]["delta_pas"], resume["filtres"]["IR685"]["delta_pas"])
            self.assertNotIn("delta_um", resume["filtres"]["CH4"])

            with open(csv_p, encoding="utf-8") as f:
                lecteur = csv.DictReader(f)
                self.assertNotIn("position_um", lecteur.fieldnames)
                self.assertNotIn("delta_um", lecteur.fieldnames)
                sections = {r["section"] for r in lecteur}
            self.assertEqual(sections, {"repetabilite", "jeu", "filtres"})

    def test_focuser_pas_par_defaut_et_um_si_calibre(self):
        with tempfile.TemporaryDirectory() as tmp_raw, tempfile.TemporaryDirectory() as tmp_cal:
            out_raw = simuler_focuser_complet(tmp_raw, n_cycles=4, jeu_sim=40)
            self.assertEqual(out_raw["resume"]["origine"], "simulation")
            self.assertEqual(out_raw["resume"]["unite_focuser"], "pas")
            self.assertIsNone(out_raw["resume"]["calibration_pas_um"])
            self.assertNotIn("jeu_um", out_raw["resume"]["jeu"])
            self.assertNotIn("pos_optique_sigma_um", out_raw["resume"]["repetabilite"])

            cal = 1.15
            out_cal = simuler_focuser_complet(tmp_cal, n_cycles=4, jeu_sim=40, pas_um=cal)
            self.assertEqual(out_cal["resume"]["origine"], "simulation")
            self.assertEqual(out_cal["resume"]["unite_focuser"], "µm")
            self.assertAlmostEqual(out_cal["resume"]["calibration_pas_um"], cal, places=4)
            self.assertAlmostEqual(
                out_cal["resume"]["jeu"]["jeu_um"],
                out_cal["resume"]["jeu"]["jeu_pas"] * cal,
                places=4,
            )
            self.assertAlmostEqual(
                out_cal["resume"]["filtres"]["CH4"]["delta_um"],
                out_cal["resume"]["filtres"]["CH4"]["delta_pas"] * cal,
                places=4,
            )
            with open(out_cal["csv"], encoding="utf-8") as f:
                champs = csv.DictReader(f).fieldnames
            self.assertIn("position_um", champs)
            self.assertIn("delta_um", champs)

    def test_vraies_images_fits_et_ser_source_artificielle(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Série FITS : répétabilité, jeu mécanique (+40 pas) et décalage filtres (+140 pas)
            d_rep = os.path.join(tmp, "rep")
            d_up = os.path.join(tmp, "up")
            d_dn = os.path.join(tmp, "dn")
            d_f1 = os.path.join(tmp, "f_uv")
            d_f2 = os.path.join(tmp, "f_ch4")
            for d in (d_rep, d_up, d_dn, d_f1, d_f2):
                os.makedirs(d, exist_ok=True)

            positions = [9400, 9600, 9800, 10000, 10200, 10400, 10600]
            for k in range(4):
                ecrire_fits(os.path.join(d_rep, f"rep_{k:02d}.fits"),
                            _generer_image_source(64.0, 48.0, 1.8), {"FOCPOS": 10000})

            for i, p in enumerate(positions):
                sig_up = 1.6 + abs(p - 10000) / 260.0
                sig_dn = 1.6 + abs(p - 10040) / 260.0
                ecrire_fits(os.path.join(d_up, f"u_{i:02d}.fits"), _generer_image_source(64.0, 48.0, sig_up), {"FOCPOS": p})
                ecrire_fits(os.path.join(d_dn, f"d_{i:02d}.fits"), _generer_image_source(64.0, 48.0, sig_dn), {"FOCPOS": p})
                ecrire_fits(os.path.join(d_f1, f"a_{i:02d}.fits"), _generer_image_source(64.0, 48.0, sig_up), {"FOCPOS": p})
                sig_ch4 = 1.6 + abs(p - 10140) / 260.0
                ecrire_fits(os.path.join(d_f2, f"b_{i:02d}.fits"), _generer_image_source(64.0, 48.0, sig_ch4), {"FOCPOS": p})

            rep = analyser_repetabilite_images(d_rep, pixel_um=2.9)
            self.assertEqual(rep["n_cycles"], 4)
            self.assertEqual(rep["essais"][0]["n_sources"], 1)
            self.assertLess(rep["hfr_sigma_um"], 0.2)

            jeu = analyser_jeu_images(d_up, d_dn, pixel_um=2.9)
            self.assertLess(abs(jeu["jeu_pas"] - 40), 15)
            self.assertNotIn("jeu_um", jeu)

            flt = analyser_filtres_images({"UV/IR-Cut": d_f1, "CH4": d_f2}, pixel_um=2.9)
            self.assertLess(abs(flt["filtres"]["CH4"]["delta_pas"] - 140), 20)

            out = exporter_validation_focuser(
                tmp, repetabilite=rep, jeu=jeu, filtres=flt, titre_source="FITS Bench", origine="mesure",
            )
            self.assertEqual(out["resume"]["origine"], "mesure")
            self.assertTrue(os.path.isfile(out["figure"]))

            # 2. Série .SER source artificielle (8 bits)
            ser_p = os.path.join(tmp, "banc.ser")
            with EnregistreurSER(ser_p, 128, 96, couleur=False) as ser:
                for _ in range(3):
                    ser.ajouter(_generer_image_source(64.0, 48.0, 2.0, ser8=True))
            rep_ser = analyser_repetabilite_images(ser_p, pixel_um=2.9)
            self.assertEqual(rep_ser["n_cycles"], 3)
            self.assertGreater(rep_ser["hfr_moy_px"], 1.0)


class TestValidationSuiviEQ5(unittest.TestCase):
    def test_simulation_origine_et_ajustement_vis(self):
        with tempfile.TemporaryDirectory() as tmp:
            with warnings.catch_warnings(record=True) as wrec:
                warnings.simplefilter("always")
                rc = main_suivi(["--sim", "--duree-s", "1200", "--dt", "1.0", "--sortie", tmp])
            self.assertEqual(rc, 0)
            self.assertTrue(any("FFT" in str(w.message) for w in wrec))

            for nom in ("suivi_eq5_mesures.csv", "suivi_eq5_fft.csv", "suivi_eq5_resume.json", "fig_suivi_eq5.png"):
                p = os.path.join(tmp, nom)
                self.assertTrue(os.path.isfile(p))
                self.assertGreater(os.path.getsize(p), 100)

            with open(os.path.join(tmp, "suivi_eq5_resume.json"), encoding="utf-8") as f:
                res = json.load(f)
            self.assertEqual(res["origine"], "simulation")
            self.assertEqual(res["origine_avec"], "simulation")
            self.assertFalse(res["sans"]["fft_utilisee"])
            self.assertTrue(res["sans"]["avertissement_fft"])
            self.assertIsNone(res["sans"]["periode_dominante_s"])
            self.assertEqual(res["sans"]["periode_vis_s"], PERIODE_VIS_EQ5_S)
            self.assertGreater(res["sans"]["amp_vis_arcsec"], 4.0)
            self.assertGreater(res["reduction_rms_ra_pct"], 60.0)
            self.assertAlmostEqual(
                res["sans"]["rms_ra_urad"],
                res["sans"]["rms_ra_arcsec"] * ARCSEC_TO_URAD,
                places=3,
            )

            with open(os.path.join(tmp, "suivi_eq5_fft.csv"), encoding="utf-8") as f:
                methodes = {r["methode"] for r in csv.DictReader(f)}
            self.assertEqual(methodes, {"ajustement_vis"})

    def test_ajustement_periode_connue_et_seuil_fft_4_periodes(self):
        amp_vrai, phase_vraie, derive_vraie = 7.5, 0.65, 0.012
        w = 2.0 * math.pi / PERIODE_VIS_EQ5_S

        # 2 périodes (~1200 s) : FFT refusée avec avertissement, ajustement à 598,4 s exact
        t_2p = np.arange(0.0, 2.0 * PERIODE_VIS_EQ5_S, 2.0)
        ra_2p = derive_vraie * t_2p + amp_vrai * np.sin(w * t_2p + phase_vraie)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res_2p = analyser_fft_ep(t_2p, ra_2p, periode_vis_s=PERIODE_VIS_EQ5_S)
        self.assertEqual(len(rec), 1)
        self.assertFalse(res_2p["fft_utilisee"])
        self.assertIn("4.0", res_2p["avertissement_fft"])
        self.assertIsNone(res_2p["periode_dominante_s"])
        harm = res_2p["ajustement_vis"]
        self.assertAlmostEqual(harm["amp_fondamentale_arcsec"], amp_vrai, delta=0.05)
        self.assertAlmostEqual(harm["phase_fondamentale_rad"], phase_vraie, delta=0.02)

        # 4,5 périodes (>= 4 * 598,4 s) : FFT activée sans avertissement, pic à 598,4 s
        t_45p = np.arange(0.0, (MIN_PERIODES_FFT + 0.5) * PERIODE_VIS_EQ5_S, 5.0)
        ra_45p = derive_vraie * t_45p + amp_vrai * np.sin(w * t_45p + phase_vraie)
        with warnings.catch_warnings(record=True) as rec45:
            warnings.simplefilter("always")
            res_45p = analyser_fft_ep(t_45p, ra_45p, periode_vis_s=PERIODE_VIS_EQ5_S)
        self.assertEqual(len(rec45), 0)
        self.assertTrue(res_45p["fft_utilisee"])
        self.assertEqual(res_45p["avertissement_fft"], "")
        self.assertLess(abs(res_45p["periode_dominante_s"] - PERIODE_VIS_EQ5_S), 15.0)
        fit_direct = ajuster_harmonique_ep(t_45p, ra_45p, periode_vis_s=PERIODE_VIS_EQ5_S)
        self.assertAlmostEqual(fit_direct["derive_lineaire_arcsec_s"], derive_vraie, delta=1e-4)

    def test_vraies_images_fits_et_ser_derive_et_fft(self):
        focale, pix = 1800.0, 2.9
        echelle = 206.265 * pix / focale  # ~0.3323 "/px
        periode = 100.0
        amp_as = 6.0
        derive_ra_s = 0.015
        derive_dec_s = -0.008

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Série FITS horodatée (DATE-OBS) sur 4,7 périodes (>= 4 -> FFT active)
            d_sans = os.path.join(tmp, "fits_sans")
            d_avec = os.path.join(tmp, "fits_avec")
            os.makedirs(d_sans, exist_ok=True)
            os.makedirs(d_avec, exist_ok=True)
            t0 = _dt.datetime(2026, 12, 5, 22, 0, 0, tzinfo=_dt.timezone.utc)

            for i in range(48):
                ts = i * 10.0  # 0..470 s (4,7 périodes de 100 s)
                dt_iso = (t0 + _dt.timedelta(seconds=ts)).strftime("%Y-%m-%dT%H:%M:%S")
                ra_as = derive_ra_s * ts + amp_as * math.sin(2.0 * math.pi * ts / periode)
                dec_as = derive_dec_s * ts
                im_s = _generer_image_source(64.0 + ra_as / echelle, 48.0 + dec_as / echelle, 1.8)
                ecrire_fits(os.path.join(d_sans, f"f_{i:03d}.fits"), im_s, {"DATE-OBS": dt_iso})

                ra_corr = 0.5 * math.sin(2.0 * math.pi * ts / periode)
                im_a = _generer_image_source(64.0 + ra_corr / echelle, 48.0, 1.8)
                ecrire_fits(os.path.join(d_avec, f"f_{i:03d}.fits"), im_a, {"DATE-OBS": dt_iso})

            s0 = mesurer_derive_images(d_sans, focale_mm=focale, pixel_um=pix)
            s1 = mesurer_derive_images(d_avec, focale_mm=focale, pixel_um=pix)
            fft0 = analyser_fft_ep(s0["t_s"], s0["ra_arcsec"], periode_vis_s=periode)
            self.assertTrue(fft0["fft_utilisee"])
            self.assertLess(abs(fft0["periode_dominante_s"] - periode), 15.0)
            self.assertLess(abs(fft0["amp_dominante_arcsec"] - amp_as), 1.5)

            comp = comparer_suivi_predictif(s0, s1, periode_vis_s=periode, origine="mesure")
            self.assertEqual(comp["origine"], "mesure")
            self.assertEqual(comp["avec"]["origine"], "mesure")
            self.assertGreater(comp["reduction_rms_ra_pct"], 80.0)
            self.assertLess(abs(comp["sans"]["stats"]["derive_dec_arcsec_s"] - derive_dec_s), 0.002)

            # 2. Série .SER 8 bits
            ser_p = os.path.join(tmp, "suivi.ser")
            with EnregistreurSER(ser_p, 128, 96, couleur=False) as ser:
                for i in range(25):
                    ts = i * 4.0
                    dx_px = (0.04 * ts) / echelle
                    ser.ajouter(_generer_image_source(40.0 + dx_px, 48.0, 1.8, ser8=True))
            s_ser = mesurer_derive_images(ser_p, focale_mm=focale, pixel_um=pix, dt_s=4.0)
            self.assertAlmostEqual(float(s_ser["ra_arcsec"][-1] - s_ser["ra_arcsec"][0]), 0.04 * 96.0, delta=0.4)


if __name__ == "__main__":
    unittest.main()
