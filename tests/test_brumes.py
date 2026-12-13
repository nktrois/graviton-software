"""Cartographie des brumes par l'angle de vue : sur une nuit simulée dont on connaît la vérité, la méthode
doit séparer la brume de l'altitude des nuages, là où une seule image méthane ne le peut pas."""

import dataclasses
import unittest

import numpy as np

from graviton_planetaire.brumes import (ajuster_minnaert, cartographier_brumes, choisir_phase, corriger_miroir,
                                       dessiner_brumes, echantillons_nuit, inverser_brumes)
from graviton_planetaire.brumes_simulation import NuitSimulee, observer, verite
from graviton_planetaire.cartographie import _grille


class TestBrumes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lon_f, lat_f = _grille(360, 180)
        cls.carte = verite(*np.meshgrid(lon_f, lat_f))
        lon, lat = _grille(120, 60)
        cls.L, cls.P = np.meshgrid(lon, lat)
        cls.vrai = verite(cls.L, cls.P)
        # Nuit de 5 h, physique volontairement différente du modèle inversé (phase, nuage, brume épaisse).
        cls.nuit = NuitSimulee(rayon_px=90.0, seeing_cont_px=1.8, seeing_ch4_px=2.5, intervalle_min=10.0,
                               phase_deg=8.0, q_nuage=0.8, tau_brume=0.5)
        cls.cont, cls.ch4, cls.minutes, cls.geo = observer(cls.nuit, cls.carte, (lon_f, lat_f))
        kw = dict(n_lon=120, n_lat=60, geometries=cls.geo, angle_pole_deg=0.0, phase_deg=8.0)
        cls.eco = echantillons_nuit(cls.cont, cls.minutes, **kw)
        cls.ec = echantillons_nuit(cls.ch4, cls.minutes, **kw)
        cls.mn = ajuster_minnaert(cls.eco)
        cls.r = inverser_brumes(cls.ec, albedo=cls.mn["albedo"])

    def test_cartes_retrouvees(self):
        m = self.r["valide"] & (np.abs(self.P) < 60)
        self.assertGreater(int(m.sum()), 300)
        self.assertGreater(np.corrcoef(self.r["beta"][m], self.vrai["beta"][m])[0, 1], 0.8)
        self.assertGreater(np.corrcoef(self.r["brume"][m], self.vrai["brume"][m])[0, 1], 0.8)
        self.assertGreater(np.corrcoef(self.mn["albedo"][m], self.vrai["albedo"][m])[0, 1], 0.95)

    def test_piege_brume_et_tache_rouge(self):
        v = self.r["valide"]
        piege = v & (self.vrai["piege"] > 0.6)
        autour = v & (np.abs(self.P - 18) < 8) & (self.vrai["piege"] < 0.05)
        grs = v & (self.vrai["grs"] > 0.6)
        b_autour = np.nanmedian(self.r["beta"][autour])
        # La plaque de brume ressort en brume…
        self.assertGreater(np.nanmean(self.r["brume"][piege]), 2.0 * np.nanmedian(self.r["brume"][autour]))
        # … la Tache rouge en nuage haut (β nettement plus petit)…
        baisse_grs = b_autour - np.nanmean(self.r["beta"][grs])
        self.assertGreater(baisse_grs, 0.6)
        # … et si une partie de la brume fuit dans β (physique différente du modèle), c'est nettement
        # moins que pour un vrai nuage haut. Constaté : baisse de 0,34 pour le piège, 1,05 pour la Tache.
        self.assertLess(b_autour - np.nanmean(self.r["beta"][piege]), 0.5 * baisse_grs)

    def test_cote_eclaire(self):
        ph = choisir_phase(self.cont, self.minutes, 8.0, n_lon=120, n_lat=60, geometries=self.geo, angle_pole_deg=0.0)
        self.assertEqual(ph, 8.0)

    def test_derive_des_nuages(self):
        # Une bande qui dérive : sans correction, le même point de la carte ne désigne plus le même nuage.
        lon_f, lat_f = _grille(360, 180)
        nuit = dataclasses.replace(self.nuit, phase_deg=0.0, tau_brume=0.0, q_nuage=1.0, intervalle_min=20.0)
        cont, _, minutes, geo = observer(nuit, self.carte, (lon_f, lat_f))
        e = echantillons_nuit(cont, minutes, n_lon=120, n_lat=60, geometries=geo, angle_pole_deg=0.0,
                              derive_deg_jour=np.zeros(60))
        self.assertEqual(e.intensite.shape[0], len(minutes))


    def test_miroir_detecte(self):
        retournees = [np.ascontiguousarray(im[:, ::-1]) for im in self.cont]
        _, miroir = corriger_miroir(retournees, self.minutes, "Jupiter", angle_pole_deg=0.0)
        self.assertTrue(miroir)
        _, miroir = corriger_miroir(self.cont, self.minutes, "Jupiter", angle_pole_deg=0.0)
        self.assertFalse(miroir)

    def test_chaine_complete(self):
        # Comme dans l'appli : géométrie estimée, images en miroir (renvoi coudé), sans phase connue.
        cont = [np.ascontiguousarray(im[:, ::-1]) for im in self.cont]
        ch4 = [np.ascontiguousarray(im[:, ::-1]) for im in self.ch4]
        res, mn, info = cartographier_brumes(cont, self.minutes, ch4, self.minutes, "Jupiter", n_lon=120, n_lat=60)
        self.assertTrue(info["miroir"])
        self.assertGreater(info["couverture"], 0.4)
        m = res["valide"] & (np.abs(self.P) < 60)
        self.assertGreater(np.corrcoef(res["brume"][m], self.vrai["brume"][m])[0, 1], 0.7)
        self.assertEqual(dessiner_brumes(res, mn).ndim, 3)

    def test_extinction_terrestre_et_fond_ciel(self):
        """Extinction atmosphérique ±35 % + passage nuageux + piédestal fond de ciel/offset caméra ZWO."""
        from graviton_planetaire.brumes_simulation import _transparence_terrestre
        lon_f, lat_f = _grille(360, 180)
        nuit_ter = dataclasses.replace(self.nuit, extinction_amp=0.35, fond_ciel=0.04)
        cont, ch4, mins, _ = observer(nuit_ter, self.carte, (lon_f, lat_f))
        res_ok, mn_ok, info = cartographier_brumes(
            cont, mins, ch4, mins, "Jupiter", n_lon=120, n_lat=60,
            soustraire_fond=True, corriger_transparence=True, phase_deg=8.0,
        )
        m = res_ok["valide"] & (np.abs(self.P) < 60)
        self.assertGreater(np.corrcoef(res_ok["brume"][m], self.vrai["brume"][m])[0, 1], 0.85)
        self.assertGreater(np.corrcoef(res_ok["beta"][m], self.vrai["beta"][m])[0, 1], 0.72)
        self.assertGreater(np.corrcoef(mn_ok["albedo"][m], self.vrai["albedo"][m])[0, 1], 0.95)
        g_vrai = np.array([_transparence_terrestre(t / 60.0, nuit_ter.duree_h, nuit_ter.extinction_amp) for t in mins])
        g_est = np.array(info["transparence_cont"])
        self.assertGreater(np.corrcoef(g_vrai, g_est)[0, 1], 0.98)
        self.assertAlmostEqual(info["fond_ch4_med"], 0.04, delta=0.01)

    def test_latitude_sub_terrestre_de(self):
        """Projection 3D avec latitude sub-terrestre non nulle (D_E = +15°) et éphémérides D_E/D_S."""
        import datetime
        from graviton_planetaire.ephemerides import geometrie_cible
        gc = geometrie_cible("Jupiter", datetime.datetime(2023, 12, 10, 12, 0, tzinfo=datetime.timezone.utc))
        self.assertIn("lat_centre_deg", gc)
        self.assertLess(abs(gc["lat_centre_deg"]), 5.0)
        lon_f, lat_f = _grille(360, 180)
        nuit_de = dataclasses.replace(self.nuit, lat_centre_deg=15.0)
        cont, ch4, mins, geo = observer(nuit_de, self.carte, (lon_f, lat_f))
        kw = dict(n_lon=120, n_lat=60, geometries=geo, angle_pole_deg=0.0, phase_deg=8.0, lat_centre_deg=15.0)
        mn = ajuster_minnaert(echantillons_nuit(cont, mins, **kw))
        res = inverser_brumes(echantillons_nuit(ch4, mins, **kw), albedo=mn["albedo"])
        m = res["valide"] & (np.abs(self.P) < 60)
        self.assertGreater(np.corrcoef(mn["albedo"][m], self.vrai["albedo"][m])[0, 1], 0.95)
        self.assertGreater(np.corrcoef(res["brume"][m], self.vrai["brume"][m])[0, 1], 0.85)
        self.assertGreater(np.corrcoef(res["beta"][m], self.vrai["beta"][m])[0, 1], 0.78)

    def test_horodatage_fits_winjupos(self):
        """Priorité FITS DATE-OBS -> WinJUPOS -> nom ISO -> fichier, et DATE-OBS auto dans ecrire_fits."""
        import datetime, os, tempfile
        from graviton_planetaire.capture import ecrire_fits, extraire_horodatage_fichier, lire_fits
        ts_wj, src_wj = extraire_horodatage_fichier("2026-11-20-2315_4-HL-CH4.png")
        self.assertEqual(src_wj, "WinJUPOS")
        self.assertEqual(datetime.datetime.fromtimestamp(ts_wj, datetime.timezone.utc),
                         datetime.datetime(2026, 11, 20, 23, 15, 24, tzinfo=datetime.timezone.utc))
        ts_iso, src_iso = extraire_horodatage_fichier("stack_ch4_20261120_231524.png")
        self.assertEqual(src_iso, "nom")
        self.assertEqual(ts_iso, ts_wj)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "test.fits")
            ecrire_fits(p, np.zeros((16, 16), np.uint8))
            _, hdr = lire_fits(p)
            self.assertIn("DATE-OBS", hdr)
            _, src_f = extraire_horodatage_fichier(p, hdr)
            self.assertEqual(src_f, "FITS")

    def test_export_dossier_brumes(self):
        """Vérifie la sauvegarde scientifique complète (.npz, FITS 32 bits, CSV transparence, JSON, PNG)."""
        import json, os, tempfile
        from graviton_planetaire.brumes import exporter_dossier_brumes
        infos = {
            "phase_deg": 8.0, "lat_centre_deg": 2.1, "angle_pole_deg": 0.0,
            "couverture": 0.72, "duree_h": 5.0, "miroir": False,
            "transparence_cont": [0.95, 1.0, 1.05], "transparence_ch4": [0.94, 1.0, 1.04],
        }
        with tempfile.TemporaryDirectory() as tmp:
            exporter_dossier_brumes(tmp, self.r, self.mn, infos, planete="Jupiter")
            for nom in ("brumes_resultats.npz", "beta.fits", "brume.fits", "albedo.fits",
                        "minnaert_k.fits", "transparence_nuit.csv", "infos.json", "planche_brumes.png"):
                self.assertTrue(os.path.isfile(os.path.join(tmp, nom)), nom)
            with np.load(os.path.join(tmp, "brumes_resultats.npz")) as z:
                self.assertEqual(z["beta"].shape, self.r["beta"].shape)
            with open(os.path.join(tmp, "infos.json"), encoding="utf-8") as fj:
                meta = json.load(fj)
            self.assertEqual(meta["planete"], "Jupiter")


if __name__ == "__main__":
    unittest.main()
