"""Tests des cartes : planisphère, mosaïque de la nuit, profil méridien et vents zonaux sur un Jupiter synthétique."""

import math
import unittest

import numpy as np

from graviton_planetaire.cartographie import (
    PLANETES, _ajuster_limbe, estimer_angle_pole, mosaique_nuit, profil_meridien, projeter_cylindrique, vents_nuit, vents_zonaux,
)
from graviton_planetaire.traitement import _vers_luma_f32

PERIODE_H, APLAT, _ = PLANETES["Jupiter"]


def texture(lon, lat, heures, derive_bande_deg_h=4.0):
    """Bandes en latitude + motifs en longitude ; la bande 15-25° N dérive de derive_bande_deg_h."""
    u = np.where((lat > 15) & (lat < 25), derive_bande_deg_h, 0.0)
    lp = np.radians(lon - u * heures)
    bandes = 40.0 * np.cos(np.radians(lat) * 9.0)
    ceinture = np.floor(lat / 4.0)  # motifs propres à chaque ceinture de 4° (comme festons et ovales)
    motif = sum(np.sin(k * lp + 0.9 * k * ceinture) / math.sqrt(k) for k in (12, 17, 23, 31, 41)) / 2.0
    return 120.0 + bandes + 30.0 * motif


def rendre_disque(heures, taille=400, re=170.0, derive=4.0):
    mc = 360.0 * heures / PERIODE_H
    rp = re * (1.0 - APLAT)
    c = taille / 2.0
    yy, xx = np.mgrid[0:taille, 0:taille].astype(np.float64)
    x = -(xx - c) / re
    y = -(yy - c) / rp
    r2 = x * x + y * y
    dans = r2 < 1.0
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    lat = np.degrees(np.arcsin(np.clip(y, -1, 1)))
    lon = mc + np.degrees(np.arctan2(x, z))
    img = texture(lon, lat, heures, derive) * (z ** 0.4)
    return np.where(dans, img, 2.0).astype(np.float32), (c, c, re)


class TestCartographie(unittest.TestCase):
    def test_projection_retrouve_la_texture(self):
        img, geo = rendre_disque(0.0)
        p = projeter_cylindrique(img, 0.0, APLAT, 360, 180, geometrie=geo, corriger_limbe=False)
        lon, lat = np.meshgrid(p.lon_deg, p.lat_deg)
        attendu = texture(lon, lat, 0.0)
        ok = p.poids > 0.6
        corr = np.corrcoef(p.carte[ok], (attendu * np.cos(np.radians(0)) ** 0)[ok])[0, 1]
        self.assertGreater(corr, 0.9)

    def test_mosaique_couvre_plus_que_une_image(self):
        imgs, mins = [], []
        for m in (0, 100, 200):
            imgs.append(rendre_disque(m / 60.0)[0])
            mins.append(m)
        seule = projeter_cylindrique(imgs[0], 0.0, APLAT, 360, 180)
        nuit = mosaique_nuit(imgs, mins, "Jupiter", 360, 180)
        self.assertGreater(nuit.couverture(), seule.couverture() + 0.25)

    def test_profil_meridien(self):
        img, geo = rendre_disque(0.0)
        p = projeter_cylindrique(img, 0.0, APLAT, 360, 180, geometrie=geo)
        prof = profil_meridien(p)
        self.assertEqual(len(prof["luminosite"]), 180)
        self.assertGreater(np.nanstd(prof["luminosite"]), 5.0)

    def test_vents_zonaux_retrouvent_la_bande_qui_derive(self):
        img1, geo = rendre_disque(0.0)
        img2, _ = rendre_disque(1.0)
        p1 = projeter_cylindrique(img1, 0.0, APLAT, 720, 360, geometrie=geo)
        p2 = projeter_cylindrique(img2, 360.0 / PERIODE_H, APLAT, 720, 360, geometrie=geo)
        v = vents_zonaux(p1, p2, 1.0, "Jupiter", lat_max_deg=50.0)
        lat, derive = v["latitude_deg"], v["derive_deg_jour"]
        bande = (lat > 16) & (lat < 24)
        reste = (np.abs(lat) < 50) & ~((lat > 12) & (lat < 28))
        self.assertAlmostEqual(float(np.median(derive[bande])), 96.0, delta=12.0)
        self.assertLess(float(np.median(np.abs(derive[reste]))), 8.0)
        # 4°/h vers l'ouest à 20° de latitude : environ -1,4 m/s × ... (vent vers l'ouest, donc négatif)
        self.assertLess(float(np.median(v["vent_m_s"][bande])), 0.0)


    def test_bord_du_disque(self):
        # Le seuil met le bord ~1,5 px trop loin ; l'ajustement du limbe doit le ramener à mieux que 0,5 px,
        # et retrouver le centre même en partant décalé.
        img, (c, _, re) = rendre_disque(0.0)
        cx, cy, r = _ajuster_limbe(_vers_luma_f32(img), c + 1.0, c - 0.8, re + 1.5, APLAT)
        self.assertAlmostEqual(r, re, delta=0.5)
        self.assertAlmostEqual(cx, c, delta=0.3)
        self.assertAlmostEqual(cy, c, delta=0.3)

    def test_vents_realistes_geometrie_estimee(self):
        # Jet de ~150 m/s (0,45°/h), géométrie du disque estimée sur l'image, plusieurs paires combinées.
        mins = [0, 50, 100, 150, 200]
        imgs = [rendre_disque(m / 60.0, derive=0.45)[0] for m in mins]
        v = vents_nuit(imgs, mins, "Jupiter", ecart_min=100.0, lat_max_deg=50.0)
        lat = v["latitude_deg"]
        attendu = -math.radians(0.45 / 3600.0) * 71492e3 * math.cos(math.radians(20.0))
        self.assertGreaterEqual(v["nb_paires"], 3)
        self.assertAlmostEqual(float(np.median(v["vent_m_s"][(lat > 16) & (lat < 24)])), attendu, delta=50.0)
        self.assertLess(abs(float(np.median(v["vent_m_s"][(np.abs(lat) < 50) & ~((lat > 12) & (lat < 28))]))), 50.0)


    def test_orientation_du_pole(self):
        # Les images réelles n'ont pas le pôle en haut (Hubble : bandes à ~45°). L'angle mesuré sur les
        # bandes doit redonner un profil aussi contrasté que l'image droite.
        import cv2
        img, (c, _, _) = rendre_disque(0.0)
        droite = np.nanstd(profil_meridien(projeter_cylindrique(img, 0.0, APLAT, 720, 360, 0.0))["luminosite"][90:270])
        for rot in (25.0, -40.0):
            tourne = cv2.warpAffine(img, cv2.getRotationMatrix2D((c, c), rot, 1.0), img.shape[::-1])
            self.assertAlmostEqual(estimer_angle_pole(tourne), -rot, delta=1.5)
            prof = profil_meridien(projeter_cylindrique(tourne, 0.0, APLAT, 720, 360))["luminosite"][90:270]
            self.assertGreater(np.nanstd(prof), 0.85 * droite)


    def test_derotation_pole_incline(self):
        # Deux images à 20 min d'écart, pôle incliné de 40° (comme sur Hubble) : la dérotation doit
        # retrouver le sens de rotation et rapprocher la seconde image de la première.
        import cv2
        from graviton_planetaire.traitement import deroter_vers
        rot = cv2.getRotationMatrix2D((200.0, 200.0), 40.0, 1.0)
        a = cv2.warpAffine(rendre_disque(0.0)[0], rot, (400, 400))
        b = cv2.warpAffine(rendre_disque(20.0 / 60.0)[0], rot, (400, 400))
        m = cv2.erode((a > 60).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        hp = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5) - cv2.GaussianBlur(x, (0, 0), 8.0)
        corr = lambda x: float(np.corrcoef(hp(a)[m], hp(x)[m])[0, 1])
        d, sens = deroter_vers(a, b, 20.0, PERIODE_H, APLAT)
        self.assertGreater(corr(d), corr(b) + 0.2)


if __name__ == "__main__":
    unittest.main()
