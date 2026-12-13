"""Mise en station en trois points : axe retrouvé sur une monture mal réglée, puis suivi du réglage."""

import math
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from graviton_planetaire.catalogue_ciel import temps_sideral_local_deg
from graviton_planetaire.mise_en_station import (OMEGA_SIDERAL_DEG_S, SuiviReglage, _rotation, hauteur_azimut_de,
                                                 mesurer_axe, pole_horizontal, sens_rotation_ciel,
                                                 vecteur_horizontal)

LAT, LON = 45.0, 2.0
T0 = datetime(2026, 11, 28, 21, 0, tzinfo=timezone.utc)


def radec_depuis_local(v, moment):
    h, a = hauteur_azimut_de(v)
    h, a, lat = math.radians(h), math.radians(a), math.radians(LAT)
    dec = math.asin(math.sin(lat) * math.sin(h) + math.cos(lat) * math.cos(h) * math.cos(a))
    ah = math.atan2(-math.sin(a) * math.cos(h), math.cos(lat) * math.sin(h) - math.sin(lat) * math.cos(h) * math.cos(a))
    ra = (temps_sideral_local_deg(LON, moment) - math.degrees(ah)) % 360.0
    return ra, math.degrees(dec)


def monture_mal_reglee(d_haut_arcmin, d_az_arcmin):
    """Axe AD décalé du pôle vrai : + en hauteur = trop haut, + en azimut = vers l'est."""
    h_pole, _ = hauteur_azimut_de(pole_horizontal(LAT, False))
    return vecteur_horizontal(h_pole + d_haut_arcmin / 60.0, (d_az_arcmin / 60.0) / math.cos(math.radians(h_pole)))


class TestMiseEnStation(unittest.TestCase):
    def _trois_points(self, axe, dec_visee=40.0):
        signe = sens_rotation_ciel(LAT)
        # visée initiale à (90° - dec) de l'axe, vers le sud-est
        perp = np.cross(axe, [0.0, 0.0, 1.0])
        perp /= np.linalg.norm(perp)
        p0 = _rotation(perp, math.radians(90.0 - dec_visee)) @ axe
        points = []
        for k, decal_ad in enumerate((0.0, 30.0, 60.0)):
            t = T0 + timedelta(seconds=90 * k)
            angle = signe * math.radians(OMEGA_SIDERAL_DEG_S * 90 * k) + math.radians(decal_ad)
            v = _rotation(axe, angle) @ p0
            points.append((*radec_depuis_local(v, t), t))
        return points, p0, signe

    def test_axe_retrouve(self):
        for dh, da in ((20.0, -30.0), (-45.0, 12.0), (0.0, 0.0), (90.0, 120.0)):
            axe = monture_mal_reglee(dh, da)
            points, _, _ = self._trois_points(axe)
            e = mesurer_axe(points, LAT, LON, refraction=False)
            self.assertAlmostEqual(e.hauteur_arcmin, dh, delta=0.3)
            self.assertAlmostEqual(e.azimut_arcmin, da, delta=0.3)
            self.assertAlmostEqual(e.rayon_deg, 50.0, delta=0.5)

    def test_reglage_suivi(self):
        axe = monture_mal_reglee(25.0, -40.0)
        points, p0, signe = self._trois_points(axe)
        e = mesurer_axe(points, LAT, LON, refraction=False)
        suivi = SuiviReglage(e, points[-1], LAT, LON, refraction=False)
        # On corrige complètement : rotation qui ramène l'axe sur le pôle (vis de hauteur puis d'azimut).
        pole = pole_horizontal(LAT, False)
        h_axe, az_axe = hauteur_azimut_de(axe)
        h_pole, _ = hauteur_azimut_de(pole)
        r = _rotation(np.array([0, 0, 1.0]), math.radians(az_axe)) @ \
            _rotation(np.array([1.0, 0, 0]), -math.radians(h_axe - h_pole))
        self.assertLess(math.degrees(math.acos(min(1, float(np.dot(r @ axe, pole))))) * 60, 0.5)
        t3 = points[-1][2]
        t4 = t3 + timedelta(seconds=120)
        v3 = _rotation(axe, signe * math.radians(OMEGA_SIDERAL_DEG_S * 0)) @ \
            _rotation(axe, math.radians(60.0) + signe * math.radians(OMEGA_SIDERAL_DEG_S * 180)) @ p0
        v4_sans = _rotation(axe, signe * math.radians(OMEGA_SIDERAL_DEG_S * 120)) @ v3
        v4 = r @ v4_sans
        e2 = suivi.mettre_a_jour(*radec_depuis_local(v4, t4), t4)
        self.assertLess(e2.totale_arcmin, 1.0)

    def test_refraction_releve_le_pole(self):
        self.assertGreater(hauteur_azimut_de(pole_horizontal(LAT, True))[0], LAT + 0.01)


if __name__ == "__main__":
    unittest.main()
