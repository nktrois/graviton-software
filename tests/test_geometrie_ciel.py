"""Tests unitaires d'astronomie sphérique hors-ligne (`geometrie_ciel.py`)."""

from datetime import datetime, timezone
import unittest

from graviton_planetaire.geometrie_ciel import (
    CibleAstronomique,
    coordonnees_horizontales,
    planifier_fenetres_cibles,
    temps_sideral_local_deg,
)


class TestGeometrieCiel(unittest.TestCase):
    def test_etoile_au_zenith_et_polaire_a_latitude(self):
        dt = datetime(2026, 12, 10, 22, 0, 0, tzinfo=timezone.utc)
        lat = 48.0
        lon = 2.0
        lst_h = temps_sideral_local_deg(dt, lon) / 15.0

        # Cible au zénith exact (RA = LST, Dec = lat) -> hauteur = 90°, HA = 0
        zen = coordonnees_horizontales(lst_h, lat, lat, lon, dt)
        self.assertAlmostEqual(zen.hauteur_deg, 90.0, delta=0.01)
        self.assertAlmostEqual(zen.angle_horaire_h, 0.0, delta=1e-4)
        self.assertTrue(zen.au_dessus_horizon)

        # Pôle Nord céleste (Dec = +90°) -> hauteur = latitude exacte, azimut ~ 0° (Nord)
        pol = coordonnees_horizontales(0.0, 90.0, lat, lon, dt)
        self.assertAlmostEqual(pol.hauteur_deg, lat, delta=0.01)
        self.assertTrue(pol.azimut_deg < 1.0 or pol.azimut_deg > 359.0)

    def test_angle_parallactique_nul_au_meridien_et_antisymetrique(self):
        dt = datetime(2026, 12, 10, 22, 0, 0, tzinfo=timezone.utc)
        lat, lon = 45.0, 2.0
        lst_h = temps_sideral_local_deg(dt, lon) / 15.0

        # Cible au méridien au sud du zénith (Dec = +15° < lat = 45°) -> q = 0°, azimut = 180° (Sud)
        mer = coordonnees_horizontales(lst_h, 15.0, lat, lon, dt)
        self.assertAlmostEqual(mer.angle_parallactique_deg, 0.0, delta=0.01)
        self.assertAlmostEqual(mer.azimut_deg, 180.0, delta=0.05)
        self.assertAlmostEqual(mer.hauteur_deg, 90.0 - (lat - 15.0), delta=0.02)
        self.assertEqual(mer.cote_pied_attendu, "W")

        # Symétrie Est (-2 h) / Ouest (+2 h) -> même hauteur, angles parallactiques opposés
        est = coordonnees_horizontales((lst_h + 2.0) % 24.0, 15.0, lat, lon, dt)
        ouest = coordonnees_horizontales((lst_h - 2.0) % 24.0, 15.0, lat, lon, dt)
        self.assertAlmostEqual(est.hauteur_deg, ouest.hauteur_deg, delta=0.01)
        self.assertAlmostEqual(est.angle_parallactique_deg, -ouest.angle_parallactique_deg, delta=0.01)
        self.assertEqual(est.cote_pied_attendu, "W")
        self.assertEqual(ouest.cote_pied_attendu, "E")

    def test_planification_nuit_detecte_culmination_bascule_et_cible_sous_horizon(self):
        dt0 = datetime(2026, 12, 10, 20, 0, 0, tzinfo=timezone.utc)
        lat, lon = 47.0, 2.0
        lst0_h = temps_sideral_local_deg(dt0, lon) / 15.0

        cibles = [
            # Passe au méridien ~2 h après dt0
            CibleAstronomique("Jupiter_sim", "planete", (lst0_h + 2.0) % 24.0, 20.0),
            # Cible australe toujours sous l'horizon à lat = +47° (Dec = -65°)
            CibleAstronomique("Australe_invisible", "galaxie", lst0_h, -65.0),
        ]
        fens = planifier_fenetres_cibles(cibles, lat_deg=lat, longitude_est_deg=lon, dt_debut_utc=dt0, duree_heures=5.0)
        self.assertTrue(fens[0].observable)
        self.assertIsNotNone(fens[0].bascule_meridien_utc)
        self.assertAlmostEqual(fens[0].hauteur_max_deg, 90.0 - (lat - 20.0), delta=0.5)

        self.assertFalse(fens[1].observable)
        self.assertLess(fens[1].hauteur_max_deg, 0.0)


if __name__ == "__main__":
    unittest.main()
