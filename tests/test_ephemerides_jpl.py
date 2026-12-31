"""Soleil, Lune et planètes comparés à JPL Horizons (positions apparentes, centre de la Terre).

Jusque-là, les jours étaient comptés depuis J2000.0 au lieu du jour zéro de ces formules : la Lune était à 20 degrés de sa place.
"""
import datetime as dt
import unittest

from graviton_planetaire.ephemerides import coordonnees_cible, separation_deg

PLACES = {
    "Soleil": [('2026-11-08T03:00:00+00:00', 223.2508, -16.544), ('2027-05-12T03:00:00+00:00', 48.7637, 18.0561), ('2027-11-13T03:00:00+00:00', 228.059, -17.8721)],
    "Lune": [('2026-11-08T03:00:00+00:00', 208.4579, -16.5456), ('2027-05-12T03:00:00+00:00', 129.7041, 19.1982), ('2027-11-13T03:00:00+00:00', 33.684, 18.8358)],
    "Mercure": [('2026-11-08T03:00:00+00:00', 215.8482, -13.4006), ('2027-05-12T03:00:00+00:00', 63.7456, 23.1003), ('2027-11-13T03:00:00+00:00', 212.8866, -11.2202)],
    "Vénus": [('2026-11-08T03:00:00+00:00', 200.6514, -12.0203), ('2027-05-12T03:00:00+00:00', 25.3246, 8.7616), ('2027-11-13T03:00:00+00:00', 253.2461, -23.4081)],
    "Mars": [('2026-11-08T03:00:00+00:00', 145.0765, 15.7933), ('2027-05-12T03:00:00+00:00', 151.8627, 13.4607), ('2027-11-13T03:00:00+00:00', 259.6016, -24.0304)],
    "Jupiter": [('2026-11-08T03:00:00+00:00', 147.6527, 13.8183), ('2027-05-12T03:00:00+00:00', 141.0108, 16.2885), ('2027-11-13T03:00:00+00:00', 173.36, 4.031)],
    "Saturne": [('2026-11-08T03:00:00+00:00', 9.1959, 1.0637), ('2027-05-12T03:00:00+00:00', 21.0861, 6.4239), ('2027-11-13T03:00:00+00:00', 21.7989, 6.1897)],
    "Uranus": [('2026-11-08T03:00:00+00:00', 62.4628, 20.8742), ('2027-05-12T03:00:00+00:00', 62.9545, 21.0008), ('2027-11-13T03:00:00+00:00', 66.9318, 21.6524)],
    "Neptune": [('2026-11-08T03:00:00+00:00', 2.3451, -0.5219), ('2027-05-12T03:00:00+00:00', 5.829, 1.033), ('2027-11-13T03:00:00+00:00', 4.3762, 0.3115)],
}


LUNE_DU_SOL = {                                       # vue de deux observatoires : Palomar et La Silla
    (33.3541, 243.1375): [('2026-10-02T03:00:00+00:00', 79.2758, 27.1049), ('2026-12-16T15:00:00+00:00', 348.0511, -3.3528), ('2027-03-02T03:00:00+00:00', 272.3763, -27.4453), ('2027-05-16T15:00:00+00:00', 186.5353, -7.819), ('2027-07-31T03:00:00+00:00', 95.3153, 25.6787)],
    (-29.2588, 289.2663): [('2026-10-02T03:00:00+00:00', 79.6523, 28.27), ('2026-12-16T15:00:00+00:00', 348.4866, -2.4243), ('2027-03-02T03:00:00+00:00', 273.0259, -26.6949), ('2027-05-16T15:00:00+00:00', 187.1735, -6.843), ('2027-07-31T03:00:00+00:00', 96.0211, 26.5098)],
}


class TestJPL(unittest.TestCase):
    def test_la_lune_vue_du_sol(self):
        for site, L in LUNE_DU_SOL.items():
            for jour, ra, dec in L:
                m = dt.datetime.fromisoformat(jour)
                self.assertLess(separation_deg(*coordonnees_cible("Lune", m, site), ra, dec) * 60, 6, (site, jour))
            self.assertGreater(max(separation_deg(*coordonnees_cible("Lune", dt.datetime.fromisoformat(j)), r, d) * 60 for j, r, d in L), 30)      # sans le site : à côté de l'image

    def test_a_quelques_minutes_d_arc(self):
        for nom, L in PLACES.items():
            for jour, ra, dec in L:
                ecart = separation_deg(*coordonnees_cible(nom, dt.datetime.fromisoformat(jour)), ra, dec) * 60
                self.assertLess(ecart, 6 if nom == "Lune" else 2.5, (nom, jour))


if __name__ == "__main__":
    unittest.main()
