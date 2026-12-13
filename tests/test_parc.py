"""Position de départ (contrepoids en bas, tube vers le pôle) et parcage."""

import datetime
import unittest

from graviton_planetaire.catalogue_ciel import temps_sideral_local_deg
from graviton_planetaire.monture import Monture, MontureLX200, MontureSimulee

LON = 2.0


class LX200Factice(MontureLX200):
    """Pilote LX200 sans port série : on choisit ce que la monture répond."""

    def __init__(self, connait_hf: bool, connait_hp: bool):
        self.envoyes, self.syncs, self.gotos = [], [], []
        self.connait_hf, self.connait_hp = connait_hf, connait_hp
        self.dec = 10.0

    def _cmd(self, texte, attente=""):
        self.envoyes.append(texte)
        if texte == "hF" and self.connait_hf:
            self.dec = 90.0
        if texte == "hP":
            if not self.connait_hp:
                raise IOError("pas de réponse")
            return "1"
        return ""

    def position(self):
        return 123.0, self.dec

    def synchroniser(self, ra, dec):
        self.syncs.append((ra, dec))

    def aller_a(self, ra, dec):
        self.gotos.append((ra, dec))


class TestParc(unittest.TestCase):
    def test_coordonnees_depart(self):
        t = datetime.datetime(2026, 11, 28, 22, 0, tzinfo=datetime.timezone.utc)
        ra, dec = Monture.coordonnees_depart(LON, t)
        self.assertEqual(dec, 90.0)
        self.assertAlmostEqual(ra, (temps_sideral_local_deg(LON, t) + 90.0) % 360.0)

    def test_simulee(self):
        m = MontureSimulee(200.0, 30.0, vitesse_slew_deg_s=500.0, longitude_deg=LON, limite_meridien_deg=-180.0)
        m.aller_a(200.0, 30.0)
        m.attendre()
        self.assertEqual(m.cote_pilier(), "est")
        m.position_depart(LON)
        self.assertEqual(m.cote_pilier(), "ouest")
        self.assertAlmostEqual(m.position()[1], 90.0)
        m.synchroniser(200.0, 30.0)
        self.assertFalse(m.parquer(LON))       # c'est à l'appelant de couper le suivi
        m.attendre()
        self.assertAlmostEqual(m.position()[1], 90.0, places=3)

    def test_lx200_qui_connait_hf_et_hp(self):
        m = LX200Factice(True, True)
        m.position_depart(LON)
        self.assertEqual(m.envoyes, ["hF"])
        self.assertEqual(m.syncs, [])
        self.assertTrue(m.parquer(LON))
        self.assertEqual(m.gotos, [])

    def test_lx200_ancienne(self):
        m = LX200Factice(False, False)
        m.position_depart(LON)
        self.assertEqual(len(m.syncs), 1)
        self.assertEqual(m.syncs[0][1], 90.0)
        self.assertFalse(m.parquer(LON))
        self.assertEqual(m.gotos[0][1], 90.0)


if __name__ == "__main__":
    unittest.main()
