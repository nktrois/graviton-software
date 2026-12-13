"""Tests unitaires du calibrateur de butées dures EQ5 (`simulateur_enveloppe_eq5.py`)."""

import json
from pathlib import Path
import tempfile
import unittest

from graviton_planetaire.simulateur_enveloppe_eq5 import (
    PAS_PAR_DEG_EQ5,
    calibrer_butees_depuis_bague_verte,
    generer_bloc_config_h,
    main as cli_main,
    simuler_campagne_adversariale_butees,
)


class TestSimulateurEnveloppeEQ5(unittest.TestCase):
    def test_calibration_et_distances_freinage_64x_128x_360x(self):
        cfg = calibrer_butees_depuis_bague_verte(-110.0, +115.0, marge_securite_deg=5.0, origine="simulation_tbd")
        self.assertEqual(cfg.butee_ra_min_deg, -105.0)
        self.assertEqual(cfg.butee_ra_max_deg, +110.0)
        self.assertEqual(cfg.butee_ra_min_pas, int(round(-105.0 * PAS_PAR_DEG_EQ5)))
        self.assertEqual(cfg.butee_ra_max_pas, int(round(+110.0 * PAS_PAR_DEG_EQ5)))

        freins = {f.multiplicateur_x: f.distance_freinage_deg for f in cfg.freinages}
        self.assertAlmostEqual(freins[64], 0.119, delta=0.01)
        self.assertAlmostEqual(freins[128], 0.477, delta=0.02)
        # À 360× (vitesse max validée sur banc laser le 09/12), la distance de freinage atteint ~3,77° !
        self.assertAlmostEqual(freins[360], 3.77, delta=0.05)

    def test_campagne_adversariale_100pct_confinement_meme_a_360x_et_spoofing_cm(self):
        cfg = calibrer_butees_depuis_bague_verte(-108.0, +112.0, marge_securite_deg=5.0)
        camp = simuler_campagne_adversariale_butees(cfg)
        self.assertTrue(camp.confinement_100pct)
        self.assertEqual(camp.nb_violations_butee, 0)
        self.assertEqual(camp.nb_violations_horizon, 0)
        self.assertGreaterEqual(camp.angle_min_atteint_deg, cfg.butee_ra_min_deg)
        self.assertLessEqual(camp.angle_max_atteint_deg, cfg.butee_ra_max_deg)

    def test_export_bloc_config_h_et_cli(self):
        cfg = calibrer_butees_depuis_bague_verte(-100.0, +105.0, marge_securite_deg=5.0, origine="simulation_tbd")
        bloc = generer_bloc_config_h(cfg)
        self.assertIn("[TBD]", bloc)
        self.assertIn("BUTEE_RA_MIN_DEG = -95.00f;", bloc)
        self.assertIn("BUTEE_RA_MAX_DEG = 100.00f;", bloc)

        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(["--est", "-100", "--ouest", "105", "--marge", "5", "--sortie", tmp])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "butees_config_extrait.h").is_file())
            data = json.loads((Path(tmp) / "calibration_butees_eq5.json").read_text(encoding="utf-8"))
            self.assertTrue(data["campagne"]["confinement_100pct"])


if __name__ == "__main__":
    unittest.main()
