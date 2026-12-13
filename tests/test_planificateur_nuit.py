"""Tests unitaires du planificateur de nuit multi-cibles (`planificateur_nuit.py`)."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from graviton_planetaire.geometrie_ciel import temps_sideral_local_deg
from graviton_planetaire.planificateur_nuit import (
    CiblePlanification,
    masse_air_pickering,
    planifier_nuit_complete,
)
from graviton_planetaire.roue_focale import profils_focale_defaut


class TestPlanificateurNuit(unittest.TestCase):
    def test_masse_air_pickering_au_zenith_et_sous_horizon(self):
        self.assertIsNone(masse_air_pickering(-1.0))
        self.assertIsNone(masse_air_pickering(0.0))
        self.assertAlmostEqual(masse_air_pickering(90.0), 1.0, delta=0.005)
        self.assertAlmostEqual(masse_air_pickering(30.0), 1.995, delta=0.03)

    def test_plan_nuit_gere_meridien_adc_actif_vs_neutre_et_roue_focale(self):
        lat, lon = 45.0, 5.0
        debut = datetime(2026, 12, 11, 21, 0, 0, tzinfo=timezone.utc)
        # Place Jupiter 1,5 h à l'Est du méridien au début de la nuit -> transit garanti pendant la session !
        lst0_h = temps_sideral_local_deg(debut, lon) / 15.0
        ra_jupiter_h = (lst0_h + 1.5) % 24.0
        ra_m42_h = (lst0_h - 0.5) % 24.0

        cibles = [
            CiblePlanification(
                nom="Jupiter",
                type_cible="planete",
                ra_heures=ra_jupiter_h,
                dec_deg=20.0,
                filtres=("UV/IR-Cut", "IR685", "CH4"),
                priorite=2,
                hauteur_min_deg=20.0,
                seeing_arcsec_estime=1.2,
            ),
            CiblePlanification(
                nom="M42",
                type_cible="nebuleuse",
                ra_heures=ra_m42_h,
                dec_deg=-5.0,
                filtres=("L-Quad",),
                priorite=1,
                hauteur_min_deg=20.0,
            ),
        ]

        # Valide la Barlow sur ciel pour vérifier le basculement automatique en bon seeing
        profils = profils_focale_defaut()
        profils["Barlow"].valide_sur_ciel = True

        with tempfile.TemporaryDirectory() as tmp:
            plan = planifier_nuit_complete(
                cibles,
                latitude_deg=lat,
                longitude_est_deg=lon,
                debut_utc=debut,
                duree_heures=3.5,
                pas_minutes=15,
                duree_calibrations_min=20,
                profils_focale=profils,
                origine="simulation",
                dossier_export=tmp,
            )

            self.assertEqual(plan.origine, "simulation")
            self.assertGreaterEqual(plan.nb_creneaux_observation, 10)
            self.assertEqual(plan.nb_bascules_meridien, 1)

            obs_jup = [c for c in plan.creneaux if c.action == "observation" and c.cible == "Jupiter"]
            self.assertGreater(len(obs_jup), 5)
            # Planétaire couleur UV/IR-Cut -> ADC actif + Barlow en bon seeing (1,2")
            self.assertTrue(all(c.adc_mode == "actif" for c in obs_jup))
            self.assertTrue(all(c.position_roue_focale == "Barlow" for c in obs_jup))
            self.assertEqual(plan.creneaux[-1].action, "calibrations_fin_nuit")

            # Exports JSON + Markdown présents et cohérents
            p_json = Path(tmp) / "plan_nuit.json"
            p_md = Path(tmp) / "plan_nuit.md"
            self.assertTrue(p_json.is_file())
            self.assertTrue(p_md.is_file())
            data = json.loads(p_json.read_text(encoding="utf-8"))
            self.assertEqual(data["nb_bascules_meridien"], 1)
            self.assertIn("bascule_meridien", p_md.read_text(encoding="utf-8"))

    def test_cible_ciel_profond_et_ir685_imposent_adc_neutre_et_cible_sous_horizon_attend(self):
        debut = datetime(2026, 12, 11, 22, 0, 0, tzinfo=timezone.utc)
        cible_sud = CiblePlanification(
            nom="ObjSud",
            type_cible="galaxie",
            ra_heures=0.0,
            dec_deg=-75.0,  # jamais visible à +45°N
            filtres=("L-Quad",),
        )
        plan_attente = planifier_nuit_complete(
            [cible_sud],
            latitude_deg=45.0,
            longitude_est_deg=2.0,
            debut_utc=debut,
            duree_heures=1.0,
            pas_minutes=20,
            duree_calibrations_min=0,
        )
        self.assertEqual(plan_attente.nb_creneaux_observation, 0)
        self.assertTrue(all(c.action == "attente_horizon" for c in plan_attente.creneaux))

        # Cible planétaire en filtre IR685 seul -> ADC forcément neutre
        lst0_h = temps_sideral_local_deg(debut, 2.0) / 15.0
        cible_ir = CiblePlanification(
            nom="Jupiter_IR",
            type_cible="planete",
            ra_heures=lst0_h,
            dec_deg=20.0,
            filtres=("IR685", "CH4"),
        )
        plan_ir = planifier_nuit_complete(
            [cible_ir],
            latitude_deg=45.0,
            longitude_est_deg=2.0,
            debut_utc=debut,
            duree_heures=1.0,
            pas_minutes=30,
            duree_calibrations_min=0,
        )
        obs = [c for c in plan_ir.creneaux if c.action == "observation"]
        self.assertGreaterEqual(len(obs), 1)
        self.assertTrue(all(c.adc_mode == "neutre" for c in obs))


if __name__ == "__main__":
    unittest.main()
