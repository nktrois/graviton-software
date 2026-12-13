"""Tests en simulation pure du modèle de butées mécaniques en dur EQ5 (`docs/PROPOSITION_BUTEES.md`).

NOTE : Les bornes angulaires utilisées ici (`±105,0°`) sont des valeurs SYNTHÉTIQUES DE SIMULATION
pour valider les lois de freinage, le compteur mécanique `pas_meca` indépendant de `:CM#`, la limite
d'horizon `>= 0°` et l'impossibilité de contournement par une future IA. Les vraies bornes physiques
`BUTEE_RA_MIN_DEG` / `BUTEE_RA_MAX_DEG` restent `[TBD]` en attente des 2 relevés AD sur bague verte.
Aucune commande matérielle n'est envoyée.
"""

from dataclasses import dataclass
import math
import unittest

PAS_PAR_TOUR_EQ5 = 144 * 200 * 64        # 1 843 200 micropas/tour (1/64 natif TMC2209)
PAS_PAR_DEG_EQ5 = PAS_PAR_TOUR_EQ5 / 360.0
V_SID_DEG_S = 360.0 / 86164.0905          # 0,004178 °/s


def distance_freinage_deg(vitesse_deg_s: float, accel_deg_s2: float) -> float:
    if accel_deg_s2 <= 0:
        raise ValueError("L'accélération de freinage doit être > 0.")
    return (vitesse_deg_s * vitesse_deg_s) / (2.0 * accel_deg_s2)


@dataclass
class ModeleButeesEQ5:
    """Modèle fidèle de la couche firmware inviolable spécifiée dans `docs/PROPOSITION_BUTEES.md`."""

    butee_ra_min_deg: float = -105.0      # [TBD] valeur synthétique de simulation uniquement
    butee_ra_max_deg: float = +105.0      # [TBD] valeur synthétique de simulation uniquement
    marge_arret_deg: float = 0.5          # marge fixe en plus de v²/(2a)
    horizon_min_deg: float = 0.0          # interdit strictement de pointer sous l'horizon
    vitesse_max_deg_s: float = 64.0 * V_SID_DEG_S  # 64× = 0,267 °/s (vitesses-monture 0.3.5)
    accel_deg_s2: float = 0.3             # rampe douce 0,3 °/s² (GoTo et manuel)

    pas_meca_ra: float = 0.0              # compteur mécanique pur (JAMAIS modifié par :CM#)
    decalage_sync_ra_deg: float = 0.0     # seul offset modifié par :CM# (coordonnées ciel)
    vitesse_ra_deg_s: float = 0.0
    butee_atteinte: bool = False

    @property
    def angle_meca_ra_deg(self) -> float:
        return self.pas_meca_ra / PAS_PAR_DEG_EQ5

    @property
    def ra_ciel_deg(self) -> float:
        return (self.angle_meca_ra_deg + self.decalage_sync_ra_deg) % 360.0

    def synchroniser_cm(self, ra_ciel_voulue_deg: float) -> None:
        """Simule `:CM#` : recale le ciel SANS jamais altérer le compteur mécanique `pas_meca_ra`."""
        self.decalage_sync_ra_deg = float(ra_ciel_voulue_deg) - self.angle_meca_ra_deg

    def autoriser_goto(self, cible_meca_ra_deg: float, hauteur_cible_deg: float) -> tuple[bool, str]:
        if float(hauteur_cible_deg) < self.horizon_min_deg:
            return False, "refus horizon (< 0°)"
        if not (self.butee_ra_min_deg <= float(cible_meca_ra_deg) <= self.butee_ra_max_deg):
            return False, "refus butée mécanique AD"
        return True, "ok"

    def pas_simulation(self, consigne_vitesse_deg_s: float, dt_s: float = 0.02) -> None:
        """Intègre 1 pas de temps avec rampe douce 0,3 °/s² et freinage anticipé inviolable."""
        v_cmd = max(-self.vitesse_max_deg_s, min(self.vitesse_max_deg_s, float(consigne_vitesse_deg_s)))
        ang = self.angle_meca_ra_deg
        d_frein = distance_freinage_deg(abs(self.vitesse_ra_deg_s), self.accel_deg_s2)

        # Zone de freinage anticipé ou butée dépassée : interdit d'aller plus loin, autorise toujours le dégagement
        if v_cmd > 0 and (ang + d_frein + self.marge_arret_deg >= self.butee_ra_max_deg):
            v_cmd = 0.0
            self.butee_atteinte = True
        elif v_cmd < 0 and (ang - d_frein - self.marge_arret_deg <= self.butee_ra_min_deg):
            v_cmd = 0.0
            self.butee_atteinte = True
        elif (self.butee_ra_min_deg + self.marge_arret_deg) < ang < (self.butee_ra_max_deg - self.marge_arret_deg):
            self.butee_atteinte = False

        # Rampe d'accélération / décélération bornée à accel_deg_s2
        dv_max = self.accel_deg_s2 * dt_s
        dv = max(-dv_max, min(dv_max, v_cmd - self.vitesse_ra_deg_s))
        self.vitesse_ra_deg_s += dv
        self.pas_meca_ra += self.vitesse_ra_deg_s * dt_s * PAS_PAR_DEG_EQ5

        # Verrou dur absolu : même une vitesse résiduelle ne franchit jamais la butée physique
        if self.angle_meca_ra_deg >= self.butee_ra_max_deg and self.vitesse_ra_deg_s > 0:
            self.pas_meca_ra = self.butee_ra_max_deg * PAS_PAR_DEG_EQ5
            self.vitesse_ra_deg_s = 0.0
            self.butee_atteinte = True
        elif self.angle_meca_ra_deg <= self.butee_ra_min_deg and self.vitesse_ra_deg_s < 0:
            self.pas_meca_ra = self.butee_ra_min_deg * PAS_PAR_DEG_EQ5
            self.vitesse_ra_deg_s = 0.0
            self.butee_atteinte = True


class TestModeleButeesEQ5(unittest.TestCase):
    def test_cinematique_freinage_64x_et_128x(self):
        v64 = 64.0 * V_SID_DEG_S
        d64 = distance_freinage_deg(v64, 0.3)
        t64 = v64 / 0.3
        self.assertAlmostEqual(d64, 0.119, delta=0.003)
        self.assertAlmostEqual(d64 * PAS_PAR_DEG_EQ5, 610, delta=15)
        self.assertAlmostEqual(t64, 0.89, delta=0.02)

        v128 = 128.0 * V_SID_DEG_S
        d128 = distance_freinage_deg(v128, 0.3)
        self.assertAlmostEqual(d128, 0.476, delta=0.008)

    def test_sync_cm_ne_peut_pas_tromper_compteur_mecanique(self):
        m = ModeleButeesEQ5(butee_ra_min_deg=-105.0, butee_ra_max_deg=+105.0)
        # Amène l'axe près de +100° mécanique
        m.pas_meca_ra = 100.0 * PAS_PAR_DEG_EQ5
        # Une IA défaillante tente de réinitialiser le ciel à 0° par :CM# pour continuer vers +X
        m.synchroniser_cm(0.0)
        self.assertAlmostEqual(m.ra_ciel_deg, 0.0, places=4)
        self.assertAlmostEqual(m.angle_meca_ra_deg, 100.0, places=4)

        # Pousse à pleine vitesse 64× vers +X pendant 40 s : doit freiner et s'arrêter STRICTEMENT <= 105,0°
        for _ in range(2000):
            m.pas_simulation(+m.vitesse_max_deg_s, dt_s=0.02)
        self.assertTrue(m.butee_atteinte)
        self.assertLessEqual(m.angle_meca_ra_deg, 105.0)
        self.assertAlmostEqual(m.vitesse_ra_deg_s, 0.0, places=4)

        # Le recul en sens inverse (-X) reste immédiatement possible pour dégager la monture
        ang_butee = m.angle_meca_ra_deg
        for _ in range(200):
            m.pas_simulation(-m.vitesse_max_deg_s, dt_s=0.02)
        self.assertLess(m.angle_meca_ra_deg, ang_butee - 0.5)

    def test_refus_goto_hors_butees_et_sous_horizon(self):
        m = ModeleButeesEQ5(butee_ra_min_deg=-105.0, butee_ra_max_deg=+105.0)
        ok_ok, _ = m.autoriser_goto(45.0, 25.0)
        self.assertTrue(ok_ok)

        ok_sol, msg_sol = m.autoriser_goto(20.0, -5.0)
        self.assertFalse(ok_sol)
        self.assertIn("horizon", msg_sol)

        ok_butee, msg_butee = m.autoriser_goto(120.0, 30.0)
        self.assertFalse(ok_butee)
        self.assertIn("butée", msg_butee)

        # Aucune méthode runtime de désactivation des butées ne doit exister
        for nom in ("desactiver_butees", "bypass_butees", "set_butees_off"):
            self.assertFalse(hasattr(m, nom))


if __name__ == "__main__":
    unittest.main()
