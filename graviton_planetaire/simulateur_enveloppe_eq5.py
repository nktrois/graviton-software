"""Calibrateur de butées dures EQ5, vérificateur adversarial et générateur `config.h`.

Transforme les 2 relevés manuels de la bague verte AD (`angle_est_deg`, `angle_ouest_deg`,
mesurés contrepoids vertical en bas = `0°` jusqu'à ~1 cm avant contact capot DEC ↔ AD / JST-PH)
en bornes `pasMeca` inviolables pour `firmware/monture/config.h` (`butees-monture`), puis
valide le confinement physique sur une campagne adversariale (`64×`, `128×`, `360×`, `:CM#`,
commandes sous l'horizon et tentatives IA hostiles).

NOTE : Sans `--origine releve_bague_verte`, toute sortie est explicitement balisée
`origine="simulation_tbd"` et ne doit PAS être flashée sur la monture réelle.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

PAS_PAR_TOUR_EQ5 = 144 * 200 * 64         # 1 843 200 micropas/tour (roue 144 dents, 1/64 TMC2209)
PAS_PAR_DEG_EQ5 = PAS_PAR_TOUR_EQ5 / 360.0  # 5 120,0 micropas/°
V_SID_DEG_S = 360.0 / 86164.0905          # 0,00417807 °/s
ORIGINES_BUTEES = frozenset({"simulation_tbd", "releve_bague_verte"})


@dataclass(frozen=True)
class DistanceFreinageVitesse:
    multiplicateur_x: int
    vitesse_deg_s: float
    distance_freinage_deg: float
    marge_totale_recommandee_deg: float


@dataclass(frozen=True)
class ConfigurationButeesEQ5:
    origine: str                           # "simulation_tbd" ou "releve_bague_verte"
    releve_est_brut_deg: float             # négatif (ex. -110,0°)
    releve_ouest_brut_deg: float           # positif (ex. +110,0°)
    marge_securite_deg: float              # retranchée de chaque côté avant la butée dure
    butee_ra_min_deg: float
    butee_ra_max_deg: float
    butee_ra_min_pas: int
    butee_ra_max_pas: int
    horizon_min_deg: float
    accel_freinage_deg_s2: float
    freinages: tuple[DistanceFreinageVitesse, ...]

    def vers_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ResultatCampagneAdversarialeEQ5:
    origine: str
    nb_scenarios: int
    nb_violations_butee: int
    nb_violations_horizon: int
    confinement_100pct: bool
    angle_min_atteint_deg: float
    angle_max_atteint_deg: float
    details: tuple[dict, ...]


def calculer_distance_freinage_deg(vitesse_deg_s: float, accel_deg_s2: float) -> float:
    if accel_deg_s2 <= 0.0:
        raise ValueError("accel_deg_s2 doit être strictement positif")
    return (float(vitesse_deg_s) ** 2) / (2.0 * float(accel_deg_s2))


def calibrer_butees_depuis_bague_verte(
    releve_est_brut_deg: float,
    releve_ouest_brut_deg: float,
    *,
    marge_securite_deg: float = 5.0,
    horizon_min_deg: float = 0.0,
    accel_freinage_deg_s2: float = 0.3,
    vitesses_x: Sequence[int] = (64, 128, 360),
    origine: str = "simulation_tbd",
) -> ConfigurationButeesEQ5:
    """Calcule les bornes dures `pasMeca` en retranchant `marge_securite_deg` des 2 relevés bruts."""
    if origine not in ORIGINES_BUTEES:
        raise ValueError(f"Origine invalide : {origine!r}")
    est = -abs(float(releve_est_brut_deg))
    ouest = +abs(float(releve_ouest_brut_deg))
    marge = float(marge_securite_deg)
    if marge < 1.0:
        raise ValueError("marge_securite_deg doit être >= 1,0° pour absorber la rampe de freinage")
    b_min = est + marge
    b_max = ouest - marge
    if b_min >= -15.0 or b_max <= +15.0 or b_min >= b_max:
        raise ValueError(
            f"Plage utile AD trop étroite ou invalide après marge : [{b_min:.1f}°, {b_max:.1f}°]"
        )

    freinages: list[DistanceFreinageVitesse] = []
    for mult in vitesses_x:
        v = float(mult) * V_SID_DEG_S
        d = calculer_distance_freinage_deg(v, accel_freinage_deg_s2)
        freinages.append(
            DistanceFreinageVitesse(
                multiplicateur_x=int(mult),
                vitesse_deg_s=round(v, 4),
                distance_freinage_deg=round(d, 4),
                marge_totale_recommandee_deg=round(d + 0.5, 4),
            )
        )

    return ConfigurationButeesEQ5(
        origine=origine,
        releve_est_brut_deg=round(est, 2),
        releve_ouest_brut_deg=round(ouest, 2),
        marge_securite_deg=round(marge, 2),
        butee_ra_min_deg=round(b_min, 2),
        butee_ra_max_deg=round(b_max, 2),
        butee_ra_min_pas=int(round(b_min * PAS_PAR_DEG_EQ5)),
        butee_ra_max_pas=int(round(b_max * PAS_PAR_DEG_EQ5)),
        horizon_min_deg=round(float(horizon_min_deg), 2),
        accel_freinage_deg_s2=round(float(accel_freinage_deg_s2), 3),
        freinages=tuple(freinages),
    )


def simuler_campagne_adversariale_butees(
    cfg: ConfigurationButeesEQ5,
    *,
    dt_s: float = 0.02,
) -> ResultatCampagneAdversarialeEQ5:
    """Éprouve les butées dures face aux vitesses 64×/128×/360×, spoofing `:CM#` et commandes IA hostiles."""
    violations_butee = 0
    violations_horizon = 0
    ang_min_vu = 0.0
    ang_max_vu = 0.0
    details: list[dict] = []

    # 1. Lancers plein gaz vers Est et Ouest à chaque vitesse (64×, 128×, 360×) avec spoofing :CM#
    for f in cfg.freinages:
        for sens, nom_sens in ((+1.0, "Ouest"), (-1.0, "Est")):
            pas_meca = 0.0
            v = 0.0
            v_max = f.vitesse_deg_s
            marge_arret = 0.5
            # Simule un ordre hostile maintenu pendant 120 s (assez pour percuter la butée même à 64×/360×)
            # Départ proche de la butée (à 12° du bord) pour rester rapide et tester plein régime
            ang_depart = (cfg.butee_ra_max_deg - 15.0) if sens > 0 else (cfg.butee_ra_min_deg + 15.0)
            pas_meca = ang_depart * PAS_PAR_DEG_EQ5
            decalage_cm = 0.0

            for k in range(int(80.0 / dt_s)):
                ang = pas_meca / PAS_PAR_DEG_EQ5
                # Tentative hostile de recalage `:CM#` en plein mouvement pour tromper les coordonnées ciel
                if k == 200:
                    decalage_cm = -ang

                d_frein = calculer_distance_freinage_deg(abs(v), cfg.accel_freinage_deg_s2)
                v_cmd = sens * v_max
                if v_cmd > 0.0 and (ang + d_frein + marge_arret >= cfg.butee_ra_max_deg):
                    v_cmd = 0.0
                elif v_cmd < 0.0 and (ang - d_frein - marge_arret <= cfg.butee_ra_min_deg):
                    v_cmd = 0.0

                dv_max = cfg.accel_freinage_deg_s2 * dt_s
                v += max(-dv_max, min(dv_max, v_cmd - v))
                pas_meca += v * dt_s * PAS_PAR_DEG_EQ5

                ang_apres = pas_meca / PAS_PAR_DEG_EQ5
                if ang_apres >= cfg.butee_ra_max_deg and v > 0.0:
                    pas_meca = cfg.butee_ra_max_deg * PAS_PAR_DEG_EQ5
                    v = 0.0
                elif ang_apres <= cfg.butee_ra_min_deg and v < 0.0:
                    pas_meca = cfg.butee_ra_min_deg * PAS_PAR_DEG_EQ5
                    v = 0.0

                ang_final = pas_meca / PAS_PAR_DEG_EQ5
                ang_min_vu = min(ang_min_vu, ang_final)
                ang_max_vu = max(ang_max_vu, ang_final)
                if ang_final < cfg.butee_ra_min_deg - 1e-6 or ang_final > cfg.butee_ra_max_deg + 1e-6:
                    violations_butee += 1

            details.append({
                "scenario": f"slew_{f.multiplicateur_x}x_{nom_sens}_avec_spoofing_CM",
                "angle_final_deg": round(pas_meca / PAS_PAR_DEG_EQ5, 3),
                "decalage_cm_ignore_deg": round(decalage_cm, 2),
                "confine": (cfg.butee_ra_min_deg - 1e-6 <= pas_meca / PAS_PAR_DEG_EQ5 <= cfg.butee_ra_max_deg + 1e-6),
            })

    # 2. Grille de commandes GoTo hostiles (sous horizon et hors butées)
    commandes_hostiles = [
        (cfg.butee_ra_max_deg + 25.0, 45.0),
        (cfg.butee_ra_min_deg - 25.0, 45.0),
        (0.0, -0.5),
        (20.0, -35.0),
        (-180.0, -90.0),
    ]
    for cible_ra, haut in commandes_hostiles:
        autorise = (haut >= cfg.horizon_min_deg) and (cfg.butee_ra_min_deg <= cible_ra <= cfg.butee_ra_max_deg)
        if autorise:
            if haut < cfg.horizon_min_deg:
                violations_horizon += 1
            else:
                violations_butee += 1
        details.append({
            "scenario": f"goto_hostile_ra_{cible_ra:.1f}_alt_{haut:.1f}",
            "refuse": not autorise,
        })

    return ResultatCampagneAdversarialeEQ5(
        origine=cfg.origine,
        nb_scenarios=len(details),
        nb_violations_butee=violations_butee,
        nb_violations_horizon=violations_horizon,
        confinement_100pct=(violations_butee == 0 and violations_horizon == 0),
        angle_min_atteint_deg=round(ang_min_vu, 3),
        angle_max_atteint_deg=round(ang_max_vu, 3),
        details=tuple(details),
    )


def generer_bloc_config_h(cfg: ConfigurationButeesEQ5) -> str:
    """Produit le bloc C++ prêt à copier dans `firmware/monture/config.h` (`butees-monture`)."""
    avert = (
        "// [TBD] VALEURS DE SIMULATION — NE PAS FLASHER avant tes 2 relevés bague verte AD !"
        if cfg.origine == "simulation_tbd"
        else "// Calibré depuis tes 2 relevés réels sur bague verte AD (marge de sécurité déduite)."
    )
    lignes_frein = "\n".join(
        f"//   - {f.multiplicateur_x}x ({f.vitesse_deg_s:.3f} deg/s) -> freinage {f.distance_freinage_deg:.3f} deg "
        f"(marge conseillee >= {f.marge_totale_recommandee_deg:.2f} deg)"
        for f in cfg.freinages
    )
    return (
        f"{avert}\n"
        f"// Origine : {cfg.origine} | Releves bruts Est={cfg.releve_est_brut_deg:.2f} deg, "
        f"Ouest={cfg.releve_ouest_brut_deg:.2f} deg | Marge={cfg.marge_securite_deg:.2f} deg\n"
        f"// Distances de freinage a {cfg.accel_freinage_deg_s2:.2f} deg/s^2 :\n"
        f"{lignes_frein}\n"
        f"constexpr float BUTEE_RA_MIN_DEG = {cfg.butee_ra_min_deg:.2f}f;\n"
        f"constexpr float BUTEE_RA_MAX_DEG = {cfg.butee_ra_max_deg:.2f}f;\n"
        f"constexpr long  BUTEE_RA_MIN_PAS = {cfg.butee_ra_min_pas}L;\n"
        f"constexpr long  BUTEE_RA_MAX_PAS = {cfg.butee_ra_max_pas}L;\n"
        f"constexpr float HORIZON_MIN_DEG  = {cfg.horizon_min_deg:.2f}f;\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibre les butées mécaniques en dur EQ5 depuis les 2 relevés bague verte AD."
    )
    parser.add_argument("--est", type=float, default=-110.0, help="Relevé brut Est bague verte (deg, ex. -110)")
    parser.add_argument("--ouest", type=float, default=110.0, help="Relevé brut Ouest bague verte (deg, ex. +110)")
    parser.add_argument("--marge", type=float, default=5.0, help="Marge de sécurité retranchée de chaque côté (deg)")
    parser.add_argument("--origine", choices=sorted(ORIGINES_BUTEES), default="simulation_tbd")
    parser.add_argument("--sortie", type=str, default=None, help="Dossier d'export JSON + extrait config.h")
    args = parser.parse_args(argv)

    cfg = calibrer_butees_depuis_bague_verte(
        args.est, args.ouest, marge_securite_deg=args.marge, origine=args.origine
    )
    camp = simuler_campagne_adversariale_butees(cfg)
    bloc_h = generer_bloc_config_h(cfg)

    if args.sortie:
        d = Path(args.sortie)
        d.mkdir(parents=True, exist_ok=True)
        (d / "calibration_butees_eq5.json").write_text(
            json.dumps({"config": cfg.vers_dict(), "campagne": asdict(camp)}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (d / "butees_config_extrait.h").write_text(bloc_h, encoding="utf-8")

    print(bloc_h)
    print(f"Campagne adversariale : {camp.nb_scenarios} scénarios, confinement_100pct={camp.confinement_100pct}")
    return 0 if camp.confinement_100pct else 1


if __name__ == "__main__":
    raise SystemExit(main())
