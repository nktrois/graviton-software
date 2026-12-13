"""Planificateur de nuit multi-cibles hors-ligne pour la station Graviton (Mak 150 + EQ5).

Relie de manière déterministe les briques déjà vérifiées de `accessoires-train-optique` :
- `geometrie_ciel.py` : hauteur, azimut, angle parallactique `q`, côté de pied (`"W"` / `"E"`),
  passage au méridien et garde d'horizon,
- `adc_controleur.py` : règle stricte `neutre` en ciel profond / proche IR (`IR685`, `CH4`) et
  pré-réglage analytique `(theta1, theta2)` en planétaire couleur (`UV/IR-Cut`),
- `roue_focale.py` : choix de position (`Natif`, `Barlow` si validée sur ciel + bon seeing,
  `Reducteur` si validé sur ciel + ciel profond).

Produit une chronologie complète (`PlanNuitComplet`) avec détection automatique de bascule au
méridien, bloc de calibrations fin de nuit (Flip-Flat fermé + darks + parc) et exports JSON/Markdown.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Sequence

from .adc_controleur import ControleurADC, pre_reglage_analytique
from .geometrie_ciel import coordonnees_horizontales
from .roue_focale import ProfilFocale, profils_focale_defaut


@dataclass(frozen=True)
class CiblePlanification:
    """Description d'une cible candidate pour la nuit."""

    nom: str
    type_cible: str                       # "planete", "nebuleuse", "galaxie"
    ra_heures: float
    dec_deg: float
    filtres: tuple[str, ...] = ("UV/IR-Cut",)
    priorite: int = 1                     # plus élevé = plus prioritaire
    hauteur_min_deg: float = 20.0
    seeing_arcsec_estime: float = 2.0


@dataclass(frozen=True)
class CreneauNuit:
    """Un créneau horaire dans la chronologie nocturne planifiée."""

    debut_utc: str
    fin_utc: str
    action: str                           # "observation", "bascule_meridien", "calibrations_fin_nuit", "attente_horizon"
    cible: str
    type_cible: str
    filtre_principal: str
    position_roue_focale: str
    adc_mode: str                         # "actif" ou "neutre"
    adc_theta1_deg: float
    adc_theta2_deg: float
    hauteur_deg: float
    masse_air: float | None
    angle_parallactique_deg: float
    cote_pied: str
    detail: str = ""


@dataclass
class PlanNuitComplet:
    """Chronologie nocturne complète exportable en JSON ou feuille de route Markdown."""

    origine: str                          # "simulation" ou "planification"
    latitude_deg: float
    longitude_est_deg: float
    debut_nuit_utc: str
    fin_nuit_utc: str
    nb_creneaux_observation: int
    nb_bascules_meridien: int
    creneaux: list[CreneauNuit] = field(default_factory=list)

    def en_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    def en_markdown(self) -> str:
        lignes = [
            f"# Plan de nuit Graviton (`origine={self.origine}`)",
            "",
            f"- **Site (grossier) :** lat `{self.latitude_deg:.1f}°`, lon `{self.longitude_est_deg:.1f}°`",
            f"- **Fenêtre UTC :** `{self.debut_nuit_utc}` -> `{self.fin_nuit_utc}`",
            f"- **Créneaux d'observation :** {self.nb_creneaux_observation} · **Bascules méridien :** {self.nb_bascules_meridien}",
            "",
            "| Début UTC | Fin UTC | Action | Cible | Filtre | Roue focale | ADC | Hauteur | Masse d'air | Pied |",
            "|---|---|---|---|---|---|---|---:|---:|:---:|",
        ]
        for c in self.creneaux:
            ma = f"{c.masse_air:.2f}" if c.masse_air is not None else "—"
            adc_lbl = f"actif ({c.adc_theta1_deg:.0f}°/{c.adc_theta2_deg:.0f}°)" if c.adc_mode == "actif" else "neutre"
            lignes.append(
                f"| `{c.debut_utc[11:16]}` | `{c.fin_utc[11:16]}` | `{c.action}` | {c.cible} | "
                f"`{c.filtre_principal}` | `{c.position_roue_focale}` | {adc_lbl} | "
                f"{c.hauteur_deg:.1f}° | {ma} | `{c.cote_pied}` |"
            )
        lignes.append("")
        return "\n".join(lignes)


def masse_air_pickering(hauteur_deg: float) -> float | None:
    """Masse d'air atmosphérique (Pickering 2002) ; retourne `None` sous l'horizon."""
    h = float(hauteur_deg)
    if h <= 0.0:
        return None
    arg_deg = h + 244.0 / (165.0 + 47.0 * (h ** 1.1))
    return round(1.0 / math.sin(math.radians(arg_deg)), 3)


def choisir_position_roue_focale(
    type_cible: str,
    seeing_arcsec: float,
    profils: dict[str, ProfilFocale],
) -> str:
    """Sélectionne `Barlow` / `Reducteur` uniquement si `valide_sur_ciel=True`, sinon `Natif`."""
    tc = (type_cible or "").strip().lower()
    if "plan" in tc:
        p_barlow = profils.get("Barlow")
        if p_barlow and p_barlow.valide_sur_ciel and seeing_arcsec <= 1.5:
            return "Barlow"
        return "Natif"
    p_red = profils.get("Reducteur")
    if p_red and p_red.valide_sur_ciel:
        return "Reducteur"
    return "Natif"


def _normaliser_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def planifier_nuit_complete(
    cibles: Sequence[CiblePlanification],
    *,
    latitude_deg: float,
    longitude_est_deg: float,
    debut_utc: datetime,
    duree_heures: float = 4.0,
    pas_minutes: int = 15,
    duree_calibrations_min: int = 20,
    profils_focale: dict[str, ProfilFocale] | None = None,
    origine: str = "simulation",
    dossier_export: str | Path | None = None,
) -> PlanNuitComplet:
    """Construit la chronologie nocturne déterministe multi-cibles avec ADC, roue focale et méridien."""
    if not cibles:
        raise ValueError("La liste des cibles ne peut pas être vide")
    if pas_minutes <= 0 or duree_heures <= 0:
        raise ValueError("pas_minutes et duree_heures doivent être strictement positifs")

    profils = profils_focale if profils_focale is not None else profils_focale_defaut()
    t_debut = _normaliser_utc(debut_utc)
    t_fin = t_debut + timedelta(hours=float(duree_heures))
    t_fin_obs = max(t_debut, t_fin - timedelta(minutes=int(duree_calibrations_min)))

    creneaux: list[CreneauNuit] = []
    cote_precedent_par_cible: dict[str, str] = {}
    nb_obs = 0
    nb_bascules = 0

    t_cur = t_debut
    pas = timedelta(minutes=int(pas_minutes))
    while t_cur < t_fin_obs:
        t_suiv = min(t_cur + pas, t_fin_obs)
        t_milieu = t_cur + (t_suiv - t_cur) / 2

        meilleure_cible: CiblePlanification | None = None
        meilleures_coords = None
        meilleur_score = -1e9

        for cible in cibles:
            coords = coordonnees_horizontales(
                cible.ra_heures, cible.dec_deg, latitude_deg, longitude_est_deg, t_milieu
            )
            if not coords.au_dessus_horizon or coords.hauteur_deg < cible.hauteur_min_deg:
                continue
            # Score déterministe : priorité dominante + bonus hauteur / faible masse d'air
            score = cible.priorite * 100.0 + coords.hauteur_deg
            if score > meilleur_score:
                meilleur_score = score
                meilleure_cible = cible
                meilleures_coords = coords

        if meilleure_cible is None or meilleures_coords is None:
            creneaux.append(
                CreneauNuit(
                    debut_utc=t_cur.isoformat(),
                    fin_utc=t_suiv.isoformat(),
                    action="attente_horizon",
                    cible="—",
                    type_cible="—",
                    filtre_principal="—",
                    position_roue_focale="Natif",
                    adc_mode="neutre",
                    adc_theta1_deg=90.0,
                    adc_theta2_deg=-90.0,
                    hauteur_deg=0.0,
                    masse_air=None,
                    angle_parallactique_deg=0.0,
                    cote_pied="W",
                    detail="Aucune cible au-dessus de hauteur_min_deg",
                )
            )
            t_cur = t_suiv
            continue

        # Détection de bascule au méridien ("W" -> "E") sur la même cible
        cote_prev = cote_precedent_par_cible.get(meilleure_cible.nom)
        if cote_prev == "W" and meilleures_coords.cote_pied_attendu == "E":
            nb_bascules += 1
            creneaux.append(
                CreneauNuit(
                    debut_utc=t_cur.isoformat(),
                    fin_utc=(t_cur + timedelta(minutes=min(5, pas_minutes))).isoformat(),
                    action="bascule_meridien",
                    cible=meilleure_cible.nom,
                    type_cible=meilleure_cible.type_cible,
                    filtre_principal=meilleure_cible.filtres[0],
                    position_roue_focale="Natif",
                    adc_mode="neutre",
                    adc_theta1_deg=90.0,
                    adc_theta2_deg=-90.0,
                    hauteur_deg=meilleures_coords.hauteur_deg,
                    masse_air=masse_air_pickering(meilleures_coords.hauteur_deg),
                    angle_parallactique_deg=meilleures_coords.angle_parallactique_deg,
                    cote_pied="E",
                    detail="Retournement EQ5 W->E + recentrage astrométrique + reprise ADC",
                )
            )
        cote_precedent_par_cible[meilleure_cible.nom] = meilleures_coords.cote_pied_attendu

        filtre_p = meilleure_cible.filtres[0]
        pos_rf = choisir_position_roue_focale(
            meilleure_cible.type_cible, meilleure_cible.seeing_arcsec_estime, profils
        )
        if ControleurADC.doit_etre_neutre(meilleure_cible.type_cible, filtre_p):
            adc_mode = "neutre"
            t1, t2 = 90.0, -90.0
        else:
            adc_mode = "actif"
            t1, t2 = pre_reglage_analytique(
                meilleures_coords.hauteur_deg, meilleures_coords.angle_parallactique_deg
            )

        nb_obs += 1
        creneaux.append(
            CreneauNuit(
                debut_utc=t_cur.isoformat(),
                fin_utc=t_suiv.isoformat(),
                action="observation",
                cible=meilleure_cible.nom,
                type_cible=meilleure_cible.type_cible,
                filtre_principal=filtre_p,
                position_roue_focale=pos_rf,
                adc_mode=adc_mode,
                adc_theta1_deg=round(t1, 2),
                adc_theta2_deg=round(t2, 2),
                hauteur_deg=round(meilleures_coords.hauteur_deg, 2),
                masse_air=masse_air_pickering(meilleures_coords.hauteur_deg),
                angle_parallactique_deg=round(meilleures_coords.angle_parallactique_deg, 2),
                cote_pied=meilleures_coords.cote_pied_attendu,
                detail=f"Filtres prévus : {', '.join(meilleure_cible.filtres)}",
            )
        )
        t_cur = t_suiv

    # Bloc final de calibrations (capot Flip-Flat fermé + Reed confirmé + flats multi-canaux + darks + parc)
    if duree_calibrations_min > 0:
        creneaux.append(
            CreneauNuit(
                debut_utc=t_fin_obs.isoformat(),
                fin_utc=t_fin.isoformat(),
                action="calibrations_fin_nuit",
                cible="Flip-Flat + Parc",
                type_cible="calibration",
                filtre_principal="DARK+FLATS",
                position_roue_focale="Natif",
                adc_mode="neutre",
                adc_theta1_deg=90.0,
                adc_theta2_deg=-90.0,
                hauteur_deg=round(float(latitude_deg), 1),
                masse_air=None,
                angle_parallactique_deg=0.0,
                cote_pied="W",
                detail="Fermeture capot (Reed=1), flats canaux utilisés, darks, parc EQ5 vérifié MPU6050",
            )
        )

    plan = PlanNuitComplet(
        origine=origine,
        latitude_deg=round(float(latitude_deg), 1),
        longitude_est_deg=round(float(longitude_est_deg), 1),
        debut_nuit_utc=t_debut.isoformat(),
        fin_nuit_utc=t_fin.isoformat(),
        nb_creneaux_observation=nb_obs,
        nb_bascules_meridien=nb_bascules,
        creneaux=creneaux,
    )

    if dossier_export is not None:
        d = Path(dossier_export)
        d.mkdir(parents=True, exist_ok=True)
        (d / "plan_nuit.json").write_text(plan.en_json(), encoding="utf-8")
        (d / "plan_nuit.md").write_text(plan.en_markdown(), encoding="utf-8")

    return plan
