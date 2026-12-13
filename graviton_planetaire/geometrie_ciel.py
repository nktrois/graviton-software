"""Géométrie céleste hors-ligne (hauteur, azimut, angle parallactique ADC et passage au méridien).

Calculs d'astronomie sphérique déterministes (Meeus, sans dépendance externe ni accès Internet)
destinés à alimenter directement :
- `ControleurADC` (`hauteur_deg` et `angle_parallactique_deg`),
- La garde d'horizon (`hauteur_deg >= 0°`) et la gestion du retournement au méridien (`cote_pied`
  aligné sur `firmware/monture/` : `'W'` avant méridien, `'E'` après bascule),
- La planification des fenêtres d'observation multi-cibles sur une nuit.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Sequence


@dataclass
class CoordonneesHorizontales:
    hauteur_deg: float
    azimut_deg: float                  # 0°=Nord, 90°=Est, 180°=Sud, 270°=Ouest
    angle_horaire_h: float             # négatif à l'Est (avant méridien), positif à l'Ouest (après)
    angle_parallactique_deg: float     # angle parallactique q (Meeus éq. 14.1) pour l'ADC
    au_dessus_horizon: bool
    cote_pied_attendu: str             # "W" avant méridien, "E" après méridien (convention firmware)
    minutes_avant_meridien: float      # > 0 avant transit, < 0 après transit


@dataclass
class CibleAstronomique:
    nom: str
    type_cible: str
    ra_heures: float
    dec_deg: float


@dataclass
class FenetreCible:
    nom: str
    type_cible: str
    observable: bool
    debut_utc: datetime | None
    fin_utc: datetime | None
    hauteur_max_deg: float
    culmination_utc: datetime | None
    bascule_meridien_utc: datetime | None


def jour_julien_utc(dt_utc: datetime) -> float:
    """Convertit un `datetime` UTC en jour julien (JD)."""
    if dt_utc.tzinfo is None:
        dt = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt = dt_utc.astimezone(timezone.utc)
    return 2440587.5 + dt.timestamp() / 86400.0


def temps_sideral_local_deg(dt_utc: datetime, longitude_est_deg: float) -> float:
    """Temps sidéral moyen local en degrés `[0, 360)` (formule UAI / Meeus chap. 12)."""
    jd = jour_julien_utc(dt_utc)
    d = jd - 2451545.0
    t = d / 36525.0
    gmst = 280.46061837 + 360.98564736629 * d + 0.000387933 * (t * t) - (t * t * t) / 38710000.0
    return (gmst + float(longitude_est_deg)) % 360.0


def coordonnees_horizontales(
    ra_heures: float,
    dec_deg: float,
    lat_deg: float,
    longitude_est_deg: float,
    dt_utc: datetime,
    *,
    hysteresis_meridien_min: float = 3.0,
) -> CoordonneesHorizontales:
    """Calcule `(hauteur, azimut, HA, angle parallactique q, côté pied, délai méridien)`."""
    lst_deg = temps_sideral_local_deg(dt_utc, longitude_est_deg)
    ha_deg = ((lst_deg - float(ra_heures) * 15.0 + 180.0) % 360.0) - 180.0
    ha_h = ha_deg / 15.0

    phi = math.radians(float(lat_deg))
    dec = math.radians(float(dec_deg))
    h_rad = math.radians(ha_deg)

    sin_alt = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(h_rad)
    sin_alt = max(-1.0, min(1.0, sin_alt))
    alt_rad = math.asin(sin_alt)
    alt_deg = math.degrees(alt_rad)

    cos_alt = math.cos(alt_rad)
    if cos_alt < 1e-9 or abs(math.cos(phi)) < 1e-9:
        az_deg = 0.0
    else:
        sin_az = -math.cos(dec) * math.sin(h_rad) / cos_alt
        cos_az = (math.sin(dec) - math.sin(phi) * sin_alt) / (math.cos(phi) * cos_alt)
        az_deg = math.degrees(math.atan2(sin_az, cos_az)) % 360.0

    # Angle parallactique q (Meeus éq. 14.1) : nul au méridien au sud du zénith, antisymétrique en HA
    q_rad = math.atan2(math.sin(h_rad), math.tan(phi) * math.cos(dec) - math.sin(dec) * math.cos(h_rad))
    q_deg = math.degrees(q_rad)

    # Convention `firmware/monture/` : "W" avant passage méridien + hystérésis 3 min, "E" après bascule
    minutes_avant = -ha_h * 60.0
    cote_pied = "E" if (ha_h * 60.0) > float(hysteresis_meridien_min) else "W"

    return CoordonneesHorizontales(
        hauteur_deg=round(alt_deg, 4),
        azimut_deg=round(az_deg, 4),
        angle_horaire_h=round(ha_h, 5),
        angle_parallactique_deg=round(q_deg, 4),
        au_dessus_horizon=(alt_deg >= 0.0),
        cote_pied_attendu=cote_pied,
        minutes_avant_meridien=round(minutes_avant, 2),
    )


def planifier_fenetres_cibles(
    cibles: Sequence[CibleAstronomique],
    *,
    lat_deg: float,
    longitude_est_deg: float,
    dt_debut_utc: datetime,
    duree_heures: float = 6.0,
    hauteur_min_deg: float = 20.0,
    pas_minutes: int = 5,
) -> list[FenetreCible]:
    """Calcule la fenêtre d'observabilité, la culmination et le passage au méridien de chaque cible."""
    if duree_heures <= 0 or pas_minutes <= 0:
        raise ValueError("Durée et pas doivent être strictement positifs")

    dt0 = dt_debut_utc.replace(tzinfo=timezone.utc) if dt_debut_utc.tzinfo is None else dt_debut_utc.astimezone(timezone.utc)
    n_pas = int(round((duree_heures * 60.0) / pas_minutes)) + 1
    instants = [dt0 + timedelta(minutes=i * pas_minutes) for i in range(n_pas)]

    fenetres: list[FenetreCible] = []
    for c in cibles:
        debut: datetime | None = None
        fin: datetime | None = None
        h_max = -90.0
        t_culm: datetime | None = None
        t_bascule: datetime | None = None
        ha_prec: float | None = None

        for dt in instants:
            ch = coordonnees_horizontales(c.ra_heures, c.dec_deg, lat_deg, longitude_est_deg, dt)
            if ch.hauteur_deg > h_max:
                h_max = ch.hauteur_deg
                t_culm = dt
            if ch.hauteur_deg >= float(hauteur_min_deg):
                if debut is None:
                    debut = dt
                fin = dt
                if ha_prec is not None and ha_prec <= 0.0 < ch.angle_horaire_h and t_bascule is None:
                    t_bascule = dt
            ha_prec = ch.angle_horaire_h

        fenetres.append(
            FenetreCible(
                nom=c.nom,
                type_cible=c.type_cible,
                observable=(debut is not None),
                debut_utc=debut,
                fin_utc=fin,
                hauteur_max_deg=round(h_max, 2),
                culmination_utc=t_culm,
                bascule_meridien_utc=t_bascule,
            )
        )
    return fenetres
