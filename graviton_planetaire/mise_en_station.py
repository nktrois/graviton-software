"""Mise en station par astrométrie, sans voir la Polaire.

Principe : la monture tourne autour de son axe d'ascension droite, qu'elle suive ou qu'elle fasse un
GOTO en AD. Dans le repère du sol (hauteur, azimut), où cet axe est fixe, toutes les visées décrivent donc
un cône autour de lui. Trois résolutions astrométriques à trois angles horaires donnent trois points de ce
cône : l'axe est la normale au plan qui les contient. On compare cet axe au pôle céleste (hauteur = latitude,
azimut nord, relevé par la réfraction si on le souhaite) et on en tire l'erreur en hauteur et en azimut.

Pendant le réglage, la monture ne tourne plus qu'à la vitesse de suivi. Une nouvelle résolution donne la
position réelle ; la position attendue sans réglage est le dernier point tourné autour de l'ancien axe du
temps écoulé. La différence, petite, est une rotation autour de l'axe est-ouest (vis de hauteur) et de la
verticale (vis d'azimut) : on la retrouve par moindres carrés et on l'applique à l'axe.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from .catalogue_ciel import hauteur_azimut

OMEGA_SIDERAL_DEG_S = 360.0 / 86164.0905


def vecteur_horizontal(hauteur_deg: float, azimut_deg: float) -> np.ndarray:
    """Repère local (est, nord, zénith)."""
    h, a = math.radians(hauteur_deg), math.radians(azimut_deg)
    return np.array([math.cos(h) * math.sin(a), math.cos(h) * math.cos(a), math.sin(h)])


def hauteur_azimut_de(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    return math.degrees(math.asin(max(-1.0, min(1.0, v[2])))), math.degrees(math.atan2(v[0], v[1])) % 360.0


def refraction_arcmin(hauteur_deg: float) -> float:
    """Réfraction moyenne (Bennett), en minutes d'arc, pour une hauteur vraie."""
    h = max(hauteur_deg, -1.0)
    return 1.02 / math.tan(math.radians(h + 10.3 / (h + 5.11)))


def pole_horizontal(latitude: float, refraction: bool = True) -> np.ndarray:
    """Direction du pôle céleste visible (relevé par la réfraction) dans le repère local."""
    h = abs(latitude)
    if refraction:
        h += refraction_arcmin(h) / 60.0
    return vecteur_horizontal(h, 0.0 if latitude >= 0 else 180.0)


def _rotation(axe: np.ndarray, angle_rad: float) -> np.ndarray:
    k = axe / np.linalg.norm(axe)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * kx + (1 - math.cos(angle_rad)) * kx @ kx


@dataclass
class ErreurStation:
    axe: np.ndarray            # axe AD de la monture, repère local
    hauteur_arcmin: float      # + : axe trop haut
    azimut_arcmin: float       # + : axe trop à l'est
    rayon_deg: float           # demi-angle du cône des visées (≈ 90° - Déc)

    @property
    def totale_arcmin(self) -> float:
        return math.hypot(self.hauteur_arcmin, self.azimut_arcmin)

    def consignes(self) -> str:
        h = "descendre" if self.hauteur_arcmin > 0 else "monter"
        a = "vers l'ouest" if self.azimut_arcmin > 0 else "vers l'est"
        return (f"Hauteur : {h} l'axe de {abs(self.hauteur_arcmin):.1f}′ · Azimut : tourner {a} de "
                f"{abs(self.azimut_arcmin):.1f}′ · erreur totale {self.totale_arcmin:.1f}′")


def erreur_depuis_axe(axe: np.ndarray, latitude: float, refraction: bool = True, rayon_deg: float = float("nan")):
    axe = axe / np.linalg.norm(axe)
    if np.dot(axe, pole_horizontal(latitude, False)) < 0:
        axe = -axe
    h_axe, az_axe = hauteur_azimut_de(axe)
    h_pole, az_pole = hauteur_azimut_de(pole_horizontal(latitude, refraction))
    d_az = ((az_axe - az_pole + 180.0) % 360.0) - 180.0
    # Écart d'azimut compté sur le ciel (grand cercle à la hauteur du pôle).
    return ErreurStation(axe, (h_axe - h_pole) * 60.0, d_az * math.cos(math.radians(h_pole)) * 60.0, rayon_deg)


def axe_depuis_visees(visees: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Axe du cône contenant les visées (au moins 3, repère local) et son demi-angle."""
    p = np.array([v / np.linalg.norm(v) for v in visees])
    if len(p) < 3:
        raise ValueError("il faut trois visées")
    if len(p) == 3:
        n = np.cross(p[1] - p[0], p[2] - p[0])
    else:
        # Plan des extrémités au sens des moindres carrés : n·p = cte.
        c = p.mean(axis=0)
        n = np.linalg.svd(p - c)[2][-1]
    if np.linalg.norm(n) < 1e-9:
        raise ValueError("visées alignées : tourner davantage en AD entre deux mesures")
    n = n / np.linalg.norm(n)
    rayon = math.degrees(math.acos(min(1.0, abs(float(np.mean(p @ n))))))
    return n, rayon


def visee_locale(ra_deg: float, dec_deg: float, latitude: float, longitude: float, moment: datetime) -> np.ndarray:
    h, a = hauteur_azimut(ra_deg, dec_deg, latitude, longitude, moment)
    return vecteur_horizontal(h, a)


def sens_rotation_ciel(latitude: float) -> float:
    """Signe de la rotation apparente du ciel autour du pôle, dans le repère local (+1 ou -1)."""
    pole = pole_horizontal(latitude, False)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    v0 = visee_locale(0.0, 10.0, latitude, 0.0, t0)
    v1 = visee_locale(0.0, 10.0, latitude, 0.0, t0 + timedelta(minutes=10))
    return 1.0 if float(np.dot(np.cross(v0, v1), pole)) > 0 else -1.0


def mesurer_axe(points: list[tuple[float, float, datetime]], latitude: float, longitude: float,
                refraction: bool = True) -> ErreurStation:
    """points : [(ra_deg, dec_deg, instant UTC)] issus de la résolution astrométrique (coordonnées de la date)."""
    visees = [visee_locale(ra, dec, latitude, longitude, t) for ra, dec, t in points]
    axe, rayon = axe_depuis_visees(visees)
    return erreur_depuis_axe(axe, latitude, refraction, rayon)


class SuiviReglage:
    """Pendant que l'on tourne les vis : chaque nouvelle résolution met l'axe à jour."""

    def __init__(self, erreur: ErreurStation, dernier_point: tuple[float, float, datetime],
                 latitude: float, longitude: float, refraction: bool = True):
        self.axe = erreur.axe.copy()
        self.lat, self.lon, self.refraction = latitude, longitude, refraction
        self.rayon = erreur.rayon_deg
        self.ref = visee_locale(*dernier_point[:2], latitude, longitude, dernier_point[2])
        self.t_ref = dernier_point[2]
        self.signe = sens_rotation_ciel(latitude)

    def mettre_a_jour(self, ra_deg: float, dec_deg: float, moment: datetime) -> ErreurStation:
        dt = (moment - self.t_ref).total_seconds()
        attendu = _rotation(self.axe, self.signe * math.radians(OMEGA_SIDERAL_DEG_S * dt)) @ self.ref
        reel = visee_locale(ra_deg, dec_deg, self.lat, self.lon, moment)
        est, zenith = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
        # reel ≈ attendu + a·(est × attendu) + b·(zénith × attendu)
        m = np.column_stack([np.cross(est, attendu), np.cross(zenith, attendu)])
        (a, b), *_ = np.linalg.lstsq(m, reel - attendu, rcond=None)
        r = _rotation(zenith, b) @ _rotation(est, a)
        self.axe = r @ self.axe
        self.ref, self.t_ref = reel, moment
        return erreur_depuis_axe(self.axe, self.lat, self.refraction, self.rayon)
