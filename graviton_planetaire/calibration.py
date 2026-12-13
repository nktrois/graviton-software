"""Darks et flats : images maîtres et correction des poses brutes.

- Dark : poses tube fermé, même temps de pose, même gain, même température que la nuit. Il retire le
  courant d'obscurité, les pixels chauds et la lueur d'ampli de la caméra non refroidie.
- Flat : tube devant une surface uniforme (écran, ciel du crépuscule), mise au point inchangée. Il
  corrige le vignetage et les poussières. Ses propres darks (« darks de flat », même temps de pose
  que les flats) lui retirent l'offset.

Les maîtres sont des médianes (un rayon cosmique ou un pixel capricieux ne passe pas). Sur une caméra
couleur, le flat est normalisé canal par canal de la matrice de Bayer, sinon il teinterait l'image.
La correction se fait sur le brut, avant le dématriçage : (brut - dark) / flat.
"""

import os

import numpy as np

from .capture import ecrire_fits, lire_fits

NOM_DARK = "maitre_dark.fits"
NOM_FLAT = "maitre_flat.fits"


def _empiler_mediane(chemins: list[str]) -> tuple[np.ndarray, dict]:
    if not chemins:
        raise ValueError("aucune image")
    images, hdr0 = [], None
    for ch in chemins:
        im, hdr = lire_fits(ch)
        if hdr0 is None:
            hdr0 = hdr
        elif im.shape != images[0].shape:
            raise ValueError(f"tailles différentes : {os.path.basename(ch)}")
        images.append(im.astype(np.float32))
    return np.median(np.stack(images, axis=0), axis=0).astype(np.float32), dict(hdr0)


def maitre_dark(chemins: list[str]) -> tuple[np.ndarray, dict]:
    dark, hdr = _empiler_mediane(chemins)
    hdr["IMAGETYP"] = "Master Dark"
    hdr["NCOMBINE"] = len(chemins)
    return dark, hdr


def _normaliser_flat(flat: np.ndarray, bayer: bool) -> np.ndarray:
    flat = flat.astype(np.float32).copy()
    if bayer and flat.ndim == 2:
        for dy in (0, 1):
            for dx in (0, 1):
                canal = flat[dy::2, dx::2]
                flat[dy::2, dx::2] = canal / max(float(np.median(canal)), 1e-3)
    else:
        flat /= max(float(np.median(flat)), 1e-3)
    return np.clip(flat, 0.05, 20.0)


def maitre_flat(chemins: list[str], chemins_darks_flat: list[str] = None) -> tuple[np.ndarray, dict]:
    flat, hdr = _empiler_mediane(chemins)
    if chemins_darks_flat:
        dark_flat, _ = _empiler_mediane(chemins_darks_flat)
        if dark_flat.shape == flat.shape:
            flat = flat - dark_flat
    flat = _normaliser_flat(flat, bool(hdr.get("BAYERPAT")))
    hdr["IMAGETYP"] = "Master Flat"
    hdr["NCOMBINE"] = len(chemins)
    return flat, hdr


class Calibration:
    """Maîtres chargés et prêts à corriger les poses. Un dark n'est appliqué qu'à une pose de même temps
    de pose (à 10 % près) et de même binning : sans bias séparé, on ne peut pas le remettre à l'échelle."""

    def __init__(self, dark: np.ndarray = None, flat: np.ndarray = None, hdr_dark: dict = None,
                 hdr_flat: dict = None):
        self.dark, self.flat = dark, flat
        self.hdr_dark, self.hdr_flat = dict(hdr_dark or {}), dict(hdr_flat or {})
        self.avertissements = []

    @property
    def vide(self) -> bool:
        return self.dark is None and self.flat is None

    def _dark_compatible(self, brut: np.ndarray, hdr: dict) -> bool:
        if self.dark is None or self.dark.shape != brut.shape:
            return False
        t_pose, t_dark = hdr.get("EXPTIME"), self.hdr_dark.get("EXPTIME")
        if t_pose is not None and t_dark is not None:
            if abs(float(t_pose) - float(t_dark)) > 0.1 * max(float(t_dark), 1e-3):
                return False
        # Le courant d'obscurité double à peu près tous les 6 °C : dark et pose à 2 °C près.
        c_pose, c_dark = hdr.get("CCD-TEMP"), self.hdr_dark.get("CCD-TEMP")
        if c_pose is not None and c_dark is not None and abs(float(c_pose) - float(c_dark)) > 2.0:
            return False
        return True

    def appliquer(self, brut: np.ndarray, hdr: dict = None) -> np.ndarray:
        hdr = hdr or {}
        x = brut.astype(np.float32)
        if self._dark_compatible(brut, hdr):
            x = x - self.dark
        elif self.dark is not None:
            msg = "dark non appliqué (temps de pose, température ou taille différents)"
            if msg not in self.avertissements:
                self.avertissements.append(msg)
        if self.flat is not None and self.flat.shape == brut.shape:
            x = x / self.flat
        if brut.dtype.kind in "ui":
            info = np.iinfo(brut.dtype)
            return np.clip(x, max(0, info.min), info.max).astype(brut.dtype)
        return x

    def resume(self) -> str:
        parts = []
        if self.dark is not None:
            parts.append(f"dark {self.hdr_dark.get('EXPTIME', '?')} s, gain {self.hdr_dark.get('GAIN', '?')}, "
                         f"{self.hdr_dark.get('NCOMBINE', '?')} poses")
        if self.flat is not None:
            parts.append(f"flat {self.hdr_flat.get('NCOMBINE', '?')} poses")
        return " · ".join(parts) or "aucun maître"

    def sauver(self, dossier: str) -> None:
        os.makedirs(dossier, exist_ok=True)
        if self.dark is not None:
            ecrire_fits(os.path.join(dossier, NOM_DARK), self.dark.astype(np.float32), self.hdr_dark)
        if self.flat is not None:
            ecrire_fits(os.path.join(dossier, NOM_FLAT), self.flat.astype(np.float32), self.hdr_flat)

    @classmethod
    def charger(cls, dossier: str) -> "Calibration":
        dark = flat = None
        hd = hf = {}
        p = os.path.join(dossier, NOM_DARK)
        if os.path.isfile(p):
            dark, hd = lire_fits(p)
            dark = dark.astype(np.float32)
        p = os.path.join(dossier, NOM_FLAT)
        if os.path.isfile(p):
            flat, hf = lire_fits(p)
            flat = flat.astype(np.float32)
        return cls(dark, flat, hd, hf)


def exposition_flat(camera, cible: float = 0.45, essais: int = 7, mini_ms: float = 1.0,
                    maxi_ms: float = 10000.0, depart_ms: float = 100.0) -> float:
    """Temps de pose qui amène la médiane d'un flat vers `cible` (fraction du maximum du capteur)."""
    t = float(depart_ms)
    for _ in range(essais):
        im = camera.pose_longue(t)
        maxi = 65535.0 if im.dtype == np.uint16 else 255.0
        niveau = float(np.median(im)) / maxi
        if abs(niveau - cible) < 0.05:
            return t
        facteur = cible / max(niveau, 1e-3)
        t = float(np.clip(t * min(8.0, max(0.125, facteur)), mini_ms, maxi_ms))
    return t
