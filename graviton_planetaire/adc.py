"""Assistant de réglage ADC (Correcteur de Dispersion Atmosphérique) par corrélation sub-pixel R / G / B."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .nettete import zone_planete


@dataclass
class MesureADC:
    dx_rb: float
    dy_rb: float
    dispersion_px: float
    angle_deg: float
    qualite: str       # "Optimal", "À ajuster", "Élevée", "Mono"


def _decalage_subpixel(a: np.ndarray, b: np.ndarray):
    """Décalage (dx, dy) pour recaler b sur a par corrélation de phase sur gradient (robuste au contraste R/B)."""
    h, w = a.shape
    if h < 16 or w < 16:
        return 0.0, 0.0

    def grad(u):
        f = np.clip(u.astype(np.float32) - float(np.percentile(u, 15)), 0.0, None)
        echelle = float(np.percentile(f, 98)) or 1.0
        f = f / echelle
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        return np.hypot(gx, gy)

    han = cv2.createHanningWindow((w, h), cv2.CV_32F)
    shift, _ = cv2.phaseCorrelate(grad(a), grad(b), han)
    dx, dy = float(shift[0]), float(shift[1])
    # Sur un disque très flou (turbulence forte, premières images), la corrélation peut se tromper de
    # plus de 10 px. Le centre du disque, lui, reste fiable : si les deux désaccordent, on le garde.
    ca, cb = _centre_disque(a), _centre_disque(b)
    if ca is not None and cb is not None:
        cx, cy = cb[0] - ca[0], cb[1] - ca[1]
        if math.hypot(dx - cx, dy - cy) > 1.5:
            return cx, cy
    return dx, dy


def _centre_disque(u: np.ndarray):
    """Barycentre de la partie éclairée au-dessus de la mi-hauteur, pondéré par l'intensité."""
    f = u.astype(np.float32) - float(np.percentile(u, 10))
    haut = float(np.percentile(f, 99.5))
    if haut <= 1e-6:
        return None
    m = f > 0.5 * haut
    if int(m.sum()) < 20:
        return None
    ys, xs = np.nonzero(m)
    wv = f[m]
    return float(np.sum(xs * wv) / np.sum(wv)), float(np.sum(ys * wv) / np.sum(wv))


def mesurer_dispersion(img: np.ndarray, zone=None) -> MesureADC:
    """Mesure le décalage chromatique entre les canaux Rouge et Bleu sur la planète."""
    if img.ndim != 3 or img.shape[2] < 3:
        return MesureADC(0.0, 0.0, 0.0, 0.0, "Mono")

    if zone is None:
        zone = zone_planete(img, marge=16)
    if zone is None:
        return MesureADC(0.0, 0.0, 0.0, 0.0, "Aucune cible")

    x, y, w, h = zone
    patch = img[y:y + h, x:x + w]
    r = patch[..., 0]
    b = patch[..., 2]
    # shift(b, r) = déplacement de r relativement à b (= +d - (-d) = 2d en X/Y)
    dx, dy = _decalage_subpixel(b, r)
    amp = float(math.hypot(dx, dy))
    ang = float(math.degrees(math.atan2(dy, dx))) if amp > 1e-4 else 0.0
    if amp < 0.35:
        qual = "Optimal"
    elif amp < 1.0:
        qual = "À ajuster"
    else:
        qual = "Élevée"
    return MesureADC(dx, dy, amp, ang, qual)
