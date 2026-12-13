"""Mesure de netteté et détection de planète (mono ou couleur RGB)."""

import numpy as np
import cv2

LISSAGE = 1.2


def vers_luma(img: np.ndarray) -> np.ndarray:
    """Convertit une image (2D mono ou 3D RGB) en luminance 2D."""
    if img.ndim == 2:
        return img
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(img.dtype)


def inverser(img: np.ndarray) -> np.ndarray:
    """Négatif d'une image, pour une cible sombre sur fond clair (clocher, antenne sur le ciel de jour).

    La mesure de netteté cherche un objet plus clair que son fond : sur une cible sombre elle vaut 0.
    Le négatif rend la cible claire sans changer ses détails (le laplacien ne change que de signe, sa
    variance est la même). La référence est le 99,9e centile et non le maximum, pour qu'un pixel chaud
    ne décale pas tout ; le fond clair devient ainsi proche de 0.
    """
    ref = float(np.percentile(img, 99.9))
    neg = np.clip(ref - img.astype(np.float32), 0.0, None)
    if np.issubdtype(img.dtype, np.integer):
        return neg.astype(img.dtype)
    return neg


def zone_planete(img: np.ndarray, marge: int = 12):
    """Rectangle (x, y, w, h) autour de l'objet le plus lumineux, ou None si ciel vide."""
    lum = vers_luma(img)
    lisse = cv2.GaussianBlur(lum, (0, 0), 3)
    pic = float(lisse.max())
    med = float(np.median(lisse))
    # Bascule sur p15 si la planète/Lune remplit plus de la moitié du cadre (ROI serré)
    fond = med if med <= 0.35 * pic else float(np.percentile(lisse, 15.0))
    seuil = max(pic * 0.25, fond + 10.0)
    masque = (lisse > seuil).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(masque)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    x0, y0 = max(0, x - marge), max(0, y - marge)
    x1, y1 = min(lum.shape[1], x + w + marge), min(lum.shape[0], y + h + marge)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def centroide_planete(img: np.ndarray, zone=None):
    """Centre de masse photométrique (cx, cy) en pixels sub-pixel, ou None si introuvable."""
    lum = vers_luma(img)
    if zone is None:
        zone = zone_planete(lum)
    if zone is None:
        return None
    x, y, w, h = zone
    patch = lum[y:y + h, x:x + w].astype(np.float32)
    fond = float(np.percentile(patch, 15))
    poids = np.clip(patch - fond - 5.0, 0.0, None)
    s = float(poids.sum())
    if s <= 0:
        return x + w / 2.0, y + h / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    cx = float((xx * poids).sum() / s) + x
    cy = float((yy * poids).sum() / s) + y
    return cx, cy


def _detail(zone_img: np.ndarray, robuste: bool = False):
    f = cv2.GaussianBlur(zone_img.astype(np.float32), (0, 0), LISSAGE)
    lap = cv2.Laplacian(f, cv2.CV_32F, ksize=3)
    if not robuste:
        return float(lap.var()), float(f.mean())
    # Estimateur MAD robuste sur le fond : insensible aux étoiles / lunes ponctuelles
    med_lap = float(np.median(lap))
    sigma_bruit = float(np.median(np.abs(lap - med_lap))) / 0.6745
    return sigma_bruit * sigma_bruit, float(np.median(f))


def _fond(img: np.ndarray, zone):
    """Un morceau de ciel noir, loin de la planète, pour estimer le bruit."""
    x, y, w, h = zone
    H, W = img.shape
    bandes = [img[:max(0, y - 4), :], img[min(H, y + h + 4):, :], img[:, :max(0, x - 4)], img[:, min(W, x + w + 4):]]
    bandes = [b for b in bandes if b.shape[0] >= 16 and b.shape[1] >= 16]
    if not bandes:
        return 0.0, 0.0
    b = max(bandes, key=lambda a: a.size)
    return _detail(b, robuste=True)


def nettete(img: np.ndarray, zone=None) -> float:
    """Énergie des détails sur la planète (variance du laplacien), moins celle du bruit
    mesurée sur le fond, rapportée à la luminosité : maximale quand c'est le plus net,
    insensible au temps de pose."""
    lum = vers_luma(img)
    if zone is None:
        zone = zone_planete(lum)
    if zone is None:
        return 0.0
    x, y, w, h = zone
    var_p, moy_p = _detail(lum[y:y + h, x:x + w])
    var_f, moy_f = _fond(lum, zone)
    signal = moy_p - moy_f
    if signal < 1:
        return 0.0
    return max(var_p - var_f, 0.0) / (signal * signal) * 1000.0


def nettete_serie(images, garder: float = 0.5) -> float:
    """Netteté d'une série : moyenne des meilleures images (la turbulence en abîme une partie)."""
    zone = zone_planete(images[len(images) // 2])
    valeurs = sorted((nettete(im, zone) for im in images), reverse=True)
    n = max(1, int(round(len(valeurs) * garder)))
    return float(np.mean(valeurs[:n]))


def tenengrad(img: np.ndarray, reduction: int = 4) -> float:
    """Netteté d'une scène qui remplit le champ (branches, clocher, paysage de jour) : énergie moyenne du
    gradient de Sobel sur toute l'image réduite, rapportée à la luminosité au carré. Aucune détection d'objet,
    donc indifférente au sens du contraste. C'est la mesure de référence des séances de jour
    (cloche nette à chaque balayage, contraste ×85), alors que `nettete` y échoue : sa zone
    d'objet couvre toute l'image et il ne reste plus de fond pour le bruit."""
    if img.ndim == 2:
        g = img.astype(np.float32)
    else:                                  # en flottant AVANT la réduction, comme balayage_fin.py
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if reduction > 1:
        g = cv2.resize(g, (max(1, g.shape[1] // reduction), max(1, g.shape[0] // reduction)),
                       interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = float(g.mean()) or 1.0
    return float(np.mean(gx * gx + gy * gy) / (m * m) * 1000.0)


def tenengrad_serie(images, garder: float = 0.5) -> float:
    """Tenengrad d'une série : moyenne des meilleures images, comme `nettete_serie`."""
    valeurs = sorted((tenengrad(im) for im in images), reverse=True)
    n = max(1, int(round(len(valeurs) * garder)))
    return float(np.mean(valeurs[:n]))


def evaluer_exposition(img: np.ndarray) -> dict:
    """Diagnostique en 1 image si les réglages d'exposition / gain donneront un résultat exploitable."""
    lum = vers_luma(img).astype(np.float32)
    fond = float(np.median(lum))
    pic = float(np.percentile(lum, 99.8))
    pct_sat = float(np.mean(lum >= 252.0) * 100.0)
    z = zone_planete(img)
    score = nettete(img, z) if z else 0.0
    if z is None or pic - fond < 15.0:
        verdict, niveau = "Trop sombre / aucune cible visible", "rouge"
    elif pct_sat > 2.5:
        verdict, niveau = "Surexposé (zone cramée : baisse expo ou gain)", "rouge"
    elif pic < 60.0:
        verdict, niveau = "Sous-exposé (monte expo ou gain)", "rouge"
    elif pic < 110.0 or pct_sat > 0.8:
        verdict, niveau = "Acceptable (marge juste)", "orange"
    else:
        verdict, niveau = "Exposition idéale", "vert"
    return {
        "fond": fond,
        "pic": pic,
        "pct_sat": pct_sat,
        "nettete": score,
        "verdict": verdict,
        "niveau": niveau,
    }
