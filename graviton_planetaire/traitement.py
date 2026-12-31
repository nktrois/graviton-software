"""Post-traitement planétaire : ondelettes dyadiques B3-spline à trous, alignement RVB et niveaux."""

import cv2
import numpy as np

from .recalage import _decalage_subpixel


def _noyau_b3(echelle: int) -> np.ndarray:
    """Noyau 1D B3-spline [1/16, 1/4, 3/8, 1/4, 1/16] dilaté par 2^echelle."""
    base = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    pas = 1 << echelle
    if pas == 1:
        return base
    taille = (len(base) - 1) * pas + 1
    noyau = np.zeros(taille, dtype=np.float32)
    noyau[::pas] = base
    return noyau


def ondelettes(img: np.ndarray, gains=(1.5, 1.3, 1.15, 1.0, 1.0, 1.0),
               lissage_bruit: float = 0.0) -> np.ndarray:
    """Ondelettes isotropes à trous à 6 niveaux (style RegiStax / AstroSurface).
    Opère sur la luminance en image couleur pour éviter l'explosion du bruit chromatique."""
    src = img.astype(np.float32)
    if src.ndim == 3:
        # Conserve la haute dynamique sur la luminance
        luma = 0.299 * src[..., 0] + 0.587 * src[..., 1] + 0.114 * src[..., 2]
        out_luma = ondelettes(luma, gains=gains, lissage_bruit=lissage_bruit)
        ratio = out_luma / np.maximum(luma, 1.0)
        res = np.clip(src * ratio[..., None], 0.0, 255.0)
        # Réinjection additive douce là où la luma était très faible
        bas = luma <= 1.0
        if np.any(bas):
            res[bas] = np.clip(out_luma[bas, None], 0.0, 255.0)
        return res.astype(np.float32)

    plans = []
    courant = src.copy()
    for ech in range(len(gains)):
        k = _noyau_b3(ech)
        suivant = cv2.sepFilter2D(courant, cv2.CV_32F, k, k, borderType=cv2.BORDER_REFLECT_101)
        plans.append(courant - suivant)
        courant = suivant

    sortie = courant
    for plan, g in zip(plans, gains):
        if lissage_bruit > 0 and g > 1.0:
            seuil = lissage_bruit * 1.5
            plan = np.sign(plan) * np.maximum(np.abs(plan) - seuil, 0.0)
        sortie = sortie + float(g) * plan
    return np.clip(sortie, 0.0, 255.0).astype(np.float32)


def aligner_rvb(img_rgb: np.ndarray) -> np.ndarray:
    """Recale R et B sur le canal Vert par corrélation de phase sub-pixel (corrige la dispersion de l'atmosphère)."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] < 3:
        return img_rgb.astype(np.float32)
    from .nettete import zone_planete

    src = img_rgb.astype(np.float32)
    H, W = src.shape[:2]
    zone = zone_planete(np.clip(src, 0, 255).astype(np.uint8), marge=16)
    x0, y0, zw, zh = zone if zone else (0, 0, W, H)

    out = src.copy()
    g_roi = src[y0:y0 + zh, x0:x0 + zw, 1]
    for canal in (0, 2):
        for _ in range(2):
            c_roi = out[y0:y0 + zh, x0:x0 + zw, canal]
            dx, dy = _decalage_subpixel(g_roi, c_roi)
            dx = float(np.clip(dx, -10.0, 10.0))
            dy = float(np.clip(dy, -10.0, 10.0))
            if abs(dx) < 0.03 and abs(dy) < 0.03:
                break
            m = np.float32([[1, 0, -dx], [0, 1, -dy]])
            out[..., canal] = cv2.warpAffine(out[..., canal], m, (W, H),
                                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # Passe finale symétrique R <-> B pour annuler le dernier dixième de pixel de dispersion
    dx_rb, dy_rb = _decalage_subpixel(out[y0:y0 + zh, x0:x0 + zw, 2], out[y0:y0 + zh, x0:x0 + zw, 0])
    dx_rb = float(np.clip(dx_rb, -4.0, 4.0))
    dy_rb = float(np.clip(dy_rb, -4.0, 4.0))
    if abs(dx_rb) >= 0.05 or abs(dy_rb) >= 0.05:
        out[..., 0] = cv2.warpAffine(out[..., 0], np.float32([[1, 0, -0.5 * dx_rb], [0, 1, -0.5 * dy_rb]]),
                                     (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out[..., 2] = cv2.warpAffine(out[..., 2], np.float32([[1, 0, 0.5 * dx_rb], [0, 1, 0.5 * dy_rb]]),
                                     (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out


def ajuster_niveaux(img: np.ndarray, gamma: float = 1.0, contraste: float = 1.0, saturation: float = 1.0) -> np.ndarray:
    """Ajuste gamma, contraste et saturation sur l'image empilée."""
    x = np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0)
    if abs(gamma - 1.0) > 1e-3:
        x = np.power(x, 1.0 / max(0.1, gamma))
    if abs(contraste - 1.0) > 1e-3:
        x = np.clip((x - 0.5) * contraste + 0.5, 0.0, 1.0)
    if x.ndim == 3 and abs(saturation - 1.0) > 1e-3:
        lum = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
        x = np.clip(lum + (x - lum) * saturation, 0.0, 1.0)
    return (x * 255.0).astype(np.float32)


def _vers_luma_f32(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    if f.ndim == 2:
        return f
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _geometrie_disque(img: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """Estime le centre (cx, cy), les demi-axes (rx, ry) et le masque du disque planétaire."""
    lum = cv2.GaussianBlur(_vers_luma_f32(img), (5, 5), 1.2)
    h, w = lum.shape
    bas = lum[lum <= np.percentile(lum, 50.0)]
    bg = float(np.median(bas)) if bas.size else 0.0
    bruit = max(float(np.median(np.abs(bas - bg))) * 1.4826 if bas.size else 0.5, 0.5)
    pic = float(np.percentile(lum, 99.5))
    seuil = bg + max(0.05 * max(pic - bg, 1.0), 4.0 * bruit)
    binaire = (lum > seuil).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binaire)
    if n_labels > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area >= 25:
            cx, cy = float(centroids[idx, 0]), float(centroids[idx, 1])
            rx = max(float(stats[idx, cv2.CC_STAT_WIDTH]) * 0.5, 4.0)
            ry = max(float(stats[idx, cv2.CC_STAT_HEIGHT]) * 0.5, 4.0)
            masque = (labels == idx).astype(np.uint8)
            return cx, cy, rx, ry, masque
    masque_def = np.ones((h, w), dtype=np.uint8)
    return w * 0.5, h * 0.5, max(w * 0.35, 4.0), max(h * 0.35, 4.0), masque_def


def deconvoluer_richardson_lucy(
    img: np.ndarray,
    sigma_psf: float = 1.35,
    iterations: int = 10,
    protection_limbe: bool = True,
) -> np.ndarray:
    """Déconvolution itérative de Richardson-Lucy sur la luminance avec protection anti-ringing du limbe."""
    if iterations <= 0 or sigma_psf <= 0.15:
        return img.astype(np.float32)

    f = np.clip(img.astype(np.float32), 0.0, None)
    luma_orig = _vers_luma_f32(f)
    echelle = max(float(np.percentile(luma_orig, 99.8)), 1e-3)
    obs = np.clip(luma_orig / echelle, 1e-4, 2.0)

    ksize = max(5, int(np.ceil(sigma_psf * 6.0)) | 1)
    k1d = cv2.getGaussianKernel(ksize, float(sigma_psf))
    psf = (k1d @ k1d.T).astype(np.float32)
    psf /= max(float(psf.sum()), 1e-6)

    est = obs.copy()
    for _ in range(int(iterations)):
        conv = np.maximum(cv2.filter2D(est, -1, psf, borderType=cv2.BORDER_REPLICATE), 1e-4)
        ratio = np.clip(obs / conv, 0.1, 10.0)
        est = np.clip(est * cv2.filter2D(ratio, -1, psf, borderType=cv2.BORDER_REPLICATE), 1e-4, 2.0)

    luma_rl = est * echelle
    if protection_limbe:
        _, _, rx, ry, masque = _geometrie_disque(f)
        rayon_erode = max(1, int(round(0.02 * min(rx, ry))))
        noyau = np.ones((2 * rayon_erode + 1, 2 * rayon_erode + 1), dtype=np.uint8)
        interieur = cv2.erode(masque, noyau).astype(np.float32)
        poids = cv2.GaussianBlur(interieur, (0, 0), sigmaX=max(1.0, float(sigma_psf)))
        luma_rl = poids * luma_rl + (1.0 - poids) * luma_orig

    luma_rl = np.clip(luma_rl, 0.0, max(float(luma_orig.max()) * 1.15, 255.0))
    if f.ndim == 2:
        return luma_rl.astype(np.float32)
    gain = luma_rl / np.maximum(luma_orig, 1e-3)
    return np.clip(f * gain[..., None], 0.0, 255.0).astype(np.float32)
