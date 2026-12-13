"""Post-traitement planétaire : ondelettes dyadiques B3-spline à trous, alignement RVB et niveaux."""

import math

import cv2
import numpy as np

from .adc import _decalage_subpixel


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
    """Recale R et B sur le canal Vert par corrélation de phase sub-pixel (compensation ADC logicielle)."""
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


def _adapter_taille(img: np.ndarray, h_cible: int, w_cible: int) -> np.ndarray:
    f = img.astype(np.float32)
    if f.shape[:2] == (h_cible, w_cible):
        return f
    return cv2.resize(f, (w_cible, h_cible), interpolation=cv2.INTER_CUBIC)


def _descripteur_alignement(img: np.ndarray) -> np.ndarray:
    """Descripteur hybride luminance + gradients de Sobel pour recaler même si l'albédo s'inverse (ex. CH4 sur anneaux)."""
    lum = _vers_luma_f32(img)
    p99 = max(float(np.percentile(lum, 99.5)), 1e-3)
    lum_n = np.clip(lum / p99, 0.0, 1.2)
    gx = cv2.Sobel(lum_n, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum_n, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    g99 = max(float(np.percentile(grad, 99.5)), 1e-3)
    return (0.55 * lum_n + 0.45 * np.clip(grad / g99, 0.0, 1.2)).astype(np.float32)


def _rayon_inertie(img: np.ndarray, centre_x: float, centre_y: float, masque: np.ndarray) -> float:
    """Rayon isotrope (moments d'ordre 2 pondérés par la luminance) invariant à la rotation du globe/anneau."""
    lum = np.where(masque > 0, np.clip(_vers_luma_f32(img), 0.0, None), 0.0)
    tot = float(lum.sum())
    if tot <= 1e-3:
        return 1.0
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    var = float((lum * ((xx - centre_x) ** 2 + (yy - centre_y) ** 2)).sum() / tot)
    return max(float(np.sqrt(var)), 2.0)


def aligner_sur_reference(ref: np.ndarray, cible: np.ndarray, auto_echelle: bool = True) -> np.ndarray:
    """Aligne sub-pixel (translation large, mise à l'échelle isotrope et rotation/shift rigide ECC) sur ref."""
    H, W = ref.shape[:2]
    src = _adapter_taille(cible, H, W)
    cx_r, cy_r, rx_r, ry_r, masque_r = _geometrie_disque(ref)
    cx_c, cy_c, rx_c, ry_c, masque_c = _geometrie_disque(src)

    # Ajustement isotrope d'échelle (invariant aux rotations/inclinaisons d'anneaux) si écart franc
    if auto_echelle and np.count_nonzero(masque_r) > 400 and np.count_nonzero(masque_c) > 400:
        rr = _rayon_inertie(ref, cx_r, cy_r, masque_r)
        rc = _rayon_inertie(src, cx_c, cy_c, masque_c)
        # Utilise la boîte géométrique si l'albédo diffère très fortement (ex. anneaux brillants vs globe sombre)
        ech_geom = float(np.hypot(rx_r, ry_r) / max(np.hypot(rx_c, ry_c), 4.0))
        ech_inert = float(rr / rc)
        ech = ech_geom if abs(ech_geom - 1.0) > 0.25 else (0.65 * ech_geom + 0.35 * ech_inert)
        if 0.45 <= ech <= 2.4 and abs(ech - 1.0) > 0.14:
            m_sc = cv2.getRotationMatrix2D((cx_c, cy_c), 0.0, ech)
            src = cv2.warpAffine(src, m_sc, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
            cx_c, cy_c, _, _, _ = _geometrie_disque(src)

    out = src.copy()
    # Macro-recentrage si l'objet est décalé de > 12 px entre filtres
    dx0, dy0 = cx_c - cx_r, cy_c - cy_r
    lim_x, lim_y = 0.45 * W, 0.45 * H
    if np.hypot(dx0, dy0) > 12.0 and abs(dx0) < lim_x and abs(dy0) < lim_y:
        out = cv2.warpAffine(out, np.float32([[1, 0, -dx0], [0, 1, -dy0]]), (W, H),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)

    ref_lum = _vers_luma_f32(ref)
    for _ in range(3):
        dx, dy = _decalage_subpixel(ref_lum, _vers_luma_f32(out))
        dx = float(np.clip(dx, -lim_x, lim_x))
        dy = float(np.clip(dy, -lim_y, lim_y))
        if abs(dx) < 0.03 and abs(dy) < 0.03:
            break
        m = np.float32([[1, 0, -dx], [0, 1, -dy]])
        out = cv2.warpAffine(out, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)

    # Raffinement rigide ECC (rotation champ + sub-pixel sans aucun cisaillement des anneaux)
    ref_desc = _descripteur_alignement(ref)
    if auto_echelle and min(H, W) >= 80:
        ech_ecc = 160.0 / float(max(H, W))
        tw, th = max(32, int(round(W * ech_ecc))), max(32, int(round(H * ech_ecc)))
        t_ref = cv2.resize(ref_desc, (tw, th), interpolation=cv2.INTER_AREA)
        t_out = cv2.resize(_descripteur_alignement(out), (tw, th), interpolation=cv2.INTER_AREA)
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        try:
            cc_avant = float(np.corrcoef(t_ref.ravel(), t_out.ravel())[0, 1]) if float(np.std(t_out)) > 1e-5 else 0.0
            cc_apres, warp_est = cv2.findTransformECC(t_ref, t_out, warp, cv2.MOTION_EUCLIDEAN, crit)
            if cc_apres > max(cc_avant + 0.005, 0.55) and abs(float(warp_est[0, 1])) < 0.28:
                m_inv = warp_est.copy()
                m_inv[0, 2] /= ech_ecc
                m_inv[1, 2] /= ech_ecc
                out = cv2.warpAffine(out, m_inv, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT)
        except cv2.error:
            pass
    return out


def _geometrie_disque(img: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """Estime le centre (cx, cy), les demi-axes (rx, ry) et le masque du disque planétaire."""
    lum = cv2.GaussianBlur(_vers_luma_f32(img), (5, 5), 1.2)
    h, w = lum.shape
    bas = lum[lum <= np.percentile(lum, 50.0)]
    bg = float(np.median(bas)) if bas.size else 0.0
    bruit = max(float(np.median(np.abs(bas - bg))) * 1.4826 if bas.size else 0.5, 0.5)
    pic = float(np.percentile(lum, 99.5))
    # Seuil sensible aux globes sombres en CH4 même lorsque des anneaux glacés saturent le pic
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


def deroter_planete(
    img: np.ndarray,
    dt_minutes: float = 0.0,
    periode_rotation_h: float = 9.925,
    proteger_anneaux: bool = True,
    angle_pole_deg: float = None,
    aplatissement: float = 0.06487,
    geometrie: tuple = None,
) -> np.ndarray:
    """Compense la rotation d'un globe acquis à t0 + dt_minutes pour le ramener à t0.

    La rotation se fait autour de l'axe polaire réel : son orientation est mesurée sur les bandes
    (le pôle n'est pas toujours en haut, ~45° sur certaines images Hubble) et le bord du disque est
    ajusté au sous-pixel. Hors du disque et là où le point source est caché, l'image est gardée."""
    if abs(float(dt_minutes)) < 1e-3 or float(periode_rotation_h) <= 0.0:
        return img.astype(np.float32)
    from .cartographie import _ajuster_limbe, estimer_angle_pole

    f = img.astype(np.float32)
    h, w = f.shape[:2]
    cx, cy, rx, ry, _ = _geometrie_disque(f)

    # Système à anneaux (ex. Saturne, rapport d'axes > 1.32) : ne pas déformer les anneaux en sphère
    if proteger_anneaux and max(rx, ry) > 1.32 * max(min(rx, ry), 1.0):
        return f

    if angle_pole_deg is None:
        angle_pole_deg = estimer_angle_pole(f)
    if geometrie is None:
        cx, cy, re = _ajuster_limbe(_vers_luma_f32(f), cx, cy, max(rx, ry / max(1.0 - aplatissement, 1e-3)),
                                    aplatissement, angle_pole_deg)
    else:
        cx, cy, re = geometrie
    rp = re * (1.0 - aplatissement)
    a = math.radians(angle_pole_deg)
    ca, sa = math.cos(a), math.sin(a)

    omega = 2.0 * np.pi * (float(dt_minutes) / (float(periode_rotation_h) * 60.0))
    c_w, s_w = float(np.cos(omega)), float(np.sin(omega))

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    # Repère de la planète : u le long de l'équateur, v le long de l'axe polaire.
    u = (dx * ca + dy * sa) / max(re, 1.0)
    v = (-dx * sa + dy * ca) / max(rp, 1.0)
    r2 = u * u + v * v
    dans_disque = r2 < 0.999
    z = np.sqrt(np.maximum(1.0 - r2, 0.0))
    u_src = u * c_w + z * s_w
    z_src = -u * s_w + z * c_w
    visible = dans_disque & (z_src > 0.0)
    pu, pv = u_src * re, v * rp
    map_x = np.where(visible, cx + pu * ca - pv * sa, xx).astype(np.float32)
    map_y = np.where(visible, cy + pu * sa + pv * ca, yy).astype(np.float32)
    return cv2.remap(f, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def deroter_vers(reference: np.ndarray, img: np.ndarray, dt_minutes: float, periode_rotation_h: float = 9.925,
                 aplatissement: float = 0.06487) -> tuple[np.ndarray, int]:
    """Dérote img (prise dt_minutes après reference) en choisissant le sens de rotation : il dépend du
    montage (un renvoi coudé retourne l'image). Le sens retenu est celui qui ressemble le plus à la
    référence, sur les détails à l'intérieur du disque. Renvoie (image dérotée, sens +1 ou -1)."""
    from .cartographie import estimer_angle_pole

    ref = _vers_luma_f32(reference.astype(np.float32))
    angle = estimer_angle_pole(reference)
    m = ref > 0.3 * float(np.percentile(ref, 99.0))
    m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if int(m.sum()) < 50 or abs(float(dt_minutes)) < 1e-3:
        return img.astype(np.float32), 1

    def details(x):
        return cv2.GaussianBlur(x, (0, 0), 1.5) - cv2.GaussianBlur(x, (0, 0), 8.0)

    d_ref = details(ref)[m]
    meilleur = (-2.0, img.astype(np.float32), 1)
    for sens in (1, -1):
        d = deroter_planete(img, sens * float(dt_minutes), periode_rotation_h, angle_pole_deg=angle,
                            aplatissement=aplatissement)
        c = float(np.corrcoef(d_ref, details(_vers_luma_f32(d))[m])[0, 1])
        if c > meilleur[0]:
            meilleur = (c, d, sens)
    return meilleur[1], meilleur[2]


def _estimer_exposant_minnaert(lum: np.ndarray, mu: np.ndarray, masque: np.ndarray) -> float:
    """Ajuste l'exposant d'assombrissement limbe de Minnaert I(mu) ~ mu^k sur l'intérieur du disque."""
    valide = masque & (mu >= 0.25) & (mu <= 0.98) & (lum > 1.0)
    if int(np.count_nonzero(valide)) < 30:
        return 0.55
    x = np.log(mu[valide])
    y = np.log(lum[valide])
    var_x = float(np.var(x))
    if var_x < 1e-5:
        return 0.55
    k = float(np.cov(x, y, bias=True)[0, 1] / var_x)
    return float(np.clip(k, 0.0, 1.4))


def _filtre_guide_bidir(guide: np.ndarray, cible: np.ndarray, rayon: int, eps: float,
                        guide_proj: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
    """Filtre guidé local signé (He-Kaiming), avec projection optionnelle sur un guide net (déconvolution MTF)."""
    k = (2 * rayon + 1, 2 * rayon + 1)
    gp = guide if guide_proj is None else guide_proj
    mg = cv2.boxFilter(guide, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    mc = cv2.boxFilter(cible, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    mgg = cv2.boxFilter(guide * guide, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    mcc = cv2.boxFilter(cible * cible, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    mgc = cv2.boxFilter(guide * cible, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    var_g = np.maximum(mgg - mg * mg, 0.0)
    var_c = np.maximum(mcc - mc * mc, 1e-6)
    cov = mgc - mg * mc
    a = np.clip(cov / (var_g + eps), -2.4, 2.4)
    b = mc - a * mg
    ma = cv2.boxFilter(a, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    mb = cv2.boxFilter(b, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
    r2_loc = np.clip((cov * cov) / (np.maximum(var_g * var_c, 1e-6)), 0.0, 1.0)
    return ma * gp + mb, r2_loc


def super_resoudre_guide(
    img_cible: np.ndarray,
    img_guide: np.ndarray,
    force: float = 0.85,
) -> np.ndarray:
    """Restauration & super-résolution inter-bandes (IR685 -> CH4/RVB) avec estimation non-biaisée par PSF."""
    f = float(np.clip(force, 0.0, 1.0))
    if f <= 1e-3:
        return img_cible.astype(np.float32)

    c_src = np.clip(img_cible.astype(np.float32), 0.0, None)
    if c_src.ndim == 3:
        plans = [super_resoudre_guide(c_src[..., ch], img_guide, force=f) for ch in range(c_src.shape[2])]
        return np.stack(plans, axis=-1).astype(np.float32)

    g_raw = _adapter_taille(_vers_luma_f32(img_guide), c_src.shape[0], c_src.shape[1])
    echelle_c = max(float(np.percentile(c_src, 99.6)), 1e-3)
    echelle_g = max(float(np.percentile(g_raw, 99.6)), 1e-3)
    c_n = np.clip(c_src / echelle_c, 0.0, 1.2)
    g_n = np.clip(g_raw / echelle_g, 0.0, 1.2)
    # Estime le gain local contre un guide mis à l'échelle de flou du seeing pour compenser la perte FTM
    g_flou = cv2.GaussianBlur(g_n, (0, 0), 1.35)

    # 1) Débruitage + transfert structurel signé non-biaisé projeté sur le guide net IR685
    base_sr, r2_macro = _filtre_guide_bidir(g_flou, c_n, rayon=4, eps=0.0014, guide_proj=g_n)
    # 2) Micro-structures corrélées de l'IR685 sans amplifier le bruit photonique du CH4
    fin_sr, r2_fin = _filtre_guide_bidir(g_n, c_n, rayon=2, eps=0.0008)
    w_corr = np.clip(np.maximum(r2_macro, r2_fin), 0.0, 1.0)
    passe_haut = (fin_sr - cv2.GaussianBlur(fin_sr, (0, 0), 1.7)) * (0.45 + 0.55 * w_corr)
    # Conservation photométrique des brumes purement méthane (non corrélées à l'IR)
    residu_bf = cv2.GaussianBlur(c_n - base_sr, (0, 0), 3.2)
    out_n = np.clip(base_sr + 0.55 * residu_bf + 0.70 * passe_haut, 0.0, 1.25)

    out_c = np.clip((1.0 - f) * c_src + f * (out_n * echelle_c), 0.0, 255.0)
    return out_c.astype(np.float32)


def _extraire_carte_minnaert(img_ch4: np.ndarray, img_ir: np.ndarray, corriger_limbe: bool = True):
    """Calcule la carte normalisée CH4/IR (loi de Minnaert) + masque intérieur partagés."""
    ir_l = _vers_luma_f32(img_ir)
    ch4_l = _adapter_taille(_vers_luma_f32(img_ch4), ir_l.shape[0], ir_l.shape[1])

    cx, cy, rx, ry, masque_u8 = _geometrie_disque(ir_l)
    # Érode le masque uniquement s'il conserve au moins 40 % de la surface (préserve les anneaux fins)
    ray_er = max(2, int(round(0.03 * min(rx, ry))))
    ker_er = np.ones((2 * ray_er + 1, 2 * ray_er + 1), dtype=np.uint8)
    erode = cv2.erode(masque_u8, ker_er)
    aire_tot = max(int(np.count_nonzero(masque_u8)), 1)
    masque_int_u8 = erode if int(np.count_nonzero(erode)) >= max(25, int(0.40 * aire_tot)) else masque_u8
    masque_int = masque_int_u8 > 0

    h, w = ir_l.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    mu = np.sqrt(np.maximum(1.0 - r2, 0.04))

    k_ir = _estimer_exposant_minnaert(ir_l, mu, masque_int)
    k_ch4 = _estimer_exposant_minnaert(ch4_l, mu, masque_int)

    if corriger_limbe:
        mu_clip = np.maximum(mu, 0.22)
        ir_corr = ir_l / (mu_clip ** k_ir)
        ch4_corr = ch4_l / (mu_clip ** k_ch4)
    else:
        ir_corr, ch4_corr = ir_l, ch4_l

    coeur = masque_int & (r2 <= 0.45)
    zone_norm = coeur if int(np.count_nonzero(coeur)) >= 20 else masque_int
    ir_ref = max(float(np.percentile(ir_corr[masque_int], 75.0)) if np.any(masque_int) else 1.0,
                 float(np.median(ir_corr[zone_norm])), 1e-2)
    ch4_ref = max(float(np.percentile(ch4_corr[masque_int], 75.0)) if np.any(masque_int) else 1.0,
                  float(np.median(ch4_corr[zone_norm])), 1e-2)

    ratio = (ch4_corr / ch4_ref) / ((ir_corr / ir_ref) + 0.16)
    valide_stats = masque_int & (ir_corr > 0.05 * ir_ref)
    valeurs = ratio[valide_stats] if int(np.count_nonzero(valide_stats)) >= 20 else (ratio[masque_int] if np.any(masque_int) else ratio.ravel())
    bas = float(np.percentile(valeurs, 3.0))
    haut = float(np.percentile(valeurs, 98.5))
    ratio_norm = np.clip((ratio - bas) / max(haut - bas, 1e-4), 0.0, 1.0)
    ir_norm = np.clip(ir_corr / max(float(np.percentile(ir_corr[masque_int], 98.0)) if np.any(masque_int) else 1.0, 1e-2), 0.0, 1.0)
    return ratio_norm, ir_norm, masque_int_u8, k_ir, k_ch4, valeurs


def carte_indice_methane(
    img_ch4: np.ndarray,
    img_ir: np.ndarray,
    corriger_limbe: bool = True,
) -> tuple[np.ndarray, dict]:
    """Produit une carte scientifique colorisée d'altitude des nuages (CH4 889 nm / IR 685 nm, loi de Minnaert)."""
    norm, _, masque_int_u8, k_ir, k_ch4, valeurs = _extraire_carte_minnaert(img_ch4, img_ir, corriger_limbe)
    carte_bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    carte_rgb = cv2.cvtColor(carte_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    masque_doux = cv2.GaussianBlur(masque_int_u8.astype(np.float32), (0, 0), sigmaX=1.4)[..., None]
    carte_rgb *= masque_doux

    stats = {
        "k_ir": round(k_ir, 3),
        "k_ch4": round(k_ch4, 3),
        "ratio_moyen": round(float(np.mean(valeurs)), 3),
        "ratio_p95": round(float(np.percentile(valeurs, 95.0)), 3),
        "ratio_max": round(float(np.max(valeurs)), 3),
    }
    return np.clip(carte_rgb, 0.0, 255.0).astype(np.float32), stats


def _separer_anneaux(masque_u8: np.ndarray):
    """Sépare le globe des anneaux sur un masque binaire. Renvoie (globe_u8, bande) où bande (0..1)
    couvre la partie des anneaux qui passe devant le globe, ou (masque_u8, None) sans anneaux.
    Les anneaux vus presque par la tranche (Saturne 2025-2026) forment une ligne fine qui traverse le
    globe : le rapport CH4/IR y est celui de la glace, pas des nuages, et ne doit pas faire de relief."""
    ys, xs = np.nonzero(masque_u8)
    if xs.size < 200:
        return masque_u8, None
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((pts - c).T))
    largeur = float(np.ptp((pts - c) @ vecs[:, 0]))
    # Une ouverture morphologique plus large que les anneaux mais plus petite que le globe les retire ;
    # sur un disque seul, elle n'enlève presque rien.
    k = max(5, int(round(0.35 * largeur)) | 1)
    ouvert = cv2.morphologyEx(masque_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ouvert)
    if n <= 1:
        return masque_u8, None
    globe = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    # Le reste n'est pris pour des anneaux que s'il est assez grand et en forme de ligne.
    reste = cv2.morphologyEx(((masque_u8 > 0) & (cv2.dilate(globe, np.ones((5, 5), np.uint8)) == 0)).astype(np.uint8),
                             cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ya, xa = np.nonzero(reste)
    if xa.size < max(50, 0.01 * xs.size):
        return masque_u8, None
    pa = np.column_stack([xa, ya]).astype(np.float64)
    ca = pa.mean(axis=0)
    va, vca = np.linalg.eigh(np.cov((pa - ca).T))
    if math.sqrt(max(va[1], 1e-9) / max(va[0], 1e-9)) < 3.0:
        return masque_u8, None
    perp_a = vca[:, 0]
    epaisseur = 2.0 * float(np.percentile(np.abs((pa - ca) @ perp_a), 90)) + 4.0
    yg, xg = np.nonzero(globe)
    diam = float(np.ptp(np.column_stack([xg, yg]) @ perp_a))
    if epaisseur > 0.5 * max(diam, 1.0):
        return globe, None       # anneaux ouverts : seul le globe est gardé
    yy, xx = np.mgrid[0:masque_u8.shape[0], 0:masque_u8.shape[1]].astype(np.float32)
    dist = np.abs((xx - ca[0]) * perp_a[0] + (yy - ca[1]) * perp_a[1])
    bande = np.clip(1.0 - (dist - 0.5 * epaisseur) / 3.0, 0.0, 1.0).astype(np.float32)
    return globe, bande


def relief_nuageux_3d(
    img_rgb: np.ndarray,
    img_ir: np.ndarray,
    img_ch4: np.ndarray,
    relief: float = 2.2,
    azimut_deg: float = -45.0,
    mode: str = "couleur",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Relief d'altitude relative des sommets nuageux (indicateur CH4/IR, loi de Minnaert), rendu en 3D avec normales et ombres portées."""
    ch4_sr = super_resoudre_guide(img_ch4, img_ir, force=0.88)
    ratio_n, ir_n, masque_u8, k_ir, k_ch4, _ = _extraire_carte_minnaert(ch4_sr, img_ir, corriger_limbe=True)
    masque_doux = cv2.GaussianBlur(masque_u8.astype(np.float32), (0, 0), sigmaX=1.4)

    globe_u8, bande_anneaux = _separer_anneaux(masque_u8)
    sur_globe = (globe_u8 > 0) if bande_anneaux is None else (globe_u8 > 0) & (bande_anneaux < 0.5)

    # Champ d'altitude normalisé sur [0..1] à l'intérieur du globe (évite toute falaise artificielle au limbe)
    h_brut = 0.68 * ratio_n + 0.32 * ir_n
    val_int = h_brut[sur_globe] if int(sur_globe.sum()) >= 25 else h_brut[masque_u8 > 0]
    if val_int.size >= 25:
        h_bas, h_haut = float(np.percentile(val_int, 2.0)), float(np.percentile(val_int, 98.0))
        h_brut = np.clip((h_brut - h_bas) / max(h_haut - h_bas, 1e-3), 0.0, 1.0)
    h_champ = cv2.GaussianBlur(h_brut, (0, 0), 0.85) * masque_doux

    # Près du limbe, le rapport CH4/IR n'indique plus l'altitude (trajet oblique, limbe mal corrigé) et
    # une coupure nette dessinait un anneau. Le relief s'efface donc doucement avec l'incidence :
    # entier pour mu > 0,55, nul pour mu < 0,25, où l'altitude est remplacée par la médiane du disque.
    m = cv2.moments(globe_u8, binaryImage=True)
    if m["m00"] >= 25:
        cx_d, cy_d = m["m10"] / m["m00"], m["m01"] / m["m00"]
        ys_d, xs_d = np.nonzero(globe_u8)
        rx_d = max(0.5 * float(xs_d.max() - xs_d.min() + 1), 4.0)
        ry_d = max(0.5 * float(ys_d.max() - ys_d.min() + 1), 4.0)
        yy_d, xx_d = np.mgrid[0:h_champ.shape[0], 0:h_champ.shape[1]].astype(np.float32)
        r2 = ((xx_d - cx_d) / rx_d) ** 2 + ((yy_d - cy_d) / ry_d) ** 2
        mu = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        t = np.clip((mu - 0.25) / 0.30, 0.0, 1.0)
        poids_relief = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        if bande_anneaux is not None:
            poids_relief *= 1.0 - bande_anneaux
        if not np.any(poids_relief > 0.9):
            poids_relief = masque_doux.astype(np.float32)
    else:
        poids_relief = masque_doux.astype(np.float32)
    interieur = poids_relief > 0.9
    h_ref = float(np.median(h_champ[interieur])) if np.any(interieur) else float(np.median(h_champ))
    h_champ = (poids_relief * h_champ + (1.0 - poids_relief) * h_ref) * masque_doux
    erode_int = (poids_relief > 0.5).astype(np.uint8)

    # Le dégradé du masque au limbe ne doit pas compter comme un relief.
    h_grad = np.where(masque_doux > 0.5, h_champ / np.maximum(masque_doux, 0.5), h_ref)
    gx = (cv2.Sobel(h_grad, cv2.CV_32F, 1, 0, ksize=3) / 8.0) * poids_relief
    gy = (cv2.Sobel(h_grad, cv2.CV_32F, 0, 1, ksize=3) / 8.0) * poids_relief
    force_z = max(0.2, float(relief) * 4.5)
    nz = np.ones_like(h_champ)
    norm_len = np.sqrt((force_z * gx) ** 2 + (force_z * gy) ** 2 + nz * nz)
    nx, ny, nzz = (-force_z * gx) / norm_len, (-force_z * gy) / norm_len, nz / norm_len

    az = float(np.radians(azimut_deg))
    el = float(np.radians(24.0))
    lx, ly, lz = float(np.cos(az) * np.cos(el)), float(np.sin(az) * np.cos(el)), float(np.sin(el))
    lambert = np.clip(nx * lx + ny * ly + nzz * lz, 0.0, 1.0)

    # Lancer de rayon rasant vers le Soleil virtuel : ombres portées des panaches sur les couches basses
    H, W = h_champ.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    horizon_max = np.zeros_like(h_champ)
    for step in (1.5, 3.0, 5.0, 7.5):
        sx = np.clip(xx + lx * step, 0.0, W - 1.0)
        sy = np.clip(yy + ly * step, 0.0, H - 1.0)
        h_ech = cv2.remap(h_champ, sx, sy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        delta_h = (h_ech - h_champ) - step * 0.015
        horizon_max = np.maximum(horizon_max, np.clip(delta_h * float(relief) * 2.8, 0.0, 1.0))

    horizon_max *= poids_relief
    ombre = 1.0 - 0.60 * horizon_max
    ao = 0.74 + 0.26 * h_champ
    eclairage = np.clip((0.35 + 0.92 * lambert) * ombre * ao, 0.28, 1.38)
    # Sur les bords du globe, revient doucement à un éclairage neutre (1,0) pour supprimer tout sillon
    eclairage_eff = 1.0 - poids_relief + poids_relief * eclairage

    if mode == "altitude":
        carte_bgr = cv2.applyColorMap((h_champ * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        rgb_alt = cv2.cvtColor(carte_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        rendu = np.clip(rgb_alt * eclairage_eff[..., None] * masque_doux[..., None], 0.0, 255.0)
    else:
        base_hd = _fusion_ir_rgb_lab(img_rgb, img_ir, poids_ir=0.75) if img_rgb is not None else np.repeat(
            np.clip(_vers_luma_f32(img_ir), 0.0, 255.0)[..., None], 3, axis=-1
        )
        lab = cv2.cvtColor(np.clip(base_hd / 255.0, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
        lab[..., 0] = np.clip(lab[..., 0] * (0.28 + 0.72 * eclairage_eff), 0.0, 100.0)
        rendu = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0, 0.0, 255.0)

    inter = (erode_int if np.count_nonzero(erode_int) >= 25 else masque_u8) > 0
    stats = {
        "k_ir": round(k_ir, 3),
        "k_ch4": round(k_ch4, 3),
        "altitude_p95": round(float(np.percentile(h_champ[inter], 95.0)) if np.any(inter) else 0.0, 3),
        "ombrage_moyen": round(float(np.mean(ombre[inter])) if np.any(inter) else 1.0, 3),
    }
    return rendu.astype(np.float32), h_champ.astype(np.float32), stats


# Ancien nom, gardé pour les scripts existants. Ce n'est pas une tomographie : une seule bande CH4
# donne un indicateur d'altitude relative des sommets nuageux, pas une reconstruction en volume.
tomographie_3d_nuageuse = relief_nuageux_3d


def _fusion_ir_rgb_lab(base_rgb: np.ndarray, ir_al: np.ndarray, poids_ir: float) -> np.ndarray:
    """Fusionne luminance multi-échelle IR685 (détails fins) et chrominance CIE L*a*b* de UV/IR-Cut."""
    lab = cv2.cvtColor(np.clip(base_rgb / 255.0, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2Lab)
    l_rgb, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]

    ir_luma = np.clip(_vers_luma_f32(ir_al), 0.0, 255.0)
    fg = l_rgb > 8.0
    if int(np.count_nonzero(fg)) >= 20 and float(np.std(ir_luma[fg])) > 1e-3:
        m_l, s_l = float(np.mean(l_rgb[fg])), float(np.std(l_rgb[fg]))
        m_i, s_i = float(np.mean(ir_luma[fg])), float(np.std(ir_luma[fg]))
        l_ir = np.clip((ir_luma - m_i) * (s_l / s_i) + m_l, 0.0, 100.0)
        # Préserve le fond noir extérieur si l'IR bave légèrement
        l_ir = np.where(l_rgb > 2.0, l_ir, l_rgb * 0.5)
    else:
        l_ir = np.clip(ir_luma * (100.0 / 255.0), 0.0, 100.0)

    # Décomposition passe-haut de l'IR685 : injecte bandes, Cassini et micro-détails sans délaver l'albédo RGB
    ir_moy = cv2.GaussianBlur(l_ir, (0, 0), 1.4)
    ir_lf = cv2.GaussianBlur(l_ir, (0, 0), 3.2)
    ir_hf_fin = l_ir - ir_moy
    ir_hf_moy = ir_moy - ir_lf

    p = float(np.clip(poids_ir, 0.0, 1.0))
    # Fait décroître l'apport basse fréquence si l'IR n'a plus de signal près d'un limbe décalé d'1-2 px
    w_limbe = np.clip(l_ir / 8.0, 0.0, 1.0)
    l_base_mix = (1.0 - 0.50 * p * w_limbe) * l_rgb + (0.50 * p * w_limbe) * ir_lf
    l_mix = np.clip(l_base_mix + p * w_limbe * (0.90 * ir_hf_moy + 1.25 * ir_hf_fin), 0.0, 100.0)
    # Limite les franges colorées aux contours sombres en modulant le boost de saturation selon la luminance
    poids_chroma = np.clip((l_rgb - 6.0) / 14.0, 0.0, 1.0)
    boost_chroma = 1.0 + 0.16 * p * poids_chroma
    lab[..., 0] = l_mix
    lab[..., 1] = np.clip(a_ch * boost_chroma, -127.0, 127.0)
    lab[..., 2] = np.clip(b_ch * boost_chroma, -127.0, 127.0)
    rgb_out = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0
    return np.clip(rgb_out, 0.0, 255.0).astype(np.float32)


def fusionner_multibandes(
    img_rgb: np.ndarray = None,
    img_ir: np.ndarray = None,
    img_ch4: np.ndarray = None,
    mode: str = "ir_rgb",
    poids_ir: float = 0.65,
    poids_ch4: float = 0.55,
    dt_ir_min: float = 0.0,
    dt_ch4_min: float = 0.0,
    periode_rot_h: float = 9.925,
    super_res: bool = True,
    relief_3d: float = 2.2,
    azimut_soleil: float = -45.0,
) -> np.ndarray:
    """Combine UV/IR-Cut (RGB), IR-Pass 685 nm et CH4 20 nm (recalage FFT/ECC, super-résolution guidée et relief nuageux 3D)."""
    ref = next((x for x in (img_rgb, img_ir, img_ch4) if x is not None), None)
    if ref is None:
        raise ValueError("au moins une image source (RGB, IR685 ou CH4) est requise")

    def norm_plan(im):
        luma = np.clip(_vers_luma_f32(im), 0.0, None)
        p99 = float(np.percentile(luma, 99.6))
        return np.clip(luma / max(p99, 1e-3), 0.0, 1.0)

    if img_rgb is not None:
        base_rgb = img_rgb.astype(np.float32)
        if base_rgb.ndim == 2:
            base_rgb = np.repeat(base_rgb[..., None], 3, axis=-1)
    else:
        lum_r = _vers_luma_f32(ref)
        base_rgb = np.repeat(lum_r[..., None], 3, axis=-1)

    ir_al = aligner_sur_reference(base_rgb, img_ir) if img_ir is not None else None
    ch4_al = aligner_sur_reference(base_rgb, img_ch4) if img_ch4 is not None else None

    # Chaque image est ramenée à l'heure de la référence couleur. Le sens de rotation (qui dépend du
    # montage optique) est choisi sur l'IR, qui ressemble à la couleur ; le méthane, trop différent
    # pour en décider seul, reprend ce sens.
    sens = None
    if ir_al is not None and abs(float(dt_ir_min)) >= 1e-3:
        ir_al, sens = deroter_vers(base_rgb, ir_al, float(dt_ir_min), float(periode_rot_h))
        ir_al = aligner_sur_reference(base_rgb, ir_al)
    if ch4_al is not None and abs(float(dt_ch4_min)) >= 1e-3:
        if sens is None:
            ch4_al, sens = deroter_vers(base_rgb, ch4_al, float(dt_ch4_min), float(periode_rot_h))
        else:
            ch4_al = deroter_planete(ch4_al, dt_minutes=sens * float(dt_ch4_min),
                                     periode_rotation_h=float(periode_rot_h))
        ch4_al = aligner_sur_reference(base_rgb, ch4_al)

    if super_res and ir_al is not None and ch4_al is not None:
        ch4_al = super_resoudre_guide(ch4_al, ir_al, force=0.82)

    if mode in ("tomo_3d_couleur", "tomo_3d_altitude"):
        ch4_src = ch4_al if ch4_al is not None else base_rgb
        ir_src = ir_al if ir_al is not None else base_rgb
        sous_mode = "altitude" if mode == "tomo_3d_altitude" else "couleur"
        rendu, _, _ = tomographie_3d_nuageuse(
            base_rgb if img_rgb is not None else None,
            ir_src, ch4_src, relief=float(relief_3d), azimut_deg=float(azimut_soleil), mode=sous_mode,
        )
        return rendu

    if mode == "altitude_ch4":
        ch4_src = ch4_al if ch4_al is not None else base_rgb
        ir_src = ir_al if ir_al is not None else base_rgb
        carte, _ = carte_indice_methane(ch4_src, ir_src, corriger_limbe=True)
        return carte

    if mode == "ch4_ir_rgb":
        # Cartographie scientifique d'altitude : Rouge = CH4, Vert = IR685, Bleu = Visible
        vis_n = norm_plan(base_rgb[..., 2] if img_rgb is not None else base_rgb)
        ir_n = norm_plan(ir_al) if ir_al is not None else norm_plan(base_rgb)
        ch4_n = norm_plan(ch4_al) if ch4_al is not None else ir_n
        sortie = np.stack([ch4_n, ir_n, vis_n], axis=-1) * 255.0
        return np.clip(sortie, 0.0, 255.0).astype(np.float32)

    # Injection multi-échelle de luminance IR685 dans la couche CIE L*a*b* (vraies couleurs préservées)
    if ir_al is not None and img_rgb is not None:
        out = _fusion_ir_rgb_lab(base_rgb, ir_al, poids_ir)
    elif ir_al is not None:
        ir_m = _vers_luma_f32(ir_al)
        out = np.repeat(ir_m[..., None], 3, axis=-1)
    else:
        out = base_rgb.copy()

    if mode == "ch4_rehausse" and ch4_al is not None:
        # Met en relief les anticyclones/brumes CH4 en préservant le grain fin des bandes sous-jacentes
        lum_out = norm_plan(out)
        relief = lum_out / np.maximum(cv2.GaussianBlur(lum_out, (0, 0), 2.5), 1e-3)
        relief = np.clip(relief, 0.72, 1.28)
        cont_n = norm_plan(ir_al) if ir_al is not None else lum_out
        ch4_n = norm_plan(ch4_al)
        exces = np.clip((ch4_n - 0.55 * cont_n) * 1.8, 0.0, 1.0) * (lum_out > 0.06)
        alpha = float(np.clip(poids_ch4, 0.0, 1.0)) * exces[..., None]
        teinte = np.stack([ch4_n * 245.0 * relief, ch4_n * 135.0 * relief, ch4_n * 55.0 * relief], axis=-1)
        out = np.clip(out * (1.0 - 0.35 * alpha) + alpha * teinte, 0.0, 255.0)

    return out.astype(np.float32)
