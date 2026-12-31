"""Moteur d'empilement planétaire Multi-AP (façon AutoStakkert) et poses longues Sigma-Clipping."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .nettete import vers_luma


@dataclass
class ResultatStack:
    image: np.ndarray      # float32 [0..255] ou uint16 selon usage
    nb_entrees: int
    nb_retenues: int
    nb_ap: int
    drizzle: float


ADOUCIR_PX = 2.0                        # sinon le bruit de la caméra compterait comme du détail, surtout sur une planète sombre


def note_image(im: np.ndarray) -> tuple[float, float]:
    """(netteté, lumière de l'astre) d'une image. Adoucir un peu, enlever le ciel, additionner les carrés des
    pentes dans le rectangle de l'astre, diviser par sa lumière au carré. Ne compare que des images d'une même série."""
    g = cv2.GaussianBlur(vers_luma(im).astype(np.float32), (0, 0), ADOUCIR_PX)
    if min(g.shape) < 32:
        return 0.0, 0.0
    ciel, pic = float(np.percentile(g[::3, ::3], 5)), float(g.max())
    ys, xs = np.nonzero(g[::2, ::2] > ciel + 0.25 * (pic - ciel))
    if not len(ys) or pic <= ciel:
        return 0.0, 0.0
    p = g[max(0, 2 * ys.min() - 12):2 * ys.max() + 13, max(0, 2 * xs.min() - 12):2 * xs.max() + 13]
    lumiere = float(p[p > ciel + 0.25 * (pic - ciel)].mean()) - ciel
    dx, dy = p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1]
    return float(np.sum(dx * dx + dy * dy, dtype=np.float64)) / lumiere ** 2, lumiere


def classer(notes: list) -> list[tuple[int, float]]:
    """[(numéro, netteté)] de la plus nette à la moins nette. Une image deux fois plus sombre que d'habitude (nuage, astre sorti du champ) passe à la fin."""
    habituel = float(np.median([l for _, l in notes]))
    return sorted(((i, q if l >= 0.5 * habituel else 0.0) for i, (q, l) in enumerate(notes)), key=lambda t: t[1], reverse=True)


def trier_frames(frames: list[np.ndarray], garder: float = 0.35) -> list[tuple[int, float]]:
    """Classe les indices des images de la plus nette à la moins nette."""
    if not frames:
        return []
    scores = classer([note_image(im) for im in frames])
    return scores[:max(1, int(round(len(scores) * garder)))]


def _aligner_global(ref_lum: np.ndarray, im: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """Recale globalement une frame sur ref_lum : centre du disque d'abord, affiné par corrélation de
    phase seulement si elle confirme ce centre (sur des images floues et bruitées, la corrélation seule
    se trompe de plusieurs pixels et brouille la pile)."""
    from .recalage import _centre_disque

    H, W = ref_lum.shape
    han = cv2.createHanningWindow((W, H), cv2.CV_32F)
    (dx, dy), reponse = cv2.phaseCorrelate(ref_lum.astype(np.float32), lum.astype(np.float32), han)
    ca, cb = _centre_disque(ref_lum), _centre_disque(lum)
    if ca is not None and cb is not None:
        cx, cy = cb[0] - ca[0], cb[1] - ca[1]
        if reponse < 0.2 or math.hypot(dx - cx, dy - cy) > 1.5:
            dx, dy = cx, cy
    dx = float(np.clip(dx, -W * 0.4, W * 0.4))
    dy = float(np.clip(dy, -H * 0.4, H * 0.4))
    m = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(im, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _points_alignement(ref_lum: np.ndarray, taille_ap: int, seuil_rel: float = 0.12):
    """Place automatiquement une grille d'AP chevauchants sur les zones actives de l'objet."""
    H, W = ref_lum.shape
    pas = max(16, taille_ap // 2)
    r = taille_ap // 2
    seuil = float(ref_lum.min()) + seuil_rel * max(1.0, float(ref_lum.max() - ref_lum.min()))
    centres = []
    for cy in range(r, H - r + 1, pas):
        for cx in range(r, W - r + 1, pas):
            patch = ref_lum[cy - r:cy + r, cx - r:cx + r]
            if float(patch.mean()) > seuil or float(patch.max()) > seuil * 1.4:
                centres.append((cx, cy))
    if not centres:
        centres.append((W // 2, H // 2))
    return centres


def empiler_planetaire(frames: list[np.ndarray], garder: float = 0.35, taille_ap: int = 64,
                       drizzle: float = 1.0, progression=None, reponse_min: float = 0.2,
                       decalage_max: float = 4.0) -> ResultatStack:
    """Empilement Lucky Imaging :
    1) Tri qualité, 2) Alignement global FFT, 3) Grille Multi-AP locale sub-pixel, 4) Drizzle optionnel."""
    if not frames:
        raise ValueError("aucune frame à empiler")
    if len(frames) == 1:
        im = frames[0].astype(np.float32)
        if drizzle > 1.01:
            im = cv2.resize(im, (0, 0), fx=drizzle, fy=drizzle, interpolation=cv2.INTER_LANCZOS4)
        return ResultatStack(im, 1, 1, 1, drizzle)

    tries = trier_frames(frames, garder=garder)
    retenues = [frames[i].astype(np.float32) for i, _ in tries]
    n_ret = len(retenues)

    # Alignement global sur la meilleure image
    ref0 = vers_luma(retenues[0])
    alignees = [retenues[0]]
    for idx, im in enumerate(retenues[1:], start=1):
        alignees.append(_aligner_global(ref0, im, vers_luma(im)))
        if progression:
            progression(idx, n_ret * 2, "Alignement global…")

    # Référence moyenne propre des 30 % meilleures alignées
    k_ref = max(1, min(len(alignees), max(3, len(alignees) // 3)))
    ref_glob = np.mean(alignees[:k_ref], axis=0).astype(np.float32)
    ref_lum = vers_luma(ref_glob)

    H, W = ref_lum.shape
    taille_ap = int(max(24, min(taille_ap, min(H, W) - 4)))
    if taille_ap % 2 == 1:
        taille_ap -= 1
    r = taille_ap // 2
    centres = _points_alignement(ref_lum, taille_ap)
    han = cv2.createHanningWindow((taille_ap, taille_ap), cv2.CV_32F)
    # Poids doux sinusoïdal pour raccorder les AP sans jointures visibles
    poids_ap = np.outer(np.hanning(taille_ap), np.hanning(taille_ap)).astype(np.float32) + 0.05

    scale = float(drizzle) if drizzle > 1.01 else 1.0
    Hs, Ws = int(round(H * scale)), int(round(W * scale))
    rs = int(round(r * scale))
    ts = rs * 2
    poids_s = cv2.resize(poids_ap, (ts, ts), interpolation=cv2.INTER_LINEAR)

    if ref_glob.ndim == 3:
        accum = np.zeros((Hs, Ws, ref_glob.shape[2]), np.float64)
        poids_tot = np.zeros((Hs, Ws, 1), np.float64)
        w_patch = poids_s[..., None]
    else:
        accum = np.zeros((Hs, Ws), np.float64)
        poids_tot = np.zeros((Hs, Ws), np.float64)
        w_patch = poids_s

    lums = [vers_luma(im) for im in alignees]

    for idx, (im, lum) in enumerate(zip(alignees, lums)):
        im_s = cv2.resize(im, (Ws, Hs), interpolation=cv2.INTER_LANCZOS4) if scale > 1.0 else im
        for cx, cy in centres:
            ref_p = ref_lum[cy - r:cy + r, cx - r:cx + r]
            cur_p = lum[cy - r:cy + r, cx - r:cx + r]
            (dx, dy), reponse = cv2.phaseCorrelate(ref_p, cur_p, han)
            # Une zone sans détail (image très floue, ciel) donne un pic de corrélation faible : le
            # décalage trouvé n'est alors que du bruit et flouterait la pile. On garde l'alignement global.
            if reponse < reponse_min or math.hypot(dx, dy) > decalage_max:
                dx = dy = 0.0
            dx, dy = dx * scale, dy * scale

            cxs = int(round(cx * scale))
            cys = int(round(cy * scale))
            # Extrait le patch recalé sub-pixel autour de la position réelle de l'AP dans la frame
            patch_s = cv2.getRectSubPix(im_s, (ts, ts), (cxs - 0.5 + dx, cys - 0.5 + dy))
            y0, x0 = cys - rs, cxs - rs
            y1, x1 = y0 + ts, x0 + ts
            if 0 <= y0 and y1 <= Hs and 0 <= x0 and x1 <= Ws:
                accum[y0:y1, x0:x1] += patch_s * w_patch
                poids_tot[y0:y1, x0:x1] += w_patch
        if progression:
            progression(n_ret + idx + 1, n_ret * 2, "Empilement Multi-AP…")

    # Zone non couverte par la grille AP (bords ciel noir) complétée par la moyenne globale
    glob_s = cv2.resize(np.mean(alignees, axis=0).astype(np.float32), (Ws, Hs), interpolation=cv2.INTER_CUBIC)
    masque_ok = poids_tot > 1e-6
    sortie = np.where(masque_ok, accum / np.maximum(poids_tot, 1e-6), glob_s).astype(np.float32)
    return ResultatStack(np.clip(sortie, 0.0, 255.0), len(frames), n_ret, len(centres), scale)


def empiler_ser(chemin: str, garder: float = 0.35, budget_mo: float = 1500.0, progression=None,
                **reglages) -> "ResultatStack":
    """Empile un .SER en le relisant depuis le disque. Première passe : la netteté de chaque image ;
    seconde passe : seules les meilleures sont chargées, et pas plus que le budget mémoire n'en permet
    (une image retenue coûte environ trois copies en flottants pendant l'alignement)."""
    from .capture import LecteurSER
    with LecteurSER(chemin) as ser:
        n = len(ser)
        if n == 0:
            raise ValueError("aucune image dans le SER")
        notes = []
        for i in range(n):
            im = ser.image(i, dematricer_bayer=False)
            notes.append(note_image(im if not ser.motif else cv2.resize(im.astype(np.float32), (ser.largeur // 2, ser.hauteur // 2), interpolation=cv2.INTER_AREA)))
            if progression and i % 50 == 0:
                progression(i, 2 * n, "Tri des images…")
        scores = classer(notes)
        a_garder = max(1, int(round(n * garder)))
        octets = ser.largeur * ser.hauteur * ser.canaux * 4 * 3
        a_garder = max(1, min(a_garder, int(budget_mo * 1e6 // octets)))
        retenues = [ser.image(i) for i, _ in scores[:a_garder]]
    return empiler_planetaire(retenues, garder=1.0, progression=progression, **reglages)


def _reference_pose(ref: np.ndarray):
    """Champ d'étoiles (ciel profond) : recalage sur les étoiles appariées. Sinon (planète, Lune) :
    recalage global sur le disque."""
    ref = ref.astype(np.float32)
    try:
        from .ciel_profond import SuiviEtoiles
        suivi = SuiviEtoiles(ref)
    except ValueError:
        suivi = None
    return vers_luma(ref), suivi


def _aligner_pose(suivi, ref_lum: np.ndarray, f: np.ndarray) -> np.ndarray:
    if suivi is not None:
        dx, dy, n = suivi.mesurer(f)
        if n >= 3:
            H, W = f.shape[:2]
            return cv2.warpAffine(f, np.float32([[1, 0, -dx], [0, 1, -dy]]), (W, H),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _aligner_global(ref_lum, f, vers_luma(f))


def charger_pose_fits(chemin: str, cote_ref: str = None, calibration=None) -> tuple[np.ndarray, str]:
    """Image de mesure d'une pose FITS de Graviton : calibration éventuelle sur le brut, moyenne 2 × 2
    si c'est une matrice de Bayer, demi-tour si la pose est de l'autre côté du pilier que la référence."""
    from .capture import lire_fits
    from .sequenceur import image_de_mesure
    brut, hdr = lire_fits(chemin)
    if calibration is not None:
        brut = calibration.appliquer(brut, hdr)
    im = image_de_mesure(brut, hdr.get("BAYERPAT")).astype(np.float32)
    cote = str(hdr.get("PIERSIDE", "") or "").strip()
    if cote_ref and cote and cote != cote_ref:
        im = np.ascontiguousarray(np.rot90(im, 2))
    return im, cote


def empiler_fits_disque(chemins: list[str], kappa: float = 2.5, calibration=None, progression=None) -> np.ndarray:
    """Empilement de poses longues relues depuis le disque, en deux passes, sans jamais garder plus de
    quelques images en mémoire : moyenne et dispersion de chaque pixel (images alignées), puis moyenne
    des seules valeurs à moins de kappa écarts-types (rejette avions, satellites, pixels chauds)."""
    if not chemins:
        raise ValueError("aucune pose à empiler")
    ref, cote_ref = charger_pose_fits(chemins[0], calibration=calibration)
    if len(chemins) == 1:
        return ref
    ref_lum, suivi = _reference_pose(ref)
    moy = np.zeros(ref.shape, np.float64)
    m2 = np.zeros(ref.shape, np.float64)
    n = 0
    total = 2 * len(chemins)
    for k, ch in enumerate(chemins):
        im = ref if k == 0 else _aligner_pose(suivi, ref_lum, charger_pose_fits(ch, cote_ref, calibration)[0])
        n += 1
        d = im - moy
        moy += d / n
        m2 += d * (im - moy)
        if progression:
            progression(k + 1, total, "Empilement : moyenne et dispersion…")
    seuil = kappa * np.maximum(np.sqrt(m2 / max(1, n - 1)), 1e-4)
    somme = np.zeros(ref.shape, np.float64)
    compte = np.zeros(ref.shape, np.float64)
    for k, ch in enumerate(chemins):
        im = ref if k == 0 else _aligner_pose(suivi, ref_lum, charger_pose_fits(ch, cote_ref, calibration)[0])
        garde = np.abs(im - moy) <= seuil
        somme += np.where(garde, im, 0.0)
        compte += garde
        if progression:
            progression(len(chemins) + k + 1, total, "Empilement : rejet des valeurs aberrantes…")
    return np.where(compte > 0, somme / np.maximum(compte, 1), moy).astype(np.float32)


def empiler_poses_longues(frames: list[np.ndarray], kappa: float = 2.5, iterations: int = 3) -> np.ndarray:
    """Alignement sub-pixel + moyenne itérative par sigma-clipping (rejette avions et pixels chauds)."""
    if not frames:
        raise ValueError("aucune frame à empiler")
    if len(frames) == 1:
        return frames[0].astype(np.float32)

    ref_lum, suivi = _reference_pose(frames[0])
    alignees = [frames[0].astype(np.float32)]
    for im in frames[1:]:
        alignees.append(_aligner_pose(suivi, ref_lum, im.astype(np.float32)))

    pile = np.stack(alignees, axis=0)
    masque = np.ones(pile.shape, dtype=bool)
    for _ in range(iterations):
        valide = np.where(masque, pile, np.nan)
        med = np.nanmedian(valide, axis=0)
        std = np.nanstd(valide, axis=0)
        masque = np.abs(pile - med) <= kappa * np.maximum(std, 1e-4)

    valide = np.where(masque, pile, np.nan)
    moy = np.nanmean(valide, axis=0)
    fallback = np.median(pile, axis=0)
    return np.where(np.isnan(moy), fallback, moy).astype(np.float32)
