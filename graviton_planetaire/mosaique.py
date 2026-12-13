"""Planification, capture automatisée et assemblage de mosaïques planétaires / lunaires."""

from dataclasses import dataclass, field
import datetime
import math
import os
import threading
import time

import cv2
import numpy as np

from .autofocus import autofocus_complet
from .capture import EnregistreurSER, ecrire_fits
from .nettete import vers_luma
from .stacking import empiler_planetaire


@dataclass
class TuileMosaique:
    col: int
    ligne: int
    ra_deg: float
    dec_deg: float
    dx_nom_px: float
    dy_nom_px: float
    chemin_ser: str = ""
    image: np.ndarray = None


@dataclass
class ResultatMosaique:
    image: np.ndarray
    tuiles: list[TuileMosaique]
    cols: int
    lignes: int
    annulee: bool = False
    nb_paires_recalées: int = 0


def planifier_grille_mosaique(
    ra_centre_deg: float,
    dec_centre_deg: float,
    largeur_px: int,
    hauteur_px: int,
    cols: int = 2,
    lignes: int = 2,
    chevauchement: float = 0.30,
    echelle_arcsec_px: float = 0.8,
    angle_cam_deg: float = 0.0,
) -> list[TuileMosaique]:
    """Calcule une grille de tuiles (ordre serpentin) centrée sur la cible."""
    chev = max(0.05, min(0.75, float(chevauchement)))
    pas_x = largeur_px * (1.0 - chev)
    pas_y = hauteur_px * (1.0 - chev)
    rad = math.radians(angle_cam_deg)
    co, si = math.cos(-rad), math.sin(-rad)
    cos_d = max(0.08, math.cos(math.radians(dec_centre_deg)))

    tuiles = []
    for ligne in range(lignes):
        ordre_cols = range(cols) if ligne % 2 == 0 else range(cols - 1, -1, -1)
        for col in ordre_cols:
            ox = (col - (cols - 1) / 2.0) * pas_x
            oy = (ligne - (lignes - 1) / 2.0) * pas_y
            sky_x = ox * co - oy * si
            sky_y = ox * si + oy * co
            ra_t = (ra_centre_deg + sky_x * echelle_arcsec_px / 3600.0 / cos_d) % 360.0
            dec_t = max(-90.0, min(90.0, dec_centre_deg - sky_y * echelle_arcsec_px / 3600.0))
            tuiles.append(TuileMosaique(col=col, ligne=ligne, ra_deg=ra_t, dec_deg=dec_t, dx_nom_px=ox, dy_nom_px=oy))
    return tuiles


def _estimer_decalage_voisine(im_a: np.ndarray, im_b: np.ndarray, dx_nom: float, dy_nom: float):
    """Mesure le décalage réel (dx, dy) entre deux tuiles adjacentes par corrélation de phase dans le recouvrement."""
    ha, wa = im_a.shape[:2]
    hb, wb = im_b.shape[:2]

    # Coordonnées dans le repère de im_a où im_b est attendue en (dx_nom, dy_nom)
    x0 = max(0, int(round(dx_nom)))
    y0 = max(0, int(round(dy_nom)))
    x1 = min(wa, int(round(dx_nom + wb)))
    y1 = min(ha, int(round(dy_nom + hb)))
    rw, rh = x1 - x0, y1 - y0
    if rw < 32 or rh < 32:
        return None

    bx0 = x0 - int(round(dx_nom))
    by0 = y0 - int(round(dy_nom))
    if bx0 < 0 or by0 < 0 or bx0 + rw > wb or by0 + rh > hb:
        return None

    la = vers_luma(im_a[y0:y1, x0:x1]).astype(np.float32)
    lb = vers_luma(im_b[by0:by0 + rh, bx0:bx0 + rw]).astype(np.float32)
    if float(la.std()) < 3.0 or float(lb.std()) < 3.0:
        return None

    # Filtre de Sobel + fenêtre de Hann : insensible aux petites variations d'éclairement
    ga = cv2.magnitude(cv2.Sobel(la, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(la, cv2.CV_32F, 0, 1, ksize=3))
    gb = cv2.magnitude(cv2.Sobel(lb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lb, cv2.CV_32F, 0, 1, ksize=3))
    han = cv2.createHanningWindow((rw, rh), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(ga, gb, han)
    if resp < 0.08 or math.hypot(sx, sy) > min(rw, rh) * 0.45:
        return None
    # phaseCorrelate(a, b) = (+sx, +sy) quand b est décalé de +sx -> recaler b de (-sx, -sy)
    return float(dx_nom - sx), float(dy_nom - sy), float(resp)


def assembler_mosaique(tuiles: list[TuileMosaique], cols: int = 2, lignes: int = 2) -> ResultatMosaique:
    """Aligne globalement les tuiles par moindres carrés et les fusionne par fondu en cosinus."""
    valides = [t for t in tuiles if t.image is not None]
    if not valides:
        raise ValueError("aucune tuile empilée à assembler")
    if len(valides) == 1:
        return ResultatMosaique(valides[0].image.astype(np.float32), tuiles, cols, lignes)

    n = len(valides)
    nom_x = np.array([t.dx_nom_px for t in valides], dtype=float)
    nom_y = np.array([t.dy_nom_px for t in valides], dtype=float)

    # Système linéaire surdéterminé : (p_j - p_i) = delta_mesure pour chaque paire voisine + ancre nominale faible
    lignes_a = []
    rhs_x = []
    rhs_y = []
    nb_rec = 0

    for i in range(n):
        ti = valides[i]
        for j in range(i + 1, n):
            tj = valides[j]
            if abs(ti.col - tj.col) + abs(ti.ligne - tj.ligne) != 1:
                continue
            dx_n = tj.dx_nom_px - ti.dx_nom_px
            dy_n = tj.dy_nom_px - ti.dy_nom_px
            mes = _estimer_decalage_voisine(ti.image, tj.image, dx_n, dy_n)
            if mes is None:
                continue
            dx_m, dy_m, resp = mes
            w = max(0.3, min(3.0, resp * 4.0))
            row = np.zeros(n, dtype=float)
            row[i] = -w
            row[j] = w
            lignes_a.append(row)
            rhs_x.append(w * dx_m)
            rhs_y.append(w * dy_m)
            nb_rec += 1

    # Ancrage doux sur la grille nominale (évite la dérive globale et positionne les tuiles de ciel noir)
    for k in range(n):
        row = np.zeros(n, dtype=float)
        row[k] = 0.05
        lignes_a.append(row)
        rhs_x.append(0.05 * nom_x[k])
        rhs_y.append(0.05 * nom_y[k])

    A = np.vstack(lignes_a)
    pos_x, _, _, _ = np.linalg.lstsq(A, np.asarray(rhs_x), rcond=None)
    pos_y, _, _, _ = np.linalg.lstsq(A, np.asarray(rhs_y), rcond=None)

    # Emprise totale de la mosaïque assemblée
    tailles = [(t.image.shape[1], t.image.shape[0]) for t in valides]
    x_min = min(px for px in pos_x)
    y_min = min(py for py in pos_y)
    x_max = max(px + w for px, (w, _) in zip(pos_x, tailles))
    y_max = max(py + h for py, (_, h) in zip(pos_y, tailles))

    cw = max(1, int(math.ceil(x_max - x_min)))
    ch = max(1, int(math.ceil(y_max - y_min)))
    est_coul = valides[0].image.ndim == 3
    accum = np.zeros((ch, cw, 3) if est_coul else (ch, cw), dtype=np.float32)
    poids_tot = np.zeros((ch, cw), dtype=np.float32)

    cache_poids = {}
    for k, t in enumerate(valides):
        im = t.image.astype(np.float32)
        th, tw = im.shape[:2]
        if (th, tw) not in cache_poids:
            # Masque de fondu doux vers les bords (bordure en sin²)
            edge = max(12, min(tw, th) // 6)
            wx = np.ones(tw, dtype=np.float32)
            wy = np.ones(th, dtype=np.float32)
            ramp = np.sin(np.linspace(0.05, math.pi / 2.0, edge, dtype=np.float32)) ** 2
            wx[:edge] = ramp
            wx[-edge:] = ramp[::-1]
            wy[:edge] = ramp
            wy[-edge:] = ramp[::-1]
            cache_poids[(th, tw)] = np.outer(wy, wx)
        w_mask = cache_poids[(th, tw)]

        ox = pos_x[k] - x_min
        oy = pos_y[k] - y_min
        fx = ox - math.floor(ox)
        fy = oy - math.floor(oy)
        if abs(fx) > 1e-3 or abs(fy) > 1e-3:
            m_sub = np.float32([[1, 0, fx], [0, 1, fy]])
            im = cv2.warpAffine(im, m_sub, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_sub = cv2.warpAffine(w_mask, m_sub, (tw, th), flags=cv2.INTER_LINEAR)
        else:
            w_sub = w_mask

        ix = int(math.floor(ox))
        iy = int(math.floor(oy))
        x_end = min(cw, ix + tw)
        y_end = min(ch, iy + th)
        sw, sh = x_end - ix, y_end - iy
        if sw <= 0 or sh <= 0:
            continue

        if est_coul:
            accum[iy:y_end, ix:x_end, :] += im[:sh, :sw, :] * w_sub[:sh, :sw, None]
        else:
            accum[iy:y_end, ix:x_end] += im[:sh, :sw] * w_sub[:sh, :sw]
        poids_tot[iy:y_end, ix:x_end] += w_sub[:sh, :sw]

    if est_coul:
        sortie = np.where(poids_tot[..., None] > 1e-5, accum / np.maximum(poids_tot[..., None], 1e-5), 0.0)
    else:
        sortie = np.where(poids_tot > 1e-5, accum / np.maximum(poids_tot, 1e-5), 0.0)
    return ResultatMosaique(np.clip(sortie, 0.0, 255.0).astype(np.float32), tuiles, cols, lignes, False, nb_rec)


def executer_mosaique(
    camera,
    monture,
    ra_centre_deg: float,
    dec_centre_deg: float,
    cols: int = 2,
    lignes: int = 2,
    chevauchement: float = 0.30,
    frames_par_tuile: int = 25,
    garder: float = 0.50,
    echelle_arcsec_px: float = 0.8,
    angle_cam_deg: float = 0.0,
    focuser=None,
    af_debut: bool = False,
    reglage_af: dict = None,
    stabilisation_s: float = 0.25,
    dossier_sortie: str = "captures",
    rappel=None,
    stop: threading.Event = None,
) -> ResultatMosaique:
    """Capture automatiquement chaque tuile en .SER, empile par Multi-AP et assemble la mosaïque."""
    stop = stop or threading.Event()
    os.makedirs(dossier_sortie, exist_ok=True)
    horodatage = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    sous_dossier = os.path.join(dossier_sortie, f"mosaique_{horodatage}")
    os.makedirs(sous_dossier, exist_ok=True)

    tuiles = planifier_grille_mosaique(
        ra_centre_deg, dec_centre_deg, camera.largeur, camera.hauteur,
        cols=cols, lignes=lignes, chevauchement=chevauchement,
        echelle_arcsec_px=echelle_arcsec_px, angle_cam_deg=angle_cam_deg,
    )

    annulee = False
    for idx, t in enumerate(tuiles, start=1):
        if stop.is_set():
            annulee = True
            break
        if rappel:
            rappel(idx, len(tuiles), f"Pointage tuile ({t.col + 1},{t.ligne + 1})…")
        monture.aller_a(t.ra_deg, t.dec_deg)
        monture.attendre()
        if stabilisation_s > 0:
            time.sleep(stabilisation_s)

        if idx == 1 and af_debut and focuser is not None:
            if rappel:
                rappel(idx, len(tuiles), "Autofocus sur tuile 1…")
            autofocus_complet(focuser, camera, stop=stop, **(reglage_af or dict(amplitude=900, pas=150, images=6)))
            if stop.is_set():
                annulee = True
                break

        if rappel:
            rappel(idx, len(tuiles), f"Capture tuile {idx}/{len(tuiles)} ({frames_par_tuile} img)…")
        chemin_ser = os.path.join(sous_dossier, f"tuile_{t.ligne}_{t.col}.ser")
        frames_mem = []
        with EnregistreurSER(chemin_ser, camera.largeur, camera.hauteur, couleur=getattr(camera, "est_couleur", False)) as ser:
            for _ in range(frames_par_tuile):
                if stop.is_set():
                    annulee = True
                    break
                im = camera.image()
                ser.ajouter(im)
                frames_mem.append(im)
        t.chemin_ser = chemin_ser
        if annulee or not frames_mem:
            break

        if rappel:
            rappel(idx, len(tuiles), f"Empilement tuile {idx}/{len(tuiles)}…")
        st = empiler_planetaire(frames_mem, garder=garder, taille_ap=64, drizzle=1.0)
        t.image = st.image

    if not any(t.image is not None for t in tuiles):
        return ResultatMosaique(np.zeros((camera.hauteur, camera.largeur), np.float32), tuiles, cols, lignes, True, 0)

    if rappel:
        rappel(len(tuiles), len(tuiles), "Assemblage global de la mosaïque…")
    res = assembler_mosaique(tuiles, cols=cols, lignes=lignes)
    res.annulee = annulee
    ecrire_fits(os.path.join(sous_dossier, "mosaique_finale.fits"), res.image, {"MOSAIC": f"{cols}x{lignes}"})
    return res
