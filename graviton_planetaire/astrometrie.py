"""Résolveur astrométrique (triangulation d'étoiles locale + ASTAP CLI) et pointage centré."""

from dataclasses import dataclass
import math
import os
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np

from .capture import ecrire_fits
from .ephemerides import decalage_tangentiel_arcsec, separation_deg
from .nettete import centroide_planete, vers_luma, zone_planete


@dataclass
class ResolutionAstro:
    reussi: bool
    ra_deg: float = 0.0
    dec_deg: float = 0.0
    angle_deg: float = 0.0
    echelle_arcsec_px: float = 0.0
    nb_inliers: int = 0
    methode: str = ""
    erreur: str = ""


def detecter_etoiles(img: np.ndarray, seuil_sigma: float = 5.0, max_etoiles: int = 40):
    """Détecte les sources ponctuelles stellaires [(x, y, flux), ...], en filtrant les gros disques planétaires."""
    lum = vers_luma(img).astype(np.float32)
    fond = float(np.median(lum))
    mad = float(np.median(np.abs(lum - fond))) * 1.4826
    bruit = max(mad, 1.5)
    net = cv2.GaussianBlur(lum - fond, (0, 0), 1.0)
    _, masque = cv2.threshold(net, seuil_sigma * bruit, 255, cv2.THRESH_BINARY)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    if n < 2:
        return []

    etoiles = []
    H, W = lum.shape
    for i in range(1, n):
        x, y, w, h, aire = stats[i]
        # Ignore les artefacts 1 px et les gros disques planétaires (> 28 px)
        if aire < 3 or w > 28 or h > 28:
            continue
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(W, x + w + 1), min(H, y + h + 1)
        patch = np.clip(lum[y0:y1, x0:x1] - fond, 0.0, None)
        flux = float(patch.sum())
        if flux <= 0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cx = float((xx * patch).sum() / flux)
        cy = float((yy * patch).sum() / flux)
        etoiles.append((cx, cy, flux))

    etoiles.sort(key=lambda e: e[2], reverse=True)
    return etoiles[:max_etoiles]


def _descripteurs_triangles(pts_xy: np.ndarray, max_pts: int = 16):
    """Forme tous les triangles ordonnés avec invariants géométriques (b/c, a/c, aire_norm)."""
    n = min(len(pts_xy), max_pts)
    tris = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                p = pts_xy[[i, j, k]]
                d_ij = float(np.linalg.norm(p[1] - p[0]))
                d_jk = float(np.linalg.norm(p[2] - p[1]))
                d_ki = float(np.linalg.norm(p[0] - p[2]))
                # Associe chaque sommet à son côté opposé
                paires = [(d_jk, i), (d_ki, j), (d_ij, k)]
                paires.sort(key=lambda t: t[0])
                a, b, c = paires[0][0], paires[1][0], paires[2][0]
                if c < 12.0 or a / c < 0.08:
                    continue
                idx_s = [paires[0][1], paires[1][1], paires[2][1]]
                tris.append((b / c, a / c, c, idx_s))
    return tris


def _ajuster_similitude(src_pts: np.ndarray, dst_pts: np.ndarray):
    """Estime la similitude 2D (dst = R_echelle @ src + t) par moindres carrés (Procrustes)."""
    ms = src_pts.mean(axis=0)
    md = dst_pts.mean(axis=0)
    sc = src_pts - ms
    dc = dst_pts - md
    norm_s = float(np.sum(sc * sc))
    if norm_s < 1e-9:
        return None
    h = sc.T @ dc
    u, s_val, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    echelle = float(np.sum(s_val) / norm_s)
    t = md - echelle * (r @ ms)
    return echelle, r, t


def resoudre_champ_local(img: np.ndarray, catalogue_etoiles, ra_est_deg: float, dec_est_deg: float,
                         echelle_init_arcsec_px: float = None, tol_desc: float = 0.02,
                         tol_echelle: float = 0.35, rayon_appariement_px: float = 6.0) -> ResolutionAstro:
    """Résout le champ par triangles d'étoiles sur un catalogue [(ra, dec, flux), ...].

    D'abord avec les étoiles du catalogue proches du champ (la plupart sont alors sur l'image, les
    triangles se retrouvent), puis sur un disque plus large si l'estimation de position est loin."""
    H, W = img.shape[:2]
    ech_ref = echelle_init_arcsec_px or 2.0
    demi_diag = 0.5 * math.hypot(W, H) * ech_ref / 3600.0
    res = None
    for rayon in (demi_diag, demi_diag + 0.15, max(0.7, min(4.0, 3.2 * demi_diag))):
        res = _resoudre_rayon(img, catalogue_etoiles, ra_est_deg, dec_est_deg, echelle_init_arcsec_px,
                              tol_desc, tol_echelle, rayon_appariement_px, rayon)
        if res.reussi:
            return res
    return res


def _resoudre_rayon(img, catalogue_etoiles, ra_est_deg, dec_est_deg, echelle_init_arcsec_px,
                    tol_desc, tol_echelle, rayon_appariement_px, rayon_rech) -> ResolutionAstro:
    etoiles_img = detecter_etoiles(img, seuil_sigma=4.0, max_etoiles=30)
    if len(etoiles_img) < 4:
        return ResolutionAstro(False, erreur=f"trop peu d'étoiles détectées ({len(etoiles_img)})")

    H, W = img.shape[:2]
    pts_img = np.array([[e[0] - W / 2.0, e[1] - H / 2.0] for e in etoiles_img], dtype=float)
    proches = [e for e in catalogue_etoiles if separation_deg(ra_est_deg, dec_est_deg, e[0], e[1]) <= rayon_rech]
    proches.sort(key=lambda e: e[2], reverse=True)
    proches = proches[:75]
    if len(proches) < 4:
        return ResolutionAstro(False, erreur="catalogue local insuffisant autour de la position estimée")

    # Plan tangent caméra en Y inversé (-d_nord correspond à +Y écran)
    pts_cat = np.array([
        [de[0], -de[1]]
        for e in proches
        for de in [decalage_tangentiel_arcsec(ra_est_deg, dec_est_deg, e[0], e[1])]
    ], dtype=float)

    tris_img = _descripteurs_triangles(pts_img, max_pts=14)
    tris_cat = _descripteurs_triangles(pts_cat, max_pts=35)
    if not tris_img or not tris_cat:
        return ResolutionAstro(False, erreur="aucun triangle stellaire exploitable")

    desc_cat = np.array([[t[0], t[1]] for t in tris_cat], dtype=float)
    meilleur = None
    best_inliers = -1
    best_paire = None

    for bc, ac, c_img, idx_img in tris_img:
        dists = np.hypot(desc_cat[:, 0] - bc, desc_cat[:, 1] - ac)
        candidats = np.where(dists < tol_desc)[0]
        if len(candidats) == 0:
            continue
        src = pts_img[idx_img]
        for ci in candidats:
            _, _, c_cat, idx_cat = tris_cat[ci]
            ech_est = c_cat / c_img
            if echelle_init_arcsec_px is not None:
                if abs(ech_est - echelle_init_arcsec_px) / echelle_init_arcsec_px > tol_echelle:
                    continue
            dst = pts_cat[idx_cat]
            sim = _ajuster_similitude(src, dst)
            if sim is None:
                continue
            echelle, r, t = sim
            proj_cat = echelle * (pts_img @ r.T) + t
            # Compte combien d'étoiles image correspondent à des étoiles du catalogue
            tol_arcsec = rayon_appariement_px * echelle
            # Une étoile du catalogue ne compte qu'une fois : sinon deux étoiles image proches
            # l'une de l'autre gonflent une fausse solution.
            paires_i, paires_c = [], []
            for ii, pc in enumerate(proj_cat):
                d2 = np.hypot(pts_cat[:, 0] - pc[0], pts_cat[:, 1] - pc[1])
                jc = int(np.argmin(d2))
                if d2[jc] <= tol_arcsec and jc not in paires_c:
                    paires_i.append(ii)
                    paires_c.append(jc)
            if len(paires_i) > best_inliers:
                best_inliers = len(paires_i)
                best_paire = (paires_i, paires_c)
                meilleur = (echelle, r, t)

    # Quatre étoiles alignées par hasard arrivent souvent sur un champ riche : on demande qu'une part
    # des étoiles détectées soit retrouvée.
    minimum = max(4, min(8, int(math.ceil(0.3 * len(pts_img)))))
    if meilleur is None or best_inliers < minimum:
        return ResolutionAstro(False, erreur=f"échec triangulation ({max(best_inliers, 0)} correspondances)")

    # Affine la similitude sur tous les inliers
    pi, pc = best_paire
    echelle, r, t = _ajuster_similitude(pts_img[pi], pts_cat[pc])
    # Centre caméra = (0, 0) dans pts_img -> t = (d_est, -d_nord) en arcsec autour de (ra_est, dec_est)
    d_est, d_nord = float(t[0]), -float(t[1])
    cos_d = max(0.05, math.cos(math.radians(dec_est_deg)))
    ra_res = (ra_est_deg + d_est / 3600.0 / cos_d) % 360.0
    dec_res = max(-90.0, min(90.0, dec_est_deg + d_nord / 3600.0))
    # Camera tourne de +angle_cam -> R(-angle_cam) pour passer de pts_img a pts_cat
    angle = -math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return ResolutionAstro(
        reussi=True,
        ra_deg=ra_res,
        dec_deg=dec_res,
        angle_deg=angle,
        echelle_arcsec_px=echelle,
        nb_inliers=best_inliers,
        methode="Triangles locaux",
    )


def calculer_echantillonnage_et_fov(largeur_px: int, hauteur_px: int,
                                   focale_mm: float, taille_pixel_um: float) -> tuple[float, float]:
    """Calcule (arcsec_par_pixel, fov_hauteur_deg) à partir de la focale et du pas pixel."""
    if focale_mm <= 0 or taille_pixel_um <= 0:
        return 0.8, 1.5
    ech = 206.2648 * float(taille_pixel_um) / float(focale_mm)
    fov_h_deg = max(0.05, float(hauteur_px) * ech / 3600.0)
    return ech, fov_h_deg


def trouver_astap(chemin_perso: str = None) -> str | None:
    """Cherche astap_cli ou astap sur le système (ou utilise le chemin fourni)."""
    if chemin_perso and os.path.isfile(chemin_perso):
        return chemin_perso
    for cmd in ("astap_cli", "astap"):
        p = shutil.which(cmd)
        if p:
            return p
    local = os.environ.get("LOCALAPPDATA", "")
    for chemin in (
        r"C:\Program Files\astap\astap_cli.exe",
        r"C:\Program Files\astap\astap.exe",
        os.path.join(local, "Programs", "astap", "astap_cli.exe"),
        os.path.join(local, "Programs", "astap", "astap.exe"),
        "/usr/bin/astap_cli", "/usr/local/bin/astap_cli", "/Applications/ASTAP.app/Contents/MacOS/astap",
    ):
        if os.path.isfile(chemin):
            return chemin
    return None


def resoudre_astap(img: np.ndarray, ra_est_deg: float, dec_est_deg: float,
                   fov_deg: float = 1.5, executable: str = None) -> ResolutionAstro:
    """Résout une image via ASTAP CLI (si installé sur la machine)."""
    exe = trouver_astap(executable)
    if not exe:
        return ResolutionAstro(False, erreur="ASTAP introuvable (installe ASTAP et une base d'étoiles : D80 pour un champ "
                                             "étroit comme le Mak 150, D50 pour un champ moyen ; ou indique son chemin)")

    with tempfile.TemporaryDirectory() as tmp:
        fits_path = os.path.join(tmp, "champ.fits")
        from .catalogue_ciel import deprecesser
        ra_j2000, dec_j2000 = deprecesser(ra_est_deg, dec_est_deg)
        ecrire_fits(fits_path, vers_luma(img), {"RA": ra_j2000, "DEC": dec_j2000})
        cmd = [
            exe, "-f", fits_path,
            "-ra", f"{(ra_j2000 / 15.0):.6f}",
            "-spd", f"{(dec_j2000 + 90.0):.6f}",
            "-fov", f"{fov_deg:.3f}",
            "-r", "15",
            "-wcs",
        ]
        try:
            # Une base D80 sur un champ très étroit peut demander plusieurs dizaines de secondes.
            subprocess.run(cmd, timeout=60, capture_output=True, check=False)
        except Exception as e:
            return ResolutionAstro(False, erreur=f"erreur ASTAP : {e}")

        ini_path = os.path.splitext(fits_path)[0] + ".ini"
        if not os.path.isfile(ini_path):
            return ResolutionAstro(False, erreur="ASTAP n'a pas produit de solution")
        vals = {}
        with open(ini_path, "r", encoding="utf-8", errors="ignore") as f:
            for lig in f:
                if "=" in lig:
                    k, v = lig.split("=", 1)
                    vals[k.strip()] = v.strip()
        if vals.get("PLTSOLVD", "").upper() != "T":
            return ResolutionAstro(False, erreur=vals.get("WARNING", "ASTAP non résolu"))
        # ASTAP rend des coordonnées J2000 ; la monture et les cibles sont en coordonnées de la date
        # (≈ 22′ d'écart en 2026, deux fois le champ du Mak) : on applique la précession.
        from .catalogue_ciel import precesser
        ra, dec = precesser(float(vals["CRVAL1"]), float(vals["CRVAL2"]))
        cd11 = float(vals.get("CD1_1", 0.0))
        cd12 = float(vals.get("CD1_2", 0.0))
        cd21 = float(vals.get("CD2_1", 0.0))
        cd22 = float(vals.get("CD2_2", 0.0))
        ech = math.sqrt(abs(cd11 * cd22 - cd12 * cd21)) * 3600.0
        ang = math.degrees(math.atan2(cd21, cd11))
        return ResolutionAstro(True, ra, dec, ang, ech, 0, "ASTAP")


def resoudre_champ(img: np.ndarray, ra_est_deg: float, dec_est_deg: float,
                   catalogue_etoiles=None, echelle_init_arcsec_px: float = None,
                   fov_deg: float = 1.5, executable_astap: str = None) -> ResolutionAstro:
    """Résout le champ sur catalogue local (simulation) ou via ASTAP (vrai ciel)."""
    r_local = None
    if catalogue_etoiles:
        r_local = resoudre_champ_local(img, catalogue_etoiles, ra_est_deg, dec_est_deg, echelle_init_arcsec_px)
        if r_local.reussi:
            return r_local
    if trouver_astap(executable_astap):
        return resoudre_astap(img, ra_est_deg, dec_est_deg, fov_deg, executable=executable_astap)
    if fov_deg < 0.35:
        return ResolutionAstro(
            False,
            erreur="champ trop étroit sans ASTAP (< 0,35°) : utilise une 2e caméra chercheur, enlève la Barlow, ou clique « Recentrer disque »",
        )
    if r_local is not None:
        # Simulation : la vraie cause (souvent la mise au point ou une pose trop courte).
        return ResolutionAstro(False, erreur=f"{r_local.erreur} — mise au point faite, pose assez longue ?")
    return ResolutionAstro(False, erreur="ASTAP non installé (installe ASTAP + base d'étoiles D50 pour résoudre le vrai ciel)")


def recentrer_planete_direct(monture, camera, ra_cible_deg: float, dec_cible_deg: float,
                             angle_deg: float = 0.0, echelle_arcsec_px: float = 0.8,
                             essais_max: int = 3, tolerance_px: float = 3.0) -> bool:
    """Règle fine du pointage uniquement d'après le disque planétaire visible sur le capteur."""
    for _ in range(essais_max):
        img = camera.image()
        z = zone_planete(img)
        if z is None:
            return False
        c = centroide_planete(img, z)
        if c is None:
            return False
        H, W = img.shape[:2]
        dx, dy = c[0] - W / 2.0, c[1] - H / 2.0
        if math.hypot(dx, dy) <= tolerance_px:
            return True
        rad = math.radians(angle_deg)
        co, si = math.cos(-rad), math.sin(-rad)
        d_est = (dx * co - dy * si) * echelle_arcsec_px
        d_nord = -(dx * si + dy * co) * echelle_arcsec_px
        ra_cur, dec_cur = monture.position()
        cos_d = max(0.05, math.cos(math.radians(dec_cur)))
        ra_adj = (ra_cur - d_est / 3600.0 / cos_d) % 360.0
        dec_adj = max(-90.0, min(90.0, dec_cur - d_nord / 3600.0))
        monture.synchroniser(ra_adj, dec_adj)
        monture.aller_a(ra_cible_deg, dec_cible_deg)
        monture.attendre()
    return True


def centrer_cible(monture, camera, ra_cible_deg: float, dec_cible_deg: float,
                  catalogue_etoiles=None, echelle_init_arcsec_px: float = None,
                  tolerance_arcmin: float = 0.5, essais_max: int = 4,
                  recentrer_disque: bool = True, rappel=None,
                  fov_deg: float = 1.5, executable_astap: str = None,
                  camera_disque=None):
    """Boucle Plate Solve -> Sync -> GoTo -> affinage disque planétaire."""
    tolerance_deg = tolerance_arcmin / 60.0
    if monture.en_mouvement():
        monture.attendre()

    # Premier GoTo vers la cible
    monture.aller_a(ra_cible_deg, dec_cible_deg)
    monture.attendre()

    derniere_res = None
    for k in range(1, essais_max + 1):
        img = capturer_pour_resolution(camera, 4) if (not catalogue_etoiles and fov_deg < 0.8) else camera.image()
        ra_m, dec_m = monture.position()
        res = resoudre_champ(img, ra_m, dec_m, catalogue_etoiles, echelle_init_arcsec_px,
                             fov_deg=fov_deg, executable_astap=executable_astap)
        derniere_res = res
        if not res.reussi:
            if rappel:
                rappel(k, essais_max, res)
            continue
        monture.synchroniser(res.ra_deg, res.dec_deg)
        err_deg = separation_deg(res.ra_deg, res.dec_deg, ra_cible_deg, dec_cible_deg)
        if rappel:
            rappel(k, essais_max, res)
        if err_deg <= tolerance_deg:
            break
        monture.aller_a(ra_cible_deg, dec_cible_deg)
        monture.attendre()

    # Affinage final au pixel près sur la planète (sur caméra principale même si solve via 2e caméra)
    cam_planete = camera_disque or camera
    if recentrer_disque and derniere_res and derniere_res.reussi:
        ech_p = getattr(cam_planete, "echelle_arcsec_px", None) or derniere_res.echelle_arcsec_px
        recentrer_planete_direct(
            monture, cam_planete, ra_cible_deg, dec_cible_deg,
            angle_deg=derniere_res.angle_deg, echelle_arcsec_px=ech_p,
        )
    return derniere_res


def capturer_pour_resolution(camera, nb_frames: int = 5) -> np.ndarray:
    """Somme plusieurs poses et étire l'histogramme pour révéler des étoiles faibles sans démonter la Barlow."""
    accum = None
    for _ in range(max(1, int(nb_frames))):
        lum = vers_luma(camera.image()).astype(np.float32)
        accum = lum if accum is None else (accum + lum)
    moy = accum / max(1, int(nb_frames))
    p_bas = float(np.percentile(moy, 10))
    p_haut = float(np.percentile(moy, 99.8))
    if p_haut - p_bas < 1.0:
        return np.clip(moy, 0, 255).astype(np.uint8)
    etiree = (moy - p_bas) * (240.0 / (p_haut - p_bas))
    return np.clip(etiree, 0, 255).astype(np.uint8)


def _astre_detecte(img: np.ndarray, seuil_contraste: float = 18.0):
    lum = vers_luma(img).astype(np.float32)
    lisse = cv2.GaussianBlur(lum, (0, 0), 2.5)
    if float(lisse.max() - np.median(lisse)) < seuil_contraste:
        return None
    z = zone_planete(img)
    if z is None or z[2] * z[3] < 25:
        return None
    return z


def rechercher_et_centrer_spirale(monture, camera, ra_cible_deg: float, dec_cible_deg: float,
                                  echelle_arcsec_px: float = 0.8, angle_deg: float = 0.0,
                                  pas_chevauchement: float = 0.65, anneaux_max: int = 4,
                                  rappel=None, stop=None) -> tuple[bool, int]:
    """Recherche en spirale sans démonter le train optique, centre la planète et synchronise l'EQ5."""
    if monture.en_mouvement():
        monture.attendre()
    ra0, dec0 = monture.position()
    pas_arcsec = min(camera.largeur, camera.hauteur) * float(echelle_arcsec_px) * float(pas_chevauchement)
    pas_dec_deg = pas_arcsec / 3600.0
    cos_d0 = max(0.1, math.cos(math.radians(dec0)))
    pas_ra_deg = pas_dec_deg / cos_d0

    # Génère une spirale carrée (0,0), (1,0), (1,1), ...
    coords = [(0, 0)]
    gx, gy = 0, 0
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    longueur = 1
    d_idx = 0
    limite = (2 * anneaux_max + 1) ** 2
    while len(coords) < limite:
        dx, dy = dirs[d_idx % 4]
        for _ in range(longueur):
            gx += dx
            gy += dy
            coords.append((gx, gy))
            if len(coords) >= limite:
                break
        d_idx += 1
        if d_idx % 2 == 0:
            longueur += 1

    for idx, (sx, sy) in enumerate(coords, start=1):
        if stop is not None and stop.is_set():
            return False, idx
        if idx > 1:
            monture.aller_a((ra0 + sx * pas_ra_deg) % 360.0, max(-90.0, min(90.0, dec0 + sy * pas_dec_deg)))
            monture.attendre()
        im = camera.image()
        z = _astre_detecte(im)
        if rappel:
            rappel(idx, len(coords), sx, sy, z is not None)
        if z is not None:
            ok = recentrer_planete_direct(
                monture, camera, ra_cible_deg, dec_cible_deg,
                angle_deg=angle_deg, echelle_arcsec_px=echelle_arcsec_px,
            )
            return ok, idx
    return False, len(coords)
