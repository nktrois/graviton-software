"""Reconnaissance de la planète visée à partir de l'image, recoupée avec les éphémérides.

Indices utilisés : forme (anneaux, phase), couleur (rapport rouge/bleu), taille apparente quand
l'échantillonnage de la caméra est connu, et visibilité (une planète trop près du Soleil est exclue).
Si le résultat n'est pas net, `identifier_planete` renvoie `nom=None` : c'est alors à l'utilisateur
de choisir dans la liste `classement`.
"""

import math
from datetime import datetime

import cv2
import numpy as np

from graviton_planetaire.ephemerides import _ORBITES, geometrie_cible

# Rapport rouge/bleu moyen sur le disque (balance des blancs neutre).
ROUGE_BLEU = {
    "Mercure": 1.07, "Vénus": 1.15, "Mars": 2.3, "Jupiter": 1.4,
    "Saturne": 1.45, "Uranus": 0.65, "Neptune": 0.35,
}
ELONGATION_MIN_DEG = 12.0
# Étalement par la turbulence et la mise au point, ajouté en quadrature à la taille attendue.
ETALEMENT_ARCSEC = 4.0
SEUIL_CONFIANCE = 0.8


def _luma(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    if f.ndim == 3:
        return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return f


def mesurer_disque(img: np.ndarray) -> dict:
    """Mesures géométriques et colorimétriques de l'objet le plus étendu de l'image."""
    lum = cv2.GaussianBlur(_luma(img), (5, 5), 1.2)
    h, w = lum.shape
    bas = lum[lum <= np.percentile(lum, 50.0)]
    fond = float(np.median(bas)) if bas.size else 0.0
    bruit = max(float(np.median(np.abs(bas - fond))) * 1.4826 if bas.size else 0.0, 1e-3)
    # Champ rempli (Lune, ou planète plus grande que le capteur) : la moitié sombre de l'image n'est pas
    # du ciel uniforme mais de la surface, bien plus dispersée que le bruit d'un pixel à l'autre.
    brut = _luma(img)
    bruit_pixel = float(np.median(np.abs(np.diff(brut, axis=1)))) * 1.4826 / math.sqrt(2.0)
    if bruit > 4.0 * max(bruit_pixel, 1e-3) and bruit > 0.02 * max(float(np.percentile(lum, 99.5)) - fond, 1e-6):
        return {"trouve": True, "champ_rempli": True, "bords_touches": 4, "fraction_champ": 1.0}
    pic = float(np.percentile(lum, 99.5))
    seuil = fond + max(0.12 * (pic - fond), 4.0 * bruit)
    binaire = (lum > seuil).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binaire)
    if n <= 1:
        return {"trouve": False}
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    # Contour extérieur rempli : les bandes sombres ou la tache rouge ne doivent pas trouer le disque.
    contours, _ = cv2.findContours((labels == idx).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    plein = np.zeros((h, w), np.uint8)
    cv2.drawContours(plein, contours, -1, 1, thickness=-1)
    masque = plein.astype(bool)
    aire = float(masque.sum())
    if aire < 12:
        return {"trouve": False}
    ys, xs = np.nonzero(masque)
    bords = int(xs.min() <= 1) + int(ys.min() <= 1) + int(xs.max() >= w - 2) + int(ys.max() >= h - 2)

    # Axes principaux du masque (indépendants de l'orientation).
    cx, cy = xs.mean(), ys.mean()
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    vp = np.sort(np.linalg.eigvalsh(cov))[::-1]
    grand, petit = 2.0 * math.sqrt(max(vp[0], 1e-6)), 2.0 * math.sqrt(max(vp[1], 1e-6))
    # Largeur totale : plus grande étendue du masque (le long de l'axe principal).
    _, vecs = np.linalg.eigh(cov)
    axe = vecs[:, -1]
    proj = (xs - cx) * axe[0] + (ys - cy) * axe[1]
    proj_perp = -(xs - cx) * axe[1] + (ys - cy) * axe[0]
    etendue = float(proj.max() - proj.min() + 1.0)
    etendue_perp = float(proj_perp.max() - proj_perp.min() + 1.0)

    # Anneaux : un objet très allongé dont le centre est plus brillant en hauteur que les extrémités
    # (globe au milieu, anneaux fins de part et d'autre).
    allongement = etendue / max(etendue_perp, 1.0)
    bord_ext = np.abs(proj) > 0.38 * etendue
    epaisseur_centre = np.ptp(proj_perp[~bord_ext]) + 1.0 if np.any(~bord_ext) else 0.0
    epaisseur_bout = np.ptp(proj_perp[bord_ext]) + 1.0 if np.any(bord_ext) else 0.0
    anneaux = bool(allongement > 1.6 and epaisseur_centre > 1.4 * max(epaisseur_bout, 1.0))

    # Phase : rapport largeur éclairée / diamètre (le diamètre est l'étendue la plus grande).
    remplissage = aire / (math.pi * 0.25 * etendue * etendue)

    # Profil : un disque planétaire est presque plat (assombri au bord), une étoile est piquée au centre.
    vals = lum[masque] - fond
    profil = float(vals.mean() / max(np.percentile(vals, 99.0), 1e-6))

    mes = {
        "trouve": True, "champ_rempli": False, "profil": profil, "aire_px": aire, "bords_touches": bords,
        "fraction_champ": aire / float(h * w),
        "etendue_px": etendue, "largeur_px": etendue_perp,
        "allongement": allongement, "anneaux": anneaux,
        "rapport_axes": petit / max(grand, 1e-6), "remplissage": remplissage,
        "rouge_bleu": None,
    }
    if img.ndim == 3 and img.shape[2] >= 3:
        f = img.astype(np.float32)
        r = float(f[..., 0][masque].mean())
        b = float(f[..., 2][masque].mean())
        if b > 1e-6:
            mes["rouge_bleu"] = r / b
    return mes


def _penalite(mesure: float, attendu: float, sigma: float) -> float:
    return 0.5 * ((mesure - attendu) / sigma) ** 2


def identifier_planete(img: np.ndarray, moment: datetime = None, echelle_arcsec_px: float = None,
                       candidats=None) -> dict:
    """Renvoie {"nom": str ou None, "confiance": 0..1, "classement": [(nom, proba)], "raison": str,
    "mesures": dict}. `echelle_arcsec_px` n'est utilisé que s'il correspond à l'optique réelle."""
    mes = mesurer_disque(img)
    if not mes.get("trouve"):
        return {"nom": None, "confiance": 0.0, "classement": [], "raison": "aucun objet détecté", "mesures": mes}

    if mes.get("champ_rempli") or mes["bords_touches"] >= 3 or mes["fraction_champ"] > 0.45:
        return {"nom": "Lune", "confiance": 0.9, "classement": [("Lune", 0.9)],
                "raison": "l'objet remplit le champ", "mesures": mes}

    noms = list(candidats) if candidats else list(_ORBITES)
    scores, exclus = {}, []
    for nom in noms:
        g = geometrie_cible(nom, moment)
        if g["elongation_soleil_deg"] < ELONGATION_MIN_DEG:
            exclus.append(nom)
            continue
        s = 0.0
        # Anneaux : seul Saturne en a (sauf anneaux vus par la tranche, rare).
        if nom == "Saturne":
            s += 0.0 if mes["anneaux"] else 3.0
        elif mes["anneaux"]:
            s += 4.0
        # Couleur.
        if mes["rouge_bleu"] is not None:
            s += _penalite(math.log(mes["rouge_bleu"]), math.log(ROUGE_BLEU[nom]), 0.2)
        # Forme et profil ne disent quelque chose que si le disque est résolu (plus grand que la
        # turbulence et que ~25 px) ; sans échantillonnage connu, on les utilise toujours.
        resolu = not echelle_arcsec_px or (g["largeur_totale_arcsec"] > ETALEMENT_ARCSEC
                                           and g["largeur_totale_arcsec"] / float(echelle_arcsec_px) > 25.0)
        if resolu and not mes["anneaux"]:
            if nom in ("Mercure", "Vénus", "Mars"):
                s += _penalite(min(mes["remplissage"], 1.0), g["fraction_eclairee"], 0.2)
            else:
                s += _penalite(min(mes["remplissage"], 1.0), 1.0 - 0.5 * g["aplatissement"], 0.15)
                # Aplatissement du globe : net pour Jupiter (6,5 %), à peine visible ailleurs.
                s += _penalite(mes["rapport_axes"], 1.0 - g["aplatissement"], 0.02)
        if resolu:
            s += _penalite(mes["profil"], 0.68, 0.1)
        if echelle_arcsec_px:
            taille = mes["etendue_px"] * float(echelle_arcsec_px)
            s += _penalite(math.log(taille), math.log(math.hypot(g["largeur_totale_arcsec"], ETALEMENT_ARCSEC)), 0.3)
        scores[nom] = s

    # Une étoile (vitesse propre nulle) reste possible pour un objet piqué au centre et sans anneaux.
    if not mes["anneaux"]:
        s = _penalite(mes["profil"], 0.2, 0.12)
        if mes["rouge_bleu"] is None:
            s += 1.5
        else:
            s += _penalite(math.log(mes["rouge_bleu"]), math.log(0.95), 0.35)
        if echelle_arcsec_px:
            s += _penalite(math.log(mes["etendue_px"] * float(echelle_arcsec_px)), math.log(ETALEMENT_ARCSEC), 0.35)
        scores["Étoile"] = s

    if not scores:
        return {"nom": None, "confiance": 0.0, "classement": [], "mesures": mes,
                "raison": "aucune planète observable à cette date"}
    m = min(scores.values())
    poids = {n: math.exp(-(s - m)) for n, s in scores.items()}
    tot = sum(poids.values())
    classement = sorted(((n, p / tot) for n, p in poids.items()), key=lambda x: -x[1])
    nom, proba = classement[0]
    # Sans échelle, Vénus et Mercure (blanches, avec une phase) ne se distinguent pas de façon sûre.
    if not echelle_arcsec_px and nom in ("Vénus", "Mercure"):
        autre = "Mercure" if nom == "Vénus" else "Vénus"
        if autre in dict(classement):
            proba = min(proba, 0.5)
    indices = []
    if mes["anneaux"]:
        indices.append("anneaux")
    if mes["rouge_bleu"] is not None:
        indices.append(f"rouge/bleu {mes['rouge_bleu']:.2f}")
    indices.append(f"remplissage {mes['remplissage']:.2f}")
    if echelle_arcsec_px:
        indices.append(f"taille {mes['etendue_px'] * echelle_arcsec_px:.1f}\"")
    raison = ", ".join(indices)
    if exclus:
        raison += " · trop près du Soleil : " + ", ".join(exclus)
    return {"nom": nom if proba >= SEUIL_CONFIANCE else None, "confiance": proba,
            "classement": classement, "raison": raison, "mesures": mes}
