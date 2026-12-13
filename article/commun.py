"""Outils communs aux scripts de l'article : lecture des fichiers Hubble, recadrage, géométrie du disque."""

import datetime
import glob
import os
import sys

import cv2
import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

# Dossier des données Hubble (non versionné) et dossier de sortie des figures.
DONNEES = os.environ.get("GRAVITON_DONNEES", os.path.join(RACINE, "donnees_hubble"))
SORTIE = os.environ.get("GRAVITON_FIGURES", os.path.join(RACINE, "article", "sorties"))


def lire_hst(chemin: str):
    """Extension SCI d'un fichier _drz Hubble et en-têtes fusionnés. La première ligne d'un FITS est le bas
    de l'image : on la remet en haut pour avoir le ciel vu de face (sinon l'image est en miroir)."""
    raw = open(chemin, "rb").read()
    pos, prim = 0, {}
    while pos < len(raw):
        meta = {}
        while pos < len(raw):
            bloc = raw[pos:pos + 2880].decode("ascii", "ignore")
            pos += 2880
            fin = False
            for i in range(0, 2880, 80):
                carte = bloc[i:i + 80]
                if carte.rstrip() == "END":
                    fin = True
                    break
                if "=" in carte[:10]:
                    meta[carte[:8].strip()] = carte[10:].split("/")[0].strip().strip("'").strip()
            if fin:
                break
        prim = prim or meta
        nax = int(meta.get("NAXIS", "0") or 0)
        bp = int(meta.get("BITPIX", "8") or 8)
        forme = [int(meta.get(f"NAXIS{k}", "0")) for k in range(1, nax + 1)]
        n = int(np.prod(forme)) if nax else 0
        taille = (n + int(meta.get("PCOUNT", "0") or 0)) * int(meta.get("GCOUNT", "1") or 1) * (abs(bp) // 8)
        if nax == 2 and n and meta.get("EXTNAME", "SCI") == "SCI":
            dt = {-32: ">f4", -64: ">f8", 16: ">i2", 32: ">i4"}[bp]
            a = np.frombuffer(raw[pos:pos + n * (abs(bp) // 8)], dtype=dt).reshape(forme[1], forme[0]).astype(np.float32)
            return np.ascontiguousarray(np.flipud(np.nan_to_num(a))), {**prim, **meta}
        pos += ((taille + 2879) // 2880) * 2880
    raise RuntimeError(f"pas d'extension SCI dans {chemin}")


def date_obs(entete: dict) -> datetime.datetime:
    return datetime.datetime.fromisoformat(entete["DATE-OBS"] + "T" + entete["TIME-OBS"]).replace(tzinfo=datetime.timezone.utc)


def fichier(racine_nom: str) -> str:
    chemin = os.path.join(DONNEES, f"{racine_nom}_drz.fits")
    if not os.path.isfile(chemin):
        raise FileNotFoundError(f"{chemin} absent : lancer d'abord article/telecharger_hubble.py")
    return chemin


def recadrer_echelle(a: np.ndarray, demi: int = 620, reduc: int = 2) -> np.ndarray:
    """Recadre autour du disque en gardant l'échelle (0,04"/px) et l'intensité calibrée (e-/s)."""
    a = np.clip(a, 0, None)
    lis = cv2.GaussianBlur(a, (0, 0), 4)
    m = (lis > 0.25 * np.percentile(lis, 99.5)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cx, cy = int(cen[i][0]), int(cen[i][1])
    c = np.zeros((2 * demi, 2 * demi), np.float32)
    src = a[max(0, cy - demi):cy + demi, max(0, cx - demi):cx + demi]
    c[:src.shape[0], :src.shape[1]] = src
    c = cv2.medianBlur(c, 3)
    return cv2.resize(c, (2 * demi // reduc, 2 * demi // reduc), interpolation=cv2.INTER_AREA)


def recadrer_normalise(a: np.ndarray, taille: int = 520) -> np.ndarray:
    """Recadre autour de l'objet et normalise sur 0..225 (pour les compositions d'images)."""
    a = np.clip(a, 0, None)
    bas = a[a <= np.percentile(a, 50)]
    a = cv2.medianBlur(np.clip(a - np.median(bas), 0, None), 5)
    a = np.clip(a / max(np.percentile(a, 99.6), 1e-3) * 225, 0, 255)
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 9).astype(np.uint8))
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x0, y0, w, h, _ = st[i]
    cx, cy, d = x0 + w // 2, y0 + h // 2, int(max(w, h) * 0.68)
    c = a[max(0, cy - d):cy + d, max(0, cx - d):cx + d]
    return cv2.resize(c, (taille, taille), interpolation=cv2.INTER_AREA).astype(np.float32)


def sortie(nom: str) -> str:
    os.makedirs(SORTIE, exist_ok=True)
    return os.path.join(SORTIE, nom)


def lister(motif: str = "*_drz.fits") -> list:
    return sorted(glob.glob(os.path.join(DONNEES, motif)))
