"""Figures et tableau d'imagerie Hubble de l'article (section 5) : dérotation des filtres, relief relatif
de Jupiter et de Saturne, super-résolution guidée du méthane sur une image dégradée.

    py -3.11 article/hubble_images.py
"""

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commun import date_obs, fichier, lire_hst, recadrer_normalise, sortie  # noqa: E402
from telecharger_hubble import JUPITER_COULEUR, SATURNE  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graviton_planetaire.traitement import (aligner_rvb, aligner_sur_reference, deconvoluer_richardson_lucy,  # noqa: E402
                                            deroter_vers, relief_nuageux_3d, super_resoudre_guide)


def jupiter():
    bandes, heures = {}, {}
    for filtre, rid in JUPITER_COULEUR.items():
        a, h = lire_hst(fichier(rid))
        bandes[filtre], heures[filtre] = recadrer_normalise(a), date_obs(h)
    dt = {f: (heures[f] - heures["F631N"]).total_seconds() / 60.0 for f in bandes}
    r = bandes["F631N"]

    def assembler(derot):
        out = {}
        for f in ("F502N", "F395N", "FQ727N", "FQ889N"):
            im = aligner_sur_reference(r, bandes[f])
            if derot:
                im, _ = deroter_vers(r, im, dt[f])
                im = aligner_sur_reference(r, im)
            out[f] = im
        rgb = np.clip(np.stack([r, out["F502N"] * 0.96, out["F395N"] * 0.95], -1), 0, 255).astype(np.float32)
        return rgb, out["FQ727N"], out["FQ889N"]

    def detail(x):
        return cv2.GaussianBlur(x, (0, 0), 1.5) - cv2.GaussianBlur(x, (0, 0), 8.0)

    m = cv2.erode((r > 0.3 * np.percentile(r, 99)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    gain = {}
    for f in ("F502N", "F395N"):
        im = aligner_sur_reference(r, bandes[f])
        d, _ = deroter_vers(r, im, dt[f])
        d = aligner_sur_reference(r, d)
        gain[f] = {"dt_min": dt[f], "translation": float(np.corrcoef(detail(r)[m], detail(im)[m])[0, 1]),
                   "derotation": float(np.corrcoef(detail(r)[m], detail(d)[m])[0, 1])}

    rgb0, _, _ = assembler(False)
    rgb, ir, ch4 = assembler(True)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), facecolor="black")
    z = slice(30, 230)
    for a_, im, t in zip(ax, (rgb0, rgb, rgb0[z, z], rgb[z, z]), ("Colour, translation-only registration", "Colour, filters derotated",
                                                                  "Limb zoom: translation", "Limb zoom: derotated")):
        a_.imshow(np.clip(im / 255, 0, 1))
        a_.set_title(t, color="w", fontsize=10)
        a_.axis("off")
    fig.suptitle("HST/WFC3 Jupiter: three filters over 7 min (4° of rotation between first and last)", color="w")
    fig.savefig(sortie("res_derotation_hst.png"), dpi=110, bbox_inches="tight", facecolor="black")
    plt.close(fig)

    coul, _, st = relief_nuageux_3d(rgb, ir, ch4, relief=2.5, azimut_deg=-42.0, mode="couleur")
    alt, _, _ = relief_nuageux_3d(rgb, ir, ch4, relief=2.5, azimut_deg=-42.0, mode="altitude")
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.8), facecolor="black")
    for a_, im, t in zip(ax, (rgb / 255, ch4 / 255, coul / 255, alt / 255),
                         ("HST colour (F631N, F502N, F395N)", "HST methane 889 nm (FQ889N)",
                          "Relative cloud-top relief, colour", "Relative cloud-top altitude")):
        a_.imshow(np.clip(im, 0, 1), cmap="gray" if im.ndim == 2 else None)
        a_.set_title(t, color="w", fontsize=10)
        a_.axis("off")
    fig.suptitle("Archival HST Jupiter (2023-12-10): relative cloud-top relief from CH4/continuum", color="w")
    fig.savefig(sortie("res_relief_hst.png"), dpi=110, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return gain, st


def recadrer_globe(a, taille=560):
    """Recadrage sur le globe de Saturne (les filtres n'ont pas tous la même taille de pixel, et les
    bouts des anneaux, faibles, ne sont pas détectés pareil d'un filtre à l'autre)."""
    a = np.clip(a, 0, None)
    bas = a[a <= np.percentile(a, 50)]
    a = cv2.medianBlur(np.clip(a - np.median(bas), 0, None), 5)
    a = np.clip(a / max(np.percentile(a, 99.6), 1e-3) * 225, 0, 255)
    m = (a > 9).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs, ys]).astype(float)
    c = pts.mean(0)
    _, vec = np.linalg.eigh(np.cov((pts - c).T))
    k = max(5, int(0.35 * np.ptp((pts - c) @ vec[:, 0])) | 1)
    o = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(o)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cx, cy = cen[i]
    d = int(2.6 * 0.5 * max(st[i][2:4]))
    x, y = int(cx), int(cy)
    out = np.zeros((2 * d, 2 * d), np.float32)
    src = a[max(0, y - d):y + d, max(0, x - d):x + d]
    out[:src.shape[0], :src.shape[1]] = src
    return cv2.resize(out, (taille, taille), interpolation=cv2.INTER_AREA)


def saturne():
    from graviton_planetaire.identification import identifier_planete
    b = {f: recadrer_globe(lire_hst(fichier(rid))[0]) for f, rid in SATURNE.items()}
    r = b["F631N"]
    rgb = np.stack([r, aligner_sur_reference(r, b["F547M"]), aligner_sur_reference(r, b["F336W"])], -1).astype(np.float32)
    centre = rgb[230:330, 230:330].reshape(-1, 3).mean(0)
    # Balance des couleurs réglée à l'œil (globe jaune pâle) : rendu seulement, sans effet sur la mesure.
    rgb = np.clip(rgb * (np.array([1.0, 0.92, 0.70]) * centre.mean() / centre)[None, None, :], 0, 255).astype(np.float32)
    ir = aligner_sur_reference(rgb, b["F689M"])
    ch4 = aligner_sur_reference(rgb, b["FQ889N"])
    ident = {n: identifier_planete(im) for n, im in (("couleur", rgb), ("methane", ch4))}
    coul, _, _ = relief_nuageux_3d(rgb, ir, ch4, relief=2.5, azimut_deg=-42.0, mode="couleur")
    alt, _, _ = relief_nuageux_3d(rgb, ir, ch4, relief=2.5, azimut_deg=-42.0, mode="altitude")
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), facecolor="black")
    for a_, im, t in zip(ax, (rgb / 255, ch4 / 255, coul / 255, alt / 255),
                         ("HST colour (F631N, F547M, F336W)", "HST methane 889 nm", "Relative relief, colour", "Relative altitude (rings excluded)")):
        a_.imshow(np.clip(im, 0, 1), cmap="gray" if im.ndim == 2 else None)
        a_.set_title(t, color="w", fontsize=10)
        a_.axis("off")
    fig.suptitle("Archival HST Saturn (2025-09-16), rings nearly edge-on", color="w")
    fig.savefig(sortie("res_saturn_hst.png"), dpi=110, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return {n: {"nom": v["nom"], "confiance": v["confiance"]} for n, v in ident.items()}


def super_resolution():
    """Image méthane FQ889N dégradée en conditions amateur (flou 2,4 px, bruit), restaurée par
    Richardson-Lucy et par la super-résolution guidée par l'infrarouge (FQ727N)."""
    def norm(a):
        return recadrer_normalise(a, 420)
    jr, jg, jb = (norm(lire_hst(fichier(JUPITER_COULEUR[f]))[0]) for f in ("F631N", "F502N", "F395N"))
    jir, jch4 = (norm(lire_hst(fichier(JUPITER_COULEUR[f]))[0]) for f in ("FQ727N", "FQ889N"))
    rgb_vrai = np.clip(np.stack([jr, aligner_sur_reference(jr, jg) * 0.96, aligner_sur_reference(jr, jb) * 0.95], -1), 0, 255).astype(np.float32)
    ir = aligner_sur_reference(rgb_vrai, jir)
    ch4_vrai = aligner_sur_reference(rgb_vrai, jch4)
    rng = np.random.default_rng(42)
    ir_amateur = cv2.GaussianBlur(ir, (0, 0), 0.65)
    flou = cv2.GaussianBlur(ch4_vrai, (0, 0), 2.4)
    bruit = rng.normal(0, 1, flou.shape).astype(np.float32) * np.sqrt(np.maximum(flou, 4.0)) * 0.85 + rng.normal(0, 5.5, flou.shape).astype(np.float32)
    ch4_bruite = np.clip(flou + bruit, 0, 255).astype(np.float32)
    rl = deconvoluer_richardson_lucy(ch4_bruite, sigma_psf=1.8, iterations=8, protection_limbe=True)
    sr = super_resoudre_guide(ch4_bruite, ir_amateur, force=0.88)
    m = (ir > 18.0)

    def psnr(x):
        return float(10 * np.log10(255.0 ** 2 / max(float(np.mean((ch4_vrai[m] - x[m]) ** 2)), 1e-6)))

    def corr(x):
        return float(np.corrcoef(ch4_vrai[m], x[m])[0, 1])

    return {n: {"psnr_db": round(psnr(x), 2), "r": round(corr(x), 3)} for n, x in (("degrade", ch4_bruite), ("richardson_lucy", rl), ("graviton_sr", sr))}


def main():
    gain, relief = jupiter()
    res = {"derotation": gain, "relief_jupiter": relief, "saturne_identification": saturne(), "super_resolution": super_resolution()}
    with open(sortie("hubble_images.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
