"""Banc de caractérisation matérielle du focuser (répétabilité HFR, jeu mécanique, décalages filtres).

Produit directement les chiffres (CSV + JSON) et la figure 300 dpi (unités SI en µm) pour la section
« Optical and on-sky characterization » de l'article HardwareX, soit en simulation, soit à partir de
vraies séries d'images FITS ou SER sur une étoile ou une source artificielle.
"""

import argparse
import csv
import glob
import json
import math
import os
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .autofocus import ajuster_v
from .camera import CameraSimulee, generer_catalogue_local
from .capture import LecteurSER, lire_fits
from .ciel_profond import hfr_etoiles
from .focuser import FocuserSimule
from .monture import MontureSimulee
from .nettete import vers_luma
from .roue_filtres import FILTRES_DEFAUT, RoueFiltresSimulee


def charger_images_source(source) -> list[tuple[np.ndarray, dict]]:
    """Charge une série d'images depuis un fichier .ser, un dossier/glob FITS ou une liste de chemins."""
    if isinstance(source, (list, tuple)):
        chemins = [str(p) for p in source]
        return [(img, hdr) for c in chemins for img, hdr in [lire_fits(c)]]

    src = str(source)
    if src.lower().endswith(".ser") and os.path.isfile(src):
        with LecteurSER(src) as lec:
            return [(lec.image(i), {"FRAME": i}) for i in range(len(lec))]

    if os.path.isdir(src):
        chemins = sorted(
            glob.glob(os.path.join(src, "*.fits")) + glob.glob(os.path.join(src, "*.fit"))
        )
    else:
        chemins = sorted(glob.glob(src))
    if not chemins:
        raise FileNotFoundError(f"Aucune image FITS/SER trouvée pour {source!r}")
    return [lire_fits(c) for c in chemins]


def _hfr_source_unique(img: np.ndarray, rayon: int = 16) -> float:
    """Mesure de repli sur une source lumineuse unique (étoile isolée ou sténopé de banc)."""
    lum = vers_luma(img).astype(np.float32)
    H, W = lum.shape
    fond = float(np.median(lum))
    lis = cv2.GaussianBlur(lum, (0, 0), 1.5)
    _, max_val, _, (cx, cy) = cv2.minMaxLoc(lis)
    if max_val <= fond + 1e-3:
        return float("nan")
    x0, x1 = max(0, cx - rayon), min(W, cx + rayon + 1)
    y0, y1 = max(0, cy - rayon), min(H, cy + rayon + 1)
    patch = np.clip(lum[y0:y1, x0:x1] - fond, 0.0, None)
    s = float(patch.sum())
    if s <= 0.0:
        return float("nan")
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mx = float((xx * patch).sum() / s)
    my = float((yy * patch).sum() / s)
    return float((np.hypot(xx - mx, yy - my) * patch).sum() / s)


def mesurer_hfr_source(img: np.ndarray, rayon: int = 16, pixel_um: float = 2.9) -> dict:
    """Mesure le HFR en pixels et en µm (SI) sur champ d'étoiles ou source ponctuelle unique."""
    hfr_px, n_et = hfr_etoiles(img, max_etoiles=20, rayon=rayon)
    if not np.isfinite(hfr_px) or n_et == 0:
        hfr_px = _hfr_source_unique(img, rayon=rayon)
        n_et = 1 if np.isfinite(hfr_px) else 0
    return {
        "hfr_px": float(hfr_px),
        "hfr_um": float(hfr_px * float(pixel_um)) if np.isfinite(hfr_px) else float("nan"),
        "n_sources": int(n_et),
    }


def _valider_pas_um(pas_um: float | None) -> float | None:
    """Retourne `float(pas_um)` si fourni (> 0), sinon `None` (pas non calibré)."""
    if pas_um is None:
        return None
    val = float(pas_um)
    if val <= 0.0:
        raise ValueError(f"La calibration pas_um doit être > 0 (reçu {pas_um!r}).")
    return val


def _stat_hfr(serie: list[dict], pas_um: float | None) -> dict:
    cal = _valider_pas_um(pas_um)
    hpx = np.array([r["hfr_px"] for r in serie], float)
    hum = np.array([r["hfr_um"] for r in serie], float)
    opt = np.array([r.get("position_optique", r.get("position_pas", 0.0)) for r in serie], float)
    sig_pas = float(np.std(opt, ddof=1)) if len(opt) > 1 else 0.0
    out = {
        "essais": serie,
        "n_cycles": len(serie),
        "pas_um": cal,
        "hfr_moy_px": float(np.nanmean(hpx)),
        "hfr_sigma_px": float(np.nanstd(hpx, ddof=1)) if len(hpx) > 1 else 0.0,
        "hfr_pp_px": float(np.nanmax(hpx) - np.nanmin(hpx)),
        "hfr_moy_um": float(np.nanmean(hum)),
        "hfr_sigma_um": float(np.nanstd(hum, ddof=1)) if len(hum) > 1 else 0.0,
        "pos_optique_sigma_pas": sig_pas,
        "hfr_pp_um": float(np.nanmax(hum) - np.nanmin(hum)),
    }
    if cal is not None:
        out["pos_optique_sigma_um"] = float(sig_pas * cal)
    return out


def analyser_repetabilite_images(source, *, pixel_um: float = 2.9, pas_um: float | None = None) -> dict:
    """Évalue la répétabilité du focuser sur une série d'images FITS ou SER (en pas, et µm si calibré)."""
    cal = _valider_pas_um(pas_um)
    images = charger_images_source(source)
    essais = []
    for k, (img, hdr) in enumerate(images, start=1):
        m = mesurer_hfr_source(img, pixel_um=pixel_um)
        pos = float(hdr.get("FOCPOS", k))
        item = {
            "cycle": k,
            "position_pas": pos,
            "position_optique": pos,
            "hfr_px": m["hfr_px"],
            "hfr_um": m["hfr_um"],
            "n_sources": m["n_sources"],
        }
        if cal is not None:
            item["position_um"] = pos * cal
        essais.append(item)
    return _stat_hfr(essais, cal)


def mesurer_repetabilite_focuser(
    focuser,
    camera,
    *,
    cible_pas: int = None,
    recul_pas: int = 400,
    n_cycles: int = 8,
    pixel_um: float = 2.9,
    pas_um: float | None = None,
) -> dict:
    """Effectue N allers-retours vers `cible_pas` (approche toujours par le bas) et mesure HFR."""
    cal = _valider_pas_um(pas_um)
    if cible_pas is None:
        cible_pas = int(focuser.position())
    essais = []
    for k in range(1, int(n_cycles) + 1):
        sens_aller = -int(recul_pas) if (k % 2 == 1) else int(recul_pas)
        focuser.aller_a(cible_pas + sens_aller)
        focuser.attendre()
        # Sur-course constante depuis le bas avant d'arriver sur la cible
        focuser.aller_a(max(0, cible_pas - 120))
        focuser.attendre()
        focuser.aller_a(cible_pas)
        focuser.attendre()
        img = camera.image()
        m = mesurer_hfr_source(img, pixel_um=pixel_um)
        pos_opt = float(focuser.position_optique() if hasattr(focuser, "position_optique") else focuser.position())
        item = {
            "cycle": k,
            "position_pas": float(cible_pas),
            "position_optique": pos_opt,
            "hfr_px": m["hfr_px"],
            "hfr_um": m["hfr_um"],
            "n_sources": m["n_sources"],
        }
        if cal is not None:
            item["position_um"] = float(cible_pas) * cal
        essais.append(item)
    return _stat_hfr(essais, cal)


def _depiler_jeu(positions_up, hfrs_up, positions_down, hfrs_down, pixel_um: float, pas_um: float | None) -> dict:
    cal = _valider_pas_um(pas_um)
    pts_up = list(zip(positions_up, hfrs_up))
    pts_dn = list(zip(positions_down, hfrs_down))
    best_up, courbe_up, _ = ajuster_v(pts_up)
    best_dn, courbe_dn, _ = ajuster_v(pts_dn)
    if best_up is None:
        best_up = int(positions_up[int(np.argmin(hfrs_up))])
    if best_dn is None:
        best_dn = int(positions_down[int(np.argmin(hfrs_down))])
    jeu_signe_pas = int(best_dn - best_up)
    jeu_pas = abs(jeu_signe_pas)

    def _fmt_pts(pts):
        liste = []
        for p, h in pts:
            d = {"position_pas": int(p), "hfr_px": float(h), "hfr_um": float(h * pixel_um)}
            if cal is not None:
                d["position_um"] = float(p * cal)
            liste.append(d)
        return liste

    out = {
        "pas_um": cal,
        "meilleur_montant_pas": int(best_up),
        "meilleur_descendant_pas": int(best_dn),
        "jeu_signe_pas": jeu_signe_pas,
        "jeu_pas": int(jeu_pas),
        "points_montant": _fmt_pts(pts_up),
        "points_descendant": _fmt_pts(pts_dn),
        "courbe_montant": courbe_up,
        "courbe_descendant": courbe_dn,
    }
    if cal is not None:
        out["jeu_um"] = float(jeu_pas * cal)
    return out


def analyser_jeu_images(
    source_montant,
    source_descendant,
    *,
    positions_montant: list[int] = None,
    positions_descendant: list[int] = None,
    pixel_um: float = 2.9,
    pas_um: float | None = None,
) -> dict:
    """Mesure le jeu mécanique (hystérésis aller/retour) à partir de deux séries FITS ou SER."""
    cal = _valider_pas_um(pas_um)
    imgs_up = charger_images_source(source_montant)
    imgs_dn = charger_images_source(source_descendant)

    def _extraire(imgs, pos_ext):
        pos_out, h_out = [], []
        for idx, (im, hdr) in enumerate(imgs):
            m = mesurer_hfr_source(im, pixel_um=pixel_um)
            if not np.isfinite(m["hfr_px"]):
                continue
            if pos_ext is not None and idx < len(pos_ext):
                p = int(pos_ext[idx])
            elif "FOCPOS" in hdr:
                p = int(round(float(hdr["FOCPOS"])))
            else:
                raise ValueError("Position FOCPOS absente des images : fournir `positions_montant`/`positions_descendant`.")
            pos_out.append(p)
            h_out.append(m["hfr_px"])
        return pos_out, h_out

    pu, hu = _extraire(imgs_up, positions_montant)
    pd, hd = _extraire(imgs_dn, positions_descendant)
    return _depiler_jeu(pu, hu, pd, hd, float(pixel_um), cal)


def mesurer_jeu_focuser(
    focuser,
    camera,
    *,
    centre_pas: int = None,
    amplitude: int = 1000,
    pas: int = 120,
    images_par_pas: int = 2,
    pixel_um: float = 2.9,
    pas_um: float | None = None,
) -> dict:
    """Balaye la mise au point en sens montant puis descendant pour quantifier le jeu mécanique réel."""
    cal = _valider_pas_um(pas_um)
    if centre_pas is None:
        centre_pas = int(focuser.position())
    positions = list(range(max(0, int(centre_pas - amplitude)), int(centre_pas + amplitude) + 1, int(pas)))

    def _mesurer_median():
        vals = [mesurer_hfr_source(camera.image(), pixel_um=pixel_um)["hfr_px"] for _ in range(max(1, int(images_par_pas)))]
        return float(np.nanmedian(vals))

    # Pré-charge côté bas puis balayage montant
    focuser.aller_a(max(0, positions[0] - 300))
    focuser.attendre()
    hfrs_up = []
    for p in positions:
        focuser.aller_a(p)
        focuser.attendre()
        hfrs_up.append(_mesurer_median())

    # Pré-charge côté haut puis balayage descendant
    pos_dn = list(reversed(positions))
    focuser.aller_a(pos_dn[0] + 300)
    focuser.attendre()
    hfrs_dn = []
    for p in pos_dn:
        focuser.aller_a(p)
        focuser.attendre()
        hfrs_dn.append(_mesurer_median())

    return _depiler_jeu(positions, hfrs_up, pos_dn, hfrs_dn, float(pixel_um), cal)


def _construire_entree_filtre(pts: list[tuple[int, float]], ref_pos: int | None, pixel_um: float, cal: float | None) -> tuple[int, dict]:
    meilleur, courbe, _ = ajuster_v(pts)
    if meilleur is None:
        meilleur = int(pts[int(np.argmin([v for _, v in pts]))][0])
    ref = int(meilleur) if ref_pos is None else int(ref_pos)
    delta_pas = int(meilleur - ref)
    pts_fmt = []
    for p, h in pts:
        d = {"position_pas": int(p), "hfr_px": float(h), "hfr_um": float(h * pixel_um)}
        if cal is not None:
            d["position_um"] = float(p * cal)
        pts_fmt.append(d)
    info = {
        "meilleur_pas": int(meilleur),
        "delta_pas": delta_pas,
        "points": pts_fmt,
        "courbe": courbe,
    }
    if cal is not None:
        info["meilleur_um"] = float(meilleur * cal)
        info["delta_um"] = float(delta_pas * cal)
    return ref, info


def analyser_filtres_images(
    sources_par_filtre: dict[str, object],
    *,
    pixel_um: float = 2.9,
    pas_um: float | None = None,
) -> dict:
    """Calcule le décalage focal HFR par filtre depuis un dictionnaire {filtre: FITS/SER}."""
    cal = _valider_pas_um(pas_um)
    resultats = {}
    ref_nom = None
    ref_pos = None
    for nom, src in sources_par_filtre.items():
        imgs = charger_images_source(src)
        pts = []
        for idx, (im, hdr) in enumerate(imgs):
            m = mesurer_hfr_source(im, pixel_um=pixel_um)
            if not np.isfinite(m["hfr_px"]):
                continue
            p = int(round(float(hdr["FOCPOS"]))) if "FOCPOS" in hdr else idx
            pts.append((p, m["hfr_px"]))
        ref_pos, info = _construire_entree_filtre(pts, ref_pos, float(pixel_um), cal)
        if ref_nom is None:
            ref_nom = nom
        resultats[nom] = info
    return {"pas_um": cal, "reference": ref_nom, "position_reference_pas": ref_pos, "filtres": resultats}


def mesurer_decalage_filtres(
    focuser,
    camera,
    roue,
    filtres: list[str] = None,
    *,
    centre_pas: int = None,
    amplitude: int = 1000,
    pas: int = 160,
    pixel_um: float = 2.9,
    pas_um: float | None = None,
) -> dict:
    """Mesure le foyer optimal par HFR pour chaque filtre et calcule le décalage relatif au 1er filtre."""
    cal = _valider_pas_um(pas_um)
    noms = list(filtres or roue.filtres())
    if centre_pas is None:
        centre_pas = int(focuser.position())
    dispo = roue.filtres()
    resultats = {}
    ref_nom, ref_pos = None, None
    for nom in noms:
        if nom not in dispo:
            continue
        roue.aller_a(dispo.index(nom))
        if hasattr(camera, "regler") and hasattr(camera, "filtre_transmission"):
            tr = float(getattr(camera, "filtre_transmission", 1.0) or 1.0)
            if 0.0 < tr < 0.8:
                camera.regler(exposition_ms=min(5000.0, 1500.0 / tr), gain=220)
            else:
                camera.regler(exposition_ms=1500.0, gain=150)
        positions = list(range(max(0, int(centre_pas - amplitude)), int(centre_pas + amplitude) + 1, int(pas)))
        focuser.aller_a(max(0, positions[0] - 200))
        focuser.attendre()
        pts = []
        for p in positions:
            focuser.aller_a(p)
            focuser.attendre()
            h = mesurer_hfr_source(camera.image(), pixel_um=pixel_um)["hfr_px"]
            pts.append((p, h))
        ref_pos, info = _construire_entree_filtre(pts, ref_pos, float(pixel_um), cal)
        if ref_nom is None:
            ref_nom = nom
        resultats[nom] = info
    return {"pas_um": cal, "reference": ref_nom, "position_reference_pas": ref_pos, "filtres": resultats}


def _deduire_pas_um(pas_um: float | None, *sections: dict | None) -> float | None:
    if pas_um is not None:
        return _valider_pas_um(pas_um)
    for sec in sections:
        if sec and sec.get("pas_um") is not None:
            return float(sec["pas_um"])
    return None


def exporter_validation_focuser(
    dossier_sortie: str,
    *,
    repetabilite: dict = None,
    jeu: dict = None,
    filtres: dict = None,
    titre_source: str = "Simulation Mak 150 + ASI585MC",
    origine: str = "mesure",
    pas_um: float | None = None,
) -> dict:
    """Écrit `focuser_validation.csv`, `focuser_resume.json` et `fig_focuser_caracterisation.png`."""
    os.makedirs(dossier_sortie, exist_ok=True)
    csv_path = os.path.join(dossier_sortie, "focuser_validation.csv")
    json_path = os.path.join(dossier_sortie, "focuser_resume.json")
    fig_path = os.path.join(dossier_sortie, "fig_focuser_caracterisation.png")
    pas_um_eff = _deduire_pas_um(pas_um, repetabilite, jeu, filtres)
    calibre = pas_um_eff is not None

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if calibre:
            w.writerow(["section", "etiquette", "direction", "position_pas", "position_um",
                        "hfr_px", "hfr_um", "delta_pas", "delta_um"])
        else:
            w.writerow(["section", "etiquette", "direction", "position_pas",
                        "hfr_px", "hfr_um", "delta_pas"])
        if repetabilite:
            for e in repetabilite.get("essais", []):
                row = ["repetabilite", f"cycle_{e['cycle']}", "aller_retour", round(e["position_optique"], 3)]
                if calibre:
                    pos_um = e.get("position_um", e["position_optique"] * pas_um_eff)
                    row.append(round(pos_um, 3))
                row.extend([round(e["hfr_px"], 4), round(e["hfr_um"], 4), 0])
                if calibre:
                    row.append(0.0)
                w.writerow(row)
        if jeu:
            for dir_nom, cle in (("UP", "points_montant"), ("DOWN", "points_descendant")):
                for pt in jeu.get(cle, []):
                    row = ["jeu", "hysteresis", dir_nom, pt["position_pas"]]
                    if calibre:
                        row.append(round(pt.get("position_um", pt["position_pas"] * pas_um_eff), 3))
                    row.extend([round(pt["hfr_px"], 4), round(pt["hfr_um"], 4), jeu["jeu_pas"]])
                    if calibre:
                        row.append(round(jeu.get("jeu_um", jeu["jeu_pas"] * pas_um_eff), 3))
                    w.writerow(row)
        if filtres:
            for nom, info in filtres.get("filtres", {}).items():
                for pt in info.get("points", []):
                    row = ["filtres", nom, "UP", pt["position_pas"]]
                    if calibre:
                        row.append(round(pt.get("position_um", pt["position_pas"] * pas_um_eff), 3))
                    row.extend([round(pt["hfr_px"], 4), round(pt["hfr_um"], 4), info["delta_pas"]])
                    if calibre:
                        row.append(round(info.get("delta_um", info["delta_pas"] * pas_um_eff), 3))
                    w.writerow(row)

    resume = {
        "source": titre_source,
        "origine": origine,
        "calibration_pas_um": pas_um_eff,
        "unite_focuser": "µm" if calibre else "pas",
    }
    if repetabilite:
        resume["repetabilite"] = {k: v for k, v in repetabilite.items() if k != "essais"}
    if jeu:
        cles_jeu = ("meilleur_montant_pas", "meilleur_descendant_pas", "jeu_signe_pas", "jeu_pas")
        if calibre:
            cles_jeu = cles_jeu + ("jeu_um",)
        resume["jeu"] = {k: jeu[k] for k in cles_jeu if k in jeu}
        if calibre and "jeu_um" not in resume["jeu"]:
            resume["jeu"]["jeu_um"] = float(jeu["jeu_pas"] * pas_um_eff)
    if filtres:
        cles_flt = ("meilleur_pas", "delta_pas") + (("meilleur_um", "delta_um") if calibre else ())
        resume["filtres"] = {}
        for nom, info in filtres.get("filtres", {}).items():
            d_flt = {k: info[k] for k in cles_flt if k in info}
            if calibre and "delta_um" not in d_flt:
                d_flt["meilleur_um"] = float(info["meilleur_pas"] * pas_um_eff)
                d_flt["delta_um"] = float(info["delta_pas"] * pas_um_eff)
            resume["filtres"][nom] = d_flt
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(resume, f, indent=2, ensure_ascii=False)

    # Figure HardwareX 3 panneaux : en pas par défaut, ou en µm seulement si calibré
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300)

    # Panneau (a) Répétabilité
    ax = axes[0]
    if repetabilite and repetabilite.get("essais"):
        cy = [e["cycle"] for e in repetabilite["essais"]]
        hum = [e["hfr_um"] for e in repetabilite["essais"]]
        moy = repetabilite["hfr_moy_um"]
        sig = repetabilite["hfr_sigma_um"]
        lbl_hfr = "Simulated HFR" if origine == "simulation" else "Measured HFR"
        ax.plot(cy, hum, "o-", color="#2563a6", lw=1.6, ms=5, label=lbl_hfr)
        ax.axhline(moy, color="#1f2937", ls="--", lw=1.2, label=f"Mean {moy:.2f} ± {sig:.2f} µm")
        ax.axhspan(moy - sig, moy + sig, color="#2563a6", alpha=0.12)
        ax.legend(fontsize=8.5, loc="best")
    ax.set_title("(a) Return Repeatability")
    ax.set_xlabel("Cycle index")
    ax.set_ylabel("Star HFR (µm)")
    ax.grid(alpha=0.28)

    # Panneau (b) Jeu mécanique
    ax = axes[1]
    if jeu:
        for cle, col, mar, lbl in (("points_montant", "#2563a6", "o", "Outward (+step)"),
                                   ("points_descendant", "#d97706", "s", "Inward (-step)")):
            pts = sorted(jeu.get(cle, []), key=lambda x: x["position_pas"])
            if pts:
                xs = [p.get("position_um", p["position_pas"] * pas_um_eff) if calibre else p["position_pas"] for p in pts]
                ax.plot(xs, [p["hfr_um"] for p in pts],
                        marker=mar, lw=1.5, ms=4.5, color=col, label=lbl)
        if calibre:
            txt_jeu = f"Backlash = {jeu.get('jeu_um', jeu['jeu_pas'] * pas_um_eff):.1f} µm ({jeu['jeu_pas']} steps)"
        else:
            txt_jeu = f"Backlash = {jeu['jeu_pas']} steps"
        ax.text(
            0.5, 0.90, txt_jeu,
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", alpha=0.92),
        )
        ax.legend(fontsize=8.5, loc="lower right")
    ax.set_title("(b) Mechanical Backlash")
    ax.set_xlabel("Focuser travel (µm)" if calibre else "Focuser position (steps)")
    ax.set_ylabel("Star HFR (µm)")
    ax.grid(alpha=0.28)

    # Panneau (c) Décalages filtres
    ax = axes[2]
    if filtres and filtres.get("filtres"):
        palette = ["#2563a6", "#d97706", "#059669", "#7c3aed", "#dc2626"]
        for (nom, info), col in zip(filtres["filtres"].items(), palette):
            pts = sorted(info.get("points", []), key=lambda x: x["position_pas"])
            if pts:
                if calibre:
                    xs = [p.get("position_um", p["position_pas"] * pas_um_eff) for p in pts]
                    best_x = info.get("meilleur_um", info["meilleur_pas"] * pas_um_eff)
                    dum = info.get("delta_um", info["delta_pas"] * pas_um_eff)
                    lbl = f"{nom} ({dum:+.0f} µm / {info['delta_pas']:+d} st)"
                else:
                    xs = [p["position_pas"] for p in pts]
                    best_x = info["meilleur_pas"]
                    lbl = f"{nom} ({info['delta_pas']:+d} steps)"
                ax.plot(xs, [p["hfr_um"] for p in pts],
                        "o-", lw=1.5, ms=4, color=col, label=lbl)
                ax.axvline(best_x, color=col, ls=":", lw=1.1, alpha=0.75)
        ax.legend(fontsize=8.0, loc="upper center")
    ax.set_title("(c) Filter Focus Offsets")
    ax.set_xlabel("Focuser travel (µm)" if calibre else "Focuser position (steps)")
    ax.set_ylabel("Star HFR (µm)")
    ax.grid(alpha=0.28)

    fig.suptitle(f"Graviton Focuser Characterization — {titre_source}", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    return {"csv": csv_path, "json": json_path, "figure": fig_path, "resume": resume}


def simuler_focuser_complet(
    dossier_sortie: str,
    *,
    n_cycles: int = 8,
    jeu_sim: int = 40,
    pas_um: float | None = None,
    pixel_um: float = 2.9,
) -> dict:
    """Lance la caractérisation focuser complète en simulation (origine='simulation', en pas sauf si `pas_um` calibré)."""
    cal = _valider_pas_um(pas_um)
    f = FocuserSimule(position=21350, vitesse=1e7, jeu=jeu_sim)
    mnt = MontureSimulee(ra_deg=120.0, dec_deg=22.0, amplitude_ep_arcsec=0.0)
    cat = generer_catalogue_local(120.0, 22.0, rayon_deg=1.0, nb_etoiles=3000, graine=42)
    cam = CameraSimulee(f, meilleur=21350, seeing=0.65, graine=42, monture=mnt, catalogue_etoiles=cat,
                        cible_ra_deg=120.0, cible_dec_deg=22.0, echelle_arcsec_px=1.6, cible="M51")
    cam.regler(exposition_ms=2000.0, gain=150)

    rep = mesurer_repetabilite_focuser(f, cam, cible_pas=21350, n_cycles=n_cycles, pixel_um=pixel_um, pas_um=cal)
    jeu = mesurer_jeu_focuser(f, cam, centre_pas=21350, amplitude=960, pas=120, images_par_pas=2, pixel_um=pixel_um, pas_um=cal)

    offsets_sim = {"UV/IR-Cut": 0, "IR685": 120, "CH4": 180}
    roue = RoueFiltresSimulee(["UV/IR-Cut", "IR685", "CH4"], camera=cam, offsets=offsets_sim)
    cam.filtre_transmission = 1.0
    flt = mesurer_decalage_filtres(f, cam, roue, ["UV/IR-Cut", "IR685", "CH4"],
                                   centre_pas=21350, amplitude=960, pas=160, pixel_um=pixel_um, pas_um=cal)

    return exporter_validation_focuser(
        dossier_sortie, repetabilite=rep, jeu=jeu, filtres=flt,
        titre_source="Simulated Mak 150 + ASI585MC", origine="simulation", pas_um=cal,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Caractérisation banc focuser Graviton (HFR en pas par défaut, µm si calibré).")
    p.add_argument("--sim", action="store_true", help="Exécute le banc complet sur simulateur.")
    p.add_argument("--n-cycles", type=int, default=8)
    p.add_argument("--jeu-sim", type=int, default=40)
    p.add_argument("--pas-um", type=float, default=None, help="Calibration mesurée (µm/pas). Omis : résultats en pas.")
    p.add_argument("--pixel-um", type=float, default=2.9, help="Taille des pixels caméra (µm).")
    p.add_argument("--repetabilite", default="", help="Dossier/glob FITS ou fichier SER de répétabilité.")
    p.add_argument("--jeu-up", default="", help="Série montante FITS/SER pour mesure de jeu.")
    p.add_argument("--jeu-down", default="", help="Série descendante FITS/SER pour mesure de jeu.")
    p.add_argument("--filtre", action="append", default=[], metavar="NOM=CHEMIN", help="Série FITS/SER par filtre.")
    p.add_argument("--sortie", default="", help="Dossier de sortie CSV/JSON/PNG.")
    args = p.parse_args(argv)

    dossier = args.sortie or tempfile.mkdtemp(prefix="graviton_foc_val_")
    if args.sim or (not args.repetabilite and not args.jeu_up and not args.filtre):
        out = simuler_focuser_complet(
            dossier, n_cycles=args.n_cycles, jeu_sim=args.jeu_sim, pas_um=args.pas_um, pixel_um=args.pixel_um,
        )
    else:
        rep = analyser_repetabilite_images(args.repetabilite, pixel_um=args.pixel_um, pas_um=args.pas_um) if args.repetabilite else None
        jeu = analyser_jeu_images(args.jeu_up, args.jeu_down, pixel_um=args.pixel_um, pas_um=args.pas_um) if (args.jeu_up and args.jeu_down) else None
        flt = None
        if args.filtre:
            mp = {}
            for item in args.filtre:
                nom, ch = item.split("=", 1)
                mp[nom.strip()] = ch.strip()
            flt = analyser_filtres_images(mp, pixel_um=args.pixel_um, pas_um=args.pas_um)
        out = exporter_validation_focuser(
            dossier, repetabilite=rep, jeu=jeu, filtres=flt,
            titre_source="On-sky / Optical Bench FITS-SER", origine="mesure", pas_um=args.pas_um,
        )
    print(f"CSV    : {out['csv']}")
    print(f"Figure : {out['figure']}")
    print(f"Résumé : {json.dumps(out['resume'], ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
