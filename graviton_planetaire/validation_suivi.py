"""Caractérisation du suivi EQ5 : dérive AD/Déc (arcsec & µrad), FFT de l'erreur périodique et suivi prédictif.

Fonctionne en simulation (`ScenarioEQ5`) ou sur de vraies séries d'images FITS/SER, et génère
les CSV, le résumé JSON et la figure 300 dpi (unités SI) prêts pour l'article HardwareX.
"""

import argparse
import csv
import datetime as _dt
import glob
import json
import math
import os
import struct
import tempfile
import warnings

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .capture import LecteurSER, lire_fits
from .ciel_profond import SuiviEtoiles
from .monture import PERIODE_VIS_EQ5_S, Autoguideur
from .nettete import vers_luma
from .pec_simulation import ScenarioEQ5, mesurer_apprentissage

ARCSEC_TO_URAD = math.pi / (180.0 * 3600.0) * 1e6  # ~4.8481368 µrad / "
MIN_PERIODES_FFT = 4.0


def _lire_timestamps_ser(chemin: str, n: int, taille_image: int, dt_defaut_s: float) -> np.ndarray:
    """Lit la table d'horodatages fin de fichier .SER v3 si présente, sinon pas uniforme dt_defaut_s."""
    taille_tot = os.path.getsize(chemin)
    off_ts = 178 + n * taille_image
    if taille_tot >= off_ts + 8 * n and n > 0:
        with open(chemin, "rb") as f:
            f.seek(off_ts)
            brut = f.read(8 * n)
        ticks = np.frombuffer(brut, dtype="<u8")
        if len(ticks) == n and ticks[-1] > ticks[0]:
            return (ticks - ticks[0]).astype(np.float64) * 1e-7
    return np.arange(n, dtype=np.float64) * float(dt_defaut_s)


def _centroide_etoile_brillante(img: np.ndarray, cx_prev: float = None, cy_prev: float = None, rayon: int = 24) -> tuple[float, float]:
    """Suit l'étoile la plus brillante en barycentre pondéré subpixel (fallback si < 3 étoiles)."""
    lum = vers_luma(img).astype(np.float32)
    H, W = lum.shape
    fond = float(np.median(lum))
    lis = cv2.GaussianBlur(lum, (0, 0), 1.5)
    if cx_prev is None or cy_prev is None:
        _, _, _, (cx, cy) = cv2.minMaxLoc(lis)
    else:
        bx0, bx1 = max(0, int(round(cx_prev - 2 * rayon))), min(W, int(round(cx_prev + 2 * rayon + 1)))
        by0, by1 = max(0, int(round(cy_prev - 2 * rayon))), min(H, int(round(cy_prev + 2 * rayon + 1)))
        sub = lis[by0:by1, bx0:bx1]
        _, _, _, (lx, ly) = cv2.minMaxLoc(sub)
        cx, cy = bx0 + lx, by0 + ly
    x0, x1 = max(0, cx - rayon), min(W, cx + rayon + 1)
    y0, y1 = max(0, cy - rayon), min(H, cy + rayon + 1)
    patch = np.clip(lum[y0:y1, x0:x1] - fond, 0.0, None)
    s = float(patch.sum())
    if s <= 0.0:
        return float(cx), float(cy)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float((xx * patch).sum() / s), float((yy * patch).sum() / s)


def _charger_serie_et_temps(source, dt_s: float = 2.0) -> tuple[list[np.ndarray], np.ndarray]:
    if isinstance(source, (list, tuple)):
        chemins = [str(c) for c in source]
    elif str(source).lower().endswith(".ser") and os.path.isfile(str(source)):
        with LecteurSER(str(source)) as lec:
            frames = [lec.image(i) for i in range(len(lec))]
            t = _lire_timestamps_ser(str(source), len(frames), lec.taille_image, dt_s)
        return frames, t
    elif os.path.isdir(str(source)):
        chemins = sorted(glob.glob(os.path.join(str(source), "*.fits")) + glob.glob(os.path.join(str(source), "*.fit")))
    else:
        chemins = sorted(glob.glob(str(source)))

    if not chemins:
        raise FileNotFoundError(f"Aucune image FITS/SER trouvée pour {source!r}")

    imgs, temps = [], []
    t0 = None
    for idx, c in enumerate(chemins):
        im, hdr = lire_fits(c)
        imgs.append(im)
        dt_str = str(hdr.get("DATE-OBS", "")).strip()
        if dt_str:
            try:
                ts = _dt.datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                if t0 is None:
                    t0 = ts
                temps.append((ts - t0).total_seconds())
                continue
            except ValueError:
                pass
        temps.append(idx * float(dt_s))
    arr_t = np.asarray(temps, dtype=np.float64)
    if len(arr_t) > 1 and arr_t[-1] <= arr_t[0]:
        arr_t = np.arange(len(imgs), dtype=np.float64) * float(dt_s)
    return imgs, arr_t


def mesurer_derive_images(
    source,
    *,
    focale_mm: float = 1800.0,
    pixel_um: float = 2.9,
    angle_cam_deg: float = 0.0,
    dt_s: float = 2.0,
) -> dict:
    """Extrait la dérive RA et DEC (arcsec et µrad) d'une étoile ou d'un champ sur FITS ou SER."""
    imgs, t_s = _charger_serie_et_temps(source, dt_s=dt_s)
    if len(imgs) < 2:
        raise ValueError("Au moins 2 images sont nécessaires pour mesurer la dérive.")

    echelle = 206.265 * float(pixel_um) / max(1.0, float(focale_mm))
    th = math.radians(float(angle_cam_deg))
    c_a, s_a = math.cos(th), math.sin(th)

    suivi = None
    try:
        suivi = SuiviEtoiles(imgs[0], rayon_appariement_px=32.0, seuil_sigma=4.0)
    except ValueError:
        suivi = None

    dx_px = np.zeros(len(imgs), dtype=np.float64)
    dy_px = np.zeros(len(imgs), dtype=np.float64)
    if suivi is not None:
        for i in range(1, len(imgs)):
            dx, dy, n = suivi.mesurer(imgs[i])
            if n < 3:
                suivi = None
                break
            dx_px[i], dy_px[i] = dx, dy

    if suivi is None:
        cx0, cy0 = _centroide_etoile_brillante(imgs[0])
        cx, cy = cx0, cy0
        for i in range(1, len(imgs)):
            cx, cy = _centroide_etoile_brillante(imgs[i], cx, cy)
            dx_px[i] = cx - cx0
            dy_px[i] = cy - cy0

    ra_arcsec = (c_a * dx_px + s_a * dy_px) * echelle
    dec_arcsec = (-s_a * dx_px + c_a * dy_px) * echelle
    return {
        "t_s": t_s,
        "ra_arcsec": ra_arcsec,
        "dec_arcsec": dec_arcsec,
        "ra_urad": ra_arcsec * ARCSEC_TO_URAD,
        "dec_urad": dec_arcsec * ARCSEC_TO_URAD,
        "echelle_arcsec_px": echelle,
    }


def ajuster_harmonique_ep(
    t_s: np.ndarray,
    ra_arcsec: np.ndarray,
    *,
    periode_vis_s: float = PERIODE_VIS_EQ5_S,
    n_harmoniques: int = 3,
) -> dict:
    """Ajuste dérive linéaire + harmoniques aux fréquences multiples de `periode_vis_s` (ex. 598,4 s)."""
    t = np.asarray(t_s, dtype=np.float64)
    y = np.asarray(ra_arcsec, dtype=np.float64)
    if len(t) < 4 or t[-1] <= t[0] or periode_vis_s <= 0.0:
        raise ValueError("Série temporelle ou période invalide pour l'ajustement harmonique.")

    t_rel = t - t[0]
    duree_s = float(t_rel[-1])
    n_periodes = duree_s / float(periode_vis_s)
    w = 2.0 * math.pi / float(periode_vis_s)
    n_harm = max(1, min(int(n_harmoniques), (len(t) - 2) // 2))

    cols = [np.ones_like(t_rel), t_rel]
    for k in range(1, n_harm + 1):
        cols.append(np.cos(k * w * t_rel))
        cols.append(np.sin(k * w * t_rel))
    X = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    residu = y - X @ beta
    rms_residu = float(np.sqrt(np.mean(residu ** 2)))
    harmoniques = []
    for idx in range(n_harm):
        k = idx + 1
        c_k = float(beta[2 + 2 * idx])
        s_k = float(beta[2 + 2 * idx + 1])
        amp = math.hypot(c_k, s_k)
        phase = math.atan2(c_k, s_k)
        harmoniques.append({
            "ordre": k,
            "periode_s": float(periode_vis_s) / k,
            "amp_arcsec": float(amp),
            "amp_urad": float(amp * ARCSEC_TO_URAD),
            "phase_rad": float(phase),
            "phase_deg": float(math.degrees(phase)),
        })

    h1 = harmoniques[0]
    return {
        "periode_vis_s": float(periode_vis_s),
        "n_periodes": float(n_periodes),
        "amp_fondamentale_arcsec": h1["amp_arcsec"],
        "amp_fondamentale_urad": h1["amp_urad"],
        "phase_fondamentale_rad": h1["phase_rad"],
        "phase_fondamentale_deg": h1["phase_deg"],
        "derive_lineaire_arcsec_s": float(beta[1]),
        "rms_residu_arcsec": rms_residu,
        "harmoniques": harmoniques,
    }


def analyser_fft_ep(
    t_s: np.ndarray,
    ra_arcsec: np.ndarray,
    *,
    periode_vis_s: float = PERIODE_VIS_EQ5_S,
    min_periodes_fft: float = MIN_PERIODES_FFT,
) -> dict:
    """Ajuste la période connue de la vis et ne calcule la FFT qu'à partir de 4 périodes (avertissement sinon)."""
    t = np.asarray(t_s, dtype=np.float64)
    y = np.asarray(ra_arcsec, dtype=np.float64)
    if len(t) < 8 or t[-1] <= t[0]:
        raise ValueError("Série temporelle trop courte pour une analyse spectrale.")

    duree_s = float(t[-1] - t[0])
    n_periodes = duree_s / float(periode_vis_s)
    harm = ajuster_harmonique_ep(t, y, periode_vis_s=periode_vis_s)

    if n_periodes < float(min_periodes_fft):
        msg = (
            f"Durée insuffisante pour la FFT ({n_periodes:.2f} périodes de vis < {min_periodes_fft:.1f}) : "
            f"utilisation de l'ajustement harmonique à {periode_vis_s:.1f} s uniquement."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        vide = np.zeros(0, dtype=np.float64)
        return {
            "fft_utilisee": False,
            "avertissement_fft": msg,
            "n_periodes": float(n_periodes),
            "min_periodes_fft": float(min_periodes_fft),
            "ajustement_vis": harm,
            "freq_hz": vide,
            "periode_s": vide,
            "amp_arcsec": vide,
            "amp_urad": vide,
            "freq_dominante_hz": None,
            "periode_dominante_s": None,
            "amp_dominante_arcsec": None,
            "amp_dominante_urad": None,
            "derive_lineaire_arcsec_s": harm["derive_lineaire_arcsec_s"],
        }

    dt_u = float(np.median(np.diff(t)))
    dt_u = max(dt_u, 1e-3)
    t_u = np.arange(t[0], t[-1] + 0.5 * dt_u, dt_u)
    y_u = np.interp(t_u, t, y)

    pente, ord0 = np.polyfit(t_u, y_u, 1)
    y_detrend = y_u - (pente * t_u + ord0)
    win = np.hanning(len(y_detrend))
    norm = 2.0 / max(1e-9, float(np.sum(win)))
    n_fft = max(8192, len(y_detrend) * 8)
    spec = np.abs(np.fft.rfft(y_detrend * win, n=n_fft)) * norm
    freq = np.fft.rfftfreq(n_fft, d=dt_u)

    masque = freq > 0.0
    freq_pos = freq[masque]
    amp_pos = spec[masque]
    freq_min = 2.0 / max(duree_s, 1e-9)
    cand = freq_pos >= freq_min
    if np.any(cand):
        idx_loc = int(np.argmax(amp_pos[cand]))
        idx_pic = int(np.flatnonzero(cand)[idx_loc])
    else:
        idx_pic = int(np.argmax(amp_pos))
    f_dom = float(freq_pos[idx_pic])
    per_dom = 1.0 / max(f_dom, 1e-12)
    return {
        "fft_utilisee": True,
        "avertissement_fft": "",
        "n_periodes": float(n_periodes),
        "min_periodes_fft": float(min_periodes_fft),
        "ajustement_vis": harm,
        "freq_hz": freq_pos,
        "periode_s": 1.0 / freq_pos,
        "amp_arcsec": amp_pos,
        "amp_urad": amp_pos * ARCSEC_TO_URAD,
        "freq_dominante_hz": f_dom,
        "periode_dominante_s": per_dom,
        "amp_dominante_arcsec": float(amp_pos[idx_pic]),
        "amp_dominante_urad": float(amp_pos[idx_pic] * ARCSEC_TO_URAD),
        "derive_lineaire_arcsec_s": float(pente),
    }


def _stat_serie_suivi(t_s: np.ndarray, ra_arcsec: np.ndarray, dec_arcsec: np.ndarray, fft_res: dict) -> dict:
    ra_c = ra_arcsec - np.mean(ra_arcsec)
    dec_c = dec_arcsec - np.mean(dec_arcsec)
    p_ra = float(np.polyfit(t_s, ra_arcsec, 1)[0]) if len(t_s) > 1 and t_s[-1] > t_s[0] else 0.0
    p_dec = float(np.polyfit(t_s, dec_arcsec, 1)[0]) if len(t_s) > 1 and t_s[-1] > t_s[0] else 0.0
    rms_ra = float(np.sqrt(np.mean(ra_c ** 2)))
    rms_dec = float(np.sqrt(np.mean(dec_c ** 2)))
    rms_tot = math.hypot(rms_ra, rms_dec)
    pp_ra = float(np.max(ra_c) - np.min(ra_c))
    harm = fft_res["ajustement_vis"]
    return {
        "n_echantillons": int(len(t_s)),
        "duree_s": float(t_s[-1] - t_s[0]) if len(t_s) > 1 else 0.0,
        "rms_ra_arcsec": rms_ra,
        "rms_dec_arcsec": rms_dec,
        "rms_tot_arcsec": rms_tot,
        "rms_ra_urad": rms_ra * ARCSEC_TO_URAD,
        "rms_dec_urad": rms_dec * ARCSEC_TO_URAD,
        "pp_ra_arcsec": pp_ra,
        "pp_ra_urad": pp_ra * ARCSEC_TO_URAD,
        "derive_ra_arcsec_s": p_ra,
        "derive_dec_arcsec_s": p_dec,
        "periode_vis_s": harm["periode_vis_s"],
        "n_periodes_vis": harm["n_periodes"],
        "amp_vis_arcsec": harm["amp_fondamentale_arcsec"],
        "amp_vis_urad": harm["amp_fondamentale_urad"],
        "phase_vis_rad": harm["phase_fondamentale_rad"],
        "phase_vis_deg": harm["phase_fondamentale_deg"],
        "harmoniques_vis": harm["harmoniques"],
        "fft_utilisee": bool(fft_res["fft_utilisee"]),
        "avertissement_fft": fft_res["avertissement_fft"],
        "periode_dominante_s": fft_res["periode_dominante_s"],
        "amp_dominante_arcsec": fft_res["amp_dominante_arcsec"],
        "amp_dominante_urad": fft_res["amp_dominante_urad"],
    }


def _simuler_trajectoire(guideur: Autoguideur, sc: ScenarioEQ5, t_debut: float, duree_s: float, dt: float, adaptatif: bool):
    rng = np.random.default_rng(sc.graine + 1000)
    n = int(round(duree_s / dt))
    t = t_debut + np.arange(n, dtype=np.float64) * dt
    e_ra, e_dec = sc.erreur_vraie(t)
    b_ra, b_dec = sc.bruit(n, dt, rng), sc.bruit(n, dt, rng)
    if adaptatif:
        guideur.demarrer_adaptation()
    comp_ra = comp_dec = 0.0
    taux = (0.0, 0.0)
    prochaine_maj = t[0]
    res_ra, res_dec = np.zeros(n), np.zeros(n)
    for i in range(n):
        if i:
            comp_ra += taux[0] * dt
            comp_dec += taux[1] * dt
        if t[i] >= prochaine_maj - 1e-9:
            taux = guideur.predire_compensation_a(t[i])
            prochaine_maj = t[i] + 1.0
        res_ra[i] = (e_ra[i] - e_ra[0]) + comp_ra
        res_dec[i] = (e_dec[i] - e_dec[0]) + comp_dec
        if adaptatif:
            guideur.observer_suivi(res_ra[i] + b_ra[i], res_dec[i] + b_dec[i], t[i])
    t_rel = t - t[0]
    return {
        "t_s": t_rel,
        "ra_arcsec": res_ra,
        "dec_arcsec": res_dec,
        "ra_urad": res_ra * ARCSEC_TO_URAD,
        "dec_urad": res_dec * ARCSEC_TO_URAD,
    }


def comparer_suivi_predictif(
    serie_sans: dict,
    serie_avec: dict = None,
    periode_vis_s: float = PERIODE_VIS_EQ5_S,
    *,
    origine: str = "mesure",
    min_periodes_fft: float = MIN_PERIODES_FFT,
) -> dict:
    """Compare deux trajectoires (sans vs avec suivi prédictif) et calcule ajustement/FFT + réduction RMS."""
    fft_sans = analyser_fft_ep(
        serie_sans["t_s"], serie_sans["ra_arcsec"],
        periode_vis_s=periode_vis_s, min_periodes_fft=min_periodes_fft,
    )
    stat_sans = _stat_serie_suivi(serie_sans["t_s"], serie_sans["ra_arcsec"], serie_sans["dec_arcsec"], fft_sans)
    mode_avec = origine

    if serie_avec is None:
        # Fallback hors-ligne : apprend la loi prédictive sur 1re moitié, évalue sur la 2e moitié
        mode_avec = "simulation_hors_ligne" if origine == "simulation" else "modele_hors_ligne"
        t = serie_sans["t_s"]
        ra = serie_sans["ra_arcsec"]
        dec = serie_sans["dec_arcsec"]
        k_mid = max(20, len(t) // 2)
        g = Autoguideur()
        g.apprendre_depuis_mesures(0.0, t[:k_mid], ra[:k_mid], dec[:k_mid], periode_vis_s, True, 50, 1.0)
        t_eval = t[k_mid:] - t[k_mid]
        comp_ra = np.zeros(len(t_eval))
        comp_dec = np.zeros(len(t_eval))
        for i in range(1, len(t_eval)):
            dt_i = t[k_mid + i] - t[k_mid + i - 1]
            v_ra, v_dec = g.predire_compensation_a(t[k_mid + i])
            comp_ra[i] = comp_ra[i - 1] + v_ra * dt_i
            comp_dec[i] = comp_dec[i - 1] + v_dec * dt_i
        ra_res = (ra[k_mid:] - ra[k_mid]) + comp_ra
        dec_res = (dec[k_mid:] - dec[k_mid]) + comp_dec
        serie_avec = {
            "t_s": t_eval,
            "ra_arcsec": ra_res,
            "dec_arcsec": dec_res,
            "ra_urad": ra_res * ARCSEC_TO_URAD,
            "dec_urad": dec_res * ARCSEC_TO_URAD,
        }

    fft_avec = analyser_fft_ep(
        serie_avec["t_s"], serie_avec["ra_arcsec"],
        periode_vis_s=periode_vis_s, min_periodes_fft=min_periodes_fft,
    )
    stat_avec = _stat_serie_suivi(serie_avec["t_s"], serie_avec["ra_arcsec"], serie_avec["dec_arcsec"], fft_avec)
    reduc_pct = 100.0 * (1.0 - stat_avec["rms_ra_arcsec"] / max(1e-9, stat_sans["rms_ra_arcsec"]))
    facteur = stat_sans["rms_ra_arcsec"] / max(1e-9, stat_avec["rms_ra_arcsec"])
    return {
        "origine": origine,
        "sans": {"serie": serie_sans, "fft": fft_sans, "stats": stat_sans},
        "avec": {"serie": serie_avec, "fft": fft_avec, "stats": stat_avec, "origine": mode_avec},
        "reduction_rms_ra_pct": float(reduc_pct),
        "facteur_reduction_ra": float(facteur),
    }


def exporter_validation_suivi(
    dossier_sortie: str,
    comp: dict,
    *,
    titre_source: str = "EQ5 Mount Characterization",
    origine: str = None,
) -> dict:
    """Écrit `suivi_eq5_mesures.csv`, `suivi_eq5_fft.csv`, `suivi_eq5_resume.json` et `fig_suivi_eq5.png`."""
    os.makedirs(dossier_sortie, exist_ok=True)
    csv_mes = os.path.join(dossier_sortie, "suivi_eq5_mesures.csv")
    csv_fft = os.path.join(dossier_sortie, "suivi_eq5_fft.csv")
    json_path = os.path.join(dossier_sortie, "suivi_eq5_resume.json")
    fig_path = os.path.join(dossier_sortie, "fig_suivi_eq5.png")
    orig = origine or comp.get("origine", "mesure")

    with open(csv_mes, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["regime", "t_s", "ra_arcsec", "dec_arcsec", "ra_urad", "dec_urad"])
        for reg in ("sans", "avec"):
            s = comp[reg]["serie"]
            for ts, ra, dec, rau, decu in zip(s["t_s"], s["ra_arcsec"], s["dec_arcsec"], s["ra_urad"], s["dec_urad"]):
                w.writerow([reg, round(float(ts), 4), round(float(ra), 4), round(float(dec), 4),
                            round(float(rau), 4), round(float(decu), 4)])

    with open(csv_fft, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["regime", "methode", "freq_hz", "periode_s", "amp_arcsec", "amp_urad", "phase_deg"])
        for reg in ("sans", "avec"):
            sp = comp[reg]["fft"]
            if sp["fft_utilisee"]:
                for fq, per, aa, au in zip(sp["freq_hz"], sp["periode_s"], sp["amp_arcsec"], sp["amp_urad"]):
                    w.writerow([reg, "fft", f"{float(fq):.6e}", round(float(per), 3), round(float(aa), 4), round(float(au), 4), ""])
            else:
                for h in sp["ajustement_vis"]["harmoniques"]:
                    w.writerow([
                        reg, "ajustement_vis", f"{1.0 / h['periode_s']:.6e}",
                        round(h["periode_s"], 3), round(h["amp_arcsec"], 4), round(h["amp_urad"], 4), round(h["phase_deg"], 2),
                    ])

    resume = {
        "source": titre_source,
        "origine": orig,
        "sans": comp["sans"]["stats"],
        "avec": comp["avec"]["stats"],
        "origine_avec": comp["avec"].get("origine", orig),
        "reduction_rms_ra_pct": comp["reduction_rms_ra_pct"],
        "facteur_reduction_ra": comp["facteur_reduction_ra"],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(resume, f, indent=2, ensure_ascii=False)

    # Figure HardwareX 3 panneaux, unités SI (s, mHz, µrad) + double échelle arcsec lisible
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=300)

    s0, s1 = comp["sans"]["serie"], comp["avec"]["serie"]
    st0, st1 = comp["sans"]["stats"], comp["avec"]["stats"]

    # (a) RA drift
    ax = axes[0]
    ax.plot(s0["t_s"], s0["ra_urad"], color="#94a3b8", lw=1.2,
            label=f"Open-loop sidereal (RMS {st0['rms_ra_urad']:.1f} µrad / {st0['rms_ra_arcsec']:.2f}\")")
    ax.plot(s1["t_s"], s1["ra_urad"], color="#2563a6", lw=1.5,
            label=f"Predictive :Tc# + Kalman (RMS {st1['rms_ra_urad']:.1f} µrad / {st1['rms_ra_arcsec']:.2f}\")")
    ax.set_title("(a) RA Tracking Error")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RA error (µrad)")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.0, loc="best")
    ax_as0 = ax.secondary_yaxis("right", functions=(lambda u: u / ARCSEC_TO_URAD, lambda a: a * ARCSEC_TO_URAD))
    ax_as0.set_ylabel("RA error (arcsec)")

    # (b) DEC drift
    ax = axes[1]
    ax.plot(s0["t_s"], s0["dec_urad"], color="#94a3b8", lw=1.2,
            label=f"Sidereal ({st0['derive_dec_arcsec_s']:+.4f}\"/s)")
    ax.plot(s1["t_s"], s1["dec_urad"], color="#059669", lw=1.5,
            label=f"Predictive ({st1['derive_dec_arcsec_s']:+.4f}\"/s)")
    ax.set_title("(b) DEC Drift")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("DEC error (µrad)")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.0, loc="best")
    ax_as1 = ax.secondary_yaxis("right", functions=(lambda u: u / ARCSEC_TO_URAD, lambda a: a * ARCSEC_TO_URAD))
    ax_as1.set_ylabel("DEC error (arcsec)")

    # (c) FFT (>= 4 worm periods) or Harmonic fit at known worm period (< 4 periods)
    ax = axes[2]
    f0, f1 = comp["sans"]["fft"], comp["avec"]["fft"]
    if f0["fft_utilisee"] and f1["fft_utilisee"]:
        mask0 = f0["freq_hz"] <= 0.025
        mask1 = f1["freq_hz"] <= 0.025
        ax.plot(f0["freq_hz"][mask0] * 1e3, f0["amp_urad"][mask0], color="#dc2626", lw=1.4,
                label=f"Sidereal (peak {st0['periode_dominante_s']:.0f} s : {st0['amp_dominante_urad']:.1f} µrad)")
        ax.plot(f1["freq_hz"][mask1] * 1e3, f1["amp_urad"][mask1], color="#2563a6", lw=1.4,
                label=f"Predictive (peak {st1['amp_dominante_urad']:.1f} µrad)")
        ax.axvline(1e3 / st0["periode_vis_s"], color="#334155", ls="--", lw=1.0,
                   label=f"Worm period ({st0['periode_vis_s']:.1f} s)")
        ax.set_title("(c) Periodic Error FFT Spectrum")
        ax.set_xlabel("Frequency (mHz)")
    else:
        h0 = f0["ajustement_vis"]["harmoniques"]
        h1 = f1["ajustement_vis"]["harmoniques"]
        ordres = [h["ordre"] for h in h0]
        x = np.arange(len(ordres))
        w_bar = 0.36
        ax.bar(x - w_bar / 2, [h["amp_urad"] for h in h0], width=w_bar, color="#dc2626",
               label=f"Sidereal (1x: {st0['amp_vis_urad']:.1f} µrad, φ={st0['phase_vis_deg']:+.0f}°)")
        ax.bar(x + w_bar / 2, [h["amp_urad"] for h in h1], width=w_bar, color="#2563a6",
               label=f"Predictive (1x: {st1['amp_vis_urad']:.1f} µrad)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}x\n({st0['periode_vis_s']/k:.0f} s)" for k in ordres])
        ax.set_title(f"(c) Worm Harmonic Fit (P={st0['periode_vis_s']:.1f} s)")
        ax.set_xlabel("Worm harmonic order")
        ax.text(
            0.98, 0.78, f"< {MIN_PERIODES_FFT:.0f} worm periods:\nFFT disabled",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.92),
        )
    ax.set_ylabel("Amplitude (µrad)")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.8, loc="upper right")
    ax_as2 = ax.secondary_yaxis("right", functions=(lambda u: u / ARCSEC_TO_URAD, lambda a: a * ARCSEC_TO_URAD))
    ax_as2.set_ylabel("Amplitude (arcsec)")

    fig.suptitle(
        f"EQ5 Mount Tracking & Periodic Error ({titre_source}) — RA RMS reduction: {comp['reduction_rms_ra_pct']:.1f}%",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

    return {"csv_mesures": csv_mes, "csv_fft": csv_fft, "json": json_path, "figure": fig_path, "resume": resume}


def simuler_suivi_eq5(
    dossier_sortie: str,
    *,
    duree_apprentissage_s: float = 2.0 * PERIODE_VIS_EQ5_S,
    duree_eval_s: float = 2.0 * PERIODE_VIS_EQ5_S,
    dt_s: float = 1.0,
) -> dict:
    """Simule l'EQ5 sans vs avec suivi prédictif (:Tc# + Kalman) et exporte CSV/PNG (origine='simulation')."""
    sc = ScenarioEQ5()
    t_ap, er, ed = mesurer_apprentissage(sc, duree_apprentissage_s, dt=0.25)

    g0 = Autoguideur()
    g0.loi_suivi = None
    s_sans = _simuler_trajectoire(g0, sc, float(t_ap[-1]), duree_eval_s, dt_s, adaptatif=False)

    g1 = Autoguideur()
    g1.apprendre_depuis_mesures(0.0, t_ap, er, ed, sc.periode_s, True, sc.cycles_elec, 1.0)
    s_avec = _simuler_trajectoire(g1, sc, float(t_ap[-1]), duree_eval_s, dt_s, adaptatif=True)

    comp = comparer_suivi_predictif(s_sans, s_avec, periode_vis_s=sc.periode_s, origine="simulation")
    return exporter_validation_suivi(dossier_sortie, comp, titre_source="Simulated EQ5", origine="simulation")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Caractérisation du suivi EQ5 (dérive RA/DEC, ajustement vis / FFT, suivi prédictif).")
    p.add_argument("--sim", action="store_true", help="Simulation EQ5 sur 2 tours de vis.")
    p.add_argument("--sans", default="", help="Série FITS/SER sans suivi prédictif.")
    p.add_argument("--avec", default="", help="Série FITS/SER avec suivi prédictif.")
    p.add_argument("--focale", type=float, default=1800.0, help="Focale du télescope (mm).")
    p.add_argument("--pixel-um", type=float, default=2.9, help="Taille des pixels (µm).")
    p.add_argument("--dt", type=float, default=2.0, help="Pas temporel par défaut si absent des en-têtes (s).")
    p.add_argument("--angle-deg", type=float, default=0.0, help="Angle caméra vs axe AD (degrés).")
    p.add_argument("--duree-s", type=float, default=2.0 * PERIODE_VIS_EQ5_S)
    p.add_argument("--sortie", default="", help="Dossier de sortie CSV/JSON/PNG.")
    args = p.parse_args(argv)

    dossier = args.sortie or tempfile.mkdtemp(prefix="graviton_suivi_val_")
    if args.sim or not args.sans:
        out = simuler_suivi_eq5(dossier, duree_eval_s=args.duree_s, dt_s=min(1.0, args.dt))
    else:
        s0 = mesurer_derive_images(
            args.sans, focale_mm=args.focale, pixel_um=args.pixel_um, angle_cam_deg=args.angle_deg, dt_s=args.dt,
        )
        s1 = (
            mesurer_derive_images(
                args.avec, focale_mm=args.focale, pixel_um=args.pixel_um, angle_cam_deg=args.angle_deg, dt_s=args.dt,
            )
            if args.avec else None
        )
        comp = comparer_suivi_predictif(s0, s1, origine="mesure")
        out = exporter_validation_suivi(dossier, comp, titre_source="On-sky EQ5 FITS/SER", origine="mesure")

    print(f"CSV mesures : {out['csv_mesures']}")
    print(f"CSV FFT     : {out['csv_fft']}")
    print(f"Figure      : {out['figure']}")
    print(f"Résumé      : {json.dumps(out['resume'], ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
