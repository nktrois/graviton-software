"""Campagne de validation complète automatisée (ex. Jupiter) : Focuser, PEC A/B, Multi-Bandes & relief nuageux 3D."""

import csv
from dataclasses import dataclass, field
import datetime
import json
import math
import os
import threading
import time

import cv2
import numpy as np

from .autofocus import autofocus_complet
from .capture import ecrire_fits
from .monture import MontureSimulee
from .nettete import centroide_planete, nettete, zone_planete
from .sequenceur import EtapeSequence, Sequenceur, conseiller_reglages
from .traitement import fusionner_multibandes, super_resoudre_guide, tomographie_3d_nuageuse


@dataclass
class BenchmarkConfig:
    cible: str = "Jupiter"
    mode_rapide: bool = True
    periode_vis_s: float = None
    duree_pec_s: float = None
    duree_eval_s: float = None
    intervalle_suivi_s: float = 0.25
    nb_frames_ser: int = 36
    nb_frames_ir: int = None
    nb_poses_ch4: int = 12
    refocus_par_filtre: bool = False
    confirmer_filtres_manuels: bool = False
    faire_autofocus: bool = True
    faire_suivi: bool = True
    faire_pose_longue: bool = True
    duree_pose_longue_s: float = None
    gain_pose_longue: int = 20
    faire_multibandes: bool = True
    dossier_sortie: str = "captures"


@dataclass
class ResultatBenchmark:
    dossier: str
    rapport_json: str = ""
    rapport_md: str = ""
    planche_png: str = ""
    pec_png: str = ""
    pose_longue_png: str = ""
    focuser_stats: dict = field(default_factory=dict)
    calibration_stats: dict = field(default_factory=dict)
    suivi_stats: dict = field(default_factory=dict)
    pose_longue_stats: dict = field(default_factory=dict)
    multibandes_stats: dict = field(default_factory=dict)
    fichiers: list[str] = field(default_factory=list)
    annulee: bool = False


def _detecter_xy(camera):
    im = camera.image()
    z = zone_planete(im)
    return centroide_planete(im, z) if z is not None else None


def _vers_uint8_bgr(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    mx = float(np.percentile(arr, 99.8)) if arr.size else 255.0
    if mx > 1.0 and mx <= 255.0 and arr.max() <= 255.0:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(arr / max(mx, 1e-3) * 255.0, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)


def _sauver_image_png(chemin: str, img: np.ndarray) -> str:
    cv2.imwrite(chemin, _vers_uint8_bgr(img))
    return chemin


def _recentrer_monture(monture, camera, guideur, max_iter: int = 16, stop=None) -> None:
    if monture is None or guideur is None or guideur.matrice_inv is None:
        return
    cx_ref, cy_ref = getattr(camera, "largeur", 640) / 2.0, getattr(camera, "hauteur", 480) / 2.0
    for _ in range(max_iter):
        if stop is not None and stop.is_set():
            break
        xy = _detecter_xy(camera)
        if xy is None:
            break
        dx, dy = float(xy[0]) - cx_ref, float(xy[1]) - cy_ref
        if math.hypot(dx, dy) <= 6.0:
            break
        t_ra, t_dec = guideur.corriger(monture, dx, dy, max_ms=1000, gain=0.85)
        if t_ra == 0 and t_dec == 0:
            break
        time.sleep(max(abs(t_ra), abs(t_dec)) / 1000.0 + 0.03)


def _stats_serie(samples: list[tuple]) -> dict:
    if len(samples) < 2:
        return {"nb_points": len(samples), "rms_ra_arcsec": 0.0, "rms_dec_arcsec": 0.0,
                "rms_tot_arcsec": 0.0, "peak_arcsec": 0.0, "derive_ra_arcsec_s": 0.0, "derive_dec_arcsec_s": 0.0}
    ts = np.asarray([s[0] for s in samples], dtype=float)
    ra = np.asarray([s[3] for s in samples], dtype=float)
    dec = np.asarray([s[4] for s in samples], dtype=float)
    # Soustrait la moyenne des 3 premiers échantillons (réduit le bruit seeing sur t=0)
    k0 = min(3, len(samples))
    ra_r = ra - float(np.mean(ra[:k0]))
    dec_r = dec - float(np.mean(dec[:k0]))
    rad = np.hypot(ra_r, dec_r)
    dt = max(float(ts[-1] - ts[0]), 1e-3)
    pente_ra = float(np.polyfit(ts, ra_r, 1)[0]) if len(ts) >= 4 else float((ra_r[-1] - ra_r[0]) / dt)
    pente_dec = float(np.polyfit(ts, dec_r, 1)[0]) if len(ts) >= 4 else float((dec_r[-1] - dec_r[0]) / dt)
    return {
        "nb_points": int(len(samples)),
        "duree_s": round(dt, 2),
        "rms_ra_arcsec": round(float(np.sqrt(np.mean(ra_r ** 2))), 3),
        "rms_dec_arcsec": round(float(np.sqrt(np.mean(dec_r ** 2))), 3),
        "rms_tot_arcsec": round(float(np.sqrt(np.mean(rad ** 2))), 3),
        "peak_arcsec": round(float(np.max(rad)), 3),
        "derive_ra_arcsec_s": round(pente_ra, 4),
        "derive_dec_arcsec_s": round(pente_dec, 4),
    }


def _mesurer_suivi_fenetre(monture, camera, guideur, duree_s: float, intervalle_s: float,
                           mode_tc: bool, stop=None, rappel=None, adaptatif: bool = False) -> tuple[list[tuple], dict]:
    samples = []
    if mode_tc and adaptatif and guideur.loi_suivi:
        guideur.demarrer_adaptation()
    t0 = time.monotonic()
    fin = t0 + max(1.0, float(duree_s))
    p0 = None
    while time.monotonic() < fin:
        if stop is not None and stop.is_set():
            break
        if mode_tc and guideur.loi_suivi:
            cra, cdec = guideur.predire_compensation_a(time.monotonic())
            monture.definir_compensation(cra, cdec)
        xy = _detecter_xy(camera)
        if xy is not None:
            if p0 is None:
                p0 = (float(xy[0]), float(xy[1]))
            dx, dy = float(xy[0]) - p0[0], float(xy[1]) - p0[1]
            e_ra, e_dec = guideur.erreur_arcsec(dx, dy)
            t_rel = time.monotonic() - t0
            samples.append((t_rel, dx, dy, e_ra, e_dec))
            if mode_tc and adaptatif and guideur.loi_suivi:
                guideur.observer_suivi(e_ra, e_dec)
            if rappel:
                rappel(len(samples), t_rel, e_ra, e_dec)
        time.sleep(max(0.02, float(intervalle_s)))
    if mode_tc and adaptatif:
        guideur.arreter_adaptation()
    return samples, _stats_serie(samples)


def _dessiner_comparatif_pec(chemin_png: str, pts_sans: list[tuple], pts_avec: list[tuple],
                             st_sans: dict, st_avec: dict) -> str:
    w, h_plot, bar_h = 1200, 440, 34
    img = np.full((h_plot + bar_h, w, 3), (13, 16, 22), dtype=np.uint8)
    m_g, m_d, m_h, m_b = 70, 30, 50, 50
    pw, ph = w - m_g - m_d, h_plot - m_h - m_b

    all_t = [p[0] for p in pts_sans] + [p[0] for p in pts_avec] or [1.0]
    all_e = [p[3] for p in pts_sans] + [p[3] for p in pts_avec] or [1.0]
    t_max = max(max(all_t), 1.0)
    e_lim = max(2.0, math.ceil(max(abs(min(all_e)), abs(max(all_e)), 1.5)))

    def to_px(t, err):
        px = int(round(m_g + (t / t_max) * pw))
        py = int(round(m_h + ph / 2.0 - (err / e_lim) * (ph / 2.0)))
        return px, max(m_h, min(m_h + ph, py))

    # Bande verte diffraction +/-1.2"
    _, y_hi = to_px(0.0, 1.2)
    _, y_lo = to_px(0.0, -1.2)
    cv2.rectangle(img, (m_g, y_hi), (m_g + pw, y_lo), (20, 44, 30), -1)
    cv2.rectangle(img, (m_g, m_h), (m_g + pw, m_h + ph), (48, 60, 78), 1)
    y_zero = m_h + ph // 2
    cv2.line(img, (m_g, y_zero), (m_g + pw, y_zero), (60, 72, 92), 1)

    for pts, col in ((pts_sans, (78, 86, 235)), (pts_avec, (95, 220, 120))):
        if len(pts) >= 2:
            poly = np.array([to_px(p[0], p[3]) for p in pts], dtype=np.int32)
            cv2.polylines(img, [poly], False, col, 2, lineType=cv2.LINE_AA)

    cv2.putText(img, "Benchmark Suivi EQ5 : Sans PEC (:Tc#=0) vs ReseauPEC (:Tc# actif)",
                (m_g, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (230, 236, 245), 2, cv2.LINE_AA)
    cv2.putText(img, f"Sans PEC : RMS {st_sans['rms_ra_arcsec']:.2f}\" (pic {st_sans['peak_arcsec']:.2f}\")",
                (m_g + 16, m_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (105, 115, 250), 1, cv2.LINE_AA)
    cv2.putText(img, f"Avec ReseauPEC :Tc# : RMS {st_avec['rms_ra_arcsec']:.2f}\" (pic {st_avec['peak_arcsec']:.2f}\")",
                (m_g + 16, m_h + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (110, 235, 135), 1, cv2.LINE_AA)
    cv2.putText(img, f"+/- {e_lim:.0f}\"", (8, m_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 165, 185), 1)
    cv2.putText(img, f"0 -> {t_max:.0f} s", (m_g + pw // 2 - 35, h_plot - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 165, 185), 1)

    cv2.line(img, (16, h_plot), (w - 16, h_plot), (45, 58, 76), 1)
    cv2.putText(img, "ReseauPEC Telemetry  |  Graviton Open Hardware & Software",
                (18, h_plot + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(img, "Hugo Lefer  -  Graviton (2026)",
                (w - 265, h_plot + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (78, 152, 235), 1, cv2.LINE_AA)
    cv2.imwrite(chemin_png, img)
    return chemin_png


def _dessiner_planche_jupiter(chemin_png: str, panneaux: list[tuple[str, np.ndarray]]) -> str:
    cols, rows, tw, th = 3, 2, 340, 340
    top_h, cell_lbl, pad, bar_h = 54, 30, 14, 34
    w = pad + cols * (tw + pad)
    h = top_h + rows * (th + cell_lbl + pad) + bar_h
    board = np.full((h, w, 3), (13, 16, 22), dtype=np.uint8)

    cv2.putText(board, "Graviton Benchmark Jupiter  |  Multi-Band Restoration & Tomo3D",
                (pad, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (78, 152, 235), 2, cv2.LINE_AA)

    for idx, (titre, im) in enumerate(panneaux[: cols * rows]):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = top_h + r * (th + cell_lbl + pad)
        cv2.putText(board, titre, (x0 + 4, y0 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 228, 238), 1, cv2.LINE_AA)
        bgr = _vers_uint8_bgr(im)
        scale = min(tw / max(bgr.shape[1], 1), th / max(bgr.shape[0], 1))
        nw, nh = max(1, int(round(bgr.shape[1] * scale))), max(1, int(round(bgr.shape[0] * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = x0 + (tw - nw) // 2
        oy = y0 + cell_lbl + (th - nh) // 2
        board[oy:oy + nh, ox:ox + nw] = resized
        cv2.rectangle(board, (x0, y0 + cell_lbl), (x0 + tw, y0 + cell_lbl + th), (45, 56, 72), 1)

    y_bar = h - bar_h
    cv2.line(board, (pad, y_bar), (w - pad, y_bar), (45, 58, 76), 1)
    cv2.putText(board, "Graviton-SR & Graviton-Tomo3D  |  Real/Sim Campaign Output",
                (pad, y_bar + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(board, "Hugo Lefer  -  Graviton (2026)",
                (w - 270, y_bar + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (78, 152, 235), 1, cv2.LINE_AA)
    cv2.imwrite(chemin_png, board)
    return chemin_png


def _sauver_courbe_af_csv(chemin_csv: str, passages: list[tuple[int, int, float]]) -> str:
    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["passe", "position_pas", "nettete"])
        w.writerows(passages)
    return chemin_csv


def _sauver_tracking_csv(chemin_csv: str, pts_sans: list[tuple], pts_avec: list[tuple]) -> str:
    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "t_s", "dx_px", "dy_px", "err_ra_arcsec", "err_dec_arcsec"])
        for label, pts in (("sans_pec", pts_sans), ("avec_pec_tc", pts_avec)):
            for t_s, dx, dy, e_ra, e_dec in pts:
                w.writerow([label, f"{t_s:.3f}", f"{dx:.3f}", f"{dy:.3f}", f"{e_ra:.4f}", f"{e_dec:.4f}"])
    return chemin_csv


def _ecrire_resume_md(chemin_md: str, res: ResultatBenchmark, cfg: BenchmarkConfig, simu: bool) -> str:
    fs = res.focuser_stats
    sv = res.suivi_stats
    pl = res.pose_longue_stats
    mb = res.multibandes_stats
    lignes = [
        f"# Rapport Campagne Benchmark — {cfg.cible}",
        "",
        f"- **Date** : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Mode** : {'Simulation' if simu else 'Matériel réel'} (`mode_rapide={cfg.mode_rapide}`)",
        f"- **Dossier** : `{os.path.basename(res.dossier)}`",
        "",
    ]
    if fs:
        lignes += [
            "## 1. Focuser & Répétabilité",
            f"- Passe 1 : `{fs.get('passe_1_pas', '—')}` pas (netteté `{fs.get('nettete_1', 0):.1f}`)",
            f"- Passe 2 (re-convergence après décalage) : `{fs.get('passe_2_pas', '—')}` pas (netteté `{fs.get('nettete_2', 0):.1f}`)",
            f"- Écart de répétabilité : **`{fs.get('ecart_pas', '—')}` pas**",
            "",
        ]
    if sv and sv.get("sans_pec") and sv.get("avec_pec_tc"):
        s0, s1 = sv["sans_pec"], sv["avec_pec_tc"]
        lignes += [
            "## 2. Comparatif Suivi EQ5 (`Sans :Tc#` vs `ReseauPEC :Tc#`)",
            "",
            "| Stratégie | RMS AD (\") | RMS DEC (\") | RMS Total (\") | Pic (\") |",
            "|---|---:|---:|---:|---:|",
            f"| Sans PEC (`:Tc#=0`) | {s0['rms_ra_arcsec']:.2f} | {s0['rms_dec_arcsec']:.2f} | {s0['rms_tot_arcsec']:.2f} | {s0['peak_arcsec']:.2f} |",
            f"| **`ReseauPEC` (`:Tc#` actif)** | **{s1['rms_ra_arcsec']:.2f}** | **{s1['rms_dec_arcsec']:.2f}** | **{s1['rms_tot_arcsec']:.2f}** | **{s1['peak_arcsec']:.2f}** |",
            "",
            f"- Modèle appris : `{sv.get('modele', '?')}` (`R² = {sv.get('r2', 0):.3f}`, excursion max `{sv.get('max_excursion_px', 0):.1f} px`)",
            f"- Gain RMS AD : **`{sv.get('gain_rms_ra_pct', 0):.1f} %`** · Gain pic : **`{sv.get('gain_pic_pct', 0):.1f} %`**",
            "",
        ]
    if pl:
        lignes += [
            f"## 3. Pose Longue Unique A/B (`{pl.get('duree_s', 0):.0f} s`, filtre `{pl.get('filtre', 'CH4')}`)",
            f"- Sans PEC : netteté **`{pl.get('nettete_sans_pec', 0):.2f}`**, ratio allongement **`{pl.get('allongement_sans_pec', 1):.3f}`**",
            f"- **`ReseauPEC` (`:Tc#` continu)** : netteté **`{pl.get('nettete_avec_pec', 0):.2f}`**, ratio allongement **`{pl.get('allongement_avec_pec', 1):.3f}`**",
            "",
        ]
    if mb:
        tm42 = mb.get("graviton_tomo3d_m42", {})
        tp135 = mb.get("graviton_tomo3d_p135", {})
        num = 4 if pl else 3
        lignes += [
            f"## {num}. Imagerie Multi-Bandes (`Graviton-SR` & `Graviton-Tomo3D`)",
            f"- Nettetés stacks : `{mb.get('nettetes', {})}`",
            f"- **`Graviton-SR` (`IR685 -> CH4`)** : netteté `{mb.get('nettete_ch4_brute', 0):.2f}` -> **`{mb.get('nettete_ch4_sr', 0):.2f}`**",
            f"- **`Graviton-Tomo3D`** (`-42°`) : `k_IR = {tm42.get('k_ir')}`, `k_CH4 = {tm42.get('k_ch4')}`, altitude `p95 = {tm42.get('altitude_p95')}`, ombrage moyen `{tm42.get('ombrage_moyen')}` (vs `{tp135.get('ombrage_moyen')}` à `+135°`)",
            "",
        ]
    with open(chemin_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lignes))
    return chemin_md


def _executer_phase_focuser(camera, focuser, monture, guideur, cfg: BenchmarkConfig,
                            reglage_af: dict, dossier: str, res: ResultatBenchmark, stop, emit) -> None:
    def guider_fn(im):
        if monture is None or guideur is None or guideur.matrice_inv is None:
            return None
        z = zone_planete(im)
        c = centroide_planete(im, z) if z is not None else None
        if c is not None:
            cx, cy = getattr(camera, "largeur", 640) / 2.0, getattr(camera, "hauteur", 480) / 2.0
            if math.hypot(c[0] - cx, c[1] - cy) > 8.0:
                guideur.corriger(monture, c[0] - cx, c[1] - cy, max_ms=500, gain=0.7)

    emit(5, "Phase 1/4 : Autofocus #1 (référence mécanique)…")
    r1 = autofocus_complet(focuser, camera, stop=stop, guider_fn=guider_fn, **reglage_af)
    if r1.annule or stop.is_set():
        res.annulee = True
        return

    # Décalage volontaire pour mesurer une vraie répétabilité aller-retour
    decal = max(180, int(reglage_af.get("pas", 150)) * 2)
    focuser.aller_a(int(r1.meilleur) + decal)
    focuser.attendre()
    emit(14, "Phase 1/4 : Autofocus #2 (vérification répétabilité)…")
    amp2 = max(450, int(reglage_af.get("amplitude", 1200)) // 2)
    pas2 = max(40, int(reglage_af.get("pas", 150)) // 2)
    r2 = autofocus_complet(focuser, camera, amplitude=amp2, pas=pas2,
                           images=max(4, int(reglage_af.get("images", 8)) // 2),
                           stop=stop, guider_fn=guider_fn)
    if r2.annule or stop.is_set():
        res.annulee = True
        return

    lignes_af = [(1, p, n) for p, n in r1.points] + [(2, p, n) for p, n in r2.points]
    csv_af = _sauver_courbe_af_csv(os.path.join(dossier, "focuser_af.csv"), lignes_af)
    res.fichiers.append(csv_af)
    res.focuser_stats = {
        "passe_1_pas": int(r1.meilleur),
        "passe_2_pas": int(r2.meilleur),
        "ecart_pas": abs(int(r2.meilleur) - int(r1.meilleur)),
        "nettete_1": round(max((n for _, n in r1.points), default=0.0), 2),
        "nettete_2": round(max((n for _, n in r2.points), default=0.0), 2),
    }


def _executer_phase_suivi(camera, monture, guideur, cfg: BenchmarkConfig,
                          dossier: str, res: ResultatBenchmark, stop, emit) -> None:
    est_simu = isinstance(monture, MontureSimulee)
    p_vis = float(cfg.periode_vis_s or (getattr(monture, "_ep_per", 60.0) if est_simu else 600.0))
    d_pec = float(cfg.duree_pec_s or (p_vis * 1.02))
    d_eval = float(cfg.duree_eval_s or (p_vis if cfg.mode_rapide else min(180.0, max(90.0, 0.25 * p_vis))))

    emit(22, "Phase 2/4 : Calibration caméra <-> monture (W/N)…")
    cal = guideur.calibrer(monture, lambda: _detecter_xy(camera), duree_impulsion_ms=650, attente_s=0.70)
    res.calibration_stats = {k: round(float(v), 4) for k, v in cal.items()}
    _recentrer_monture(monture, camera, guideur, stop=stop)

    emit(30, f"Phase 2/4 : Mesure baseline SANS PEC ({d_eval:.0f} s)…")
    monture.definir_compensation(0.0, 0.0)
    pts_sans, st_sans = _mesurer_suivi_fenetre(
        monture, camera, guideur, d_eval, cfg.intervalle_suivi_s, mode_tc=False, stop=stop,
    )
    if stop.is_set():
        res.annulee = True
        return

    _recentrer_monture(monture, camera, guideur, stop=stop)
    emit(42, f"Phase 2/4 : Apprentissage ReseauPEC ({d_pec:.0f} s sur cible)…")
    pec_json = os.path.join(dossier, "pec_modele.json")
    info_pec = guideur.apprendre_derive(
        monture, lambda: _detecter_xy(camera),
        duree_s=d_pec, intervalle_s=cfg.intervalle_suivi_s, periode_vis_s=p_vis,
        neuronal=True, maintenir_centre=True, sauver_chemin=pec_json, stop=stop,
    )
    if os.path.isfile(pec_json):
        res.fichiers.append(pec_json)
    if stop.is_set():
        res.annulee = True
        return

    _recentrer_monture(monture, camera, guideur, stop=stop)
    emit(60, f"Phase 2/4 : Validation AVEC ReseauPEC :Tc# ({d_eval:.0f} s sans correction)…")
    pts_avec, st_avec = _mesurer_suivi_fenetre(
        monture, camera, guideur, d_eval, cfg.intervalle_suivi_s, mode_tc=True, stop=stop,
    )

    csv_tr = _sauver_tracking_csv(os.path.join(dossier, "tracking_comparatif.csv"), pts_sans, pts_avec)
    pec_png = _dessiner_comparatif_pec(os.path.join(dossier, "pec_comparatif_hugo_lefer.png"),
                                       pts_sans, pts_avec, st_sans, st_avec)
    res.fichiers.extend([csv_tr, pec_png])
    res.pec_png = pec_png
    g_rms = 100.0 * (st_sans["rms_ra_arcsec"] - st_avec["rms_ra_arcsec"]) / max(st_sans["rms_ra_arcsec"], 1e-4)
    g_pic = 100.0 * (st_sans["peak_arcsec"] - st_avec["peak_arcsec"]) / max(st_sans["peak_arcsec"], 1e-4)
    res.suivi_stats = {
        "periode_vis_s": p_vis,
        "sans_pec": st_sans,
        "avec_pec_tc": st_avec,
        "modele": info_pec.get("modele", ""),
        "r2": round(float(info_pec.get("r2", 0.0)), 4),
        "max_excursion_px": round(float(info_pec.get("max_excursion_px", 0.0)), 2),
        "gain_rms_ra_pct": round(g_rms, 1),
        "gain_pic_pct": round(g_pic, 1),
    }


def _ratio_allongement(img: np.ndarray) -> float:
    """Estime l'allongement (sources ponctuelles lunes/étoiles si détectées, sinon disque global)."""
    lum = np.mean(img.astype(np.float32), axis=2) if img.ndim == 3 else img.astype(np.float32)
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med))) * 1.4826
    seuil_src = med + max(4.5 * mad, 3.0)
    mask = (lum > seuil_src).astype(np.uint8)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    ratios_src = []
    for idx in range(1, n_lab):
        aire = int(stats[idx, cv2.CC_STAT_AREA])
        if 4 <= aire <= 260:
            x, y, bw, bh = [int(stats[idx, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
            sub_m = labels[y:y + bh, x:x + bw] == idx
            w_s = np.where(sub_m, np.clip(lum[y:y + bh, x:x + bw] - med, 0.0, None), 0.0)
            tot = float(np.sum(w_s))
            if tot <= 1e-3:
                continue
            yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float64)
            mx, my = float(np.sum(xx * w_s) / tot), float(np.sum(yy * w_s) / tot)
            mu20 = float(np.sum(((xx - mx) ** 2) * w_s) / tot)
            mu02 = float(np.sum(((yy - my) ** 2) * w_s) / tot)
            mu11 = float(np.sum((xx - mx) * (yy - my) * w_s) / tot)
            rac = math.hypot(mu20 - mu02, 2.0 * mu11)
            l1 = max(0.5 * (mu20 + mu02 + rac) + 0.08, 1e-6)
            l2 = max(0.5 * (mu20 + mu02 - rac) + 0.08, 1e-6)
            ratios_src.append(math.sqrt(l1 / l2))
    if ratios_src:
        return round(float(np.median(ratios_src)), 3)

    fond = float(np.percentile(lum, 65.0))
    seuil = fond + 0.18 * max(float(np.max(lum)) - fond, 1.0)
    w = np.clip(lum - seuil, 0.0, None)
    s = float(np.sum(w))
    if s <= 1e-3:
        return 1.0
    yy, xx = np.mgrid[0:lum.shape[0], 0:lum.shape[1]].astype(np.float64)
    mx, my = float(np.sum(xx * w) / s), float(np.sum(yy * w) / s)
    mu20 = float(np.sum(((xx - mx) ** 2) * w) / s)
    mu02 = float(np.sum(((yy - my) ** 2) * w) / s)
    mu11 = float(np.sum((xx - mx) * (yy - my) * w) / s)
    rac = math.hypot(mu20 - mu02, 2.0 * mu11)
    l1 = max(0.5 * (mu20 + mu02 + rac), 1e-6)
    l2 = max(0.5 * (mu20 + mu02 - rac), 1e-6)
    return round(math.sqrt(l1 / l2), 3)


def _capturer_pose_longue_unique(camera, monture, guideur, duree_s: float, gain: int,
                                  mode_tc: bool, stop=None) -> np.ndarray | None:
    """Réalise 1 cliché pose longue (accumulé en simu pour reproduire le filé, ou pose matérielle ZWO avec :Tc# continu)."""
    ancien_exp = float(getattr(camera, "exposition_ms", getattr(camera, "_expo_ms", 8.0)))
    ancien_gain = int(getattr(camera, "gain", 300))
    est_simu = hasattr(camera, "seeing")

    try:
        if est_simu:
            transm = float(getattr(camera, "filtre_transmission", 1.0))
            if transm < 0.25:
                camera.regler(exposition_ms=350.0, gain=440)
            else:
                camera.regler(exposition_ms=110.0, gain=340)
            acc = None
            n = 0
            t0 = time.monotonic()
            while time.monotonic() - t0 < float(duree_s):
                if stop is not None and stop.is_set():
                    return None
                if mode_tc and guideur.loi_suivi:
                    monture.definir_compensation(*guideur.predire_compensation_a(time.monotonic()))
                else:
                    monture.definir_compensation(0.0, 0.0)
                fr = camera.image().astype(np.float32)
                acc = fr if acc is None else (acc + fr)
                n += 1
                time.sleep(0.08)
            return np.clip(acc / max(n, 1), 0.0, 255.0).astype(np.float32) if acc is not None else None

        ev_fin = threading.Event()

        def pompe_tc():
            while not ev_fin.is_set():
                if stop is not None and stop.is_set():
                    break
                if mode_tc and guideur.loi_suivi:
                    monture.definir_compensation(*guideur.predire_compensation_a(time.monotonic()))
                else:
                    monture.definir_compensation(0.0, 0.0)
                ev_fin.wait(0.5)

        th = threading.Thread(target=pompe_tc, daemon=True)
        th.start()
        try:
            camera.regler(exposition_ms=float(duree_s) * 1000.0, gain=int(gain))
            return camera.image()
        finally:
            ev_fin.set()
            th.join(timeout=2.0)
    finally:
        try:
            camera.regler(exposition_ms=ancien_exp, gain=ancien_gain)
        except Exception:
            pass


def _etirer_apercu_pl(img: np.ndarray, ref_max: float) -> np.ndarray:
    """Étirement doux (asinh/gamma) sur une échelle commune A/B pour révéler lunes & étoiles faibles."""
    arr = np.asarray(img, dtype=np.float32)
    fond = float(np.percentile(arr, 15.0)) if arr.size else 0.0
    plage = max(ref_max - fond, 1.0)
    norm = np.clip((arr - fond) / plage, 0.0, 1.0)
    # asinh révèle les lunes/étoiles faibles sans écraser les bandes de Jupiter
    stretch = np.arcsinh(norm * 6.5) / math.asinh(6.5)
    u8 = np.clip(stretch * 255.0, 0.0, 255.0).astype(np.uint8)
    if u8.ndim == 2:
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)


def _dessiner_comparatif_pose_longue(chemin_png: str, im_sans: np.ndarray, im_avec: np.ndarray,
                                     duree_s: float, filtre: str, st: dict) -> str:
    tw, th, pad, top_h, lbl_h, bar_h = 460, 345, 16, 54, 48, 34
    w = pad * 3 + tw * 2
    h = top_h + lbl_h + th + pad + bar_h
    board = np.full((h, w, 3), (13, 16, 22), dtype=np.uint8)
    cv2.putText(board, f"Pose Longue Unique ({duree_s:.0f} s, {filtre}) : Sans PEC vs ReseauPEC (:Tc#)",
                (pad, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (78, 152, 235), 2, cv2.LINE_AA)

    ref_max = max(float(np.percentile(im_avec, 99.8)), float(np.percentile(im_sans, 99.8)), 10.0)
    panneaux = [
        ("1. SANS PEC (:Tc#=0)", f"Net {st['nettete_sans_pec']:.1f}  |  Allong. {st['allongement_sans_pec']:.2f}x", im_sans, (105, 115, 250)),
        ("2. AVEC ReseauPEC (:Tc# continu)", f"Net {st['nettete_avec_pec']:.1f}  |  Allong. {st['allongement_avec_pec']:.2f}x", im_avec, (110, 235, 135)),
    ]
    for idx, (t1, t2, im, col_t) in enumerate(panneaux):
        x0 = pad + idx * (tw + pad)
        cv2.putText(board, t1, (x0 + 4, top_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col_t, 1, cv2.LINE_AA)
        cv2.putText(board, t2, (x0 + 4, top_h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 215, 228), 1, cv2.LINE_AA)
        bgr = _etirer_apercu_pl(im, ref_max)
        sc = min(tw / max(bgr.shape[1], 1), th / max(bgr.shape[0], 1))
        nw, nh = max(1, int(round(bgr.shape[1] * sc))), max(1, int(round(bgr.shape[0] * sc)))
        resz = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        ox, oy = x0 + (tw - nw) // 2, top_h + lbl_h + (th - nh) // 2
        board[oy:oy + nh, ox:ox + nw] = resz
        cv2.rectangle(board, (x0, top_h + lbl_h), (x0 + tw, top_h + lbl_h + th), (45, 56, 72), 1)

    yb = h - bar_h
    cv2.line(board, (pad, yb), (w - pad, yb), (45, 58, 76), 1)
    cv2.putText(board, "Single-Frame Continuous :Tc# Tracking Proof (stretch asinh commun)",
                (pad, yb + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(board, "Hugo Lefer  -  Graviton (2026)",
                (w - 265, yb + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (78, 152, 235), 1, cv2.LINE_AA)
    cv2.imwrite(chemin_png, board)
    return chemin_png


def _executer_phase_pose_longue(camera, focuser, monture, guideur, gest_filtres, cfg: BenchmarkConfig,
                                dossier: str, res: ResultatBenchmark, stop, emit) -> None:
    est_simu = isinstance(monture, MontureSimulee) or hasattr(camera, "seeing")
    duree_pl = float(cfg.duree_pose_longue_s or (10.0 if (cfg.mode_rapide and est_simu) else 240.0))
    ancien_exp = float(getattr(camera, "exposition_ms", getattr(camera, "_expo_ms", 8.0)))
    ancien_gain = int(getattr(camera, "gain", 300))

    filtre_pl = "CH4"
    if gest_filtres is not None:
        avail = gest_filtres.roue.filtres()
        filtre_pl = "CH4" if "CH4" in avail else ("IR685" if "IR685" in avail else avail[0])
        gest_filtres.changer(filtre_pl, focuser=focuser, forcer_confirmation=bool(cfg.confirmer_filtres_manuels))
        prof = gest_filtres.profils.get(filtre_pl)
        if prof is not None:
            exp_c = max(float(prof.exposition_ms), 280.0) if (est_simu and float(getattr(camera, "filtre_transmission", 1.0)) < 0.25) else float(prof.exposition_ms)
            gain_c = max(int(prof.gain), 420) if (est_simu and float(getattr(camera, "filtre_transmission", 1.0)) < 0.25) else int(prof.gain)
            camera.regler(exposition_ms=exp_c, gain=gain_c)

    try:
        if guideur.loi_suivi:
            monture.definir_compensation(*guideur.predire_compensation_a(time.monotonic()))
        _recentrer_monture(monture, camera, guideur, max_iter=24, stop=stop)
        emit(64, f"Pose longue A/B #1 ({duree_pl:.0f} s, {filtre_pl}) SANS PEC…")
        im_sans = _capturer_pose_longue_unique(camera, monture, guideur, duree_pl, cfg.gain_pose_longue, mode_tc=False, stop=stop)
        if im_sans is None or stop.is_set():
            res.annulee = True
            return

        if guideur.loi_suivi:
            monture.definir_compensation(*guideur.predire_compensation_a(time.monotonic()))
        _recentrer_monture(monture, camera, guideur, max_iter=24, stop=stop)
        emit(68, f"Pose longue A/B #2 ({duree_pl:.0f} s, {filtre_pl}) AVEC ReseauPEC :Tc#…")
        im_avec = _capturer_pose_longue_unique(camera, monture, guideur, duree_pl, cfg.gain_pose_longue, mode_tc=True, stop=stop)
        if im_avec is None or stop.is_set():
            res.annulee = True
            return
    finally:
        try:
            camera.regler(exposition_ms=ancien_exp, gain=ancien_gain)
        except Exception:
            pass

    p_f_s = os.path.join(dossier, f"pose_longue_{int(duree_pl)}s_sans_pec.fits")
    p_f_a = os.path.join(dossier, f"pose_longue_{int(duree_pl)}s_avec_pec.fits")
    ecrire_fits(p_f_s, im_sans, {"OBJECT": cfg.cible, "FILTER": filtre_pl, "EXPTIME": duree_pl, "PEC": 0})
    ecrire_fits(p_f_a, im_avec, {"OBJECT": cfg.cible, "FILTER": filtre_pl, "EXPTIME": duree_pl, "PEC": 1})
    p_p_s = _sauver_image_png(os.path.join(dossier, f"pose_longue_{int(duree_pl)}s_sans_pec.png"), im_sans)
    p_p_a = _sauver_image_png(os.path.join(dossier, f"pose_longue_{int(duree_pl)}s_avec_pec.png"), im_avec)

    st_pl = {
        "duree_s": duree_pl,
        "filtre": filtre_pl,
        "nettete_sans_pec": round(float(nettete(im_sans)), 2),
        "nettete_avec_pec": round(float(nettete(im_avec)), 2),
        "allongement_sans_pec": _ratio_allongement(im_sans),
        "allongement_avec_pec": _ratio_allongement(im_avec),
    }
    comp_png = _dessiner_comparatif_pose_longue(
        os.path.join(dossier, f"pose_longue_{int(duree_pl)}s_hugo_lefer.png"),
        im_sans, im_avec, duree_pl, filtre_pl, st_pl,
    )
    res.pose_longue_stats = st_pl
    res.pose_longue_png = comp_png
    res.fichiers.extend([p_f_s, p_f_a, p_p_s, p_p_a, comp_png])


def _executer_phase_multibandes(camera, focuser, monture, guideur, gest_filtres,
                                cfg: BenchmarkConfig, reglage_af: dict, dossier: str,
                                res: ResultatBenchmark, stop, emit) -> None:
    filtres_dispo = gest_filtres.roue.filtres() if gest_filtres is not None else []
    vis_nom = "UV/IR-Cut" if "UV/IR-Cut" in filtres_dispo else ("L" if "L" in filtres_dispo else None)
    ir_nom = "IR685" if "IR685" in filtres_dispo else None
    ch4_nom = "CH4" if "CH4" in filtres_dispo else None

    cibles_filtres = [(k, f) for k, f in (("rgb", vis_nom), ("ir", ir_nom), ("ch4", ch4_nom)) if f or gest_filtres is None]
    if not cibles_filtres:
        cibles_filtres = [("rgb", "UV/IR-Cut"), ("ir", "IR685"), ("ch4", "CH4")]

    est_simu = hasattr(camera, "seeing")
    seq = Sequenceur(camera, focuser, monture, guideur, gest_filtres, dossier_sortie=dossier)
    etapes = []
    cles_etapes = []
    nb_par_bande = {}
    for cle, f_nom in cibles_filtres:
        nom_f = f_nom or cle.upper()
        reg = conseiller_reglages(cfg.cible, nom_f)
        expo = float(reg["exposition_ms"])
        mode = reg["mode"]
        if cle == "ch4":
            nb = int(cfg.nb_poses_ch4)
        elif cle == "ir":
            nb = int(cfg.nb_frames_ir or cfg.nb_frames_ser)
        else:
            nb = int(cfg.nb_frames_ser)
        if est_simu and cfg.mode_rapide:
            mode = "ser"
            expo = min(expo, 45.0 if cle == "ch4" else 16.0)
        nb_par_bande[cle] = nb
        etapes.append(EtapeSequence(
            nom=f"{cfg.cible.split()[0]}_{nom_f}",
            filtre=nom_f,
            mode=mode,
            nb_poses=nb,
            exposition_ms=expo,
            gain=int(reg["gain"]),
            autofocus_debut=bool(cfg.refocus_par_filtre and focuser is not None),
            empiler_apres=True,
            garder_pct=0.45,
            suivi_roi=(mode == "ser"),
            roi_taille=(256, 256) if mode == "ser" else None,
            confirmer_filtre=bool(cfg.confirmer_filtres_manuels),
        ))
        cles_etapes.append(cle)

    emit(72, "Phase 3/4 : Capture multi-bandes (UV/IR-Cut, IR685, CH4) + empilement…")
    r_seq = seq.executer(
        etapes,
        rappel=lambda i, n, k, tot, msg: emit(72 + int(18 * (i - 1 + k / max(1, tot)) / max(1, n)), msg),
        stop=stop,
        reglage_af=reglage_af,
    )
    res.fichiers.extend(r_seq.fichiers)
    if r_seq.annulee or stop.is_set():
        res.annulee = True
        return

    stacks = {}
    nettetes = {}
    for cle, (_, st) in zip(cles_etapes, r_seq.stacks):
        im_s = np.asarray(st.image if hasattr(st, "image") else st, dtype=np.float32)
        stacks[cle] = im_s
        nettetes[cle] = round(float(nettete(im_s)), 2)
        f_fits = os.path.join(dossier, f"stack_{cle}.fits")
        ecrire_fits(f_fits, np.clip(im_s, 0, 255).astype(np.uint8), {"OBJECT": cfg.cible, "BAND": cle.upper()})
        f_png = _sauver_image_png(os.path.join(dossier, f"stack_{cle}.png"), im_s)
        res.fichiers.extend([f_fits, f_png])

    emit(92, "Phase 4/4 : Graviton-SR, Graviton-Tomo3D & génération du rapport…")
    im_rgb = stacks.get("rgb")
    im_ir = stacks.get("ir") if stacks.get("ir") is not None else im_rgb
    im_ch4 = stacks.get("ch4") if stacks.get("ch4") is not None else im_ir
    if im_rgb is None:
        im_rgb = im_ir

    ch4_sr = super_resoudre_guide(im_ch4, im_ir, force=0.84)
    hd_rgb = fusionner_multibandes(img_rgb=im_rgb, img_ir=im_ir, img_ch4=im_ch4, mode="ir_rgb", super_res=True)
    tomo_col, _, stats_m42 = tomographie_3d_nuageuse(im_rgb, im_ir, im_ch4, relief=2.2, azimut_deg=-42.0, mode="couleur")
    tomo_alt_m42, _, _ = tomographie_3d_nuageuse(im_rgb, im_ir, im_ch4, relief=2.2, azimut_deg=-42.0, mode="altitude")
    tomo_alt_p135, _, stats_p135 = tomographie_3d_nuageuse(im_rgb, im_ir, im_ch4, relief=2.2, azimut_deg=135.0, mode="altitude")

    for nom_f, im_o in (("graviton_sr_ch4.png", ch4_sr), ("graviton_hd_ir_rgb.png", hd_rgb),
                        ("tomo3d_col_m42.png", tomo_col), ("tomo3d_alt_m42.png", tomo_alt_m42),
                        ("tomo3d_alt_p135.png", tomo_alt_p135)):
        res.fichiers.append(_sauver_image_png(os.path.join(dossier, nom_f), im_o))

    panneaux = [
        (f"1. Visible Stack (Net {nettetes.get('rgb', 0):.1f})", im_rgb),
        (f"2. IR685 Stack (Net {nettetes.get('ir', 0):.1f})", im_ir),
        (f"3. CH4 Brut (Net {nettetes.get('ch4', 0):.1f})", im_ch4),
        (f"4. Graviton-SR (Net {nettete(ch4_sr):.1f})", ch4_sr),
        (f"5. Graviton-Tomo3D (-42 deg)", tomo_col),
        (f"6. Altitude p95={stats_m42.get('altitude_p95', 0):.2f}", tomo_alt_m42),
    ]
    planche = _dessiner_planche_jupiter(os.path.join(dossier, "planche_jupiter_hugo_lefer.png"), panneaux)
    res.fichiers.append(planche)
    res.planche_png = planche
    res.multibandes_stats = {
        "nettetes": nettetes,
        "nb_images_par_bande": nb_par_bande,
        "nettete_ch4_brute": nettetes.get("ch4", nettetes.get("ir", 0.0)),
        "nettete_ch4_sr": round(float(nettete(ch4_sr)), 2),
        "nettete_hd_rgb": round(float(nettete(hd_rgb)), 2),
        "graviton_tomo3d_m42": stats_m42,
        "graviton_tomo3d_p135": stats_p135,
        "stacks": stacks,
        "hd_rgb": hd_rgb,
        "ch4_sr": ch4_sr,
        "tomo_col": tomo_col,
    }


def executer_benchmark_jupiter(camera, focuser=None, monture=None, guideur=None,
                               gest_filtres=None, config: BenchmarkConfig = None,
                               reglage_af: dict = None, rappel=None,
                               stop: threading.Event = None) -> ResultatBenchmark:
    """Orchestre une campagne complète de mesure (AF, PEC sans/avec :Tc#, multi-bandes, 3D) et exporte le rapport."""
    cfg = config or BenchmarkConfig()
    stop = stop or threading.Event()
    reg_af = dict(reglage_af or dict(amplitude=1200, pas=150, images=6))
    horo = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    nom_c = (cfg.cible or "Jupiter").split()[0].lower()
    dossier = os.path.join(cfg.dossier_sortie, f"benchmark_{nom_c}_{horo}")
    os.makedirs(dossier, exist_ok=True)
    res = ResultatBenchmark(dossier=dossier)

    def emit(pct: int, msg: str):
        if rappel:
            rappel(pct, msg)

    if cfg.faire_autofocus and focuser is not None:
        _executer_phase_focuser(camera, focuser, monture, guideur, cfg, reg_af, dossier, res, stop, emit)
        if res.annulee:
            return res

    if cfg.faire_suivi and monture is not None and guideur is not None:
        _executer_phase_suivi(camera, monture, guideur, cfg, dossier, res, stop, emit)
        if res.annulee:
            return res

    if cfg.faire_pose_longue and monture is not None and guideur is not None and guideur.loi_suivi:
        _executer_phase_pose_longue(camera, focuser, monture, guideur, gest_filtres, cfg, dossier, res, stop, emit)
        if res.annulee:
            return res

    if cfg.faire_multibandes:
        _executer_phase_multibandes(camera, focuser, monture, guideur, gest_filtres, cfg, reg_af, dossier, res, stop, emit)
        if res.annulee:
            return res

    est_simu = isinstance(monture, MontureSimulee) or hasattr(camera, "seeing")
    rapport_data = {
        "cible": cfg.cible,
        "auteur": "Hugo Lefer",
        "simulation": est_simu,
        "horodatage": horo,
        "focuser": res.focuser_stats,
        "calibration": res.calibration_stats,
        "suivi": res.suivi_stats,
        "pose_longue": res.pose_longue_stats,
        "multibandes": {k: v for k, v in res.multibandes_stats.items() if k not in ("stacks", "hd_rgb", "ch4_sr", "tomo_col")},
        "fichiers": [os.path.basename(p) for p in res.fichiers],
    }
    p_json = os.path.join(dossier, "rapport_campagne.json")
    with open(p_json, "w", encoding="utf-8") as f:
        json.dump(rapport_data, f, indent=2, ensure_ascii=False)
    p_md = _ecrire_resume_md(os.path.join(dossier, "RESUME_CAMPAGNE.md"), res, cfg, est_simu)
    res.rapport_json = p_json
    res.rapport_md = p_md
    res.fichiers.extend([p_json, p_md])
    emit(100, f"Benchmark terminé — rapport sauvé dans {dossier}")
    return res
