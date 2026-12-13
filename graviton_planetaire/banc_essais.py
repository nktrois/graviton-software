"""Banc d'essais scientifique modulaire (5 protocoles indépendants + export rédaction article)."""

import csv
from dataclasses import dataclass, field
import datetime
import math
import os
import threading
import time

import cv2
import numpy as np

from graviton_planetaire.autofocus import autofocus_complet
from graviton_planetaire.benchmark import (
    BenchmarkConfig,
    ResultatBenchmark,
    _dessiner_comparatif_pec,
    _detecter_xy,
    _executer_phase_multibandes,
    _executer_phase_pose_longue,
    _mesurer_suivi_fenetre,
    _recentrer_monture,
    _sauver_courbe_af_csv,
    _sauver_tracking_csv,
)
from graviton_planetaire.camera import CameraSimulee
from graviton_planetaire.monture import CYCLES_ELEC_NEMA17, PERIODE_VIS_EQ5_S, MontureSimulee, ReseauPEC
from graviton_planetaire.nettete import nettete
from graviton_planetaire.campagne import ecrire_manifeste, materiel_reel
from graviton_planetaire.telemetrie import EnregistreurSession


def _est_monture_simu(monture) -> bool:
    cible = getattr(monture, "_cible", monture)
    return isinstance(cible, MontureSimulee)


@dataclass
class ConfigBanc:
    cible: str = "Jupiter"
    mode_rapide: bool = True
    periode_vis_s: float = None
    duree_pec_s: float = None
    duree_eval_s: float = None
    intervalle_suivi_s: float = 0.25
    nb_passes_af: int = 3
    duree_pose_longue_s: float = None
    faire_pose_longue: bool = True
    gain_pose_longue: int = 20
    nb_frames_ser: int = 60
    nb_frames_ir: int = None
    nb_poses_ch4: int = 15
    refocus_par_filtre: bool = True
    confirmer_filtres_manuels: bool = False
    reglage_af: dict = field(default_factory=lambda: dict(amplitude=1200, pas=150, images=6))
    dossier_sortie: str = "captures"
    # Protocole « article » sur la vraie monture : 2 tours de vis pour la référence, l'apprentissage
    # et la validation (sinon on ne voit pas l'erreur périodique), recalage sur 40 % de tour.
    protocole_article: bool = False
    apprentissage_continu: bool = True


@dataclass
class ResultatBanc:
    dossier: str
    parties_executees: list[str] = field(default_factory=list)
    focuser_stats: dict = field(default_factory=dict)
    cinematique_stats: dict = field(default_factory=dict)
    suivi_stats: dict = field(default_factory=dict)
    pose_longue_stats: dict = field(default_factory=dict)
    multibandes_stats: dict = field(default_factory=dict)
    generalisation_stats: dict = field(default_factory=dict)
    lois_json: str = ""
    pec_courbe_csv: str = ""
    rapport_redaction_md: str = ""
    tableaux_tex: str = ""
    figures_png: dict = field(default_factory=dict)
    fichiers: list[str] = field(default_factory=list)
    annulee: bool = False


def _ajuster_parabole(points: list[tuple[int, float]]) -> dict:
    if len(points) < 3:
        return {}
    xs = np.asarray([p[0] for p in points], dtype=float)
    ys = np.asarray([math.log(max(float(p[1]), 1e-3)) for p in points], dtype=float)
    a, b, c = np.polyfit(xs, ys, 2)
    pred = a * xs ** 2 + b * xs + c
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = max(float(np.sum((ys - np.mean(ys)) ** 2)), 1e-12)
    sommet = -b / (2.0 * a) if abs(a) > 1e-12 else float(xs[int(np.argmax(ys))])
    return {
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "sommet_pas": round(float(sommet), 2),
        "r2_log": round(1.0 - ss_res / ss_tot, 4),
    }


def _dessiner_banc1_focuser(chemin_png: str, rampe: list[tuple], courbes_af: list[list[tuple]], st: dict) -> str:
    w, h = 1180, 460
    img = np.full((h, w, 3), (13, 16, 22), dtype=np.uint8)
    cv2.putText(img, "Banc 1 : Dynamique Moteur Focuser & Repetabilite Autofocus",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (78, 152, 235), 2, cv2.LINE_AA)

    # Panneau gauche : profil rampe GP(t)
    x0, y0, pw, ph = 55, 62, 510, 320
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (46, 58, 76), 1)
    cv2.putText(img, f"Rampe aller-retour (v_moy={st.get('vitesse_mesuree_pas_s', 0):.0f} pas/s, "
                     f"backlash~{st.get('ecart_aller_retour_pas', 0)} pas)",
                (x0 + 8, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 220, 232), 1, cv2.LINE_AA)
    if len(rampe) >= 2:
        ts = np.asarray([r[0] for r in rampe], dtype=float)
        ps = np.asarray([r[1] for r in rampe], dtype=float)
        cs = np.asarray([r[2] for r in rampe], dtype=float)
        tmin, tmax = float(ts[0]), max(float(ts[-1]), float(ts[0]) + 0.1)
        pmin, pmax = min(float(ps.min()), float(cs.min())) - 50, max(float(ps.max()), float(cs.max())) + 50
        def map_l(t, p):
            px = int(round(x0 + (t - tmin) / (tmax - tmin) * pw))
            py = int(round(y0 + ph - (p - pmin) / max(pmax - pmin, 1.0) * ph))
            return px, max(y0, min(y0 + ph, py))
        poly_c = np.array([map_l(t, c) for t, _, c, _ in rampe], dtype=np.int32)
        poly_p = np.array([map_l(t, p) for t, p, _, _ in rampe], dtype=np.int32)
        cv2.polylines(img, [poly_c], False, (95, 110, 140), 1, cv2.LINE_AA)
        cv2.polylines(img, [poly_p], False, (95, 225, 130), 2, cv2.LINE_AA)

    # Panneau droit : K passes AF superposées
    x1, y1, pw2, ph2 = 625, 62, 520, 320
    cv2.rectangle(img, (x1, y1), (x1 + pw2, y1 + ph2), (46, 58, 76), 1)
    cv2.putText(img, f"{len(courbes_af)} passes AF : ecart={st.get('ecart_pas', 0)} pas, "
                     f"sigma={st.get('ecart_type_pas', 0):.1f} pas",
                (x1 + 8, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 220, 232), 1, cv2.LINE_AA)
    tous_pts = [pt for c in courbes_af for pt in c]
    cols = [(78, 152, 235), (95, 225, 130), (235, 120, 210), (90, 220, 240)]
    if tous_pts:
        pmin = min(p for p, _ in tous_pts) - 50
        pmax = max(p for p, _ in tous_pts) + 50
        nmax = max(n for _, n in tous_pts) * 1.08
        for idx, c in enumerate(courbes_af):
            if len(c) >= 2:
                pts_s = sorted(c, key=lambda u: u[0])
                poly = np.array([
                    (int(round(x1 + (p - pmin) / max(pmax - pmin, 1.0) * pw2)),
                     int(round(y1 + ph2 - (n / max(nmax, 1e-3)) * ph2)))
                    for p, n in pts_s
                ], dtype=np.int32)
                cv2.polylines(img, [poly], False, cols[idx % len(cols)], 2, cv2.LINE_AA)

    cv2.line(img, (20, h - 34), (w - 20, h - 34), (45, 58, 76), 1)
    cv2.putText(img, "Moonlite USB Telemetry  |  Ramp Velocity & Multi-Pass Focus Repeatability",
                (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(img, "Hugo Lefer  -  Graviton (2026)",
                (w - 265, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (78, 152, 235), 1, cv2.LINE_AA)
    cv2.imwrite(chemin_png, img)
    return chemin_png


def protocole_focuser(focuser, camera=None, monture=None, guideur=None,
                      cfg: ConfigBanc = None, enreg: EnregistreurSession = None,
                      dossier: str = ".", stop=None, emit=None) -> tuple[dict, str, list[str]]:
    """Banc 1 : Mesure vitesse réelle, latence USB, jeu aller-retour et répétabilité AF sur K passes."""
    cfg = cfg or ConfigBanc()
    if enreg:
        enreg.definir_phase("banc1_focuser")
    if emit:
        emit(8, "Banc 1 : Profil rampe moteur aller-retour focuser…")

    pos_init = int(focuser.position())
    sauts = [pos_init + 700, pos_init - 200, pos_init + 250, pos_init]
    rampe = []
    vitesses = []
    t0 = time.monotonic()
    for cible in sauts:
        if stop is not None and stop.is_set():
            break
        p_dep = int(focuser.position())
        ts_dep = time.monotonic()
        focuser.aller_a(max(0, cible))
        while focuser.en_mouvement():
            if stop is not None and stop.is_set():
                break
            tel = focuser.telemetrie()
            rampe.append((round(time.monotonic() - t0, 4), int(tel["pos"]), int(cible), float(tel.get("rtt_ms", 0.0))))
            time.sleep(0.03)
        tel_f = focuser.telemetrie()
        rampe.append((round(time.monotonic() - t0, 4), int(tel_f["pos"]), int(cible), float(tel_f.get("rtt_ms", 0.0))))
        dt_m = max(time.monotonic() - ts_dep, 1e-3)
        dp = abs(int(tel_f["pos"]) - p_dep)
        if dp >= 150:
            vitesses.append(dp / dt_m)

    p_csv = os.path.join(dossier, "focuser_rampe.csv")
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "pos_pas", "cible_pas", "rtt_ms"])
        w.writerows(rampe)
    fichiers = [p_csv]

    tel_fin = focuser.telemetrie()
    ecart_ar = abs(int(round(tel_fin.get("optique", tel_fin["pos"]))) - int(tel_fin["pos"]))
    st = {
        "position_initiale": pos_init,
        "vitesse_mesuree_pas_s": round(float(np.mean(vitesses)) if vitesses else 0.0, 1),
        "ecart_aller_retour_pas": int(ecart_ar),
        "jeu_configure_pas": int(tel_fin.get("jeu", 0)),
        "nb_echantillons_rampe": len(rampe),
    }

    courbes_af = []
    if camera is not None and (stop is None or not stop.is_set()):
        k_passes = max(2, int(cfg.nb_passes_af))
        reg = dict(cfg.reglage_af)
        meilleurs = []
        nettetes_p = []
        paraboles = []
        lignes_csv = []

        if monture is not None and guideur is not None and getattr(guideur, "matrice_inv", None) is None:
            guideur.calibrer(monture, lambda: _detecter_xy(camera), duree_impulsion_ms=650, attente_s=0.70)

        def guider_fn(im):
            if monture is None or guideur is None or guideur.matrice_inv is None:
                return None
            xy = _detecter_xy(camera)
            if xy is not None:
                cx, cy = getattr(camera, "largeur", 640) / 2.0, getattr(camera, "hauteur", 480) / 2.0
                if math.hypot(xy[0] - cx, xy[1] - cy) > 8.0:
                    guideur.corriger(monture, xy[0] - cx, xy[1] - cy, max_ms=500, gain=0.7)

        for idx in range(k_passes):
            if stop is not None and stop.is_set():
                break
            if emit:
                emit(15 + idx * 10, f"Banc 1 : Autofocus passe {idx + 1}/{k_passes}…")
            if monture is not None and guideur is not None and guideur.matrice_inv is not None:
                _recentrer_monture(monture, camera, guideur, stop=stop)
            if idx > 0 and meilleurs:
                sens = 1 if idx % 2 == 1 else -1
                focuser.aller_a(max(0, int(meilleurs[-1]) + sens * 350))
                focuser.attendre()
            res_af = autofocus_complet(
                focuser, camera, stop=stop, guider_fn=guider_fn,
                amplitude=int(reg.get("amplitude", 1200)),
                pas=int(reg.get("pas", 150)),
                images=max(4, int(reg.get("images", 6))),
            )
            if res_af.annule:
                break
            meilleurs.append(int(res_af.meilleur))
            nettetes_p.append(round(max((n for _, n in res_af.points), default=0.0), 2))
            courbes_af.append(res_af.points)
            paraboles.append(_ajuster_parabole(res_af.points))
            for pos, net in res_af.points:
                lignes_csv.append((idx + 1, pos, net))

        if lignes_csv:
            af_csv = _sauver_courbe_af_csv(os.path.join(dossier, "focuser_af.csv"), lignes_csv)
            fichiers.append(af_csv)
        if meilleurs:
            st.update({
                "passes_pas": meilleurs,
                "passe_1_pas": meilleurs[0],
                "passe_2_pas": meilleurs[1] if len(meilleurs) >= 2 else meilleurs[0],
                "ecart_pas": max(meilleurs) - min(meilleurs),
                "ecart_type_pas": round(float(np.std(meilleurs)), 2),
                "nettetes_max": nettetes_p,
                "paraboles": paraboles,
            })

    fig_png = _dessiner_banc1_focuser(os.path.join(dossier, "banc1_focuser_hugo_lefer.png"), rampe, courbes_af, st)
    fichiers.append(fig_png)
    return st, fig_png, fichiers


def _dessiner_banc2_cinematique(chemin_png: str, paliers: list[dict], st: dict) -> str:
    w, h = 1140, 420
    img = np.full((h, w, 3), (13, 16, 22), dtype=np.uint8)
    cv2.putText(img, "Banc 2 : Cinematique Moteur EQ5 (:GS# + :Tc#) & Fidelite pas",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (78, 152, 235), 2, cv2.LINE_AA)

    x0, y0, pw, ph = 70, 62, 610, 285
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (46, 58, 76), 1)
    cv2.putText(img, "Vitesse :Tc# commandee (\"/s) vs derive mesuree sur :GS# (\"/s)",
                (x0 + 8, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 215, 228), 1, cv2.LINE_AA)
    if paliers:
        vmax = max(max(abs(p["cmd_as_s"]), abs(p["mesure_as_s"])) for p in paliers) * 1.2 + 0.5
        def to_xy(vx, vy):
            px = int(round(x0 + pw / 2.0 + (vx / vmax) * (pw / 2.0 - 18)))
            py = int(round(y0 + ph / 2.0 - (vy / vmax) * (ph / 2.0 - 18)))
            return px, max(y0, min(y0 + ph, py))
        cv2.line(img, to_xy(-vmax * 0.9, -vmax * 0.9), to_xy(vmax * 0.9, vmax * 0.9), (48, 56, 70), 1)
        if st.get("pente_tc") is not None and st.get("biais_tc") is not None:
            sl, b0 = float(st["pente_tc"]), float(st["biais_tc"])
            cv2.line(img, to_xy(-2.2, sl * -2.2 + b0), to_xy(2.2, sl * 2.2 + b0), (78, 152, 235), 2, cv2.LINE_AA)
            cv2.putText(img, f"Ajustement : pente={sl:.3f}, biais={b0:+.2f}\"/s",
                        (x0 + 12, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (78, 152, 235), 1, cv2.LINE_AA)
        for p in paliers:
            pt = to_xy(p["cmd_as_s"], p["mesure_as_s"])
            cv2.circle(img, pt, 6, (95, 225, 130), -1, cv2.LINE_AA)

    # Panneau résumé métrique à droite
    xr = 710
    cv2.rectangle(img, (xr, y0), (w - 20, y0 + ph), (46, 58, 76), 1)
    r2_txt = f"{st['linearite_tc_r2']:.4f}" if st.get("linearite_tc_r2") is not None else "n/a (bureau :Tc#)"
    lignes_txt = [
        ("Telemetrie bus :GS#", (78, 152, 235)),
        (f"RTT moyen : {st.get('rtt_moy_ms', 0):.2f} ms (p95={st.get('rtt_p95_ms', 0):.2f})", (220, 228, 238)),
        (f"Linearite :Tc# R2 = {r2_txt}", (110, 235, 135)),
        (f"PulseGuide 500ms : dRA={st.get('delta_pg_500ms_steps_ra', 0)} / dDEC={st.get('delta_pg_500ms_steps_dec', 0)} pas", (220, 228, 238)),
        ("", (0, 0, 0)),
        ("Optique & Calibration", (78, 152, 235)),
        (f"Echantillonnage : {st.get('arcsec_par_px', '—')} \"/px", (220, 228, 238)),
        (f"Angle camera : {st.get('angle_deg', '—')} deg", (220, 228, 238)),
        (f"Backlash AD / DEC : {st.get('backlash_ra_arcsec', '—')}\" / {st.get('backlash_dec_arcsec', '—')}\"", (235, 180, 100)),
    ]
    for i, (txt, col) in enumerate(lignes_txt):
        if txt:
            cv2.putText(img, txt, (xr + 16, y0 + 30 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)

    cv2.line(img, (20, h - 34), (w - 20, h - 34), (45, 58, 76), 1)
    cv2.putText(img, "ESP32 TMC2209 Step/Dir Command-Response & Optical Backlash Audit",
                (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(img, "Hugo Lefer  -  Graviton (2026)",
                (w - 265, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (78, 152, 235), 1, cv2.LINE_AA)
    cv2.imwrite(chemin_png, img)
    return chemin_png


def protocole_cinematique_monture(monture, camera=None, guideur=None,
                                  cfg: ConfigBanc = None, enreg: EnregistreurSession = None,
                                  dossier: str = ".", stop=None, emit=None) -> tuple[dict, str, list[str]]:
    """Banc 2 : Latence :GS#, linéarité de commande :Tc# sur paliers, calibration et backlash optique."""
    cfg = cfg or ConfigBanc()
    est_simu = _est_monture_simu(monture)
    if enreg:
        enreg.definir_phase("banc2_cinematique")
    if emit:
        emit(25, "Banc 2 : Test bus :GS# & linéarité des paliers de vitesse :Tc#…")

    rtts = []
    for _ in range(15):
        t_m = monture.telemetrie()
        rtts.append(float(t_m.get("rtt_ms", 0.0)))
        time.sleep(0.02)

    duree_palier = 1.0 if (cfg.mode_rapide and est_simu) else 2.5
    paliers_cmd = (0.0, 0.8, -0.8, 2.0, -2.0)
    paliers_res = []
    pas_par_arcsec = (144.0 * 200.0 * 64.0) / 1296000.0
    for cmd_v in paliers_cmd:
        if stop is not None and stop.is_set():
            break
        monture.definir_compensation(cmd_v, 0.0)
        t_d = monture.telemetrie()
        t_s0 = time.monotonic()
        time.sleep(duree_palier)
        t_f = monture.telemetrie()
        dt = max(time.monotonic() - t_s0, 1e-3)
        d_ra_as = (((t_f["ra_deg"] - t_d["ra_deg"] + 180.0) % 360.0) - 180.0) * 3600.0
        d_steps = int(t_f.get("step_ra", 0)) - int(t_d.get("step_ra", 0))
        paliers_res.append({
            "cmd_as_s": round(cmd_v, 3),
            "duree_s": round(dt, 3),
            "delta_ra_as": round(d_ra_as, 3),
            "mesure_as_s": round(d_ra_as / dt, 3),
            "delta_steps": d_steps,
            "steps_attendus": int(round(d_ra_as * pas_par_arcsec)),
        })
    monture.definir_compensation(0.0, 0.0)

    # Test PulseGuide (:Mgw / :Mgn) vérifiant l'incrément des compteurs :GS# (actif même ESP32 sur bureau)
    t_pg0 = monture.telemetrie()
    monture.impulsion_guidage("w", 500)
    time.sleep(0.58)
    monture.impulsion_guidage("n", 500)
    time.sleep(0.58)
    t_pg1 = monture.telemetrie()
    delta_pg_steps_ra = abs(int(t_pg1.get("step_ra", 0)) - int(t_pg0.get("step_ra", 0)))
    delta_pg_steps_dec = abs(int(t_pg1.get("step_dec", 0)) - int(t_pg0.get("step_dec", 0)))

    # Régression linéaire cmd vs mesuré (si la monture simule la dérive :Tc# dans :GS#, sinon mesuré optiquement)
    cmds_x = np.asarray([p["cmd_as_s"] for p in paliers_res], dtype=float)
    mes_y = np.asarray([p["mesure_as_s"] for p in paliers_res], dtype=float)
    r2_lin = None
    pente_lin = None
    biais_lin = None
    if len(cmds_x) >= 3 and np.std(cmds_x) > 1e-6 and np.std(mes_y) > 1e-3:
        pente_lin, biais_v = np.polyfit(cmds_x, mes_y, 1)
        pred_y = pente_lin * cmds_x + biais_v
        ss_tot = max(float(np.sum((mes_y - np.mean(mes_y)) ** 2)), 1e-9)
        r2_lin = round(1.0 - float(np.sum((mes_y - pred_y) ** 2)) / ss_tot, 4)
        pente_lin = round(float(pente_lin), 4)
        biais_lin = round(float(biais_v), 4)

    p_csv = os.path.join(dossier, "monture_rampe_tc.csv")
    with open(p_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cmd_as_s", "duree_s", "delta_ra_as", "mesure_as_s", "delta_steps", "steps_attendus"])
        for p in paliers_res:
            w.writerow([p["cmd_as_s"], p["duree_s"], p["delta_ra_as"], p["mesure_as_s"], p["delta_steps"], p["steps_attendus"]])
    fichiers = [p_csv]

    st = {
        "rtt_moy_ms": round(float(np.mean(rtts)), 2),
        "rtt_p95_ms": round(float(np.percentile(rtts, 95)), 2),
        "linearite_tc_r2": r2_lin,
        "pente_tc": pente_lin,
        "biais_tc": biais_lin,
        "delta_pg_500ms_steps_ra": delta_pg_steps_ra,
        "delta_pg_500ms_steps_dec": delta_pg_steps_dec,
        "delta_steps_ra_max": max((abs(p["delta_steps"]) for p in paliers_res), default=0),
        "paliers": paliers_res,
    }

    if camera is not None and guideur is not None and (stop is None or not stop.is_set()):
        if emit:
            emit(35, "Banc 2 : Calibration W/N et mesure backlash AD/DEC sur cible…")
        cal = guideur.calibrer(monture, lambda: _detecter_xy(camera), duree_impulsion_ms=650, attente_s=0.70)
        st.update({k: round(float(v), 4) for k, v in cal.items()})
        _recentrer_monture(monture, camera, guideur, stop=stop)

        # Aller-retour de jeu mécanique sur AD (w puis e) et DEC (n puis s)
        for axe_nom, d1, d2 in (("ra", "w", "e"), ("dec", "n", "s")):
            p0 = _detecter_xy(camera)
            monture.impulsion_guidage(d1, 500)
            time.sleep(0.58)
            p1 = _detecter_xy(camera)
            monture.impulsion_guidage(d2, 500)
            time.sleep(0.58)
            p2 = _detecter_xy(camera)
            if p0 and p1 and p2:
                ea0 = guideur.erreur_arcsec(p2[0] - p0[0], p2[1] - p0[1])
                ret_err = abs(ea0[0]) if axe_nom == "ra" else abs(ea0[1])
                st[f"backlash_{axe_nom}_arcsec"] = round(float(ret_err), 3)

    fig_png = _dessiner_banc2_cinematique(os.path.join(dossier, "banc2_cinematique_monture_hugo_lefer.png"), paliers_res, st)
    fichiers.append(fig_png)
    return st, fig_png, fichiers


def _dessiner_banc3_decomposition(chemin_png: str, guideur, st: dict) -> str:
    """Visualise la loi apprise sur 1 tour : Fourier harmonique vs Résidu capté par le MLP ReseauPEC."""
    w, h = 1140, 420
    img = np.full((h, w, 3), (13, 16, 22), dtype=np.uint8)
    cv2.putText(img, f"Banc 3 : Loi Apprise ({st.get('modele', 'ReseauPEC')}) - Fourier vs MLP",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (78, 152, 235), 2, cv2.LINE_AA)

    ls = guideur.loi_suivi
    x0, y0, pw, ph = 70, 62, 1030, 290
    cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (46, 58, 76), 1)
    if ls:
        p_vis = float(ls.get("periode_vis_s", 60.0))
        omega = 2.0 * math.pi / max(10.0, p_vis)
        c_ra = ls["coeffs_ra"]
        nn_ra = ReseauPEC.depuis_dict(ls["nn_ra"]) if ls.get("nn_ra") else None
        tg = np.linspace(0.0, p_vis, 220, endpoint=False)
        f_pos = np.full_like(tg, float(c_ra[0]))
        for k in range(max(0, (len(c_ra) - 2) // 2)):
            kw = (k + 1) * omega
            f_pos += float(c_ra[2 + 2 * k]) * np.cos(kw * tg) + float(c_ra[3 + 2 * k]) * np.sin(kw * tg)
        m_pos, _ = nn_ra.predire_avec_vitesse(tg) if nn_ra else (np.zeros_like(tg), np.zeros_like(tg))
        tot = f_pos + m_pos
        lim = max(2.0, float(np.max(np.abs(tot))) * 1.25)

        def to_px(t, y):
            return int(round(x0 + (t / p_vis) * pw)), max(y0, min(y0 + ph, int(round(y0 + ph / 2.0 - (y / lim) * (ph / 2.0)))))

        cv2.line(img, (x0, y0 + ph // 2), (x0 + pw, y0 + ph // 2), (60, 72, 92), 1)
        for courbe, col, ep in ((f_pos, (78, 152, 235), 1), (m_pos, (235, 130, 210), 2), (tot, (95, 225, 130), 2)):
            poly = np.array([to_px(t, y) for t, y in zip(tg, courbe)], dtype=np.int32)
            cv2.polylines(img, [poly], False, col, ep, cv2.LINE_AA)

        cv2.putText(img, f"Fourier (bleue) + MLP non-sinusoidal (magenta) = Loi totale (verte) | R2={st.get('r2', 0):.3f}",
                    (x0 + 12, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 225, 235), 1, cv2.LINE_AA)
        rs = st.get("resync", {})
        if rs:
            cv2.putText(img, f"Re-sync rapide : phase={rs.get('phase_s', 0):.1f}s | confiance={rs.get('confiance', 0):.2f} | res={rs.get('rms_res_arcsec', 0):.2f}\"",
                        (x0 + 12, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (155, 225, 175), 1, cv2.LINE_AA)

    cv2.line(img, (20, h - 34), (w - 20, h - 34), (45, 58, 76), 1)
    cv2.putText(img, "ReseauPEC Fourier + Neural Weight Decomposition & Fast Phase Re-Sync",
                (20, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(img, "Hugo Lefer  -  Graviton (2026)",
                (w - 265, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (78, 152, 235), 1, cv2.LINE_AA)
    cv2.imwrite(chemin_png, img)
    return chemin_png


def protocole_pec_suivi(camera, monture, guideur, focuser=None, gest_filtres=None,
                        cfg: ConfigBanc = None, enreg: EnregistreurSession = None,
                        dossier: str = ".", stop=None, emit=None) -> tuple[dict, dict, list[str]]:
    """Banc 3 : Baseline Sans PEC, Apprentissage ReseauPEC, Validation :Tc#, Re-sync phase & Pose longue A/B."""
    cfg = cfg or ConfigBanc()
    est_simu = _est_monture_simu(monture)
    p_vis = float(cfg.periode_vis_s or (getattr(monture, "_ep_per", 60.0) if est_simu else PERIODE_VIS_EQ5_S))
    if cfg.protocole_article and not est_simu:
        d_pec = float(cfg.duree_pec_s or 2.0 * p_vis)
        d_eval = float(cfg.duree_eval_s or 2.0 * p_vis)
    else:
        d_pec = float(cfg.duree_pec_s or (p_vis * 1.02))
        d_eval = float(cfg.duree_eval_s or (p_vis if cfg.mode_rapide else min(180.0, max(90.0, 0.25 * p_vis))))

    if enreg:
        enreg.definir_phase("banc3_pec_cal")
    if guideur.matrice_inv is None:
        if emit:
            emit(42, "Banc 3 : Calibration caméra <-> monture (W/N)…")
        guideur.calibrer(monture, lambda: _detecter_xy(camera), duree_impulsion_ms=650, attente_s=0.70)

    _recentrer_monture(monture, camera, guideur, stop=stop)
    if enreg:
        enreg.definir_phase("banc3_sans_pec")
    if emit:
        emit(48, f"Banc 3 : Mesure baseline SANS PEC ({d_eval:.0f} s)…")
    monture.definir_compensation(0.0, 0.0)
    pts_sans, st_sans = _mesurer_suivi_fenetre(monture, camera, guideur, d_eval, cfg.intervalle_suivi_s, False, stop=stop)
    if stop is not None and stop.is_set():
        return {}, {}, []

    _recentrer_monture(monture, camera, guideur, stop=stop)
    if enreg:
        enreg.definir_phase("banc3_apprentissage_pec")
    if emit:
        emit(56, f"Banc 3 : Apprentissage ReseauPEC ({d_pec:.0f} s)…")
    pec_json = os.path.join(dossier, "pec_modele.json")
    brutes = []

    def noter(_n, _dx, _dy, e_ra, e_dec):
        brutes.append((time.monotonic(), e_ra, e_dec))

    info_pec = guideur.apprendre_derive(
        monture, lambda: _detecter_xy(camera),
        duree_s=d_pec, intervalle_s=cfg.intervalle_suivi_s, periode_vis_s=p_vis,
        neuronal=True, maintenir_centre=True, sauver_chemin=pec_json, stop=stop, rappel=noter,
        cycles_elec=None if est_simu else CYCLES_ELEC_NEMA17,
    )
    # Mesures brutes de l'apprentissage : permettent de rejouer plus tard d'autres versions de
    # l'algorithme sur les mêmes données réelles, sans retourner sous le ciel.
    csv_brut = os.path.join(dossier, "mesures_apprentissage.csv")
    with open(csv_brut, "w", encoding="utf-8") as f:
        f.write(f"# periode_vis_s={p_vis:.4f} simulation={int(est_simu)}\n")
        f.write("t_s,erreur_ad_arcsec,erreur_dec_arcsec\n")
        if brutes:
            t_premier = brutes[0][0]
            for tb, era, edec in brutes:
                f.write(f"{tb - t_premier:.3f},{era:.4f},{edec:.4f}\n")
    if stop is not None and stop.is_set():
        return {}, {}, []

    _recentrer_monture(monture, camera, guideur, stop=stop)
    if enreg:
        enreg.definir_phase("banc3_avec_pec_tc")
    if emit:
        emit(64, f"Banc 3 : Validation AVEC ReseauPEC :Tc# ({d_eval:.0f} s boucle ouverte)…")
    pts_avec, st_avec = _mesurer_suivi_fenetre(monture, camera, guideur, d_eval, cfg.intervalle_suivi_s, True, stop=stop,
                                               adaptatif=cfg.apprentissage_continu)

    # Re-synchronisation rapide sur loi sauvegardée (démontre la reprise rapide sans réapprendre 1 tour complet)
    if enreg:
        enreg.definir_phase("banc3_resync_phase")
    if emit:
        emit(72, "Banc 3 : Test Re-synchronisation rapide de phase…")
    d_resync = None   # 40 % d'un tour de vis : en dessous, la phase est ambiguë
    resync_info = guideur.resynchroniser_phase(
        monture, lambda: _detecter_xy(camera),
        duree_s=d_resync, intervalle_s=cfg.intervalle_suivi_s, stop=stop,
    )

    csv_tr = _sauver_tracking_csv(os.path.join(dossier, "tracking_comparatif.csv"), pts_sans, pts_avec)
    pec_png = _dessiner_comparatif_pec(os.path.join(dossier, "pec_comparatif_hugo_lefer.png"),
                                       pts_sans, pts_avec, st_sans, st_avec)
    fichiers = [csv_tr, pec_png, csv_brut]
    if os.path.isfile(pec_json):
        fichiers.append(pec_json)

    g_rms = 100.0 * (st_sans["rms_ra_arcsec"] - st_avec["rms_ra_arcsec"]) / max(st_sans["rms_ra_arcsec"], 1e-4)
    g_pic = 100.0 * (st_sans["peak_arcsec"] - st_avec["peak_arcsec"]) / max(st_sans["peak_arcsec"], 1e-4)
    st = {
        "cible": cfg.cible,
        "periode_vis_s": p_vis,
        "sans_pec": st_sans,
        "avec_pec_tc": st_avec,
        "modele": info_pec.get("modele", ""),
        "r2": round(float(info_pec.get("r2", 0.0)), 4),
        "max_excursion_px": round(float(info_pec.get("max_excursion_px", 0.0)), 2),
        "gain_rms_ra_pct": round(g_rms, 1),
        "gain_pic_pct": round(g_pic, 1),
        "resync": {k: round(float(v), 3) if isinstance(v, float) else v for k, v in resync_info.items()},
    }
    decomp_png = _dessiner_banc3_decomposition(os.path.join(dossier, "banc3_pec_et_lois_hugo_lefer.png"), guideur, st)
    fichiers.append(decomp_png)
    figs = {"pec_comparatif": pec_png, "pec_decomposition": decomp_png}

    pl_st = {}
    if cfg.faire_pose_longue and guideur.loi_suivi and (stop is None or not stop.is_set()):
        if enreg:
            enreg.definir_phase("banc3_pose_longue")
        res_tmp = ResultatBenchmark(dossier=dossier)
        bcfg = BenchmarkConfig(
            cible=cfg.cible, mode_rapide=cfg.mode_rapide,
            faire_pose_longue=True, duree_pose_longue_s=cfg.duree_pose_longue_s,
            gain_pose_longue=cfg.gain_pose_longue,
            confirmer_filtres_manuels=cfg.confirmer_filtres_manuels,
        )
        _executer_phase_pose_longue(camera, focuser, monture, guideur, gest_filtres, bcfg, dossier, res_tmp, stop, emit)
        if not res_tmp.annulee:
            pl_st = res_tmp.pose_longue_stats
            st["pose_longue"] = pl_st
            fichiers.extend(res_tmp.fichiers)
            if res_tmp.pose_longue_png:
                figs["pose_longue"] = res_tmp.pose_longue_png

    return st, figs, fichiers


def protocole_generalisation_algo(dossier: str, enreg: EnregistreurSession = None, emit=None) -> tuple[dict, str, list[str]]:
    """Banc 5 : Démontre ReseauPEC (Fourier vs Fourier+MLP) sur 3 régimes (EQ5, point dur ciel profond, axe labo)."""
    if enreg:
        enreg.definir_phase("banc5_generalisation")
    if emit:
        emit(92, "Banc 5 : Validation multi-domaines Fourier vs Fourier+MLP ReseauPEC…")

    p_vis = 60.0
    omega = 2.0 * math.pi / p_vis
    rng = np.random.default_rng(2026)
    t = np.linspace(0.0, p_vis, 180, endpoint=False)
    phase = omega * t

    def f_eq5(ph):
        return 4.2 * np.sin(ph) + 1.4 * np.sin(2.0 * ph + 0.4) + 0.7 * np.cos(3.0 * ph - 0.3)

    def f_point_dur(ph):
        pic = 3.8 * np.exp(-(((ph - 2.3) / 0.28) ** 2)) - 2.1 * np.exp(-(((ph - 4.8) / 0.22) ** 2))
        return 3.0 * np.sin(ph) + 1.1 * np.sin(2.0 * ph) + pic

    def f_dent_scie_labo(ph):
        scie = 2.6 * (((ph / (2.0 * math.pi)) % 1.0) * 2.0 - 1.0)
        return scie + 1.5 * np.tanh(3.5 * np.sin(ph))

    cas_defs = [
        ("eq5_planetaire", "EQ5 Planetaire (harm. 1x/2x/3x)", f_eq5, 0.35),
        ("ciel_profond_point_dur", "Ciel Profond (point dur engrenage)", f_point_dur, 0.30),
        ("axe_mecatronique_labo", "Axe Labo Hors-Astro (dent de scie)", f_dent_scie_labo, 0.25),
    ]

    cols_f = [np.ones_like(t), t]
    for k in range(1, 3):
        cols_f.extend((np.cos(k * phase), np.sin(k * phase)))
    design = np.column_stack(cols_f)

    resultats = []
    courbes_vis = []
    for cle, titre, fn, sig in cas_defs:
        signal_vrai = fn(phase) + 0.28 * t / p_vis
        y_mes = signal_vrai + rng.normal(0.0, sig, size=len(t))
        c, *_ = np.linalg.lstsq(design, y_mes, rcond=None)
        pred_f = design @ c
        res_f = y_mes - pred_f
        nn = ReseauPEC(omega=omega, caches=18, graine=4, n_harm=5)
        # Comparaison sur un seul tour, jugée sur ce même tour : pas de validation mise de côté ici.
        nn.entrainer(t, res_f, epochs=260, lr=0.04, part_validation=0.0)
        pred_nn, _ = nn.predire_avec_vitesse(t)
        pred_tot = pred_f + pred_nn

        rmse_f = float(np.sqrt(np.mean((pred_f - signal_vrai) ** 2)))
        rmse_tot = float(np.sqrt(np.mean((pred_tot - signal_vrai) ** 2)))
        gain = 100.0 * (rmse_f - rmse_tot) / max(rmse_f, 1e-6)
        r2_f = 1.0 - float(np.sum((pred_f - signal_vrai) ** 2) / max(np.sum((signal_vrai - np.mean(signal_vrai)) ** 2), 1e-9))
        r2_tot = 1.0 - float(np.sum((pred_tot - signal_vrai) ** 2) / max(np.sum((signal_vrai - np.mean(signal_vrai)) ** 2), 1e-9))
        resultats.append({
            "regime": cle, "titre": titre,
            "rmse_fourier_seul": round(rmse_f, 3),
            "rmse_fourier_mlp": round(rmse_tot, 3),
            "gain_mlp_pct": round(gain, 1),
            "r2_fourier": round(r2_f, 4),
            "r2_fourier_mlp": round(r2_tot, 4),
        })
        courbes_vis.append((titre, signal_vrai, pred_f, pred_tot, resultats[-1]))

    # Figure 3 panneaux côte-à-côte
    w, h = 1180, 390
    board = np.full((h, w, 3), (13, 16, 22), dtype=np.uint8)
    cv2.putText(board, "Banc 5 : Generalisation ReseauPEC (Fourier seul vs Fourier + MLP sur 3 regimes)",
                (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (78, 152, 235), 2, cv2.LINE_AA)
    pw, ph, pad, top_y = 368, 250, 18, 72
    for idx, (titre, vrai, pf, ptot, met) in enumerate(courbes_vis):
        x0 = pad + idx * (pw + pad)
        cv2.putText(board, titre, (x0 + 4, top_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 228, 238), 1, cv2.LINE_AA)
        cv2.rectangle(board, (x0, top_y), (x0 + pw, top_y + ph), (46, 58, 76), 1)
        lim = max(float(np.max(np.abs(vrai))) * 1.2, 2.0)
        def mp(ti, yi):
            return int(round(x0 + (ti / p_vis) * pw)), max(top_y, min(top_y + ph, int(round(top_y + ph / 2.0 - (yi / lim) * (ph / 2.0)))))
        for c, col, ep in ((vrai, (120, 130, 145), 1), (pf, (78, 152, 235), 1), (ptot, (95, 225, 130), 2)):
            poly = np.array([mp(tt, yy) for tt, yy in zip(t, c)], dtype=np.int32)
            cv2.polylines(board, [poly], False, col, ep, cv2.LINE_AA)
        cv2.putText(board, f"RMSE: {met['rmse_fourier_seul']:.2f} -> {met['rmse_fourier_mlp']:.2f} (-{met['gain_mlp_pct']:.0f}%)",
                    (x0 + 8, top_y + ph - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 235, 135), 1, cv2.LINE_AA)

    cv2.line(board, (16, h - 34), (w - 16, h - 34), (45, 58, 76), 1)
    cv2.putText(board, "Grey=True | Orange/Blue=Fourier k=1..2 | Green=Fourier+MLP Hybrid Law",
                (16, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(board, "Hugo Lefer  -  Graviton (2026)",
                (w - 265, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (78, 152, 235), 1, cv2.LINE_AA)
    fig_png = os.path.join(dossier, "banc5_generalisation_reseau_hugo_lefer.png")
    cv2.imwrite(fig_png, board)
    return {"regimes": resultats}, fig_png, [fig_png]


def generer_rapport_redaction(dossier: str, res: ResultatBanc, cfg: ConfigBanc, est_simu: bool, latences: dict) -> tuple[str, str]:
    """Rédige RAPPORT_REDACTION.md et tableaux_article.tex en distinguant explicitement SIMULATION et MATÉRIEL RÉEL."""
    mode_lbl = "SIMULATION SYNTHÉTIQUE (Banc logiciel)" if est_simu else "MATÉRIEL RÉEL (ESP32 + Monture + Caméra ZWO)"
    statut_lbl = "ESSAI SIMULÉ — À REMPLACER PAR MESURES TERRAIN" if est_simu else "MESURES MATÉRIEL RÉEL — PRÊT POUR RÉDACTION"
    tag_tex = "SIMULATION (SYNTHETIQUE)" if est_simu else "MATERIEL REEL (TERRAIN)"
    md = [
        f"# Dossier Expérimental Graviton [{statut_lbl}] ({cfg.cible})",
        "",
        f"> **Origine des données : `{mode_lbl}`**",
        "",
        f"- **Date** : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Mode d'acquisition** : **{mode_lbl}** | Parties exécutées : `{', '.join(res.parties_executees)}`",
        f"- **Télémétrie enregistrée** : `telemetrie_moteurs.csv`, `commandes_moteurs.csv`, `lois_automatiques.json`",
        f"- **Latences bus mesurées** : Monture `:GS#` `moy = {latences.get('monture_gs', {}).get('moy_ms', 0):.2f} ms` (`p95 = {latences.get('monture_gs', {}).get('p95_ms', 0):.2f} ms`) · "
        f"Focuser `:GP#` `moy = {latences.get('focuser_gp', {}).get('moy_ms', 0):.2f} ms`",
        "",
    ]
    tex = [
        f"% Tableaux experimentaux auto-generes par Graviton Lab (Hugo Lefer, 2026) — MODE : {tag_tex}",
        f"% ATTENTION : Donnees issues de {tag_tex}",
        "",
    ]

    fs = res.focuser_stats
    if fs:
        md += [
            "## Banc 1 — Focuser Motorisé & Répétabilité Autofocus",
            f"- Vitesse mesurée sur rampe `:GP#` : **`{fs.get('vitesse_mesuree_pas_s', 0):.1f}` pas/s** · Écart aller/retour : **`{fs.get('ecart_aller_retour_pas', 0)}` pas**",
            f"- Passes AF (`{len(fs.get('passes_pas', []))}`) : `{fs.get('passes_pas', [])}` → étendue **`{fs.get('ecart_pas', 0)}` pas** (`σ = {fs.get('ecart_type_pas', 0):.2f}` pas)",
            "",
        ]
    cm = res.cinematique_stats
    if cm:
        r2_cm = f"`R² = {cm['linearite_tc_r2']:.4f}` (pente `{cm.get('pente_tc', 1.0):.4f}`)" if cm.get("linearite_tc_r2") is not None else "vérifiée via `:Mg#` (`delta_steps`)"
        md += [
            "## Banc 2 — Cinématique Monture EQ5 (`:GS#` + `:Tc#`)",
            f"- Linéarité vitesse `:Tc#` : {r2_cm} · Pas PulseGuide `500 ms` : AD `{cm.get('delta_pg_500ms_steps_ra', 0)}`, DEC `{cm.get('delta_pg_500ms_steps_dec', 0)}`",
            f"- Calibration W/N : `{cm.get('arcsec_par_px', '—')} \"/px`, angle caméra `{cm.get('angle_deg', '—')}°` · Backlash AD/DEC : `{cm.get('backlash_ra_arcsec', '—')}\" / {cm.get('backlash_dec_arcsec', '—')}\"`",
            "",
        ]
    sv = res.suivi_stats
    if sv and sv.get("avec_pec_tc"):
        s0, s1 = sv["sans_pec"], sv["avec_pec_tc"]
        rs = sv.get("resync", {})
        md += [
            "## Banc 3 — Loi Prédictive `ReseauPEC` & Suivi `:Tc#`",
            f"- Modèle : **`{sv.get('modele', '')}`** (`R² = {sv.get('r2', 0):.4f}`, excursion max `{sv.get('max_excursion_px', 0):.1f} px`)",
            f"- RMS AD : **`{s0['rms_ra_arcsec']:.2f}\"`** (sans PEC) → **`{s1['rms_ra_arcsec']:.2f}\"`** (`:Tc#` actif, gain **`{sv['gain_rms_ra_pct']:.1f} %`**) · Pic : `{s0['peak_arcsec']:.2f}\"` → `{s1['peak_arcsec']:.2f}\"` (`-{sv['gain_pic_pct']:.1f} %`)",
            f"- Re-synchronisation rapide de phase : phase retrouvée à `{rs.get('phase_s', 0):.1f} s` (confiance `{rs.get('confiance', 0):.2f}`, résidu `{rs.get('rms_res_arcsec', 0):.2f}\"`)",
        ]
        pl = res.pose_longue_stats or sv.get("pose_longue", {})
        if pl:
            md.append(f"- Pose longue unique (`{pl.get('duree_s', 0):.0f} s`, `{pl.get('filtre', 'CH4')}`) : "
                      f"allongement **`{pl.get('allongement_sans_pec', 1):.2f}x`** → **`{pl.get('allongement_avec_pec', 1):.2f}x`**, "
                      f"netteté `{pl.get('nettete_sans_pec', 0):.2f}` → `{pl.get('nettete_avec_pec', 0):.2f}`")
        md.append("")
        tex += [
            "% Tableau Suivi EQ5 (:Tc#=0 vs ReseauPEC :Tc#)",
            f"% Sans PEC: RMS_RA={s0['rms_ra_arcsec']:.2f}, RMS_DEC={s0['rms_dec_arcsec']:.2f}, Peak={s0['peak_arcsec']:.2f}",
            f"% Avec Tc:  RMS_RA={s1['rms_ra_arcsec']:.2f}, RMS_DEC={s1['rms_dec_arcsec']:.2f}, Peak={s1['peak_arcsec']:.2f}, Gain={sv['gain_rms_ra_pct']:.1f}%",
        ]
    mb = res.multibandes_stats
    if mb:
        tm = mb.get("graviton_tomo3d_m42", {})
        md += [
            "## Banc 4 — Imagerie Multi-Bandes (`Graviton-SR` & `Graviton-Tomo3D`)",
            f"- Images capturées par bande : `{mb.get('nb_images_par_bande', {})}`",
            f"- Netteté `CH4` : `{mb.get('nettete_ch4_brute', 0):.2f}` → **`{mb.get('nettete_ch4_sr', 0):.2f}`** (`Graviton-SR`)",
            f"- `Graviton-Tomo3D` : `k_IR = {tm.get('k_ir')}`, `k_CH4 = {tm.get('k_ch4')}`, altitude `p95 = {tm.get('altitude_p95')}`, ombrage moyen `{tm.get('ombrage_moyen')}`",
            "",
        ]
    gn = res.generalisation_stats
    if gn and gn.get("regimes"):
        md += ["## Banc 5 — Généralisation Algorithme (`Fourier` vs `Fourier + MLP ReseauPEC`)", "",
               "| Régime testé | RMSE Fourier seul | RMSE Fourier+MLP | Gain MLP | R² hybride |",
               "|---|---:|---:|---:|---:|"]
        tex += [r"\begin{tabular}{lrrrr}", r"\hline Regime & Fourier RMSE & Hybrid MLP RMSE & Gain (\%) & $R^2$ \\ \hline"]
        for r in gn["regimes"]:
            md.append(f"| {r['titre']} | {r['rmse_fourier_seul']:.3f} | **{r['rmse_fourier_mlp']:.3f}** | **{r['gain_mlp_pct']:.1f} %** | {r['r2_fourier_mlp']:.4f} |")
            tex.append(f"{r['titre']} & {r['rmse_fourier_seul']:.3f} & {r['rmse_fourier_mlp']:.3f} & {r['gain_mlp_pct']:.1f} & {r['r2_fourier_mlp']:.4f} \\\\")
        tex += [r"\hline", r"\end{tabular}", ""]

    p_md = os.path.join(dossier, "RAPPORT_REDACTION.md")
    with open(p_md, "w", encoding="utf-8") as fm:
        fm.write("\n".join(md))
    p_tex = os.path.join(dossier, "tableaux_article.tex")
    with open(p_tex, "w", encoding="utf-8") as ft:
        ft.write("\n".join(tex))
    return p_md, p_tex


def executer_banc_essais(parties: list[str], camera=None, focuser=None, monture=None, guideur=None,
                         gest_filtres=None, cfg: ConfigBanc = None, rappel=None,
                         stop: threading.Event = None, enreg_externe: EnregistreurSession = None) -> ResultatBanc:
    """Exécute au choix 1 à 5 bancs avec boîte noire moteurs (:GS#/:Tc#/:GP#) et export rédaction."""
    cfg = cfg or ConfigBanc()
    stop = stop or threading.Event()
    horo = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dossier = os.path.join(cfg.dossier_sortie, f"labo_{horo}")
    os.makedirs(dossier, exist_ok=True)
    res = ResultatBanc(dossier=dossier)

    enreg = enreg_externe or EnregistreurSession(dossier)
    mnt_p = enreg.envelopper_monture(monture)
    foc_p = enreg.envelopper_focuser(focuser)
    enreg.demarrer_echantillonnage(monture=monture, focuser=focuser, freq_hz=5.0)

    def emit(pct: int, msg: str):
        if rappel:
            rappel(pct, msg)

    try:
        if "focuser" in parties and foc_p is not None:
            res.parties_executees.append("focuser")
            st, png, fl = protocole_focuser(foc_p, camera=camera, monture=mnt_p, guideur=guideur, cfg=cfg, enreg=enreg, dossier=dossier, stop=stop, emit=emit)
            res.focuser_stats = st
            res.figures_png["focuser"] = png
            res.fichiers.extend(fl)
            if stop.is_set():
                res.annulee = True
                return res

        if "cinematique" in parties and mnt_p is not None:
            res.parties_executees.append("cinematique")
            st, png, fl = protocole_cinematique_monture(mnt_p, camera=camera, guideur=guideur, cfg=cfg, enreg=enreg, dossier=dossier, stop=stop, emit=emit)
            res.cinematique_stats = st
            res.figures_png["cinematique"] = png
            res.fichiers.extend(fl)
            if stop.is_set():
                res.annulee = True
                return res

        if "pec" in parties and mnt_p is not None and camera is not None and guideur is not None:
            res.parties_executees.append("pec")
            st, figs, fl = protocole_pec_suivi(camera, mnt_p, guideur, focuser=foc_p, gest_filtres=gest_filtres, cfg=cfg, enreg=enreg, dossier=dossier, stop=stop, emit=emit)
            res.suivi_stats = st
            res.pose_longue_stats = st.get("pose_longue", {})
            res.figures_png.update(figs)
            res.fichiers.extend(fl)
            if stop.is_set():
                res.annulee = True
                return res

        if "multibandes" in parties and camera is not None:
            res.parties_executees.append("multibandes")
            enreg.definir_phase("banc4_multibandes")
            res_tmp = ResultatBenchmark(dossier=dossier)
            bcfg = BenchmarkConfig(
                cible=cfg.cible, mode_rapide=cfg.mode_rapide,
                nb_frames_ser=cfg.nb_frames_ser,
                nb_frames_ir=cfg.nb_frames_ir,
                nb_poses_ch4=cfg.nb_poses_ch4,
                refocus_par_filtre=cfg.refocus_par_filtre,
                confirmer_filtres_manuels=cfg.confirmer_filtres_manuels,
            )
            _executer_phase_multibandes(camera, foc_p, mnt_p, guideur, gest_filtres, bcfg, cfg.reglage_af, dossier, res_tmp, stop, emit)
            res.multibandes_stats = res_tmp.multibandes_stats
            res.fichiers.extend(res_tmp.fichiers)
            if res_tmp.planche_png:
                res.figures_png["multibandes"] = res_tmp.planche_png
            if res_tmp.annulee or stop.is_set():
                res.annulee = True
                return res

        if "generalisation" in parties and not stop.is_set():
            res.parties_executees.append("generalisation")
            st, png, fl = protocole_generalisation_algo(dossier=dossier, enreg=enreg, emit=emit)
            res.generalisation_stats = st
            res.figures_png["generalisation"] = png
            res.fichiers.extend(fl)

        enreg.definir_phase("export_final")
        p_json, p_courbe = enreg.sauver_lois_automatiques(
            guideur=guideur,
            focuser_stats=res.focuser_stats,
            cinematique_stats=res.cinematique_stats,
            suivi_stats=res.suivi_stats,
            multibandes_stats=res.multibandes_stats,
            generalisation_stats=res.generalisation_stats,
        )
        res.lois_json = p_json
        res.pec_courbe_csv = p_courbe or ""
        res.fichiers.extend([p_json, enreg.chemin_tel, enreg.chemin_cmd])
        if p_courbe:
            res.fichiers.append(p_courbe)

        est_simu = _est_monture_simu(monture) or isinstance(camera, CameraSimulee)
        p_md, p_tex = generer_rapport_redaction(dossier, res, cfg, est_simu, enreg.resume_latences())
        res.rapport_redaction_md = p_md
        res.tableaux_tex = p_tex
        res.fichiers.extend([p_md, p_tex])
        res.fichiers.append(ecrire_manifeste(
            dossier, res.parties_executees, cfg, materiel_reel(monture, focuser, camera), res.fichiers,
            {"suivi": {k: v for k, v in res.suivi_stats.items() if k in ("modele", "r2", "periode_vis_s")}},
        ))
        emit(100, f"Banc terminé ({len(res.parties_executees)} partie(s)) → {dossier}")
        return res
    finally:
        if enreg_externe is None:
            enreg.fermer()
