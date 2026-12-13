"""Enregistrement haute fréquence de la télémétrie moteurs (:GS# / Moonlite) et export des lois automatiques."""

from collections import deque
import csv
import datetime
import json
import math
import os
import threading
import time

import numpy as np


def _decomp_fourier(coeffs: list[float], omega: float) -> dict:
    """Extrait biais, pente linéaire et spectre harmonique (amplitude, phase) depuis coeffs_ra/dec."""
    if not coeffs or len(coeffs) < 2:
        return {}
    harmoniques = []
    n_harm = max(0, (len(coeffs) - 2) // 2)
    for k in range(n_harm):
        a = float(coeffs[2 + 2 * k])
        b = float(coeffs[3 + 2 * k])
        amp = math.hypot(a, b)
        phase = math.degrees(math.atan2(b, a))
        harmoniques.append({
            "ordre": k + 1,
            "freq_rad_s": round((k + 1) * omega, 6),
            "cos_arcsec": round(a, 5),
            "sin_arcsec": round(b, 5),
            "amplitude_arcsec": round(amp, 5),
            "phase_deg": round(phase, 2),
        })
    return {
        "biais_c0_arcsec": round(float(coeffs[0]), 5),
        "derive_lineaire_arcsec_s": round(float(coeffs[1]), 6),
        "harmoniques": harmoniques,
    }


def _resume_reseau(nn_dict: dict) -> dict | None:
    if not nn_dict:
        return None
    w1 = np.asarray(nn_dict["w1"], dtype=float)
    w2 = np.asarray(nn_dict["w2"], dtype=float)
    return {
        "n_harmoniques_entree": int(nn_dict.get("n_harm", max(1, w1.shape[0] // 2))),
        "dim_entree": int(w1.shape[0]),
        "neurones_caches": int(w1.shape[1]),
        "dim_sortie": int(w2.shape[1]),
        "nb_membres": len(nn_dict.get("membres") or [1]),
        "nb_parametres": int(w1.size + w2.size + len(nn_dict["b1"][0]) + len(nn_dict["b2"][0])) * len(nn_dict.get("membres") or [1]),
        "validation": nn_dict.get("stats", {}),
        "omega_rad_s": round(float(nn_dict["omega"]), 6),
        "echelle_y_arcsec": round(float(nn_dict["echelle_y"]), 5),
        "norme_l2_w1": round(float(np.linalg.norm(w1)), 5),
        "norme_l2_w2": round(float(np.linalg.norm(w2)), 5),
        "poids": nn_dict,
    }


class ProxyMontureEnregistree:
    """Enveloppe transparente enregistrant chaque commande moteur (GoTo, :Tc#, :Mg#, suivi)."""

    def __init__(self, cible, enregistreur: "EnregistreurSession"):
        self._cible = cible
        self._enreg = enregistreur

    def __getattr__(self, nom):
        return getattr(self._cible, nom)

    def _mesurer(self, cmd: str, a1, a2, fn):
        t0 = time.perf_counter()
        res = fn()
        rtt = (time.perf_counter() - t0) * 1000.0
        self._enreg.noter_commande("monture", cmd, a1, a2, rtt)
        return res

    def definir_compensation(self, ra_arcsec_s: float, dec_arcsec_s: float) -> None:
        return self._mesurer("Tc", f"{ra_arcsec_s:+.4f}", f"{dec_arcsec_s:+.4f}",
                             lambda: self._cible.definir_compensation(ra_arcsec_s, dec_arcsec_s))

    def impulsion_guidage(self, direction: str, duree_ms: int) -> None:
        return self._mesurer(f"Mg{direction.lower()[0]}", int(duree_ms), "",
                             lambda: self._cible.impulsion_guidage(direction, duree_ms))

    def aller_a(self, ra_deg: float, dec_deg: float) -> None:
        return self._mesurer("MS_GoTo", f"{ra_deg:.5f}", f"{dec_deg:.5f}",
                             lambda: self._cible.aller_a(ra_deg, dec_deg))

    def synchroniser(self, ra_deg: float, dec_deg: float) -> None:
        return self._mesurer("CM_Sync", f"{ra_deg:.5f}", f"{dec_deg:.5f}",
                             lambda: self._cible.synchroniser(ra_deg, dec_deg))

    def suivi(self, mode: str) -> None:
        return self._mesurer("ModeSuivi", mode, "", lambda: self._cible.suivi(mode))

    def arreter(self) -> None:
        return self._mesurer("Q_Stop", "", "", lambda: self._cible.arreter())

    def vitesse_manuelle(self, ra_x_sidereal: float, dec_x_sidereal: float) -> None:
        return self._mesurer("VManuelle", f"{ra_x_sidereal:.2f}", f"{dec_x_sidereal:.2f}",
                             lambda: self._cible.vitesse_manuelle(ra_x_sidereal, dec_x_sidereal))


class ProxyFocuserEnregistre:
    """Enveloppe transparente enregistrant chaque déplacement Moonlite (:SN/:FG, :SP, :FQ)."""

    def __init__(self, cible, enregistreur: "EnregistreurSession"):
        self._cible = cible
        self._enreg = enregistreur

    def __getattr__(self, nom):
        return getattr(self._cible, nom)

    def _mesurer(self, cmd: str, a1, a2, fn):
        t0 = time.perf_counter()
        res = fn()
        rtt = (time.perf_counter() - t0) * 1000.0
        self._enreg.noter_commande("focuser", cmd, a1, a2, rtt)
        return res

    def aller_a(self, position: int) -> None:
        return self._mesurer("SN_FG", int(position), "", lambda: self._cible.aller_a(position))

    def definir_position(self, position: int) -> None:
        return self._mesurer("SP_Sync", int(position), "", lambda: self._cible.definir_position(position))

    def arreter(self) -> None:
        return self._mesurer("FQ_Stop", "", "", lambda: self._cible.arreter())


class EnregistreurSession:
    """Boîte noire scientifique enregistrant télémétrie (:GS#/:GP#), commandes et lois apprises."""

    def __init__(self, dossier: str, max_tampon: int = 4000):
        self.dossier = dossier
        os.makedirs(dossier, exist_ok=True)
        self.chemin_tel = os.path.join(dossier, "telemetrie_moteurs.csv")
        self.chemin_cmd = os.path.join(dossier, "commandes_moteurs.csv")
        self._t0 = time.monotonic()
        self.phase = "init"
        self._verrou = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.tampon_tel = deque(maxlen=max_tampon)
        self.tampon_cmd = deque(maxlen=max_tampon)
        self.nb_echantillons = 0
        self.nb_commandes = 0
        self._derniere_tel = {}

        self._f_tel = open(self.chemin_tel, "w", newline="", encoding="utf-8")
        self._w_tel = csv.writer(self._f_tel)
        self._w_tel.writerow([
            "t_rel_s", "phase", "mode_suivi", "ra_deg", "dec_deg",
            "step_ra", "step_dec", "comp_ra_as", "comp_dec_as",
            "foc_pos", "foc_cible", "foc_optique", "foc_mouvement",
            "err_ra_as", "err_dec_as", "rtt_mnt_ms", "rtt_foc_ms",
        ])

        self._f_cmd = open(self.chemin_cmd, "w", newline="", encoding="utf-8")
        self._w_cmd = csv.writer(self._f_cmd)
        self._w_cmd.writerow(["t_rel_s", "horodatage", "phase", "peripherique", "commande", "arg1", "arg2", "rtt_ms"])

    def definir_phase(self, nom: str) -> None:
        self.phase = str(nom)

    def envelopper_monture(self, monture):
        return None if monture is None else ProxyMontureEnregistree(monture, self)

    def envelopper_focuser(self, focuser):
        return None if focuser is None else ProxyFocuserEnregistre(focuser, self)

    def noter_commande(self, periph: str, cmd: str, arg1="", arg2="", rtt_ms: float = 0.0) -> None:
        t_rel = time.monotonic() - self._t0
        ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        ligne = [f"{t_rel:.4f}", ts, self.phase, periph, cmd, arg1, arg2, f"{rtt_ms:.2f}"]
        with self._verrou:
            if not self._f_cmd.closed:
                self._w_cmd.writerow(ligne)
                self._f_cmd.flush()
            self.tampon_cmd.append({
                "t_rel_s": round(t_rel, 4), "horodatage": ts, "phase": self.phase,
                "peripherique": periph, "commande": cmd, "arg1": arg1, "arg2": arg2, "rtt_ms": round(rtt_ms, 2),
            })
            self.nb_commandes += 1

    def enregistrer_mesure(self, tm: dict | None = None, tf: dict | None = None,
                           err_ra_as: float = None, err_dec_as: float = None) -> dict:
        """Enregistre une mesure déjà lue par l'interrogateur sans ré-interroger les ports série."""
        t_rel = time.monotonic() - self._t0
        tm = tm or {}
        tf = tf or {}
        row = {
            "t_rel_s": round(t_rel, 4),
            "phase": self.phase,
            "mode_suivi": tm.get("mode_suivi", ""),
            "ra_deg": tm.get("ra_deg", ""),
            "dec_deg": tm.get("dec_deg", ""),
            "step_ra": tm.get("step_ra", ""),
            "step_dec": tm.get("step_dec", ""),
            "comp_ra_as": tm.get("comp_ra_as", ""),
            "comp_dec_as": tm.get("comp_dec_as", ""),
            "foc_pos": tf.get("pos", ""),
            "foc_cible": tf.get("cible", ""),
            "foc_optique": tf.get("optique", ""),
            "foc_mouvement": int(bool(tf.get("en_mouvement", False))) if tf else "",
            "err_ra_as": "" if err_ra_as is None else round(float(err_ra_as), 4),
            "err_dec_as": "" if err_dec_as is None else round(float(err_dec_as), 4),
            "rtt_mnt_ms": tm.get("rtt_ms", ""),
            "rtt_foc_ms": tf.get("rtt_ms", ""),
        }
        with self._verrou:
            if not self._f_tel.closed:
                self._w_tel.writerow(list(row.values()))
            self.tampon_tel.append(row)
            self.nb_echantillons += 1
            self._derniere_tel = row
        return row

    def echantillonner_une_fois(self, monture=None, focuser=None,
                               err_ra_as: float = None, err_dec_as: float = None) -> dict:
        tm = {}
        tf = {}
        if monture is not None:
            try:
                tm = monture.telemetrie()
            except Exception:
                tm = {}
        if focuser is not None:
            try:
                tf = focuser.telemetrie()
            except Exception:
                tf = {}
        return self.enregistrer_mesure(tm=tm, tf=tf, err_ra_as=err_ra_as, err_dec_as=err_dec_as)

    def derniere_mesure(self) -> dict:
        with self._verrou:
            return dict(self._derniere_tel)

    def demarrer_echantillonnage(self, monture=None, focuser=None, freq_hz: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        periode = max(0.05, 1.0 / max(freq_hz, 0.5))

        def boucle():
            while not self._stop.is_set():
                self.echantillonner_une_fois(monture=monture, focuser=focuser)
                self._stop.wait(periode)

        self._thread = threading.Thread(target=boucle, daemon=True)
        self._thread.start()

    def arreter_echantillonnage(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def resume_latences(self) -> dict:
        with self._verrou:
            mnt_r = [float(r["rtt_mnt_ms"]) for r in self.tampon_tel if r.get("rtt_mnt_ms") not in ("", None)]
            foc_r = [float(r["rtt_foc_ms"]) for r in self.tampon_tel if r.get("rtt_foc_ms") not in ("", None)]
            cmd_r = [float(c["rtt_ms"]) for c in self.tampon_cmd]
        def stats(arr):
            if not arr:
                return {"n": 0, "moy_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
            a = np.asarray(arr, dtype=float)
            return {"n": int(len(a)), "moy_ms": round(float(np.mean(a)), 2),
                    "p95_ms": round(float(np.percentile(a, 95)), 2), "max_ms": round(float(np.max(a)), 2)}
        return {"monture_gs": stats(mnt_r), "focuser_gp": stats(foc_r), "commandes": stats(cmd_r)}

    def sauver_lois_automatiques(self, guideur=None, focuser_stats: dict = None,
                                 cinematique_stats: dict = None, suivi_stats: dict = None,
                                 multibandes_stats: dict = None, generalisation_stats: dict = None) -> tuple[str, str | None]:
        """Exporte toutes les lois mathématiques apprises (Fourier, poids MLP, paraboles AF, calibration)."""
        lois = {
            "auteur": "Hugo Lefer",
            "horodatage": datetime.datetime.now().isoformat(timespec="seconds"),
            "telemetrie_latences": self.resume_latences(),
            "nb_echantillons_moteurs": self.nb_echantillons,
            "nb_commandes_envoyees": self.nb_commandes,
        }
        if focuser_stats:
            lois["focuser"] = focuser_stats
        if cinematique_stats:
            lois["cinematique_monture"] = cinematique_stats
        if guideur is not None and getattr(guideur, "matrice_inv", None) is not None:
            m_inv = np.asarray(guideur.matrice_inv, dtype=float)
            lois["calibration_camera_monture"] = {
                "matrice_inv_ms_par_px": m_inv.round(6).tolist(),
                "echantillonnage_arcsec_px": round(float(guideur.echelle_cal), 5) if getattr(guideur, "echelle_cal", None) else None,
            }

        chemin_courbe = None
        if guideur is not None and guideur.loi_suivi:
            ls = guideur.loi_suivi
            p_vis = float(ls.get("periode_vis_s", 600.0))
            omega = 2.0 * math.pi / max(10.0, p_vis)
            lois["loi_pec_apprise"] = {
                "modele": ls.get("modele", ""),
                "periode_vis_s": p_vis,
                "duree_apprentissage_s": round(float(ls.get("duree_s", 0.0)), 2),
                "nb_points": int(ls.get("nb_points", 0)),
                "r2_ra": round(float(ls.get("r2_ra", 0.0)), 5),
                "r2_dec": round(float(ls.get("r2_dec", 0.0)), 5),
                "axe_ra": _decomp_fourier(ls.get("coeffs_ra", []), omega),
                "axe_dec": _decomp_fourier(ls.get("coeffs_dec", []), omega),
                "reseau_pec_ra": _resume_reseau(ls.get("nn_ra")),
                "reseau_pec_dec": _resume_reseau(ls.get("nn_dec")),
            }
            # Échantillonnage de la loi continue sur 1 tour complet pour tracer dans l'article
            from graviton_planetaire.monture import ReseauPEC
            c_ra = ls["coeffs_ra"]
            nn_ra = ReseauPEC.depuis_dict(ls["nn_ra"]) if ls.get("nn_ra") else None
            t_grid = np.linspace(0.0, p_vis, 240, endpoint=False)
            fourier_pos = np.full_like(t_grid, float(c_ra[0]))
            fourier_vit = np.zeros_like(t_grid)
            for k in range(max(0, (len(c_ra) - 2) // 2)):
                kw = (k + 1) * omega
                a, b = float(c_ra[2 + 2 * k]), float(c_ra[3 + 2 * k])
                fourier_pos += a * np.cos(kw * t_grid) + b * np.sin(kw * t_grid)
                fourier_vit += -a * kw * np.sin(kw * t_grid) + b * kw * np.cos(kw * t_grid)
            if nn_ra is not None:
                nn_pos, nn_vit = nn_ra.predire_avec_vitesse(t_grid)
            else:
                nn_pos, nn_vit = np.zeros_like(t_grid), np.zeros_like(t_grid)
            v_tot = float(c_ra[1]) + fourier_vit + nn_vit

            chemin_courbe = os.path.join(self.dossier, "loi_pec_courbe.csv")
            with open(chemin_courbe, "w", newline="", encoding="utf-8") as fc:
                wc = csv.writer(fc)
                wc.writerow(["t_s", "phase_deg", "fourier_pos_arcsec", "mlp_resid_arcsec",
                             "ep_totale_arcsec", "tc_commande_ra_arcsec_s"])
                for idx_t in range(len(t_grid)):
                    wc.writerow([
                        f"{t_grid[idx_t]:.3f}",
                        f"{360.0 * t_grid[idx_t] / p_vis:.2f}",
                        f"{fourier_pos[idx_t]:.5f}",
                        f"{nn_pos[idx_t]:.5f}",
                        f"{fourier_pos[idx_t] + nn_pos[idx_t]:.5f}",
                        f"{-v_tot[idx_t]:.5f}",
                    ])

        if suivi_stats:
            lois["suivi_stats"] = suivi_stats
        if multibandes_stats:
            lois["multibandes_3d"] = {
                k: v for k, v in multibandes_stats.items() if k not in ("stacks", "hd_rgb", "ch4_sr", "tomo_col")
            }
        if generalisation_stats:
            lois["generalisation_reseau"] = generalisation_stats

        chemin_json = os.path.join(self.dossier, "lois_automatiques.json")
        with open(chemin_json, "w", encoding="utf-8") as fj:
            json.dump(lois, fj, indent=2, ensure_ascii=False)
        return chemin_json, chemin_courbe

    def fermer(self) -> None:
        self.arreter_echantillonnage()
        with self._verrou:
            for f in (self._f_tel, self._f_cmd):
                try:
                    if not f.closed:
                        f.flush()
                        f.close()
                except Exception:
                    pass
