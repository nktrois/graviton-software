"""Banc de simulation causal pour l'erreur périodique EQ5 et le suivi prédictif (Article 2).

Aligne la mécanique exacte de `firmware/monture/config.h` :
- Roue de 144 dents -> période fondamentale de la vis sans fin : `86164.0905 / 144 = 598.3617 s`,
- Commande continue `:Tc±RA,±DEC#` bornée en dur à `±20"/s`.

Évalue de manière strictement causale (apprentissage sur les `n_cycles_train >= 2` premiers tours
de vis, évaluation hors-échantillon sur les tours suivants) trois régimes :
1. `brut` : suivi sidéral boucle ouverte (zéro correction),
2. `reactif_pi` : guidage réactif PI avec latence d'exposition / lecture caméra,
3. `predictif_tc` : prédiction harmonique Ridge de la dérivée `de/dt` (commande `:Tc#` bornée `±20"/s`)
   + faible résidu PI réactif.

Toute exécution synthétique est explicitement balisée `origine="simulation"`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np


JOUR_SIDERAL_S = 86164.0905
DENTS_ROUE_EQ5 = 144
PERIODE_VIS_EQ5_S = JOUR_SIDERAL_S / DENTS_ROUE_EQ5  # 598.36173958 s (~10 min)
LIMITE_RATE_TC_ARCSEC_S = 20.0


@dataclass
class ParametresEQ5Sim:
    """Paramètres synthétiques d'erreur périodique EQ5 (valeurs de simulation, pas des mesures)."""
    amplitude_h1_arcsec: float = 16.0
    phase_h1_rad: float = 0.4
    amplitude_h2_arcsec: float = 5.5
    phase_h2_rad: float = -1.1
    amplitude_h3_arcsec: float = 2.8
    phase_h3_rad: float = 0.9
    amplitude_h4_arcsec: float = 1.2
    phase_h4_rad: float = -0.3
    derive_polaire_arcsec_s: float = 0.008  # dérive lente mise en station (~4.8"/tour)
    seeing_sigma_arcsec: float = 0.55       # bruit de centroïde lié au seeing
    rafale_t_s: float = -1.0                # < 0 = désactivée
    rafale_amp_arcsec: float = 0.0
    rafale_largeur_s: float = 6.0


@dataclass
class MetriquesRegime:
    nom: str
    rms_arcsec: float
    p2p_arcsec: float
    max_abs_arcsec: float
    taux_saturation_tc: float


@dataclass
class RapportBancPE:
    origine: str  # "simulation" ou "observation"
    periode_vis_s: float
    cadence_s: float
    n_cycles_train: int
    n_cycles_test: int
    brut: MetriquesRegime
    reactif_pi: MetriquesRegime
    predictif_tc: MetriquesRegime
    gain_rms_predictif_vs_brut_pct: float
    gain_rms_predictif_vs_reactif_pct: float

    def en_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def generer_erreur_periodique_eq5(
    t_s: np.ndarray,
    params: ParametresEQ5Sim,
    *,
    graine: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retourne `(erreur_vraie_arcsec, erreur_mesuree_arcsec, vitesse_vraie_arcsec_s)` sur `t_s`."""
    t = np.asarray(t_s, dtype=np.float64)
    omega = 2.0 * math.pi / PERIODE_VIS_EQ5_S

    harmoniques = (
        (1, params.amplitude_h1_arcsec, params.phase_h1_rad),
        (2, params.amplitude_h2_arcsec, params.phase_h2_rad),
        (3, params.amplitude_h3_arcsec, params.phase_h3_rad),
        (4, params.amplitude_h4_arcsec, params.phase_h4_rad),
    )
    err = np.zeros_like(t)
    vit = np.zeros_like(t)
    for k, amp, phi in harmoniques:
        arg = k * omega * t + phi
        err += amp * np.sin(arg)
        vit += amp * (k * omega) * np.cos(arg)

    # Dérive linéaire de mise en station
    err += float(params.derive_polaire_arcsec_s) * (t - t[0])
    vit += float(params.derive_polaire_arcsec_s)

    # Rafale de vent optionnelle (gaussienne)
    if params.rafale_t_s >= 0.0 and params.rafale_amp_arcsec != 0.0:
        w = max(1e-3, float(params.rafale_largeur_s))
        dt = t - float(params.rafale_t_s)
        g = float(params.rafale_amp_arcsec) * np.exp(-0.5 * (dt / w) ** 2)
        err += g
        vit += g * (-dt / (w * w))

    rng = np.random.default_rng(int(graine))
    bruit = rng.normal(0.0, float(params.seeing_sigma_arcsec), size=t.shape) if params.seeing_sigma_arcsec > 0 else 0.0
    return err, err + bruit, vit


class PredicteurPEHarmonique:
    """Modèle harmonique Fourier + dérive linéaire régularisé (Ridge) sur la période EQ5 `598,36 s`."""

    def __init__(
        self,
        *,
        periode_s: float = PERIODE_VIS_EQ5_S,
        harmoniques: Sequence[int] = (1, 2, 3, 4),
        ridge: float = 1e-3,
    ):
        self.periode_s = float(periode_s)
        self.harmoniques = tuple(int(h) for h in harmoniques)
        self.ridge = float(ridge)
        self._coeffs: np.ndarray | None = None
        self._t0: float = 0.0

    def _matrice_design(self, t_s: np.ndarray) -> np.ndarray:
        t = np.asarray(t_s, dtype=np.float64)
        omega = 2.0 * math.pi / self.periode_s
        cols = [np.ones_like(t), (t - self._t0) / self.periode_s]
        for k in self.harmoniques:
            arg = k * omega * t
            cols.append(np.sin(arg))
            cols.append(np.cos(arg))
        return np.column_stack(cols)

    def entrainer(self, t_s: np.ndarray, erreur_mesuree_arcsec: np.ndarray) -> None:
        t = np.asarray(t_s, dtype=np.float64)
        y = np.asarray(erreur_mesuree_arcsec, dtype=np.float64)
        if t.size < 20:
            raise ValueError("Trop peu d'échantillons pour ajuster le prédicteur harmonique")
        self._t0 = float(t[0])
        X = self._matrice_design(t)
        reg = self.ridge * np.eye(X.shape[1])
        reg[0, 0] = 0.0  # pas de pénalité sur l'offset constant
        self._coeffs = np.linalg.solve(X.T @ X + reg, X.T @ y)

    def predire_erreur(self, t_s: np.ndarray) -> np.ndarray:
        if self._coeffs is None:
            raise RuntimeError("Le prédicteur doit être entraîné avant prédiction")
        return self._matrice_design(t_s) @ self._coeffs

    def predire_vitesse_arcsec_s(self, t_s: np.ndarray) -> np.ndarray:
        """Dérivée analytique `de/dt` en `"/s` (pour commande prédictive `:Tc#`)."""
        if self._coeffs is None:
            raise RuntimeError("Le prédicteur doit être entraîné avant prédiction")
        t = np.asarray(t_s, dtype=np.float64)
        omega = 2.0 * math.pi / self.periode_s
        # coeffs = [c0, c_drift, a1, b1, a2, b2, ...]
        vit = np.full_like(t, self._coeffs[1] / self.periode_s, dtype=np.float64)
        idx = 2
        for k in self.harmoniques:
            a_k = self._coeffs[idx]
            b_k = self._coeffs[idx + 1]
            idx += 2
            arg = k * omega * t
            vit += (k * omega) * (a_k * np.cos(arg) - b_k * np.sin(arg))
        return vit


def _calculer_metriques(nom: str, residu_arcsec: np.ndarray, taux_sat: float) -> MetriquesRegime:
    r = np.asarray(residu_arcsec, dtype=np.float64)
    r_centre = r - float(np.mean(r))
    return MetriquesRegime(
        nom=nom,
        rms_arcsec=float(np.sqrt(np.mean(r_centre ** 2))),
        p2p_arcsec=float(np.max(r_centre) - np.min(r_centre)),
        max_abs_arcsec=float(np.max(np.abs(r_centre))),
        taux_saturation_tc=float(taux_sat),
    )


def _simuler_boucle_suivi(
    t_s: np.ndarray,
    err_vraie: np.ndarray,
    bruit_mesure: np.ndarray,
    vitesse_ff_arcsec_s: np.ndarray,
    *,
    kp: float,
    ki: float,
    limite_tc: float = LIMITE_RATE_TC_ARCSEC_S,
) -> tuple[np.ndarray, float]:
    """Simule le suivi en boucle fermée avec retard d'une pose caméra (`t[i-1]` -> correction sur `[t[i-1], t[i]]`)."""
    n = t_s.size
    residu = np.zeros(n, dtype=np.float64)
    correction_cumulee = 0.0
    integrale = 0.0
    nb_sat = 0

    # À l'instant 0, on cale la référence sur la position initiale
    ref0 = err_vraie[0]
    residu[0] = 0.0
    for i in range(1, n):
        dt = float(t_s[i] - t_s[i - 1])
        # Mesure disponible à la fin de la pose précédente (retard 1 trame)
        mesure_prec = residu[i - 1] + float(bruit_mesure[i - 1])
        integrale += mesure_prec * dt
        v_react = -(kp * mesure_prec + ki * integrale) / max(dt, 1e-3)
        v_tot = float(vitesse_ff_arcsec_s[i - 1]) + v_react
        if abs(v_tot) > limite_tc:
            nb_sat += 1
            v_tot = math.copysign(limite_tc, v_tot)
        correction_cumulee += v_tot * dt
        residu[i] = (err_vraie[i] - ref0) + correction_cumulee

    taux_sat = nb_sat / max(1, n - 1)
    return residu, taux_sat


def executer_banc_comparatif(
    params: ParametresEQ5Sim | None = None,
    *,
    cadence_s: float = 3.0,
    n_cycles_train: int = 2,
    n_cycles_test: int = 2,
    harmoniques: Sequence[int] = (1, 2, 3, 4),
    graine: int = 42,
    origine: str = "simulation",
) -> RapportBancPE:
    """Exécute le banc causal `brut` vs `reactif_pi` vs `predictif_tc` hors-échantillon."""
    if n_cycles_train < 2:
        raise ValueError("Au moins 2 tours de vis sans fin sont requis en apprentissage")
    if n_cycles_test < 1:
        raise ValueError("Au moins 1 tour de vis sans fin est requis en évaluation")
    if origine not in ("simulation", "observation"):
        raise ValueError(f"Origine invalide : {origine!r}")

    p = params if params is not None else ParametresEQ5Sim()
    duree_tot = (n_cycles_train + n_cycles_test) * PERIODE_VIS_EQ5_S
    t_all = np.arange(0.0, duree_tot, float(cadence_s), dtype=np.float64)
    err_vraie, err_mes, _ = generer_erreur_periodique_eq5(t_all, p, graine=graine)
    bruit = err_mes - err_vraie

    t_split = n_cycles_train * PERIODE_VIS_EQ5_S
    masque_train = t_all < t_split
    masque_test = t_all >= t_split

    # Entraînement strictement causal sur les tours passés uniquement
    pred = PredicteurPEHarmonique(harmoniques=harmoniques)
    pred.entrainer(t_all[masque_train], err_mes[masque_train])

    t_test = t_all[masque_test]
    err_test = err_vraie[masque_test]
    bruit_test = bruit[masque_test]

    # 1. Brut (boucle ouverte)
    m_brut = _calculer_metriques("brut", err_test - err_test[0], 0.0)

    # 2. Réactif PI classique (retard d'une pose `cadence_s`)
    zeros = np.zeros_like(t_test)
    res_react, sat_react = _simuler_boucle_suivi(t_test, err_test, bruit_test, zeros, kp=0.55, ki=0.02)
    m_react = _calculer_metriques("reactif_pi", res_react, sat_react)

    # 3. Prédictif `:Tc#` (-de_hat/dt anticipé au milieu de l'intervalle) + faible PI résiduel
    v_ff = -pred.predire_vitesse_arcsec_s(t_test + 0.5 * float(cadence_s))
    res_pred, sat_pred = _simuler_boucle_suivi(t_test, err_test, bruit_test, v_ff, kp=0.35, ki=0.01)
    m_pred = _calculer_metriques("predictif_tc", res_pred, sat_pred)

    gain_brut = 100.0 * (1.0 - m_pred.rms_arcsec / max(1e-9, m_brut.rms_arcsec))
    gain_react = 100.0 * (1.0 - m_pred.rms_arcsec / max(1e-9, m_react.rms_arcsec))

    return RapportBancPE(
        origine=origine,
        periode_vis_s=PERIODE_VIS_EQ5_S,
        cadence_s=float(cadence_s),
        n_cycles_train=int(n_cycles_train),
        n_cycles_test=int(n_cycles_test),
        brut=m_brut,
        reactif_pi=m_react,
        predictif_tc=m_pred,
        gain_rms_predictif_vs_brut_pct=gain_brut,
        gain_rms_predictif_vs_reactif_pct=gain_react,
    )


def estimer_periode_vis_autocorrelation(
    t_s: np.ndarray,
    signal: np.ndarray,
    *,
    periode_nominale_s: float = PERIODE_VIS_EQ5_S,
    fenetre_pct: float = 0.10,
) -> float:
    """Estime la période de vis sans fin par autocorrélation (interpolation parabolique sous-échantillon)."""
    t = np.asarray(t_s, dtype=np.float64)
    y = np.asarray(signal, dtype=np.float64)
    if t.size < 40 or (t[-1] - t[0]) < 1.3 * periode_nominale_s:
        raise ValueError("Série trop courte pour estimer la période de vis par autocorrélation")

    # Ré-échantillonnage uniforme + retrait de la dérive linéaire
    dt = float(np.median(np.diff(t)))
    if dt <= 0.0:
        raise ValueError("Horodatages non strictement croissants")
    t_u = np.arange(t[0], t[-1] + 0.5 * dt, dt, dtype=np.float64)
    y_u = np.interp(t_u, t, y)
    pente, ordon = np.polyfit(t_u - t_u[0], y_u, 1)
    y_det = y_u - (pente * (t_u - t_u[0]) + ordon)

    # Autocorrélation normalisée non biaisée
    n = y_det.size
    ac_full = np.correlate(y_det, y_det, mode="full")[n - 1 :]
    ac = ac_full / np.arange(n, 0, -1, dtype=np.float64)

    lag_min = max(1, int(math.floor(periode_nominale_s * (1.0 - fenetre_pct) / dt)))
    lag_max = min(n - 2, int(math.ceil(periode_nominale_s * (1.0 + fenetre_pct) / dt)))
    if lag_max <= lag_min:
        raise ValueError("Fenêtre d'autocorrélation vide")

    idx_rel = int(np.argmax(ac[lag_min : lag_max + 1]))
    k = lag_min + idx_rel
    # Affinage parabolique sur 3 points (k-1, k, k+1)
    delta = 0.0
    if 0 < k < n - 1:
        y0, y1, y2 = float(ac[k - 1]), float(ac[k]), float(ac[k + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    return float((k + delta) * dt)


def charger_csv_erreur_ra(chemin_csv: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Charge un CSV à deux colonnes `(t_s, erreur_ra_arcsec)` (ignore `#` et ligne d'en-tête)."""
    ts: list[float] = []
    errs: list[float] = []
    with open(chemin_csv, "r", encoding="utf-8", newline="") as fh:
        lecteur = csv.reader(fh)
        for ligne in lecteur:
            if not ligne:
                continue
            c0 = ligne[0].strip()
            if not c0 or c0.startswith("#"):
                continue
            try:
                t_val = float(c0)
                e_val = float(ligne[1].strip())
            except (ValueError, IndexError):
                continue
            ts.append(t_val)
            errs.append(e_val)
    if len(ts) < 20:
        raise ValueError(f"CSV trop court ({len(ts)} lignes numériques valides) : {chemin_csv}")
    t_arr = np.asarray(ts, dtype=np.float64)
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("Les horodatages t_s du CSV doivent être strictement croissants")
    return t_arr, np.asarray(errs, dtype=np.float64)


def analyser_serie_observee(
    t_s: np.ndarray,
    erreur_ra_arcsec: np.ndarray,
    *,
    n_cycles_train: int = 2,
    periode_vis_s: float = PERIODE_VIS_EQ5_S,
    harmoniques: Sequence[int] = (1, 2, 3, 4),
    origine: str = "observation",
) -> RapportBancPE:
    """Exécute le banc causal `brut` vs `reactif_pi` vs `predictif_tc` sur une série enregistrée réelle."""
    if n_cycles_train < 2:
        raise ValueError("Au moins 2 tours de vis sans fin sont requis en apprentissage")
    if origine not in ("simulation", "observation"):
        raise ValueError(f"Origine invalide : {origine!r}")

    t = np.asarray(t_s, dtype=np.float64)
    y = np.asarray(erreur_ra_arcsec, dtype=np.float64)
    if t.shape != y.shape or t.size < 40:
        raise ValueError("Série temporelle invalide ou trop courte")
    duree = float(t[-1] - t[0])
    if duree < (n_cycles_train + 0.5) * float(periode_vis_s):
        raise ValueError("La série doit couvrir au moins n_cycles_train + 0,5 tour de vis")

    cadence = float(np.median(np.diff(t)))
    t_split = float(t[0]) + n_cycles_train * float(periode_vis_s)
    m_train = t < t_split
    m_test = t >= t_split

    pred = PredicteurPEHarmonique(periode_s=periode_vis_s, harmoniques=harmoniques)
    pred.entrainer(t[m_train], y[m_train])

    t_test = t[m_test]
    y_test = y[m_test]
    zeros = np.zeros_like(t_test)

    m_brut = _calculer_metriques("brut", y_test - y_test[0], 0.0)
    res_react, sat_react = _simuler_boucle_suivi(t_test, y_test, zeros, zeros, kp=0.55, ki=0.02)
    m_react = _calculer_metriques("reactif_pi", res_react, sat_react)

    v_ff = -pred.predire_vitesse_arcsec_s(t_test + 0.5 * cadence)
    res_pred, sat_pred = _simuler_boucle_suivi(t_test, y_test, zeros, v_ff, kp=0.35, ki=0.01)
    m_pred = _calculer_metriques("predictif_tc", res_pred, sat_pred)

    gain_brut = 100.0 * (1.0 - m_pred.rms_arcsec / max(1e-9, m_brut.rms_arcsec))
    gain_react = 100.0 * (1.0 - m_pred.rms_arcsec / max(1e-9, m_react.rms_arcsec))
    n_test_cycles = max(1, int(round((float(t_test[-1] - t_test[0])) / float(periode_vis_s))))

    return RapportBancPE(
        origine=origine,
        periode_vis_s=float(periode_vis_s),
        cadence_s=round(cadence, 3),
        n_cycles_train=int(n_cycles_train),
        n_cycles_test=n_test_cycles,
        brut=m_brut,
        reactif_pi=m_react,
        predictif_tc=m_pred,
        gain_rms_predictif_vs_brut_pct=gain_brut,
        gain_rms_predictif_vs_reactif_pct=gain_react,
    )
