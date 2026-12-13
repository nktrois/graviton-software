"""Analyse spectrale harmonique, étude d'ablation causale et export LaTeX/JSON (Article 2 EQ5).

Complète `banc_pe_eq5.py` pour produire directement les tableaux reproductibles de l'article 2
(`graviton-suivi`) à partir d'un CSV réel (banc laser ou nuit claire) ou d'un banc synthétique :
- Estimation de la période de vis par autocorrélation (`estimer_periode_vis_autocorrelation`),
- Décomposition harmonique (`H1..H4`, `H6`) : amplitude (`"`), phase (`rad`), part de variance (`%`),
  dérive linéaire de mise en station (`"/min`),
- Étude d'ablation strictement causale hors-échantillon : `brut`, `reactif_pi`, `predictif_H1`,
  `predictif_H1_H2`, `predictif_H1_H3`, `predictif_H1_H4`,
- Export structuré JSON, Markdown et tableau LaTeX (`booktabs`), toujours balisé `origine`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from .banc_pe_eq5 import (
    PERIODE_VIS_EQ5_S,
    ParametresEQ5Sim,
    PredicteurPEHarmonique,
    analyser_serie_observee,
    charger_csv_erreur_ra,
    estimer_periode_vis_autocorrelation,
    generer_erreur_periodique_eq5,
)


@dataclass(frozen=True)
class ComposanteHarmonique:
    ordre: int
    periode_s: float
    amplitude_arcsec: float
    phase_rad: float
    part_variance_pct: float


@dataclass(frozen=True)
class SpectreHarmoniqueEQ5:
    origine: str
    periode_vis_s: float
    derive_polaire_arcsec_min: float
    rms_total_detrend_arcsec: float
    rms_residu_arcsec: float
    r2_harmonique: float
    composantes: tuple[ComposanteHarmonique, ...]

    def vers_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LigneAblationPE:
    regime: str
    harmoniques: tuple[int, ...]
    rms_arcsec: float
    p2p_arcsec: float
    max_abs_arcsec: float
    taux_saturation_tc: float
    gain_vs_brut_pct: float


def decomposer_harmoniques_vis(
    t_s: np.ndarray,
    erreur_ra_arcsec: np.ndarray,
    *,
    periode_vis_s: float = PERIODE_VIS_EQ5_S,
    harmoniques: Sequence[int] = (1, 2, 3, 4),
    ridge: float = 1e-6,
    origine: str = "simulation",
) -> SpectreHarmoniqueEQ5:
    """Ajuste les harmoniques de la vis sans fin + dérive linéaire et calcule leur part de variance."""
    if origine not in ("simulation", "observation"):
        raise ValueError(f"Origine invalide : {origine!r}")
    t = np.asarray(t_s, dtype=np.float64)
    y = np.asarray(erreur_ra_arcsec, dtype=np.float64)
    if t.shape != y.shape or t.size < 20:
        raise ValueError("Série temporelle invalide ou trop courte pour la décomposition harmonique")

    pred = PredicteurPEHarmonique(periode_s=periode_vis_s, harmoniques=harmoniques, ridge=ridge)
    pred.entrainer(t, y)
    coeffs = pred._coeffs
    assert coeffs is not None

    derive_s = float(coeffs[1] / float(periode_vis_s))
    y_sans_derive = y - (float(coeffs[0]) + derive_s * (t - float(t[0])))
    var_tot = float(np.var(y_sans_derive))
    y_hat = pred.predire_erreur(t)
    residu = y - y_hat
    rms_res = float(np.sqrt(np.mean(residu ** 2)))
    rms_tot = float(np.sqrt(max(0.0, var_tot)))
    r2 = 1.0 - (float(np.var(residu)) / var_tot) if var_tot > 1e-12 else 0.0

    omega = 2.0 * math.pi / float(periode_vis_s)
    composantes: list[ComposanteHarmonique] = []
    idx = 2
    for k in pred.harmoniques:
        a_k = float(coeffs[idx])      # sin(k*omega*t)
        b_k = float(coeffs[idx + 1])  # cos(k*omega*t)
        idx += 2
        amp = math.hypot(a_k, b_k)
        # a*sin + b*cos = amp * sin(k*omega*t + atan2(b, a))
        phase = math.atan2(b_k, a_k)
        comp_sig = a_k * np.sin(k * omega * t) + b_k * np.cos(k * omega * t)
        part_var = (100.0 * float(np.var(comp_sig)) / var_tot) if var_tot > 1e-12 else 0.0
        composantes.append(
            ComposanteHarmonique(
                ordre=k,
                periode_s=round(float(periode_vis_s) / k, 3),
                amplitude_arcsec=round(amp, 4),
                phase_rad=round(phase, 4),
                part_variance_pct=round(part_var, 2),
            )
        )

    return SpectreHarmoniqueEQ5(
        origine=origine,
        periode_vis_s=round(float(periode_vis_s), 3),
        derive_polaire_arcsec_min=round(derive_s * 60.0, 4),
        rms_total_detrend_arcsec=round(rms_tot, 4),
        rms_residu_arcsec=round(rms_res, 4),
        r2_harmonique=round(r2, 4),
        composantes=tuple(composantes),
    )


def etude_ablation_harmoniques(
    t_s: np.ndarray,
    erreur_ra_arcsec: np.ndarray,
    *,
    n_cycles_train: int = 2,
    periode_vis_s: float = PERIODE_VIS_EQ5_S,
    ordres_max: Sequence[int] = (1, 2, 3, 4),
    origine: str = "simulation",
) -> list[LigneAblationPE]:
    """Compare hors-échantillon `brut`, `reactif_pi` et `predictif_tc` pour 1..K harmoniques."""
    ordres = sorted({int(k) for k in ordres_max if int(k) >= 1})
    if not ordres:
        raise ValueError("ordres_max doit contenir au moins un entier >= 1")

    lignes: list[LigneAblationPE] = []
    ref_brut_rms = 1.0
    for i, k_max in enumerate(ordres):
        harms = tuple(range(1, k_max + 1))
        rep = analyser_serie_observee(
            t_s,
            erreur_ra_arcsec,
            n_cycles_train=n_cycles_train,
            periode_vis_s=periode_vis_s,
            harmoniques=harms,
            origine=origine,
        )
        if i == 0:
            ref_brut_rms = max(1e-9, rep.brut.rms_arcsec)
            lignes.append(
                LigneAblationPE(
                    regime="Suivi sidéral brut",
                    harmoniques=(),
                    rms_arcsec=round(rep.brut.rms_arcsec, 3),
                    p2p_arcsec=round(rep.brut.p2p_arcsec, 3),
                    max_abs_arcsec=round(rep.brut.max_abs_arcsec, 3),
                    taux_saturation_tc=round(rep.brut.taux_saturation_tc, 4),
                    gain_vs_brut_pct=0.0,
                )
            )
            gain_react = 100.0 * (1.0 - rep.reactif_pi.rms_arcsec / ref_brut_rms)
            lignes.append(
                LigneAblationPE(
                    regime="Guidage réactif PI",
                    harmoniques=(),
                    rms_arcsec=round(rep.reactif_pi.rms_arcsec, 3),
                    p2p_arcsec=round(rep.reactif_pi.p2p_arcsec, 3),
                    max_abs_arcsec=round(rep.reactif_pi.max_abs_arcsec, 3),
                    taux_saturation_tc=round(rep.reactif_pi.taux_saturation_tc, 4),
                    gain_vs_brut_pct=round(gain_react, 2),
                )
            )
        gain_pred = 100.0 * (1.0 - rep.predictif_tc.rms_arcsec / ref_brut_rms)
        lignes.append(
            LigneAblationPE(
                regime=f"Prédictif :Tc# (H1..H{k_max})",
                harmoniques=harms,
                rms_arcsec=round(rep.predictif_tc.rms_arcsec, 3),
                p2p_arcsec=round(rep.predictif_tc.p2p_arcsec, 3),
                max_abs_arcsec=round(rep.predictif_tc.max_abs_arcsec, 3),
                taux_saturation_tc=round(rep.predictif_tc.taux_saturation_tc, 4),
                gain_vs_brut_pct=round(gain_pred, 2),
            )
        )
    return lignes


def formater_tableau_latex_article2(
    ablation: Sequence[LigneAblationPE],
    spectre: SpectreHarmoniqueEQ5,
    *,
    periode_estimee_s: float | None = None,
) -> str:
    """Génère un tableau LaTeX (`booktabs`) prêt pour l'article 2, balisé par son origine."""
    etiquette_origine = (
        "Simulation hors-ligne" if spectre.origine == "simulation" else "Observations EQ5 enregistrées"
    )
    info_per = (
        f"période autocorrélation {periode_estimee_s:.2f}~s vs nominale {PERIODE_VIS_EQ5_S:.2f}~s"
        if periode_estimee_s is not None
        else f"période {spectre.periode_vis_s:.2f}~s"
    )
    lignes = [
        f"% Tableau généré automatiquement par rapport_pe_eq5.py (origine={spectre.origine})",
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Étude d'ablation hors-échantillon du suivi prédictif EQ5 ({etiquette_origine}, {info_per}).}}",
        r"\label{tab:ablation_pe_eq5}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Régime de suivi & RMS ($''$) & Crête-à-crête ($''$) & Max $|e|$ ($''$) & Gain RMS vs brut (\%) \\",
        r"\midrule",
    ]
    for row in ablation:
        nom_tex = row.regime.replace("#", r"\#")
        lignes.append(
            f"{nom_tex} & {row.rms_arcsec:.2f} & {row.p2p_arcsec:.2f} & "
            f"{row.max_abs_arcsec:.2f} & {row.gain_vs_brut_pct:.1f} \\\\"
        )
    lignes.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lignes)


def generer_rapport_complet_pe(
    t_s: np.ndarray,
    erreur_ra_arcsec: np.ndarray,
    *,
    n_cycles_train: int = 2,
    origine: str = "simulation",
    dossier_sortie: str | Path | None = None,
) -> dict:
    """Pipeline complet Article 2 : autocorrélation, spectre, ablation causale et exports."""
    periode_est = estimer_periode_vis_autocorrelation(t_s, erreur_ra_arcsec)
    ecart_periode_pct = 100.0 * abs(periode_est - PERIODE_VIS_EQ5_S) / PERIODE_VIS_EQ5_S

    # Décomposition spectrale sur la fenêtre d'apprentissage (strictement causale)
    t_split = float(t_s[0]) + n_cycles_train * periode_est
    m_train = np.asarray(t_s, dtype=np.float64) < t_split
    spectre = decomposer_harmoniques_vis(
        t_s[m_train],
        erreur_ra_arcsec[m_train],
        periode_vis_s=periode_est,
        harmoniques=(1, 2, 3, 4),
        origine=origine,
    )
    ablation = etude_ablation_harmoniques(
        t_s,
        erreur_ra_arcsec,
        n_cycles_train=n_cycles_train,
        periode_vis_s=periode_est,
        ordres_max=(1, 2, 3, 4),
        origine=origine,
    )
    latex = formater_tableau_latex_article2(ablation, spectre, periode_estimee_s=periode_est)

    resultat = {
        "origine": origine,
        "periode_nominale_s": round(PERIODE_VIS_EQ5_S, 4),
        "periode_estimee_s": round(periode_est, 3),
        "ecart_periode_pct": round(ecart_periode_pct, 3),
        "n_cycles_train": int(n_cycles_train),
        "spectre_train": spectre.vers_dict(),
        "ablation_hors_echantillon": [asdict(l) for l in ablation],
        "tableau_latex": latex,
    }

    if dossier_sortie is not None:
        d = Path(dossier_sortie)
        d.mkdir(parents=True, exist_ok=True)
        (d / "rapport_pe_eq5.json").write_text(
            json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (d / "tableau_ablation_pe_eq5.tex").write_text(latex, encoding="utf-8")

    return resultat


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyse harmonique et ablation causale de l'erreur périodique EQ5 (Article 2)."
    )
    parser.add_argument("--csv", type=str, default=None, help="Fichier CSV (t_s, erreur_ra_arcsec)")
    parser.add_argument(
        "--origine",
        choices=("simulation", "observation"),
        default="simulation",
        help="Balise d'origine des données (défaut : simulation)",
    )
    parser.add_argument("--cycles-train", type=int, default=2, help="Tours de vis d'apprentissage (>= 2)")
    parser.add_argument("--sortie", type=str, default=None, help="Dossier d'export JSON + LaTeX")
    args = parser.parse_args(argv)

    if args.csv:
        t, y = charger_csv_erreur_ra(args.csv)
        origine = args.origine
    else:
        t = np.arange(0.0, 4.0 * PERIODE_VIS_EQ5_S, 3.0, dtype=np.float64)
        _, y, _ = generer_erreur_periodique_eq5(t, ParametresEQ5Sim(), graine=42)
        origine = "simulation"

    res = generer_rapport_complet_pe(
        t, y, n_cycles_train=args.cycles_train, origine=origine, dossier_sortie=args.sortie
    )
    print(f"Origine : {res['origine']} | Période estimée : {res['periode_estimee_s']:.2f} s "
          f"(écart {res['ecart_periode_pct']:.2f} %)")
    for row in res["ablation_hors_echantillon"]:
        print(f"  - {row['regime']:<28} RMS={row['rms_arcsec']:6.2f}\"  gain={row['gain_vs_brut_pct']:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
