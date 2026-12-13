"""Analyse d'une séance focuser de jour : répétabilité de l'autofocus, jeu, figure pour l'article.

Entrées
- le dossier du journal labo (`captures/labo_…`), dont `autofocus.csv` : chaque autofocus y laisse ses points
  et une ligne « résultat » (méthode « contraste disque » ou « contraste disque, image inversée ») ;
- facultatif : des CSV de balayages fins (`--balayages f1.csv f2.csv …`), avec une colonne `position` et une
  colonne de mesure (`--colonne`, par défaut la première colonne numérique autre que la position). Le sens du
  balayage (montant ou descendant) se lit dans l'ordre des positions.

Sorties (dans `--sortie`) : `resume_focuser.json`, `figure_focuser.png`, et le résumé à l'écran.

    py -3.11 outils/analyse_focuser_terrain.py captures/labo_20261213_1500 --balayages bal_*.csv
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from graviton_planetaire.autofocus import ajuster  # noqa: E402  même ajustement que l'appli


def lire_autofocus(dossier):
    """{numéro: {"methode", "points": [(pos, mesure)], "resultat": pos ou None}} depuis autofocus.csv."""
    runs = {}
    with open(os.path.join(dossier, "autofocus.csv"), encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            n = int(ligne["balayage"])
            r = runs.setdefault(n, dict(methode=ligne["methode"], points=[], resultat=None))
            if ligne["resultat"]:
                r["resultat"] = int(float(ligne["position"]))
            elif ligne["mesure"] not in ("", "nan"):
                r["points"].append((int(float(ligne["position"])), float(ligne["mesure"])))
    return runs


def lire_balayage(chemin, colonne=None):
    with open(chemin, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    if not lignes or "position" not in lignes[0]:
        raise ValueError(f"{chemin} : colonne « position » absente")
    if colonne is None:
        for c in lignes[0]:
            if c != "position":
                try:
                    float(lignes[0][c])
                    colonne = c
                    break
                except ValueError:
                    pass
    pts = [(int(float(l["position"])), float(l[colonne])) for l in lignes if l[colonne] not in ("", "nan")]
    sens = "montant" if pts[-1][0] > pts[0][0] else "descendant"
    meilleur, _courbe, au_bord = ajuster(sorted(pts))
    return dict(fichier=os.path.basename(chemin), colonne=colonne, sens=sens, meilleur=int(meilleur),
                au_bord=bool(au_bord), points=pts)


def stats(valeurs):
    v = np.asarray(valeurs, float)
    if len(v) == 0:
        return None
    return dict(n=int(len(v)), moyenne=round(float(v.mean()), 1),
                ecart_type=round(float(v.std(ddof=1)), 1) if len(v) > 1 else None,
                min=int(v.min()), max=int(v.max()))


def analyser(dossier, balayages=(), colonne=None):
    runs = lire_autofocus(dossier)
    par_methode = {}
    for n, r in sorted(runs.items()):
        if r["resultat"] is not None:
            par_methode.setdefault(r["methode"], []).append(r["resultat"])
    res = dict(dossier=os.path.basename(os.path.normpath(dossier)),
               autofocus={m: dict(positions=p, **stats(p)) for m, p in par_methode.items()})
    bals = [lire_balayage(b, colonne) for b in balayages]
    if bals:
        mont = [b["meilleur"] for b in bals if b["sens"] == "montant" and not b["au_bord"]]
        desc = [b["meilleur"] for b in bals if b["sens"] == "descendant" and not b["au_bord"]]
        res["balayages"] = dict(montant=stats(mont), descendant=stats(desc),
                                au_bord=[b["fichier"] for b in bals if b["au_bord"]])
        if mont and desc:
            jeu = float(np.mean(mont) - np.mean(desc))
            err = float(np.sqrt((np.var(mont, ddof=1) / len(mont) if len(mont) > 1 else 0.0)
                                + (np.var(desc, ddof=1) / len(desc) if len(desc) > 1 else 0.0)))
            res["jeu_pas"] = dict(valeur=round(jeu, 1), incertitude_type=round(err, 1),
                                  note="foyer moyen en montant moins foyer moyen en descendant")
        tous = mont + desc
        if tous and res["autofocus"]:
            ref = float(np.mean(mont)) if mont else float(np.mean(tous))
            res["ecart_autofocus_reference"] = {m: [p - round(ref) for p in d["positions"]]
                                                for m, d in res["autofocus"].items()}
    return res, runs, bals


def figure(runs, bals, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    couleurs = {"contraste disque": "#9a6700", "contraste disque, image inversée": "#0969da"}
    noms = {"contraste disque": "raw image", "contraste disque, image inversée": "inverted image"}
    vus = set()
    for r in runs.values():
        if not r["points"]:
            continue
        p = np.array(r["points"], float)
        m = p[:, 1] / p[:, 1].max() if p[:, 1].max() > 0 else p[:, 1]
        c = couleurs.get(r["methode"], "#59636e")
        lab = noms.get(r["methode"], r["methode"]) if r["methode"] not in vus else None
        vus.add(r["methode"])
        axes[0].plot(p[:, 0], m, ".", ms=3, color=c, alpha=0.6, label=lab)
        if r["resultat"] is not None:
            axes[0].axvline(r["resultat"], color=c, lw=0.8, alpha=0.5)
    axes[0].set_xlabel("Focuser position (steps)")
    axes[0].set_ylabel("Normalised sharpness")
    axes[0].set_title("(a) Autofocus sweeps")
    if vus:
        axes[0].legend(frameon=False, fontsize=8)
    for b in bals:
        p = np.array(sorted(b["points"]), float)
        c = "#1a7f37" if b["sens"] == "montant" else "#cf222e"
        axes[1].plot(p[:, 0], p[:, 1] / p[:, 1].max(), "-", lw=0.8, color=c, alpha=0.7)
        axes[1].axvline(b["meilleur"], color=c, lw=0.8, ls="--", alpha=0.7)
    axes[1].plot([], [], color="#1a7f37", label="sweeps, increasing position")
    axes[1].plot([], [], color="#cf222e", label="sweeps, decreasing position")
    axes[1].set_xlabel("Focuser position (steps)")
    axes[1].set_title("(b) Fine reference sweeps")
    if bals:
        axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("dossier", help="dossier du journal labo (contient autofocus.csv)")
    a.add_argument("--balayages", nargs="*", default=[], help="CSV de balayages fins (motifs acceptés)")
    a.add_argument("--colonne", help="colonne de mesure des balayages (défaut : première colonne numérique)")
    a.add_argument("--sortie", default="analyse_focuser")
    o = a.parse_args(argv)
    fichiers = sorted({f for motif in o.balayages for f in glob.glob(motif)})
    res, runs, bals = analyser(o.dossier, fichiers, o.colonne)
    os.makedirs(o.sortie, exist_ok=True)
    with open(os.path.join(o.sortie, "resume_focuser.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    figure(runs, bals, os.path.join(o.sortie, "figure_focuser.png"))
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
