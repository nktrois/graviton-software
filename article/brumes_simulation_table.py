"""Tableau et figure des simulations de la cartographie des brumes (article, section 3).

Planète simulée dont on connaît la vérité ; physique de la simulation volontairement différente du
modèle inversé. Chaque ligne du tableau est la moyenne de deux tirages de bruit.

    py -3.11 article/brumes_simulation_table.py
"""

import dataclasses
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commun import sortie  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graviton_planetaire.brumes import ajuster_minnaert, cartographier_brumes, echantillons_nuit, inverser_brumes  # noqa: E402
from graviton_planetaire.brumes_simulation import NuitSimulee, observer, verite  # noqa: E402
from graviton_planetaire.cartographie import _grille  # noqa: E402

LON_F, LAT_F = _grille(720, 360)
CARTE_F = None
LON, LAT = _grille(180, 90)
L, P = np.meshgrid(LON, LAT)


def scores(r, vrai, extra=None):
    m = r["valide"] & (np.abs(P) < 60)
    piege = r["valide"] & (vrai["piege"] > 0.6)
    autour = r["valide"] & (np.abs(P - 18) < 8) & (vrai["piege"] < 0.05)
    grs = r["valide"] & (vrai["grs"] > 0.6)
    f = lambda a, z: float(np.nanmean(a[z])) if z.any() else float("nan")
    d = {"corr_brume": float(np.corrcoef(r["brume"][m], vrai["brume"][m])[0, 1]) if m.sum() > 10 else float("nan"),
         "corr_beta": float(np.corrcoef(r["beta"][m], vrai["beta"][m])[0, 1]) if m.sum() > 10 else float("nan"),
         "couverture": float(np.mean(r["valide"][np.abs(P) < 60])),
         "piege_brume_x": f(r["brume"], piege) / float(np.nanmedian(r["brume"][autour])) if autour.any() else float("nan"),
         "baisse_beta_piege": float(np.nanmedian(r["beta"][autour])) - f(r["beta"], piege) if autour.any() else float("nan"),
         "baisse_beta_tache": float(np.nanmedian(r["beta"][autour])) - f(r["beta"], grs) if autour.any() else float("nan")}
    if extra:
        d.update(extra)
    return d


def direct(nuit, graine, phase_modele=None):
    """Inversion avec la géométrie connue (seule la physique est en cause)."""
    carte = verite(*np.meshgrid(LON_F, LAT_F), graine)
    cont, ch4, minutes, geo = observer(dataclasses.replace(nuit, graine=graine), carte, (LON_F, LAT_F))
    ph = nuit.phase_deg if phase_modele is None else phase_modele
    kw = dict(n_lon=180, n_lat=90, geometries=geo, angle_pole_deg=0.0, phase_deg=ph, lat_centre_deg=nuit.lat_centre_deg)
    nmin = 3 if len(minutes) < 12 else 5
    mn = ajuster_minnaert(echantillons_nuit(cont, minutes, **kw), n_min=nmin, ecart_mu_min=0.2)
    r = inverser_brumes(echantillons_nuit(ch4, minutes, **kw), n_min=nmin, ecart_mu_min=0.2, albedo=mn["albedo"])
    return scores(r, verite(L, P, graine))


def chaine(nuit, graine, **kw):
    """Chaîne complète de l'appli : géométrie estimée sur les images, fond de ciel, transparence."""
    carte = verite(*np.meshgrid(LON_F, LAT_F), graine)
    cont, ch4, minutes, _ = observer(dataclasses.replace(nuit, graine=graine), carte, (LON_F, LAT_F))
    r, mn, infos = cartographier_brumes(cont, minutes, ch4, minutes, "Jupiter", phase_deg=nuit.phase_deg,
                                        lat_centre_deg=nuit.lat_centre_deg, **kw)
    extra = {}
    if nuit.extinction_amp > 0 and len(infos.get("transparence_ch4", [])) == len(minutes):
        from graviton_planetaire.brumes_simulation import _transparence_terrestre
        vrai_g = np.array([_transparence_terrestre(m / 60.0, nuit.duree_h, nuit.extinction_amp) for m in minutes])
        g = np.asarray(infos["transparence_ch4"])
        extra["corr_transparence"] = float(np.corrcoef(g, vrai_g)[0, 1])
    return scores(r, verite(L, P, graine), extra)


def moyenne(fn, *a, graines=(0, 1), **kw):
    rs = [fn(*a, g, **kw) for g in graines]
    return {k: float(np.nanmean([r[k] for r in rs])) for k in rs[0]}


def main():
    base = NuitSimulee()
    reel = dataclasses.replace(base, phase_deg=8.0, q_nuage=0.8, tau_brume=0.5)
    sol = dataclasses.replace(reel, extinction_amp=0.35, fond_ciel=0.04)
    lignes = [
        ("Same physics as model", direct, (base,), {}),
        ("Different physics (phase, clouds, haze)", direct, (reel,), {}),
        ("  idem, phase ignored in model", direct, (reel,), {"phase_modele": 0.0}),
        ("  idem, full pipeline (geometry from images)", chaine, (reel,), {}),
        ("Ground: ±35% extinction, cloud dip, sky offset, no correction", chaine, (sol,), {"soustraire_fond": False, "corriger_transparence": False}),
        ("  idem, sky subtraction and g_t self-calibration", chaine, (sol,), {}),
        ("Sub-observer latitude +15°", direct, (dataclasses.replace(reel, lat_centre_deg=15.0),), {}),
        ("HST OPAL cadence (0, 1.5, 11 h)", direct, (dataclasses.replace(reel, snr_ch4=150, snr_cont=400, seeing_cont_px=1.0,
                                                                          seeing_ch4_px=1.0, extra={"minutes": [0, 4, 89, 93, 659, 663]}),), {}),
    ]
    for d in (2.0, 3.0, 5.0):
        lignes.append((f"Amateur night {d:.0f} h", direct, (dataclasses.replace(reel, duree_h=d),), {}))
    for snr in (15, 80):
        lignes.append((f"Methane S/N {snr} (5 h)", direct, (dataclasses.replace(reel, snr_ch4=snr),), {}))
    res = {}
    for nom, fn, a, kw in lignes:
        res[nom] = moyenne(fn, *a, **kw)
        d = res[nom]
        print(f"{nom:62s} haze {d['corr_brume']:.2f}  beta {d['corr_beta']:.2f}  coverage {d['couverture']:.0%}"
              f"  decoy x{d['piege_brume_x']:.1f}  Δβ decoy {d['baisse_beta_piege']:+.2f} / spot {d['baisse_beta_tache']:+.2f}"
              + (f"  g_t r={d['corr_transparence']:.3f}" if "corr_transparence" in d else ""), flush=True)
    with open(sortie("brumes_simulation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    figure(reel)


def figure(nuit):
    carte = verite(*np.meshgrid(LON_F, LAT_F))
    vrai = verite(L, P)
    nuit = dataclasses.replace(nuit, snr_ch4=25)
    cont, ch4, minutes, _ = observer(nuit, carte, (LON_F, LAT_F))
    r, mn, _ = cartographier_brumes(cont, minutes, ch4, minutes, "Jupiter", phase_deg=nuit.phase_deg)
    kw = dict(n_lon=180, n_lat=90, geometries=None, angle_pole_deg=None, phase_deg=nuit.phase_deg)
    ec, eco = echantillons_nuit(ch4, minutes, **kw), echantillons_nuit(cont, minutes, **kw)
    k = np.nanargmax(np.where(np.isfinite(ec.mu), ec.mu, -1), axis=0)
    ii, jj = np.indices(k.shape)
    ratio = ec.intensite[k, ii, jj] / np.maximum(eco.intensite[k, ii, jj], 1e-6)
    v = r["valide"]
    plt.style.use("dark_background")
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.2))
    panneaux = ((vrai["beta"], "Truth: β (methane above cloud, low = high)", "turbo_r", 0, 2.5, False),
                (vrai["brume"], "Truth: haze H (incl. decoy patch at 230°, +18°)", "magma", 0, 0.06, False),
                (ratio, "Single image: methane / continuum ratio", "gray", None, None, False),
                (r["beta"], "Retrieved: β (5 h night)", "turbo_r", 0, 2.5, True),
                (r["brume"], "Retrieved: haze H", "magma", 0, 0.06, True),
                (mn["albedo"], "Retrieved: continuum albedo", "copper", None, None, True))
    for a_, (c, t, cmap, vmin, vmax, masque) in zip(ax.ravel(), panneaux):
        im = a_.imshow(np.where(v, c, np.nan) if masque else c, extent=(0, 360, -90, 90), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        a_.set_title(t, fontsize=11)
        fig.colorbar(im, ax=a_, fraction=0.03)
        a_.set_ylim(-70, 70)
        a_.add_patch(plt.Rectangle((215, 12), 30, 12, fill=False, ec="cyan", lw=1))
        a_.add_patch(plt.Rectangle((48, -28), 24, 12, fill=False, ec="lime", lw=1))
    fig.suptitle("Simulated night, forward physics deliberately different from the retrieval model (8° phase, saturating haze, "
                 "full pipeline with geometry from images, CH4 S/N 25).\nCyan: haze patch without high cloud (decoy). "
                 "Green: Great Red Spot analogue (very high cloud).", fontsize=11)
    fig.tight_layout()
    fig.savefig(sortie("res_haze_simulation.png"), dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    main()
