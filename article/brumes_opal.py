"""Brumes et altitude des nuages sur les données Hubble OPAL de Jupiter (trois dates).

Pour chaque date : géométrie de chaque image (orientation du pôle sur le continuum de la même série,
rayon du continuum pour le méthane), angle de phase et latitude sub-terrestre par les éphémérides,
côté éclairé choisi sur le continuum, puis inversion point par point. Sorties : une figure par date,
les profils en latitude des trois dates et un résumé JSON (Minnaert, Tache rouge, reproductibilité).

    py -3.11 article/brumes_opal.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commun import date_obs, fichier, lire_hst, recadrer_echelle, sortie  # noqa: E402
from telecharger_hubble import OPAL  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graviton_planetaire.brumes import ajuster_minnaert, choisir_phase, echantillons_nuit, inverser_brumes, soustraire_fond_ciel  # noqa: E402
from graviton_planetaire.cartographie import PLANETES, _ajuster_limbe, _grille, estimer_angle_pole  # noqa: E402
from graviton_planetaire.ephemerides import geometrie_cible  # noqa: E402
from graviton_planetaire.traitement import _geometrie_disque  # noqa: E402

APLAT = PLANETES["Jupiter"][1]
N_LON, N_LAT = 180, 90


def preparer(date: str):
    """Images recadrées, minutes depuis la première pose, géométrie et angle par image, par filtre."""
    poses = []
    for filtre, ids in OPAL[date].items():
        for rid in ids:
            a, h = lire_hst(fichier(rid))
            poses.append((date_obs(h), float(h.get("EXPTIME", 0)), filtre, rid, recadrer_echelle(a)))
    t0 = min(p[0] for p in poses)
    par = {"F631N": [], "FQ889N": []}
    for t, expo, filtre, rid, img in sorted(poses, key=lambda p: p[0]):
        minutes = (t - t0).total_seconds() / 60.0 + 0.5 * expo / 60.0
        cx, cy, rx, ry, _ = _geometrie_disque(img)
        ang = estimer_angle_pole(img)
        geo = _ajuster_limbe(img, cx, cy, max(rx, ry / (1 - APLAT)), APLAT, ang)
        img, _ = soustraire_fond_ciel(img, geo[0], geo[1], geo[2])
        par[filtre].append({"t": minutes, "img": img, "geo": geo, "angle": ang, "id": rid})
    # Même orientation pendant une série ; en méthane, bandes peu contrastées et bord très sombre :
    # on reprend l'angle du continuum le plus proche et le rayon médian du continuum.
    rayon = float(np.median([x["geo"][2] for x in par["F631N"]]))
    for x in par["FQ889N"]:
        proche = min(par["F631N"], key=lambda c: abs(c["t"] - x["t"]))
        x["angle"] = proche["angle"]
        cx, cy, rx, ry, _ = _geometrie_disque(x["img"])
        g = _ajuster_limbe(x["img"], cx, cy, max(rx, ry / (1 - APLAT)), APLAT, x["angle"])
        x["geo"] = (g[0], g[1], rayon)
    return par, t0


def echantillonner(liste, phase, de):
    return echantillons_nuit([x["img"] for x in liste], [x["t"] for x in liste], "Jupiter", N_LON, N_LAT,
                             geometries=[x["geo"] for x in liste], angle_pole_deg=[x["angle"] for x in liste],
                             mu_min=0.25, phase_deg=phase, lat_centre_deg=de)


def inverser(par, phase, de, idx=None):
    cont = par["F631N"] if idx is None else [par["F631N"][i] for i in idx]
    ch4 = par["FQ889N"] if idx is None else [par["FQ889N"][i] for i in idx]
    mn = ajuster_minnaert(echantillonner(cont, phase, de), n_min=3, ecart_mu_min=0.2)
    r = inverser_brumes(echantillonner(ch4, phase, de), n_min=3, ecart_mu_min=0.2, albedo=mn["albedo"])
    return mn, r


def traiter(date: str) -> dict:
    par, t0 = preparer(date)
    g = geometrie_cible("Jupiter", t0)
    phase_abs = float(np.degrees(np.arccos(np.clip(2.0 * g["fraction_eclairee"] - 1.0, -1, 1))))
    de = float(g.get("lat_centre_deg", 0.0))
    c = par["F631N"]
    phase = choisir_phase([x["img"] for x in c], [x["t"] for x in c], phase_abs, planete="Jupiter", n_lon=N_LON,
                          n_lat=N_LAT, geometries=[x["geo"] for x in c], angle_pole_deg=[x["angle"] for x in c],
                          lat_centre_deg=de)
    mn, r = inverser(par, phase, de)
    mn0, _ = inverser(par, 0.0, de)
    lon, lat = _grille(N_LON, N_LAT)
    L, P = np.meshgrid(lon, lat)
    v = r["valide"]

    def k_par_zone(m):
        vv = m["valide"]
        zones = []
        for c0 in np.arange(0, 360, 30):
            z = vv & (np.abs(((L - c0 + 180) % 360) - 180) < 15)
            if z.sum() >= 30:
                zones.append(float(np.nanmedian(m["k"][z])))
        return zones

    # Nuage le plus haut entre -35° et -10° (bande de la Tache rouge).
    sud = v & (P < -10) & (P > -35)
    j = np.nanargmin(np.where(sud, r["beta"], np.nan)) if sud.any() else None
    prof = {k: [float(np.nanmedian(np.where(v[i], r[k][i], np.nan))) if v[i].sum() >= 3 else None for i in range(N_LAT)]
            for k in ("beta", "brume")}
    # Reproductibilité : séries (0,1), (2,3), (4,5) pour chaque filtre ; combinaisons deux à deux.
    combis = {"AB": [0, 1, 2, 3], "AC": [0, 1, 4, 5], "BC": [2, 3, 4, 5]}
    sous = {n: inverser(par, phase, de, idx)[1] for n, idx in combis.items()}
    repro = {}
    for a, b in (("AB", "AC"), ("AB", "BC"), ("AC", "BC")):
        ok = sous[a]["valide"] & sous[b]["valide"] & (np.abs(P) < 50)
        if ok.sum() >= 20:
            repro[f"{a}/{b}"] = {"points": int(ok.sum()),
                                 "beta": float(np.corrcoef(sous[a]["beta"][ok], sous[b]["beta"][ok])[0, 1]),
                                 "brume": float(np.corrcoef(sous[a]["brume"][ok], sous[b]["brume"][ok])[0, 1])}
    mid = v & (np.abs(P) > 15) & (np.abs(P) < 35)
    pol = v & (np.abs(P) > 45)
    res = {
        "date": date, "phase_deg": phase, "lat_centre_deg": de,
        "couverture": float(v[np.abs(P) < 60].mean()),
        "minnaert_k_zones_avec_phase": k_par_zone(mn), "minnaert_k_zones_sans_phase": k_par_zone(mn0),
        "tache_rouge": None if j is None else {"lat": float(P.flat[j]), "lon": float(L.flat[j]), "beta": float(r["beta"].flat[j])},
        "beta_median_zone_equatoriale": float(np.nanmedian(r["beta"][v & (np.abs(P) < 5)])) if (v & (np.abs(P) < 5)).any() else None,
        "brume_polaire_sur_moyennes_latitudes": float(np.nanmedian(r["brume"][pol]) / np.nanmedian(r["brume"][mid])) if pol.any() and mid.any() else None,
        "facteur_albedo": r["facteur_albedo"], "reproductibilite": repro, "profils": prof,
    }
    figure(date, mn, r, v)
    return res


def figure(date, mn, r, v):
    fig, ax = plt.subplots(2, 2, figsize=(14, 8), facecolor="black")
    titres = (("albedo", mn, "Continuum F631N albedo A (e-/s)", "copper", None, None),
              ("k", mn, "Continuum Minnaert exponent k", "viridis", 0.6, 1.4),
              ("beta", r, "β: methane above the cloud (low = high cloud)", "turbo_r", 0, 3),
              ("brume", r, "H: haze", "magma", 0, None))
    for a_, (cle, src, titre, cmap, vmin, vmax) in zip(ax.ravel(), titres):
        carte = np.where(v, src[cle], np.nan)
        if cle == "brume":
            vmax = np.nanpercentile(carte, 98)
        im = a_.imshow(carte, extent=(0, 360, -90, 90), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        a_.set_title(titre, color="w", fontsize=10)
        a_.tick_params(colors="w", labelsize=8)
        a_.set_facecolor("#111")
        cb = fig.colorbar(im, ax=a_, fraction=0.03)
        cb.ax.tick_params(colors="w", labelsize=8)
        a_.set_xlabel("longitude (relative, rotation frame)", color="w", fontsize=9)
        a_.set_ylabel("latitude", color="w", fontsize=9)
    fig.suptitle(f"HST OPAL Jupiter ({date}): haze and cloud height from rotational viewing geometry", color="w")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(sortie(f"res_haze_opal_{date}.png"), dpi=110, facecolor="black")
    plt.close(fig)


def profils(resultats):
    lat = _grille(N_LON, N_LAT)[1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for r_ in resultats:
        for a_, cle in zip(ax, ("beta", "brume")):
            y = np.array([np.nan if x is None else x for x in r_["profils"][cle]])
            if cle == "brume":
                y = y / np.nanmedian(y[np.abs(lat) < 35])
            a_.plot(y, lat, label=r_["date"])
    ax[0].set_xlabel("median β (low = high cloud)")
    ax[1].set_xlabel("median haze H (normalised to |lat| < 35°)")
    ax[0].set_ylabel("latitude (deg)")
    for a_ in ax:
        a_.grid(alpha=.3)
        a_.set_ylim(-60, 60)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(sortie("res_haze_opal_profiles.png"), dpi=150)
    plt.close(fig)


def main():
    resultats = [traiter(d) for d in OPAL]
    profils(resultats)
    with open(sortie("brumes_opal.json"), "w", encoding="utf-8") as f:
        json.dump(resultats, f, indent=1, ensure_ascii=False)
    for r_ in resultats:
        print(r_["date"], f"phase {r_['phase_deg']:+.1f}°, D_E {r_['lat_centre_deg']:+.2f}°, couverture {r_['couverture']:.0%}")
        print("   Minnaert k par zone (avec phase)", np.round(r_["minnaert_k_zones_avec_phase"], 2))
        print("   Minnaert k par zone (sans phase)", np.round(r_["minnaert_k_zones_sans_phase"], 2))
        print("   nuage le plus haut au sud", r_["tache_rouge"], "| β zone équatoriale", r_["beta_median_zone_equatoriale"])
        print("   brume polaire / moyennes latitudes", r_["brume_polaire_sur_moyennes_latitudes"])
        print("   reproductibilité", {k: (v["points"], round(v["beta"], 2), round(v["brume"], 2)) for k, v in r_["reproductibilite"].items()})


if __name__ == "__main__":
    main()
