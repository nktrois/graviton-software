"""Muon Ciel profond : comment l'objet tient dans le champ du capteur, mosaïque conseillée, carte du ciel.

Panneau calculé dans Graviton, sans Internet, mis à jour quand la cible, le profil ou le mode changent.
Le bouton du bas ouvre la version web de Muon Ciel profond (images DSS2), préremplie.
"""

import math
from urllib.parse import urlencode

NOM = "Muon Ciel profond"
DESCRIPTION = "L'objet dans le champ de ta caméra : remplissage, mosaïque conseillée, et la vraie carte du ciel."
VERSION = "2.0"
ADRESSE = "https://nktrois.github.io/muon-ciel-profond/"
RECOUVREMENT = 0.15

_panneau = {}


def calculer(ctx) -> dict:
    from graviton_planetaire.catalogue_ciel import trouver_objet
    p = ctx.profil()
    nom, _, _ = ctx.cible()
    o = trouver_objet(nom)
    if o is None:
        return {"erreur": "Choisis une galaxie, une nébuleuse ou un amas du catalogue comme cible."}
    fw, fh = (c * 60.0 for c in p.champ_deg)           # champ en minutes d'arc
    taille = float(o.taille_arcmin)
    remplissage = taille / fw
    r = {"objet": o.libelle, "taille": taille, "champ": (fw, fh), "remplissage": remplissage,
         "focale": p.focale_mm}
    if taille > 1.05 * fw:
        pas_w, pas_h = fw * (1 - RECOUVREMENT), fh * (1 - RECOUVREMENT)
        r["mosaique"] = (max(2, math.ceil((taille - fw) / pas_w) + 1), max(1, math.ceil((taille - fh) / pas_h) + 1))
    elif remplissage < 0.15:
        # Focale qui ferait remplir à l'objet environ la moitié de la largeur du capteur.
        r["focale_conseillee"] = p.focale_mm * 0.5 / max(remplissage, 1e-3)
    return r


def texte(r: dict, tr=lambda s: s) -> str:
    if "erreur" in r:
        return tr(r["erreur"])
    fw, fh = r["champ"]
    lignes = [f"{r['objet']} : {r['taille']:.0f}′ ; {tr('champ')} {fw:.0f}′ × {fh:.0f}′"]
    if "mosaique" in r:
        c, l = r["mosaique"]
        lignes.append(f"{tr('Plus grand que le champ')} ({r['remplissage']:.1f}×) : "
                      f"{tr('mosaïque conseillée')} {c} × {l} ({int(RECOUVREMENT * 100)} % {tr('de recouvrement')})")
    elif "focale_conseillee" in r:
        facteur = r["focale_conseillee"] / r["focale"]
        debut = f"{tr('Petit dans le champ')} ({100 * r['remplissage']:.0f} % {tr('de la largeur')})"
        if facteur <= 3.0:
            lignes.append(f"{debut} : {tr('une Barlow')} {facteur:.1f}× ({r['focale_conseillee']:.0f} mm) "
                          f"{tr('le ferait remplir la moitié du capteur')}")
        else:
            lignes.append(f"{debut} : {tr('très petit pour ce champ, un télescope à plus longue focale lui irait mieux')}")
    else:
        lignes.append(f"{tr('Bien cadré')} : {100 * r['remplissage']:.0f} % {tr('de la largeur du capteur')}")
    return "\n".join(lignes)


def adresse(ctx) -> str:
    p = ctx.profil()
    nom, ra, dec = ctx.cible()
    r = calculer(ctx)
    mosaique = max(r.get("mosaique", (1, 1)))
    params = {"telescopeId": "custom", "focal": round(p.focale_mm, 1), "factor": 1, "cameraId": "custom",
              "pixelsX": int(p.largeur_px), "pixelsY": int(p.hauteur_px), "pixelUm": p.pixel_um,
              "rotation": 0, "mosaic": min(4, mosaique), "overlap": int(RECOUVREMENT * 100), "survey": "dss"}
    if ra is not None:
        params.update({"ra": round(ra, 5), "dec": round(dec, 5), "title": nom[:60]})
    return ADRESSE + "?" + urlencode(params)


def page(ctx):
    from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    l = QLabel()
    l.setWordWrap(True)
    v.addWidget(l)
    web = QPushButton("Voir le cadrage sur la carte du ciel (Muon web, Internet)")
    web.clicked.connect(lambda: ctx.ouvrir_url(adresse(ctx)))
    v.addWidget(web)
    _panneau.update(label=l)
    maj(ctx)
    return w


def maj(ctx):
    if not _panneau:
        return
    from graviton_planetaire.langue import tr
    _panneau["label"].setText(texte(calculer(ctx), tr))


def evenement(ctx, type_, valeur):
    if type_ in ("cible", "profil", "mode", "connexion", "langue"):
        maj(ctx)
