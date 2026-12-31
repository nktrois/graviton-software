"""Muon Planétaire : la planète sur le capteur à la date du jour, échantillonnage, Barlow et fenêtre de capture.

Panneau calculé dans Graviton, sans Internet, mis à jour quand la cible, le profil ou le mode changent.
Le bouton du bas ouvre la version web de Muon Planétaire, préremplie, pour le dessin détaillé.
"""

import datetime
import math
from urllib.parse import urlencode

NOM = "Muon Planétaire"
DESCRIPTION = "La planète sur ton capteur aujourd'hui : taille, échantillonnage, Barlow et fenêtre de capture conseillées."
VERSION = "2.0"
ADRESSE = "https://nktrois.github.io/muon-planetaire/"

CIBLES = {"Jupiter": "jupiter", "Saturne": "saturn", "Mars": "mars", "Vénus": "venus", "Mercure": "mercury",
          "Uranus": "uranus", "Neptune": "neptune", "Lune": "moon", "Soleil": "sun"}
# Rapport F/D idéal ≈ K × pixel (µm) : règle courante en imagerie planétaire (capteur couleur, vert).
K_ECHANTILLONNAGE = 5.0
BARLOWS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
DIAMETRES_MOYENS = {"Lune": 1865.0, "Soleil": 1919.0}   # secondes d'arc

_panneau = {}


def calculer(ctx) -> dict:
    """Tout ce que le panneau affiche, pour la cible et le profil du moment (ou {"erreur": …})."""
    from graviton_planetaire.ephemerides import geometrie_cible
    p = ctx.profil()
    nom, _, _ = ctx.cible()
    planete = nom.split(" ")[0]
    if planete not in CIBLES:
        return {"erreur": "Choisis une planète, la Lune ou le Soleil comme cible."}
    if planete in DIAMETRES_MOYENS:
        diam = DIAMETRES_MOYENS[planete]          # varie de quelques % selon la distance
    else:
        try:
            diam = float(geometrie_cible(planete)["largeur_totale_arcsec"])
        except Exception:
            return {"erreur": "Diamètre indisponible pour cette cible."}
    e = p.echelle_arcsec_px
    d_px = diam / e
    f_ideal = K_ECHANTILLONNAGE * p.pixel_um * p.binning
    rapport = p.rapport_f / f_ideal
    if rapport < 0.8:
        verdict = "sous-échantillonné"
    elif rapport > 1.25:
        verdict = "sur-échantillonné"
    else:
        verdict = "bien échantillonné"
    barlow = min(BARLOWS, key=lambda b: abs(p.rapport_f * b - f_ideal))
    # Fenêtre : 1,6 fois le disque pour garder la planète malgré la turbulence et la dérive, en multiples
    # de 32 px (le SDK veut des multiples de 8), sans dépasser le capteur.
    larg_capteur, haut_capteur = p.largeur_px // p.binning, p.hauteur_px // p.binning
    cote = max(128, int(math.ceil(1.6 * d_px / 32.0)) * 32)
    fenetre = (min(cote, larg_capteur // 8 * 8), min(cote, haut_capteur // 2 * 2))
    return {"planete": planete, "diametre": diam, "moyen": planete in DIAMETRES_MOYENS, "pixels": d_px, "echelle": e, "f": p.rapport_f,
            "f_ideal": f_ideal, "verdict": verdict, "barlow": barlow, "fenetre": fenetre,
            "deborde": d_px > min(larg_capteur, haut_capteur)}


def texte(r: dict, tr=lambda s: s) -> str:
    if "erreur" in r:
        return tr(r["erreur"])
    lignes = [
        f"{r['planete']} {tr('valeur moyenne') if r['moyen'] else tr('aujourd’hui')} : "
        f"{r['diametre']:.1f}″ → {r['pixels']:.0f} px "
        f"({r['echelle']:.2f}″/px)",
        f"F/{r['f']:.1f} {tr('pour un idéal vers')} F/{r['f_ideal']:.0f} : {tr(r['verdict'])}",
        f"{tr('Barlow conseillée')} : {r['barlow']:g}×" if r["barlow"] > 1 else tr("Pas de Barlow nécessaire"),
        f"{tr('Fenêtre de capture conseillée')} : {r['fenetre'][0]} × {r['fenetre'][1]}",
    ]
    if r["deborde"]:
        lignes.append(tr("Le disque déborde du capteur : mosaïque nécessaire."))
    return "\n".join(lignes)


def adresse(ctx) -> str:
    p = ctx.profil()
    nom, _, _ = ctx.cible()
    params = {"targetId": CIBLES.get(nom.split(" ")[0], "jupiter"), "dateStr": datetime.date.today().isoformat(),
              "telescopeId": "custom", "aperture": round(p.diametre_mm), "focal": round(p.focale_mm),
              "cameraId": "custom", "pixelsX": int(p.largeur_px), "pixelsY": int(p.hauteur_px),
              "pixelUm": p.pixel_um, "binning": int(p.binning)}
    return ADRESSE + "?" + urlencode(params)


def page(ctx):
    from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(0, 0, 0, 0)
    l = QLabel()
    l.setWordWrap(True)
    v.addWidget(l)
    bt = QPushButton("Utiliser cette fenêtre pour la capture")
    bt.clicked.connect(lambda: _appliquer_fenetre(ctx))
    v.addWidget(bt)
    web = QPushButton("Voir le dessin détaillé (Muon web, Internet)")
    web.clicked.connect(lambda: ctx.ouvrir_url(adresse(ctx)))
    v.addWidget(web)
    _panneau.update(label=l, bouton=bt)
    maj(ctx)
    return w


def _appliquer_fenetre(ctx):
    r = calculer(ctx)
    if "fenetre" in r:
        ctx.definir_fenetre_capture(*r["fenetre"])
        ctx.message(f"Fenêtre de capture : {r['fenetre'][0]} × {r['fenetre'][1]}")


def maj(ctx):
    if not _panneau:
        return
    r = calculer(ctx)
    from graviton_planetaire.langue import tr
    _panneau["label"].setText(texte(r, tr))
    _panneau["bouton"].setEnabled("fenetre" in r)


def evenement(ctx, type_, valeur):
    if type_ in ("cible", "profil", "mode", "connexion", "langue"):
        maj(ctx)
