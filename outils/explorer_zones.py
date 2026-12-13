"""Relevé assisté des zones interdites de la monture EQ5.

Les butées dépendent des deux axes à la fois : le moteur DEC ne passe pas le moteur AD, mais seulement pour
certaines combinaisons. Cet outil choisit les combinaisons, l'opérateur garde la main sur l'arrêt.

Pour chaque DEC de la grille, deux passes, toujours en passant par le pôle (DEC 90°), où l'AD est libre :
- passe « depuis le centre » : AD 0 au pôle, descente en DEC, puis avance en AD vers l'est ;
- passe « depuis l'est » : AD près de la butée est au pôle, descente en DEC, puis avance en AD vers l'ouest.
On a ainsi les deux bords de chaque obstacle. Chaque passe revient au pôle puis à AD 0.

Commande, au plus près de la monture :
- **g tenue = la monture avance** vers la prochaine étape choisie par l'outil. Relâcher = STOP.
- Au plus 3° par appui (réglable) : relâcher puis réappuyer pour continuer.
- **c = contact** : une pièce arrive à quelques centimètres. L'outil arrête, note le point, puis refait le
  chemin de l'aller à l'envers jusqu'au pôle (toujours g tenue, un segment à la fois). Un contact pendant un
  retour arrête tout.
- Relâcher g à chaque fin d'étape avant de passer à la suivante.
- ESPACE = STOP, q = quitter. Même sécurité que `releve_butees.py`, dont tout est importé : homme mort tenu
  par l'outil seul, tout relâcher après un arrêt, focus vérifié, 16× par défaut.
- Une zone déjà connue (relevé précédent + marge) n'est jamais traversée : l'outil s'arrête avant.

Chaque point est écrit tout de suite dans le JSON. À la fin : rectangles proposés et figure de la carte.

    py -3.11 outils/explorer_zones.py --port COM14 --connues butees_AAAA-MM-JJ_HHMM.json   (fichier écrit par releve_butees.py)
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

ICI = os.path.dirname(os.path.abspath(__file__))
if ICI not in sys.path:
    sys.path.insert(0, ICI)

from releve_butees import Clavier, ReleveButees, _ecrire, choisir  # noqa: E402,F401

AXE = {"ad": 0, "dec": 1}
TOUCHE = {("ad", 1): "o", ("ad", -1): "e", ("dec", 1): "n", ("dec", -1): "s"}
TOLERANCE_DEG = 0.05
ANTICIPATION_DEG = 0.3


class Zone:
    """Rectangle interdit (AD, DEC) en degrés mécaniques, marge comprise."""

    def __init__(self, ad_min, ad_max, dec_min, dec_max, nom=""):
        self.ad_min, self.ad_max, self.dec_min, self.dec_max, self.nom = ad_min, ad_max, dec_min, dec_max, nom

    def contient(self, ad, dec):
        return self.ad_min <= ad <= self.ad_max and self.dec_min <= dec <= self.dec_max

    def dict(self):
        return dict(ad_min=round(self.ad_min, 2), ad_max=round(self.ad_max, 2),
                    dec_min=round(self.dec_min, 2), dec_max=round(self.dec_max, 2), nom=self.nom)


def zones_depuis_releve(chemin, marge=5.0, dec_plancher=-90.0):
    """Zone combinée d'un relevé `releve_butees` : boîte des marques hors du pôle, élargie de la marge.
    Son bord bas n'a pas été relevé : par défaut on la prolonge jusqu'en bas (-90°), comme le firmware.
    Ne donner un autre `dec_plancher` qu'après avoir constaté ce bord sur la monture."""
    with open(chemin, encoding="utf-8") as f:
        marques = json.load(f)["marques"]
    hors_pole = [m for m in marques if abs(m["dec_meca_deg"] - 90.0) > 0.5]
    if not hors_pole:
        return []
    ad = [m["ad_meca_deg"] for m in hors_pole]
    dec = [m["dec_meca_deg"] for m in hors_pole]
    bas = min(dec_plancher, min(dec) - marge)
    return [Zone(min(ad) - marge, max(ad) + marge, bas, max(dec) + marge, "relevé précédent")]


def bornes_ad_depuis_releve(chemin, marge=5.0):
    """Butées AD relevées au pôle (est < 0 < ouest), marge retirée. None si absentes."""
    with open(chemin, encoding="utf-8") as f:
        marques = json.load(f)["marques"]
    pole = [m["ad_meca_deg"] for m in marques if abs(m["dec_meca_deg"] - 90.0) <= 0.5]
    est = [a for a in pole if a < 0]
    ouest = [a for a in pole if a > 0]
    return (max(est) + marge if est else None, min(ouest) - marge if ouest else None)


def planifier(decs, ad_est, ad_centre=0.0):
    """Les passes : étapes ALLER seulement (axe, cible, phase). Le retour est toujours le chemin de l'aller
    refait à l'envers, construit pendant la passe."""
    passes = []
    for d in decs:
        for depart, but, cote in ((ad_centre, ad_est, "depuis le centre, vers l'est"),
                                  (ad_est, ad_centre, "depuis l'est, vers l'ouest")):
            passes.append(dict(dec=d, cote=cote, etapes=[
                ("dec", 90.0, "approche"), ("ad", depart, "approche"), ("dec", d, "approche"),
                ("ad", but, "exploration")]))
    return passes


class Explorateur:
    """La logique, sans clavier ni écran : testable contre le firmware compilé pour PC.

    Règles (relecture Gemini du 13/12) :
    - le retour d'une passe refait le chemin de l'aller à l'envers, segment par segment, et rien d'autre ;
    - un contact pendant un retour arrête tout : dégager à la main ;
    - chaque fin d'étape impose de relâcher g ; un arrêt n'est levé que si g est vraiment relâchée ;
    - aucun pas ne part vers une zone connue (tout le segment anticipé est testé) ; dans une zone, plus rien
      ne bouge ; les bornes AD ne sont jamais dépassées.
    """

    def __init__(self, releve, passes, zones=(), pas_max_deg=3.0, bornes_ad=(None, None), ecrire=None):
        self.r, self.passes, self.zones = releve, list(passes), list(zones)
        self.pas_max, self.bornes_ad = pas_max_deg, bornes_ad
        self.ecrire = ecrire or (lambda points: None)
        self.points = []
        self.k_passe = 0
        self.etapes, self.chemin, self.en_retour = [], [], False
        self.depart_etape = None
        self.depart_appui = None
        self.message = ""
        self.fini = False
        self._charger_passe()

    # --- passes et chemin ---
    def _charger_passe(self):
        if self.k_passe >= len(self.passes):
            self.etapes, self.fini, self.message = [], True, "relevé terminé"
            return
        self.etapes = list(self.passes[self.k_passe]["etapes"])
        self.chemin, self.en_retour, self.depart_etape = [], False, None

    def _passe_suivante(self):
        self.k_passe += 1
        self._charger_passe()

    def _rebrousser(self, pos):
        """Retour : le segment en cours puis les segments faits, à l'envers, jusqu'au début de la passe."""
        segments = list(self.chemin)
        if self.depart_etape is not None:
            segments.append((self.etapes[0][0], self.depart_etape))
        self.etapes = [(axe, depart, "retour") for axe, depart in reversed(segments)]
        self.chemin, self.en_retour, self.depart_etape = [], True, None
        if not self.etapes:
            self._passe_suivante()

    def _noter(self, **k):
        p = self.passes[min(self.k_passe, len(self.passes) - 1)]
        k.update(dec_grille=p["dec"], cote=p["cote"], heure_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.points.append(k)
        self.ecrire(self.points)

    def noter(self, note):
        """Ajoute la note de l'opérateur au dernier point (saisie APRÈS l'arrêt)."""
        if self.points:
            self.points[-1]["note"] = note
            self.ecrire(self.points)

    # --- sécurité ---
    def _dans_zone(self, pos):
        return any(z.contient(*pos) for z in self.zones)

    def _bloque(self, pos, axe, sens):
        """Vrai si le segment [pos, pos + anticipation] touche une zone ou dépasse une borne AD."""
        i = AXE[axe]
        for k in range(1, 7):
            q = list(pos)
            q[i] += sens * ANTICIPATION_DEG * k / 6
            if any(z.contient(*q) for z in self.zones):
                return True
            est, ouest = self.bornes_ad
            if axe == "ad" and ((est is not None and q[0] < est) or (ouest is not None and q[0] > ouest)):
                return True
        return False

    def contact(self):
        """L'opérateur a tapé c. Arrêt d'abord ; la note est demandée ensuite et ajoutée par `noter`."""
        self.r.arret_operateur()
        if self.fini or not self.etapes:
            return
        time.sleep(0.3)
        pos = self.r.angles()
        axe, cible, phase = self.etapes[0]
        sens = 1 if cible > pos[AXE[axe]] else -1
        self._noter(type="contact", ad_meca_deg=round(pos[0], 2), dec_meca_deg=round(pos[1], 2),
                    axe=axe, sens=sens, phase=phase)
        if self.en_retour:
            self.fini = True
            self.message = "contact pendant un retour : STOP. Dégager à la main avec releve_butees.py"
            return
        self.message = f"contact à AD {pos[0]:+.2f}°, DEC {pos[1]:.2f}° : retour par le chemin de l'aller"
        self._rebrousser(pos)

    # --- boucle ---
    def tour(self, tient_g: bool) -> str:
        """Un tour de boucle. `tient_g` : l'opérateur tient g (et la fenêtre a le focus)."""
        if self.fini:
            self.r.piloter(set())
            return self.message
        if self.r.verrou:                                  # après un arrêt : g doit être vraiment relâchée
            if not tient_g:
                self.r.piloter(set())
            return "relâcher g"
        pos = self.r.angles()
        if self._dans_zone(pos):
            self.r.arret_operateur()
            self.fini = True
            self.message = "la monture est dans une zone connue : STOP. Dégager à la main"
            self._noter(type="dans zone connue", ad_meca_deg=round(pos[0], 2), dec_meca_deg=round(pos[1], 2))
            return self.message
        axe, cible, phase = self.etapes[0]
        if self.depart_etape is None:
            self.depart_etape = pos[AXE[axe]]
        ecart = cible - pos[AXE[axe]]
        if abs(ecart) <= TOLERANCE_DEG:
            self.r.arret_operateur()                       # fin d'étape : relâcher g avant la suivante
            self.depart_appui = None
            self.chemin.append((axe, self.depart_etape))
            self.depart_etape = None
            self.etapes.pop(0)
            if phase == "exploration":
                self._noter(type="libre", ad_meca_deg=round(pos[0], 2), dec_meca_deg=round(pos[1], 2), axe=axe)
                self._rebrousser(pos)
            elif not self.etapes:
                self._passe_suivante()
            return "étape atteinte : relâcher g"
        sens = 1 if ecart > 0 else -1
        if self._bloque(pos, axe, sens):
            self.r.arret_operateur()
            self._noter(type="zone connue", ad_meca_deg=round(pos[0], 2), dec_meca_deg=round(pos[1], 2),
                        axe=axe, phase=phase)
            if self.en_retour:
                self.fini = True
                self.message = "retour bloqué par une zone connue : STOP, à dégager à la main"
                return self.message
            self.message = "arrêt avant une zone connue : retour par le chemin de l'aller"
            self._rebrousser(pos)
            return self.message
        if self.r.touche_en_cours is None:
            self.depart_appui = None
        elif self.depart_appui is None:
            self.depart_appui = pos[AXE[axe]]
        elif abs(pos[AXE[axe]] - self.depart_appui) >= self.pas_max:
            self.r.arret_operateur()
            self.depart_appui = None
            return "pas maximal atteint : relâcher g puis réappuyer"
        en_cours = self.r.piloter({TOUCHE[(axe, sens)]} if tient_g else set())
        return f"{'avance' if en_cours else 'arrêt'} : {axe.upper()} vers {cible:+.1f}° ({phase})"

    def zones_proposees(self, marge=5.0):
        """Pour chaque DEC de la grille, l'intervalle d'AD bloqué entre les contacts des deux côtés."""
        par_dec = {}
        for p in self.points:
            if p["type"] == "contact" and p.get("phase") == "exploration":
                par_dec.setdefault(p["dec_grille"], []).append(p)
        zones = []
        for d, pts in sorted(par_dec.items()):
            ad = [p["ad_meca_deg"] for p in pts]
            zones.append(Zone(min(ad) - marge, max(ad) + marge, d - marge, d + marge, f"DEC {d:g}°"))
        return zones


def _figure(points, zones, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for z in zones:
        ax.add_patch(Rectangle((z.ad_min, z.dec_min), z.ad_max - z.ad_min, z.dec_max - z.dec_min,
                               fc="#ec4647", alpha=0.25, ec="#ec4647"))
    style = {"contact": ("o", "#191919"), "libre": ("^", "#00b894"), "zone connue": ("s", "#f47230")}
    for t, (mk, c) in style.items():
        q = [p for p in points if p["type"] == t]
        if q:
            ax.plot([p["ad_meca_deg"] for p in q], [p["dec_meca_deg"] for p in q], mk, color=c, label=t)
    ax.axhline(90, color="#666666", lw=0.6, ls=":")
    ax.set_xlabel("AD mécanique (°), + = côté bouton ouest")
    ax.set_ylabel("DEC mécanique (°)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin)


def main(argv=None):
    from graviton_planetaire.monture import MontureLX200
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--port", required=True)
    a.add_argument("--connues", help="relevé JSON précédent (zones jamais traversées)")
    a.add_argument("--decs", default="85,80,75,70,65", help="DEC de la grille, en degrés mécaniques")
    a.add_argument("--ad-est", type=float, default=-75.0, help="bout de course est à ne pas dépasser (°)")
    a.add_argument("--pas-max", type=float, default=3.0)
    a.add_argument("--marge", type=float, default=5.0)
    a.add_argument("--sortie", default="releve_butees")
    o = a.parse_args(argv)

    print(__doc__.split("Commande, au plus près")[1].split("Chaque point")[0])
    print("Départ : contrepoids en bas, tube au pôle, câbles avec du mou, bouton STOP à portée de main.")
    input("Entrée quand c'est bon… ")
    m = MontureLX200(o.port)
    r = ReleveButees(m)
    os.makedirs(o.sortie, exist_ok=True)
    base = os.path.join(o.sortie, datetime.now().strftime("zones_%Y-%m-%d_%H%M"))

    def ecrire(points):
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(dict(origine="explorer_zones", convention="AD + = côté bouton ouest ; DEC 90° au pôle",
                           points=points), f, ensure_ascii=False, indent=2)

    zones = zones_depuis_releve(o.connues, o.marge) if o.connues else []
    bornes = bornes_ad_depuis_releve(o.connues, o.marge) if o.connues else (None, None)
    if bornes[0] is not None and o.ad_est < bornes[0]:
        sys.exit(f"--ad-est {o.ad_est}° dépasse la butée est relevée moins la marge ({bornes[0]:.2f}°)")
    decs = [float(x) for x in o.decs.split(",")]
    e = Explorateur(r, planifier(decs, o.ad_est, 0.0), zones, o.pas_max, bornes, ecrire)
    clavier = Clavier()
    dernier = 0.0
    try:
        while not e.fini:
            t = choisir_exploration()
            if t == " ":
                r.arret_operateur()
            elif t == "q":
                break
            elif t == "c":
                e.contact()                          # STOP d'abord, la note ensuite
                print("\n" + e.message)
                e.noter(input("Qu'est-ce qui touche ? "))
                continue
            tient = clavier.tient("g")
            etat = e.tour(tient)
            if time.monotonic() - dernier > 0.3:
                ad, dec = r.angles()
                p = e.passes[min(e.k_passe, len(e.passes) - 1)]
                print(f"\rpasse {e.k_passe + 1}/{len(e.passes)} DEC {p['dec']:g}° ({p['cote']}) | "
                      f"AD {ad:+7.2f}° DEC {dec:6.2f}° | {etat:<45}", end="", flush=True)
                dernier = time.monotonic()
            time.sleep(0.03)
    finally:
        r.arret_operateur()
        m.fermer()
    print("\n" + e.message)
    zp = e.zones_proposees(o.marge)
    with open(base + "_zones.json", "w", encoding="utf-8") as f:
        json.dump([z.dict() for z in zp], f, ensure_ascii=False, indent=2)
    _figure(e.points, zp + zones, base + ".png")
    print(f"Points : {base}.json ; zones proposées : {base}_zones.json ; carte : {base}.png")


def choisir_exploration():
    """Comme `releve_butees._clavier`, avec c (contact) en plus ; ESPACE et q restent prioritaires."""
    import msvcrt
    lues = []
    while msvcrt.kbhit():
        c = msvcrt.getwch()
        if c in ("\x00", "\xe0"):
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue
        lues.append(c.lower())
    for c in (" ", "q", "c"):
        if c in lues:
            return c
    return None


if __name__ == "__main__":
    main()
