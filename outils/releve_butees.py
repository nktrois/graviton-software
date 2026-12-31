"""Relevé des butées de la monture EQ5 aux moteurs, sans rapporteur.

On part de la position de départ (contrepoids en bas, tube vers le pôle), suivi coupé. On avance un axe au
clavier, on stoppe juste avant le premier contact, on marque. L'outil affiche les angles mécaniques de chaque
axe depuis le départ, déduits des compteurs du firmware :

- Déclinaison : l'angle DEC est ancré à 90° au départ, tube vers le pôle :
  angle = 90° + (compteur - compteur_départ) / pas_par_degré.
- Attention : l'arrêt automatique du firmware « au pôle » est volontairement contourné ici. Une DEC nord
  depuis le départ fait passer le tube au-delà du pôle, vers l'autre côté.
- Ascension droite : le compteur AD de :GS# est une coordonnée céleste ; suivi coupé, elle avance à la vitesse
  sidérale alors que le moteur est immobile. L'angle mécanique se retrouve donc par
  angle = -(compteur - compteur_départ) / pas_par_degré + vitesse_sidérale × temps écoulé.

Touches : o / e = AD vers l'ouest / l'est, n / s = DEC nord / sud, À MAINTENIR : le mouvement s'arrête
dès qu'on relâche la touche (homme mort, vérifié 20 fois par seconde sur l'état physique du clavier).
Un mouvement continu s'arrête aussi seul au bout de 8 s : relâcher puis réappuyer pour continuer.
ESPACE = STOP, 1 = 1×, 2 = 16× (défaut), 3 = 64×, m = marquer une butée, q = quitter (STOP).
Chaque marque est écrite tout de suite dans le JSON : rien n'est perdu si l'outil est fermé de force.

Le firmware 0.4.0 porte les butées de MA monture. Pour relever la vôtre : `BUTEES_MECA_QUALIFIEES` à 0 dans
`firmware/monture/courses.h` (graviton-hardware), et rester à côté, car elle n'a alors aucune butée.

Ouvrir le port redémarre la carte de la monture : lancer l'outil la monture EN POSITION DE DÉPART.

    py -3.11 outils/releve_butees.py --port COM14
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

from graviton_planetaire.monture import MontureLX200  # noqa: E402

JOUR_SIDERAL_S = 86164.0905
PAS_PAR_TOUR_EQ5 = 144 * 200 * 64          # roue de 144 dents, moteur 200 pas, 1/64 interpolé (config.h)
DIRECTIONS = {"o": (1, 0, "AD ouest"), "e": (-1, 0, "AD est"), "n": (0, 1, "DEC nord"), "s": (0, -1, "DEC sud")}


class ReleveButees:
    """Le calcul et la commande, sans clavier : testable contre le firmware compilé pour PC.

    Sécurité :
    - le mouvement n'est reconfirmé auprès du firmware QUE par `piloter`, appelé par la boucle principale
      quand la touche est tenue. Le fil de reconfirmation du pilote est vidé : si l'outil se fige (clic dans
      le terminal, plantage), le firmware s'arrête seul après HOMME_MORT_MS ;
    - après tout arrêt (relâchement, ESPACE, changement de vitesse, 8 s, deux touches à la fois), aucun
      mouvement ne repart tant que les quatre touches de direction ne sont pas toutes relâchées.
    """

    HOMME_MORT_MS = 500          # le firmware coupe un mouvement non reconfirmé après ce délai
    RECONFIRMER_S = 0.15
    MOUVEMENT_MAX_S = 8.0

    def __init__(self, monture, pas_par_tour: float = PAS_PAR_TOUR_EQ5, horloge=time.monotonic):
        self.m, self.horloge = monture, horloge
        self.pas_par_deg = pas_par_tour / 360.0
        self.v_sid_deg_s = 360.0 / JOUR_SIDERAL_S
        self.vitesse_x = 16
        self.derniere_direction = None
        self.touche_en_cours = None
        self.verrou = False                # vrai après un arrêt : tout relâcher avant de repartir
        self.debut_mouvement = 0.0
        self.derniere_confirmation = 0.0
        self._commandes = []
        self.marques = []
        if self.m._cmd("Td", "1char", prioritaire=True) != "1":
            raise IOError("la monture refuse de couper le suivi")
        if self.m._cmd(f"hW{self.HOMME_MORT_MS}", "1char", prioritaire=True) != "1":
            raise IOError("la monture ne connaît pas l'homme mort :hW# : relevé refusé")
        # Le firmware arrête un mouvement manuel quand il croit être au pôle. Lui dire qu'il en est loin : le relevé doit
        # pouvoir passer de l'autre côté. Les angles affichés se comptent depuis ici, ils n'en dépendent pas.
        self.m.synchroniser(0.0, -80.0)
        self.ra0, self.dec0 = self._compteurs()
        self.t0 = self.horloge()

    def _compteurs(self):
        champs = self.m._cmd("GS", "#").split(",")
        if len(champs) < 9:
            raise IOError(f"réponse :GS# inattendue : {champs!r}")
        if champs[0].strip() != "0":
            raise IOError("le suivi s'est remis en route : relevé faux, recommencer")
        return int(champs[4]), int(champs[5])

    def angles(self):
        ra, dec = self._compteurs()
        dt = self.horloge() - self.t0
        ra_meca = -(ra - self.ra0) / self.pas_par_deg + self.v_sid_deg_s * dt
        return ra_meca, 90.0 + (dec - self.dec0) / self.pas_par_deg

    def _demarrer(self, touche):
        sens_ra, sens_dec, nom = DIRECTIONS[touche]
        self.derniere_direction = nom
        with self.m._verrou_mvt:
            self.m.vitesse_manuelle(sens_ra * self.vitesse_x, sens_dec * self.vitesse_x)
            self._commandes = list(self.m._mouvements)
            self.m._mouvements = []        # plus aucune reconfirmation en arrière-plan
        self.touche_en_cours = touche
        self.debut_mouvement = self.derniere_confirmation = self.horloge()

    def _reconfirmer(self):
        for c in self._commandes:
            self.m._cmd(c, prioritaire=True)
        self.derniere_confirmation = self.horloge()

    def stop(self):
        self.m.arreter()
        self._commandes = []
        if self.touche_en_cours is not None:
            self.verrou = True
        self.touche_en_cours = None

    def arret_operateur(self):
        """ESPACE, changement de vitesse, marque, quitter : arrêt, puis tout relâcher avant de repartir."""
        self.stop()
        self.verrou = True

    def piloter(self, tenues) -> bool:
        """Un tour de boucle. `tenues` : ensemble des touches de direction physiquement tenues.
        Vrai si un mouvement est en cours après ce tour."""
        tenues = set(tenues) & set(DIRECTIONS)
        if self.touche_en_cours is not None:
            if (tenues != {self.touche_en_cours}
                    or self.horloge() - self.debut_mouvement > self.MOUVEMENT_MAX_S):
                self.stop()
                if not tenues:
                    self.verrou = False      # tout est déjà relâché
                return False
            if self.horloge() - self.derniere_confirmation >= self.RECONFIRMER_S:
                self._reconfirmer()
            return True
        if self.verrou:
            if not tenues:
                self.verrou = False
            return False
        if len(tenues) == 1:
            self._demarrer(next(iter(tenues)))
            return True
        return False

    def marquer(self, note=""):
        self.arret_operateur()
        time.sleep(0.4)
        ra, dec = self.angles()
        marque = dict(direction=self.derniere_direction, ad_meca_deg=round(ra, 2), dec_meca_deg=round(dec, 2),
                      note=note, heure_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.marques.append(marque)
        return marque


PRIORITE = (" ", "q")                      # jamais écrasées par la répétition d'une autre touche


def _clavier():
    """Toutes les touches en attente ; ESPACE et q passent avant tout. Les touches étendues (flèches,
    F1…) sont ignorées : leur deuxième caractère ne doit pas passer pour une lettre."""
    import msvcrt
    lues = []
    while msvcrt.kbhit():
        c = msvcrt.getwch()
        if c in ("\x00", "\xe0"):
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue
        lues.append(c.lower())
    return choisir(lues)


def choisir(lues):
    """La touche à traiter parmi celles lues ce tour-ci : ESPACE et q d'abord, puis m, 1, 2, 3.
    Les lettres de direction ne comptent pas ici : le mouvement suit l'état physique des touches."""
    for c in PRIORITE + ("m", "1", "2", "3"):
        if c in lues:
            return c
    return None


class Clavier:
    """État physique des touches de direction, seulement si la fenêtre de l'outil a le focus."""

    def __init__(self):
        import ctypes
        self.u = ctypes.windll.user32
        self.fenetre = self.u.GetForegroundWindow()      # la console, au moment où l'opérateur valide
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):      # pas d'« édition rapide » : un clic ne fige rien
            k.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)

    def tenues(self):
        if self.u.GetForegroundWindow() != self.fenetre:
            return set()                                   # focus perdu (Alt-Tab) : comme tout relâché
        return {t for t in DIRECTIONS if self.u.GetAsyncKeyState(ord(t.upper())) & 0x8000}

    def tient(self, touche) -> bool:
        """Une touche précise tenue, fenêtre au premier plan (utilisé par explorer_zones : g)."""
        if self.u.GetForegroundWindow() != self.fenetre:
            return False
        return bool(self.u.GetAsyncKeyState(ord(touche.upper())) & 0x8000)


def _ecrire(dossier, chemin, marques):
    os.makedirs(dossier, exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(dict(origine="releve_moteurs_depuis_depart", pas_par_tour=PAS_PAR_TOUR_EQ5,
                       convention="AD + = côté bouton ouest ; DEC mécanique ancrée à 90° au départ (pôle)",
                       marques=marques), f, ensure_ascii=False, indent=2)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--port", required=True, help="port série de la monture (COM14, /dev/ttyUSB0…)")
    a.add_argument("--sortie", default="releve_butees", help="dossier où écrire le relevé JSON")
    o = a.parse_args(argv)

    print("Départ : contrepoids en bas, tube vers le pôle, embrayages serrés, bouton STOP à portée de main.")
    print("Les câbles doivent avoir du mou dans tous les sens : on s'arrête AVANT qu'ils tirent.")
    input("Entrée quand c'est bon… ")
    m = MontureLX200(o.port)
    if (m.etat_butees() or {}).get("actives"):
        m.fermer()
        print("La carte a déjà des butées actives : elle ne laisserait pas aller plus loin. Pour relever une autre monture, compiler le firmware\n"
              "avec BUTEES_MECA_QUALIFIEES à 0 dans courses.h, relever, écrire les nouvelles limites dans courses.h, puis remettre 1.")
        return 1
    r = ReleveButees(m)
    chemin = os.path.join(o.sortie, datetime.now().strftime("butees_%Y-%m-%d_%H%M.json"))
    print("o/e/n/s À MAINTENIR (relâcher = STOP), ESPACE = STOP, 1/2/3 = 1×/16×/64×, m = marquer, q = quitter")
    print("Ne cliquez pas ailleurs : si la fenêtre perd le focus, la monture s'arrête.")
    clavier = Clavier()
    dernier_affichage = 0.0
    try:
        while True:
            t = _clavier()
            if t == " ":
                r.arret_operateur()
            elif t == "q":
                r.arret_operateur()
                break
            elif t in ("1", "2", "3"):
                r.arret_operateur()
                r.vitesse_x = {"1": 1, "2": 16, "3": 64}[t]
                print(f"\nvitesse {r.vitesse_x}× (tout relâcher puis réappuyer)")
            elif t == "m":
                r.arret_operateur()          # arrêter AVANT de taper la note
                note = input("\nQu'est-ce qui touche ? ")
                mq = r.marquer(note)
                _ecrire(o.sortie, chemin, r.marques)
                print(f"BUTÉE {mq['direction']} : AD {mq['ad_meca_deg']:+.2f}°, DEC {mq['dec_meca_deg']:.2f}° "
                      f"(écrit dans {chemin})")
            r.piloter(clavier.tenues())
            if time.monotonic() - dernier_affichage > 0.3:
                ra, dec = r.angles()
                etat = r.derniere_direction if r.touche_en_cours else ("relâcher" if r.verrou else "arrêt")
                print(f"\rAD {ra:+8.2f}°  DEC {dec:7.2f}°  {r.vitesse_x}×  {etat:<9}", end="", flush=True)
                dernier_affichage = time.monotonic()
            time.sleep(0.03)
    finally:
        r.stop()
        m.fermer()
    if r.marques:
        _ecrire(o.sortie, chemin, r.marques)
        print(f"\nRelevé écrit : {chemin}")

if __name__ == "__main__":
    main()
