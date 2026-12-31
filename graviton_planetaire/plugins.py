"""Plugins : fichiers Python déposés dans Documents/Graviton/plugins (ou livrés dans graviton_planetaire/plugins).

Un plugin est un module qui définit :

    NOM = "Mon plugin"
    DESCRIPTION = "Ce qu'il fait, en une phrase."
    VERSION = "1.0"

    def actions(ctx):          # facultatif : boutons sur la page Plugins
        return [("Faire quelque chose", lambda: ...)]

    def page(ctx):             # facultatif : un panneau (QWidget) sur la page Plugins
        ...

    def evenement(ctx, type_, valeur):   # facultatif : appelé quand quelque chose change
        ...      # "connexion", "mode", "profil", "cible", "langue", "pose", "pile", "seeing", "fin_sequence"

`ctx` (Contexte) donne un accès simple au logiciel : profil, cible, caméra, monture, focuser, langue,
journal, messages, ouverture d'une page web. Un plugin qui lève une exception est arrêté et signalé, il
n'emporte pas Graviton. Un plugin est du code Python exécuté sur le PC : n'installer que ceux dont on
connaît la source.
"""

import importlib.util
import os
import traceback

DOSSIER_INTEGRES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plugins")
DOSSIER_UTILISATEUR = os.path.join(os.path.expanduser("~"), "Documents", "Graviton", "plugins")


class Contexte:
    """Ce que Graviton montre aux plugins."""

    def __init__(self, fenetre):
        self._f = fenetre

    def profil(self):
        f = self._f
        return f.profils[f.cb_profil.currentIndex()]

    def mode(self) -> str:
        return self.profil().mode

    def cible(self):
        """(nom, AD en degrés, Déc en degrés) de la cible choisie, ou (nom, None, None)."""
        from .ephemerides import coordonnees_cible
        nom = self._f.cb_cible.currentText()
        try:
            ra, dec = coordonnees_cible(nom, site=self._f._site())
        except Exception:
            ra = dec = None
        return nom, ra, dec

    @property
    def camera(self):
        return self._f.camera

    @property
    def monture(self):
        return self._f.monture

    @property
    def focuser(self):
        return self._f.focuser

    def site(self):
        return self._f.sp_lat.value(), self._f.sp_lon.value()

    def langue(self) -> str:
        from . import langue
        return langue.langue()

    def journal(self, texte: str) -> None:
        self._f._noter("plugin", texte)

    def message(self, texte: str, duree_ms: int = 6000) -> None:
        self._f.statusBar().showMessage(texte, duree_ms)

    def fenetre_capture(self) -> tuple:
        """Taille (largeur, hauteur) de la fenêtre de capture planétaire."""
        return tuple(self._f.roi_capture)

    def definir_fenetre_capture(self, largeur: int, hauteur: int) -> None:
        self._f.definir_fenetre_capture(int(largeur), int(hauteur))

    def ouvrir_url(self, url: str) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl(url))


class Plugin:
    def __init__(self, chemin: str, module=None, erreur: str = ""):
        self.chemin, self.module, self.erreur = chemin, module, erreur
        self.actif = module is not None and not erreur

    @property
    def nom(self) -> str:
        return getattr(self.module, "NOM", os.path.splitext(os.path.basename(self.chemin))[0])

    @property
    def description(self) -> str:
        return getattr(self.module, "DESCRIPTION", "")

    @property
    def version(self) -> str:
        return str(getattr(self.module, "VERSION", ""))

    def appeler(self, fonction: str, *args):
        """Appelle une fonction du plugin ; une erreur le désactive au lieu de faire tomber Graviton."""
        if not self.actif:
            return None
        f = getattr(self.module, fonction, None)
        if f is None:
            return None
        try:
            return f(*args)
        except Exception:
            self.erreur = traceback.format_exc(limit=3)
            self.actif = False
            return None


def charger_plugins(dossiers=None) -> list:
    """Charge chaque fichier .py (hors ceux qui commencent par _) des dossiers de plugins."""
    dossiers = dossiers or [DOSSIER_INTEGRES, DOSSIER_UTILISATEUR]
    plugins, vus = [], set()
    for dossier in dossiers:
        if not os.path.isdir(dossier):
            continue
        for nom in sorted(os.listdir(dossier)):
            if not nom.endswith(".py") or nom.startswith("_") or nom in vus:
                continue
            vus.add(nom)
            chemin = os.path.join(dossier, nom)
            try:
                spec = importlib.util.spec_from_file_location(f"graviton_plugin_{nom[:-3]}", chemin)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                plugins.append(Plugin(chemin, module))
            except Exception:
                plugins.append(Plugin(chemin, None, traceback.format_exc(limit=3)))
    return plugins
