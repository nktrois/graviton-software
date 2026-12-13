"""Langue de l'interface : français (langue d'écriture du logiciel) ou anglais.

Les textes restent écrits en français dans le code ; `traductions/en.json` donne leur version anglaise
(`outils/extraire_textes.py` liste ceux qui manquent). `installer()` fait passer par la traduction tous
les textes affichés ensuite (setText, bulles d'aide, messages d'état…) ; `appliquer(fenetre)` traduit ce
qui est déjà affiché, dans un sens ou dans l'autre, à partir du français gardé à côté. Les menus
déroulants affichent la traduction mais `currentText()` et `findText()` continuent de parler français :
le code qui compare des libellés ne voit pas la différence.
"""

import json
import os
import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QComboBox, QGroupBox, QLabel, QLineEdit, QListWidget, QMessageBox, QStatusBar,
                               QTableWidget, QTabWidget, QWidget)

DOSSIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traductions")
LANGUES = {"fr": "Français", "en": "English"}
ROLE_FR = Qt.UserRole + 7

_etat = {"langue": "fr", "en": None, "modeles": None}


def langue() -> str:
    return _etat["langue"]


def _dictionnaire() -> dict:
    if _etat["en"] is None:
        try:
            with open(os.path.join(DOSSIER, "en.json"), encoding="utf-8") as f:
                _etat["en"] = {k: v for k, v in json.load(f).items() if v}
        except (OSError, ValueError):
            _etat["en"] = {}
    return _etat["en"]


def tr(texte: str) -> str:
    """Traduction d'un texte français (inchangé s'il n'a pas de traduction ou si la langue est le français)."""
    if _etat["langue"] != "en" or not isinstance(texte, str) or not texte:
        return texte
    d = _dictionnaire()
    t = d.get(texte)
    if t is None:
        t = d.get(texte.strip())
    if t is None:
        t = _par_modele(texte)
    return t if t is not None else texte


def _modeles():
    """Entrées à trous (« {} images perdues ») : messages composés avec des valeurs."""
    if _etat["modeles"] is None:
        liste = []
        for fr, en in _dictionnaire().items():
            if "{}" in fr and en.count("{}") == fr.count("{}"):
                motif = "^" + "(.*?)".join(re.escape(m) for m in fr.split("{}")) + "$"
                liste.append((len(fr), re.compile(motif, re.S), en))
        liste.sort(key=lambda e: -e[0])               # le modèle le plus précis d'abord
        _etat["modeles"] = [(m, en) for _, m, en in liste]
    return _etat["modeles"]


def _par_modele(texte: str):
    for motif, en in _modeles():
        r = motif.match(texte)
        if r:
            valeurs = iter(tr(v) for v in r.groups())   # une valeur peut être elle-même un texte connu
            return re.sub(r"\{\}", lambda _: next(valeurs), en)
    return None


def tr_resume(texte: str) -> str:
    """Ligne d'infos du profil : quelques mots à remplacer dans un texte composé."""
    if _etat["langue"] != "en":
        return texte
    for fr, en in (("champ ", "field "), ("pouvoir séparateur ", "resolving power ")):
        texte = texte.replace(fr, en)
    return texte


def definir_langue(code: str) -> None:
    _etat["langue"] = code if code in LANGUES else "fr"


# ---------- textes affichés après coup : on garde le français, on montre la traduction ----------

_METHODES = [(QLabel, "setText"), (QAbstractButton, "setText"), (QGroupBox, "setTitle"),
             (QWidget, "setToolTip"), (QWidget, "setWindowTitle"), (QLineEdit, "setPlaceholderText")]
_installe = []


def installer() -> None:
    if _installe:
        return
    for cls, nom in _METHODES:
        origine = getattr(cls, nom)

        def remplacant(self, texte, *args, _origine=origine, _nom=nom, **kw):
            if isinstance(texte, str):
                self.setProperty("_fr_" + _nom, texte)
                texte = tr(texte)
            return _origine(self, texte, *args, **kw)
        setattr(cls, nom, remplacant)
        _installe.append((cls, nom, origine))

    montrer = QStatusBar.showMessage
    QStatusBar.showMessage = lambda self, texte, *a, **k: montrer(self, tr(texte), *a, **k)
    _installe.append((QStatusBar, "showMessage", montrer))

    # Fenêtres de message : titre et texte traduits.
    for nom in ("warning", "information", "question", "critical"):
        origine = getattr(QMessageBox, nom)

        def boite(parent, titre, texte, *a, _origine=origine, **k):
            return _origine(parent, tr(titre), tr(texte), *a, **k)
        setattr(QMessageBox, nom, staticmethod(boite))
        _installe.append((QMessageBox, nom, origine))

    # Menus déroulants : texte affiché traduit, français gardé dans une donnée de l'élément.
    ajouter, ajouter_liste = QComboBox.addItem, QComboBox.addItems
    texte_courant, chercher, texte_element = QComboBox.currentText, QComboBox.findText, QComboBox.itemText

    def add_item(self, *args, **kw):
        if args and isinstance(args[0], str) and len(args) == 1 and not kw:
            ajouter(self, tr(args[0]))
            self.setItemData(self.count() - 1, args[0], ROLE_FR)
            return
        ajouter(self, *args, **kw)

    def add_items(self, textes):
        for t in textes:
            add_item(self, t)

    def current_text(self):
        fr = self.itemData(self.currentIndex(), ROLE_FR)
        return fr if isinstance(fr, str) else texte_courant(self)

    def find_text(self, texte, *args, **kw):
        for i in range(self.count()):
            if self.itemData(i, ROLE_FR) == texte:
                return i
        return chercher(self, texte, *args, **kw)

    def item_text(self, i):
        fr = self.itemData(i, ROLE_FR)
        return fr if isinstance(fr, str) else texte_element(self, i)

    for nom, neuf, ancien in (("addItem", add_item, ajouter), ("addItems", add_items, ajouter_liste),
                              ("currentText", current_text, texte_courant), ("findText", find_text, chercher),
                              ("itemText", item_text, texte_element)):
        setattr(QComboBox, nom, neuf)
        _installe.append((QComboBox, nom, ancien))


def _retraduire_proprietes(w: QWidget, propriete: str, lire, ecrire) -> None:
    fr = w.property("_fr_" + propriete)
    if not isinstance(fr, str):
        fr = lire()
        if not isinstance(fr, str) or not fr:
            return
        w.setProperty("_fr_" + propriete, fr)
    ecrire(tr(fr))


def appliquer(racine: QWidget) -> None:
    """Traduit (ou remet en français) tout ce qui est déjà affiché sous `racine`."""
    widgets = [racine] + racine.findChildren(QWidget)
    for w in widgets:
        base = type(w).__mro__
        if QLabel in base:
            _retraduire_proprietes(w, "setText", w.text, lambda t, w=w: _ecrire(w, QLabel, "setText", t))
        elif QAbstractButton in base:
            _retraduire_proprietes(w, "setText", w.text, lambda t, w=w: _ecrire(w, QAbstractButton, "setText", t))
        if QGroupBox in base:
            _retraduire_proprietes(w, "setTitle", w.title, lambda t, w=w: _ecrire(w, QGroupBox, "setTitle", t))
        if QLineEdit in base:
            _retraduire_proprietes(w, "setPlaceholderText", w.placeholderText,
                                   lambda t, w=w: _ecrire(w, QLineEdit, "setPlaceholderText", t))
        if w.toolTip():
            _retraduire_proprietes(w, "setToolTip", w.toolTip, lambda t, w=w: _ecrire(w, QWidget, "setToolTip", t))
        if QAbstractSpinBox in base and hasattr(w, "prefix"):
            for nom, lire, ecrire in (("prefix", w.prefix, w.setPrefix), ("suffix", w.suffix, w.setSuffix)):
                cle = "_fr_" + nom
                fr = w.property(cle)
                if not isinstance(fr, str):
                    fr = lire()
                    w.setProperty(cle, fr)
                if fr.strip():
                    ecrire(_traduire_bord(fr))
        if QComboBox in base:
            for i in range(w.count()):
                fr = w.itemData(i, ROLE_FR)
                if not isinstance(fr, str):
                    fr = _origine(QComboBox, "itemText")(w, i)
                    if not fr:
                        continue
                    w.setItemData(i, fr, ROLE_FR)
                w.setItemText(i, tr(fr))
        if QTableWidget in base:
            for j in range(w.columnCount()):
                it = w.horizontalHeaderItem(j)
                if it is not None:
                    fr = it.data(ROLE_FR)
                    if not isinstance(fr, str):
                        fr = it.text()
                        it.setData(ROLE_FR, fr)
                    it.setText(tr(fr))
        if QListWidget in base and w.property("_traduire_elements"):
            for j in range(w.count()):
                it = w.item(j)
                fr = it.data(ROLE_FR)
                if not isinstance(fr, str):
                    fr = it.text()
                    it.setData(ROLE_FR, fr)
                    it.setData(ROLE_FR + 1, it.toolTip())
                it.setText(tr(fr))
                aide = it.data(ROLE_FR + 1)
                if aide:
                    it.setToolTip(tr(aide))
        if QTabWidget in base:
            for j in range(w.count()):
                cle = f"_fr_onglet_{j}"
                fr = w.property(cle)
                if not isinstance(fr, str):
                    fr = w.tabText(j)
                    w.setProperty(cle, fr)
                w.setTabText(j, tr(fr))
    if racine.isWindow():
        fr = racine.property("_fr_setWindowTitle")
        if not isinstance(fr, str):
            fr = racine.windowTitle()
            racine.setProperty("_fr_setWindowTitle", fr)
        _ecrire(racine, QWidget, "setWindowTitle", tr(fr))


def _traduire_bord(texte: str) -> str:
    """Préfixe ou suffixe d'un compteur (« dither toutes les », « poses max ») : on garde les espaces."""
    coeur = texte.strip()
    t = tr(coeur)
    return texte.replace(coeur, t) if coeur else texte


def _origine(cls, nom):
    for c, n, o in _installe:
        if c is cls and n == nom:
            return o
    return None


def _ecrire(w, cls, nom, texte):
    """Écrit le texte sans repasser par la traduction (le français d'origine est déjà gardé)."""
    o = _origine(cls, nom)
    (o or getattr(cls, nom))(w, texte)
