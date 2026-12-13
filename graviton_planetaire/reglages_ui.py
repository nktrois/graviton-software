"""Réglages de l'interface gardés d'un lancement à l'autre (~/.graviton_reglages.json, hors dépôt)."""

import json
import os

from PySide6.QtWidgets import QAbstractButton, QComboBox, QDoubleSpinBox, QLineEdit, QSpinBox

CHEMIN_REGLAGES = os.path.join(os.path.expanduser("~"), ".graviton_reglages.json")

# Widgets de la fenêtre principale à garder (attributs de Fenetre). Ceux qui n'existent pas sont ignorés.
WIDGETS = [
    "mode", "port_foc", "port_mnt", "port_roue", "cb_depart", "chk_couleur", "dll",
    "cb_profil", "sp_focale", "sp_pixel", "ed_astap",
    "expo", "gain", "amplitude", "pas_af", "images",
    "sp_nuit_pose", "sp_nuit_nb", "sp_nuit_dither", "sp_nuit_hfr", "chk_nuit_meridien",
    "chk_nuit_parquer", "chk_nuit_thermique", "chk_nuit_direct",
    "sp_cal_nb", "chk_calibration", "sp_test_amplitude",
    "sp_ser_frames", "chk_roi", "sp_garder", "cb_ap", "cb_drizzle", "cb_langue",
]


def lire(chemin: str = CHEMIN_REGLAGES) -> dict:
    try:
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def lire_widget(w):
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        return w.value()
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, QAbstractButton) and w.isCheckable():
        return w.isChecked()
    if isinstance(w, QLineEdit):
        return w.text()
    return None


def ecrire_widget(w, valeur) -> bool:
    try:
        if isinstance(w, (QSpinBox, QDoubleSpinBox)):
            w.setValue(type(w.value())(valeur))
        elif isinstance(w, QComboBox):
            i = w.findText(str(valeur))
            if i < 0:                     # port COM débranché, profil supprimé : on garde le choix actuel
                return False
            w.setCurrentIndex(i)
        elif isinstance(w, QAbstractButton) and w.isCheckable():
            w.setChecked(bool(valeur))
        elif isinstance(w, QLineEdit):
            w.setText(str(valeur))
        else:
            return False
        return True
    except (TypeError, ValueError):
        return False


def sauver(fenetre, chemin: str = CHEMIN_REGLAGES, noms=WIDGETS) -> dict:
    d = {}
    for nom in noms:
        w = getattr(fenetre, nom, None)
        if w is not None:
            v = lire_widget(w)
            if v is not None:
                d[nom] = v
    try:
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
    except OSError:
        pass
    return d


def restaurer(fenetre, chemin: str = CHEMIN_REGLAGES, noms=WIDGETS) -> int:
    try:
        with open(chemin, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return 0
    n = 0
    for nom in noms:
        w = getattr(fenetre, nom, None)
        if w is not None and nom in d and ecrire_widget(w, d[nom]):
            n += 1
    return n
