"""Liste les textes fixes de l'interface (libellés, boutons, bulles d'aide, menus) pour la traduction.

    python outils/extraire_textes.py            # affiche le nombre de textes et ceux sans traduction
    python outils/extraire_textes.py --ecrire   # ajoute les textes manquants (à traduire) à traductions/en.json
"""

import ast
import json
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAQUET = os.path.join(RACINE, "graviton_planetaire")
FICHIER_EN = os.path.join(PAQUET, "traductions", "en.json")

CONSTRUCTEURS = {"QLabel", "QPushButton", "QCheckBox", "QGroupBox", "QRadioButton", "QListWidgetItem",
                 "QTableWidgetItem", "QAction", "tr"}
METHODES = {"setText", "setToolTip", "setWindowTitle", "setTitle", "addItem", "addItems", "setPlaceholderText",
            "setSuffix", "setPrefix", "setHorizontalHeaderLabels", "showMessage", "setTabText", "addRow",
            "setStatusTip", "setSpecialValueText", "warning", "information", "question", "critical",
            "_confirmer"}


def _textes_appel(noeud):
    f = noeud.func
    nom = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
    if nom not in CONSTRUCTEURS and nom not in METHODES:
        return []
    out = []
    for arg in noeud.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            out.append(arg.value)
        elif isinstance(arg, ast.JoinedStr):
            # Message composé : modèle à trous, « {} » à la place de chaque valeur.
            morceaux = [v.value if isinstance(v, ast.Constant) else "{}" for v in arg.values]
            modele = "".join(morceaux)
            fixe = modele.replace("{}", "")
            if sum(c.isalpha() for c in fixe) >= 3 and "{}" in modele:
                out.append(modele)
        elif isinstance(arg, (ast.List, ast.Tuple)):
            out += [e.value for e in arg.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return out


def textes_interface() -> list[str]:
    vus = []
    fichiers = [os.path.join(PAQUET, n) for n in sorted(os.listdir(PAQUET)) if n.endswith(".py")]
    dossier_plugins = os.path.join(PAQUET, "plugins")
    fichiers += [os.path.join(dossier_plugins, n) for n in sorted(os.listdir(dossier_plugins)) if n.endswith(".py")]
    for chemin in fichiers:
        arbre = ast.parse(open(chemin, encoding="utf-8").read())
        for n in ast.walk(arbre):
            if isinstance(n, ast.Call):
                for t in _textes_appel(n):
                    t = t.strip()
                    if t and any(c.isalpha() for c in t) and t not in vus:
                        vus.append(t)
    return vus


if __name__ == "__main__":
    textes = textes_interface()
    try:
        en = json.load(open(FICHIER_EN, encoding="utf-8"))
    except (OSError, ValueError):
        en = {}
    manquants = [t for t in textes if t not in en]
    print(f"{len(textes)} textes d'interface, {len(manquants)} sans traduction anglaise")
    if "--ecrire" in sys.argv:
        os.makedirs(os.path.dirname(FICHIER_EN), exist_ok=True)
        for t in manquants:
            en[t] = ""
        json.dump(en, open(FICHIER_EN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
