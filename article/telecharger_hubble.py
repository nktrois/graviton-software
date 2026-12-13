"""Télécharge depuis l'archive publique MAST (STScI) les images Hubble utilisées dans l'article.

Environ 2,5 Go au total. Les fichiers sont rangés dans GRAVITON_DONNEES (par défaut donnees_hubble/,
non versionné). Un fichier déjà présent n'est pas retéléchargé.

    py -3.11 article/telecharger_hubble.py
"""

import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commun import DONNEES  # noqa: E402

# Programme OPAL (GO 17495), Jupiter : trois séries par date, méthane FQ889N et continuum F631N.
OPAL = {
    "2023-12-10": {
        "FQ889N": ["if9i04kgq", "if9i04khq", "if9i05l0q", "if9i05l1q", "if9i06o4q", "if9i06o5q"],
        "F631N": ["if9i04kbq", "if9i04kjq", "if9i05kqq", "if9i05l3q", "if9i06nzq", "if9i06o7q"],
    },
    "2024-01-12": {
        "FQ889N": ["if9i10eiq", "if9i10ejq", "if9i11eyq", "if9i11f0q", "if9i12ipq", "if9i12iqq"],
        "F631N": ["if9i10eeq", "if9i10elq", "if9i11euq", "if9i11f5q", "if9i12ilq", "if9i12isq"],
    },
    "2024-01-31": {
        "FQ889N": ["if9i13r4q", "if9i13r5q", "if9i14rdq", "if9i14req", "if9i15smq", "if9i15snq"],
        "F631N": ["if9i13r0q", "if9i13r7q", "if9i14r9q", "if9i14rgq", "if9i15skq", "if9i15soq"],
    },
}
# Compositions couleur et méthane (Jupiter 2023-12-10, même série) et Saturne (GO 18102, 2025-09-16).
JUPITER_COULEUR = {"F631N": "if9i04kbq", "F502N": "if9i04kcq", "F395N": "if9i04kdq",
                   "FQ727N": "if9i04kiq", "FQ889N": "if9i04kgq"}
SATURNE = {"F631N": "ifls01g8q", "F547M": "ifls01g9q", "F336W": "ifls01gaq",
           "F689M": "ifls01gbq", "FQ889N": "ifls01g6q"}


def tous():
    ids = set(JUPITER_COULEUR.values()) | set(SATURNE.values())
    for date in OPAL.values():
        for liste in date.values():
            ids.update(liste)
    return sorted(ids)


def main():
    os.makedirs(DONNEES, exist_ok=True)
    for rid in tous():
        chemin = os.path.join(DONNEES, f"{rid}_drz.fits")
        if os.path.isfile(chemin) and os.path.getsize(chemin) > 1_000_000:
            continue
        url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST/product/{rid}_drz.fits"
        print("téléchargement", rid)
        urllib.request.urlretrieve(url, chemin)
    print(len(tous()), "fichiers dans", DONNEES)


if __name__ == "__main__":
    main()
