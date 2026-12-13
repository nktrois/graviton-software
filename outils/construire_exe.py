"""Construit Graviton.exe (dossier autonome, sans Python à installer) avec PyInstaller.

    python -m pip install pyinstaller
    python outils/construire_exe.py

Résultat : dist/Graviton/Graviton.exe. Le dossier dist/Graviton se copie tel quel (clé USB, portable de
terrain). Restent à installer à part : ASTAP (résolution astrométrique) et le SDK ZWO (ASIStudio).
"""

import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paquets présents sur ce PC mais inutiles à Graviton : on ne les emporte pas.
# Note : matplotlib est conservé (requis par validation_suivi, validation_focuser et nuit_mesure).
EXCLUS = ["tkinter", "pandas", "scipy", "IPython", "jupyter", "notebook", "pytest",
          "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick",
          "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization"]


def construire():
    import PyInstaller.__main__
    sep = os.pathsep
    ressources = os.path.join(RACINE, "graviton_planetaire", "ressources")
    docs = os.path.join(RACINE, "docs")
    args = [
        os.path.join(RACINE, "outils", "lanceur_graviton.py"),
        "--name", "Graviton",
        "--noconfirm", "--clean", "--windowed",
        "--icon", os.path.join(ressources, "icone.ico"),
        "--add-data", f"{ressources}{sep}graviton_planetaire/ressources",
        "--add-data", f"{docs}{sep}docs",
        # lus au démarrage depuis le disque : traduction anglaise et plugins livrés (Muon)
        "--add-data", f"{os.path.join(RACINE, 'graviton_planetaire', 'traductions')}{sep}graviton_planetaire/traductions",
        "--add-data", f"{os.path.join(RACINE, 'graviton_planetaire', 'plugins')}{sep}graviton_planetaire/plugins",
        "--collect-submodules", "graviton_planetaire",
        "--hidden-import", "zwoasi",
        "--distpath", os.path.join(RACINE, "dist"),
        "--workpath", os.path.join(RACINE, "build"),
        "--specpath", os.path.join(RACINE, "build"),
        "--paths", RACINE,
    ]
    for m in EXCLUS:
        args += ["--exclude-module", m]
    PyInstaller.__main__.run(args)
    exe = os.path.join(RACINE, "dist", "Graviton", "Graviton.exe")
    print("\nConstruit :", exe if os.path.isfile(exe) else "ÉCHEC")
    return exe


if __name__ == "__main__":
    sys.exit(0 if os.path.isfile(construire()) else 1)
