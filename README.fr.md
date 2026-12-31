<p align="center"><img src="docs/demarrage_apercu.gif" width="640" alt="Graviton"></p>

# Graviton, le logiciel

*[English](README.md) · Français*

Application de bureau qui pilote le focuser motorisé [Graviton](https://github.com/nktrois/graviton), la monture EQ5 Graviton et une caméra ZWO. CAO et firmwares : [graviton-hardware](https://github.com/nktrois/graviton-hardware).

![Interface Graviton](docs/interface_fr.png)

| Axe DEC de l'EQ5 | Chaîne d'entraînement | Axe AD de l'EQ5 |
| :---: | :---: | :---: |
| ![Axe DEC](docs/figures/materiel_axe_dec.jpg) | ![Chaîne d'entraînement](docs/figures/materiel_eclate.jpg) | ![Axe AD](docs/figures/materiel_axe_ad.jpg) |

*Le [matériel Graviton](https://github.com/nktrois/graviton-hardware) : des NEMA 17 qui tournent directement les vis sans fin de l'EQ5, imprimés en ASA (rendus des vrais fichiers CAO).*

> [!NOTE]
> Utilisé sur le vrai télescope (Maksutov 150/1800, EQ5 Graviton, focuser Graviton, ZWO ASI585MC) au banc et de jour,
> plus une nuit sur la Lune, télescope pointé à la main. Le suivi et l'autofocus ne sont pas encore validés de nuit.
> Les 171 tests automatiques tournent sur des simulateurs ; ceux de la monture pilotent le vrai firmware ESP32 compilé
> pour PC. **L'EQ5 n'a pas de butées mécaniques, et les butées du firmware sont celles de ma monture : ne laissez jamais un GOTO sans
> surveillance.**

## Ce qui marche sur le vrai matériel

- **Monture** : pilote LX200 du firmware EQ5 Graviton, deux axes ; raquette, GOTO, suivi, STOP.
- **Focuser** : pilote Moonlite, déplacements à la main et autofocus au contraste, avec un mode de jour
  pour les scènes qui remplissent l'image (journal : [`docs/ESSAIS_TERRAIN.md`](docs/ESSAIS_TERRAIN.md)).
- **Caméra** : ZWO ASI585MC, aperçu en direct, vidéos SER et poses FITS.
- **Relevé des butées** : [`outils/releve_butees.py`](outils/releve_butees.py), la monture ne bouge que tant
  qu'une touche est tenue.
- **Plugins** : un fichier Python déposé dans `Documents\Graviton\plugins` obtient son panneau et voit la cible,
  le profil, la caméra, la monture et le focuser. Deux plugins sans Internet sont livrés, *Muon Planétaire*
  (taille de la planète en pixels, échantillonnage, Barlow et fenêtre de capture conseillées) et *Muon Ciel
  profond* (taille de l'objet face au champ, mosaïque). Un plugin qui plante est arrêté sans emporter
  l'application (`plugins.py`).

Le reste n'a tourné que sur des simulateurs et des fichiers d'exemple : centrage avec ASTAP, autofocus sur étoiles, mise
en station, guidage, empilement, ondelettes, mosaïques et suites de captures.

Documentation pas à pas : [`docs/GUIDE_UTILISATION.md`](docs/GUIDE_UTILISATION.md).

## Lancer

```bash
pip install -r requirements.txt
python -m graviton_planetaire
```

Ajouter `--sans-intro` pour passer l'animation de démarrage. Choisir **Simulation complète** puis **Connecter** pour tout essayer sans matériel. Pour le matériel réel : sélectionner les ports COM du focuser Graviton, de l'ESP32 monture et le SDK ZWO (`ASICamera2.dll`).

### En logiciel Windows (Graviton.exe)

```bash
pip install pyinstaller
python outils/construire_exe.py
```

Donne `dist/Graviton/Graviton.exe`, un dossier autonome (environ 260 Mo) qui se lance sans Python et se copie tel quel sur un autre PC ou une clé USB. Les captures vont dans `Documents\Graviton`. ASTAP et le SDK ZWO (ASIStudio) restent à installer à part.

## Tests

```bash
python -m unittest discover -s tests -v
```

Environ cinq minutes. Les tests de la monture demandent `g++` et une copie de graviton-hardware à côté de ce dossier,
sinon ils sont sautés.

## Citer Graviton

Graviton est en préversion (0.9.2, voir `CHANGELOG.md`). Les métadonnées de citation sont dans
`CITATION.cff` ; le bouton **À propos** du logiciel affiche la version et copie la référence.

## Licence

Gratuit pour un usage non commercial, sous [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (`LICENSE`). Vous pouvez le construire, le modifier et le partager pour un usage personnel, éducatif ou de recherche. Le vendre, ou l'utiliser dans un produit commercial, demande mon accord écrit : contactez-moi.
