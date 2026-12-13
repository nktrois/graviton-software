<p align="center"><img src="docs/demarrage_apercu.gif" width="640" alt="Graviton"></p>

# Graviton — Station d'astrophotographie

*[English](README.md) · Français*

Application de bureau qui pilote le focuser motorisé [Graviton](https://github.com/nktrois/graviton), la monture EQ5 Graviton et une caméra ZWO. CAO et firmwares : [graviton-hardware](https://github.com/nktrois/graviton-hardware).

![Interface Graviton](docs/interface_fr.png)

| Axe DEC de l'EQ5 | Chaîne d'entraînement | Axe AD de l'EQ5 |
| :---: | :---: | :---: |
| ![Axe DEC](docs/figures/materiel_axe_dec.jpg) | ![Chaîne d'entraînement](docs/figures/materiel_eclate.jpg) | ![Axe AD](docs/figures/materiel_axe_ad.jpg) |

*Le [matériel Graviton](https://github.com/nktrois/graviton-hardware) : des NEMA 17 qui tournent directement les vis sans fin de l'EQ5, imprimés en ASA (rendus des vrais fichiers CAO).*

> [!NOTE]
> **Utilisé sur le vrai télescope** (Maksutov 150/1800, EQ5 Graviton, focuser Graviton, ZWO ASI585MC), au banc et
> de jour, pas encore sous le ciel de nuit. Tout le reste tourne sur des simulateurs (318 tests automatiques, dont
> des tests de la monture qui pilotent le vrai firmware ESP32 compilé pour PC). **L'EQ5 n'a pas de butées
> mécaniques : ne laissez jamais un GOTO sans surveillance.**

## Ce qui marche sur le vrai matériel

- **Monture** : pilote LX200 du firmware EQ5 Graviton, deux axes ; raquette, GOTO, suivi, STOP.
- **Focuser** : pilote Moonlite, déplacements à la main et **autofocus complet au contraste**, avec un mode de jour
  pour les scènes qui remplissent l'image (journal : [`docs/ESSAIS_TERRAIN.md`](docs/ESSAIS_TERRAIN.md)).
- **Caméra** : ZWO ASI585MC, aperçu en direct, vidéos SER et poses FITS.
- **Relevé des butées** : [`outils/releve_butees.py`](outils/releve_butees.py), la monture ne bouge que tant
  qu'une touche est tenue.
- **Plugins** : un fichier Python déposé dans `Documents\Graviton\plugins` obtient son panneau et voit la cible,
  le profil, la caméra, la monture et le focuser. Deux plugins sans Internet sont livrés, *Muon Planétaire*
  (taille de la planète en pixels, échantillonnage, Barlow et fenêtre de capture conseillées) et *Muon Ciel
  profond* (taille de l'objet face au champ, mosaïque). Un plugin qui plante est arrêté sans emporter
  l'application (`plugins.py`).

L'application contient aussi des outils qui n'ont tourné que sur des simulateurs et des fichiers FITS NASA/HST
(résolution astrométrique avec ASTAP, autofocus sur étoiles, mise en station, guidage, correction de l'erreur
périodique, empilement, ondelettes, mosaïques, séquenceur, client ASCOM Alpaca). Ils restent dans le code mais sont cachés dans
cette version publique, avec la page Science et le journal labo ; `GRAVITON_EDITION_COMPLETE=1` les montre.

Documentation pas à pas : [`docs/GUIDE_UTILISATION.md`](docs/GUIDE_UTILISATION.md) · Modèles mathématiques & équations : [`docs/METHODOLOGIE_SCIENTIFIQUE.md`](docs/METHODOLOGIE_SCIENTIFIQUE.md).

## Lancer

```bash
pip install -r requirements.txt
python -m graviton_planetaire
```

Ajouter `--sans-intro` pour passer l'animation de démarrage. Choisir **Simulation complète** puis **Connecter** pour tester toute la chaîne sans matériel. Pour le matériel réel : sélectionner les ports COM du focuser Graviton, de l'ESP32 monture et le SDK ZWO (`ASICamera2.dll`).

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

## Citer Graviton

Graviton est en préversion (0.9.0, voir `CHANGELOG.md`). Les métadonnées de citation sont dans
`CITATION.cff` ; le bouton **À propos** du logiciel affiche la version et copie la référence.

## Licence

Plans et code ouverts, **gratuits pour un usage non commercial**. Logiciel sous [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (`LICENSE`). Vous pouvez le construire, le modifier et le partager pour un usage personnel, éducatif ou de recherche. **Le vendre, ou l'utiliser dans un produit commercial, demande mon accord écrit : pour un usage commercial, contactez-moi.**
