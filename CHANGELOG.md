# Journal des versions

Les numéros suivent [SemVer](https://semver.org/lang/fr/).

## 0.9.2 (préversion)

- Butées de la monture : avec le firmware 0.4.0, Graviton demande de confirmer la position de départ avant le premier mouvement. Sans cela,
  la carte refuse de bouger.
- Un GOTO, un parcage ou un suivi refusé par la carte dit pourquoi : zone interdite, butée, position de départ à confirmer. Avant,
  Graviton pouvait croire suivre alors que la monture était immobile.
- `outils/releve_butees.py` refuse de partir si la carte a déjà ses butées, et peut toujours passer le pôle.
- Essais ajoutés avec le vrai firmware compilé pour PC. Pas encore essayé avec la vraie carte.

## 0.9.1 (préversion), décembre 2026

Corrections vérifiées par le calcul et en simulation, pas encore sur le ciel.

- Positions du Soleil, de la Lune et des planètes : les jours étaient comptés depuis une mauvaise origine, un jour et demi
  trop tard. La Lune était affichée et pointée à environ 20° de sa place, le Soleil à 1,5°, les planètes de 0,4° à 2° en
  moyenne. Écart restant avec JPL Horizons sur douze dates : 4,2' au pire pour la Lune, 1,9' pour les planètes. Les étoiles
  et le ciel profond n'étaient pas touchés.
- La Lune est calculée depuis le site d'observation, et plus depuis le centre de la Terre (jusqu'à 1° d'écart). Comparée à JPL
  Horizons pour deux observatoires et cinq dates : 2,7' d'écart au pire.
- L'autofocus sur une planète annonçait parfois « Aucun pic visible » alors que le foyer était trouvé.
- Tri des images d'une vidéo : nouvelle mesure de netteté, meilleure sur les astres sombres et plus rapide.
- Le logiciel ne garde que la monture, le focuser, la caméra et les outils courants d'une séance.
- Le journal de la nuit (images, guidage, autofocus, moteurs en CSV) se coche dans la barre du haut.

Limite connue : le recalage des couleurs d'une planète peut laisser 1 à 1,6 pixel entre le rouge et le bleu, sur environ 5 au
départ (simulation).

## 0.9.0 (préversion), décembre 2026

Première version publique.

- Focuser (protocole Moonlite), monture EQ5 Graviton (LX200), caméras ZWO : aperçu, vidéos SER, poses FITS.
- Autofocus au contraste, essayé de jour sur le vrai télescope : 14 et 46 pas du foyer. Jeu du focuser mesuré à 257 ± 20 pas,
  approche finale passée à 400 pas. Détails dans `docs/ESSAIS_TERRAIN.md`.
- Case « Cible terrestre de jour » pour une scène qui remplit l'image.
- `outils/releve_butees.py` : relevé des limites de la monture, touche tenue.
- La monture s'arrête si Graviton cesse de confirmer un mouvement à la raquette (plantage, USB débranché).
- Interface en français et en anglais, plugins.
