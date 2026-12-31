# Guide d'utilisation

Graviton pilote le focuser, la monture EQ5 et une caméra ZWO depuis un PC sous Windows. Tout s'essaie aussi sans
matériel, en simulation.

Ont servi sur le vrai télescope : la connexion, la raquette, le focuser, l'autofocus sur une scène de
jour, l'aperçu et les vidéos SER. Le reste (centrage par ASTAP, mise en station, guidage, nuit complète, mosaïque,
empilement) n'a tourné qu'en simulation.

## Lancer

```powershell
python -m graviton_planetaire
```

`--sans-intro` passe l'animation de démarrage.

## Se connecter

Page Équipement. Choisir un mode, puis cliquer sur Connecter :

- Simulation complète : rien à brancher, pour découvrir le logiciel.
- Focuser réel et le reste simulé.
- Matériel réel : port du focuser, port de la monture (9600 bauds) et fichier `ASICamera2.dll` de ZWO.

Avant le premier mouvement de la vraie monture, une fenêtre demande de vérifier les moteurs, les embrayages, la place
autour du tube et la position de départ. Le bouton « Test des moteurs » fait ensuite tourner chaque axe de 2° et
revenir, puis bouge le focuser de 200 pas.

Avec le firmware 0.4.0, une deuxième question demande si la monture est exactement en position de départ : les butées de la carte se
comptent depuis là. Ces butées sont celles de ma monture, pas forcément de la vôtre. Rester à côté pendant chaque GOTO, la main sur le STOP.

## La fenêtre

- À gauche, les pages, dans l'ordre d'une séance.
- Au centre, l'image de la caméra, l'histogramme et trois courbes : netteté, autofocus, erreur de suivi.
- À droite, toujours visibles, la raquette de la monture et les boutons du focuser.
- En haut, le choix planétaire ou ciel profond et le profil (télescope et caméra).

À la raquette, 16× ne fait tourner l'axe que de 4′ par seconde. Prendre 64× pour voir le tube bouger.

## Faire la mise au point

1. Viser la cible et régler la pose pour ne pas saturer.
2. S'approcher du foyer à la main avec les boutons de pas.
3. Cliquer sur Autofocus. Le focuser balaie large, puis fin, et revient au meilleur point en arrivant toujours du
   même côté, à cause du jeu de la molette.

De jour, sur des arbres ou un toit, cocher « Cible terrestre de jour » : la netteté est mesurée sur toute l'image.

## Enregistrer

Page Capture. En planétaire, vidéo SER, avec une fenêtre réduite autour de la planète pour aller plus vite. En ciel
profond, poses en FITS 16 bits. Les fichiers vont dans `captures/`, ou dans `Documents\Graviton` avec Graviton.exe.

## Viser

La page Ciel ce soir liste les objets levés, avec leur hauteur. Entrer d'abord le site (latitude et longitude) : il
reste sur le PC et sert aussi à placer la Lune, qui se décale d'un degré selon l'endroit d'où on la regarde.

Un GOTO est refusé à moins de 10° du Soleil ou sous l'horizon. Les chocs entre les moteurs et la monture
sont évités par les butées de la carte, si elles correspondent à votre montage : sinon, relever les vôtres avec `outils/releve_butees.py`.

## Plugins

Un fichier Python posé dans `Documents\Graviton\plugins` obtient son panneau. Deux exemples sont fournis : Muon
Planétaire (taille de la planète en pixels, Barlow conseillée) et Muon Ciel profond (taille de l'objet dans le champ).

## Réglages

Les réglages sont gardés d'un lancement à l'autre dans `~/.graviton_reglages.json`, et les profils dans
`~/.graviton_profils.json`. L'interface existe en français et en anglais (page Équipement).
