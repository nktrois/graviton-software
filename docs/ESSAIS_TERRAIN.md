# Essais sur le terrain

Deux séances de jour, en décembre 2026, avec le Maksutov 150/1800 (sans Barlow), une ZWO ASI585MC et le focuser
Graviton en USB. La monture n'était pas branchée. Cible : des branches d'arbre sur le ciel.

## Premier autofocus

![Deux oiseaux dans les branches, au foyer trouvé](figures/terrain/oiseaux_au_foyer.jpg)

*Pose de 4 ms, image réduite de 3840 à 1600 pixels.*

Lancé deux fois depuis l'interface, l'autofocus s'est arrêté à 14 et 46 pas du foyer, pour une courbe large de 363 pas
à mi-hauteur. Le foyer de référence vient d'un balayage séparé, tous les 50 pas, avec une autre mesure de netteté
(Tenengrad).

![Courbe de référence et positions trouvées par l'autofocus](figures/terrain/courbe_mise_au_point_reference.jpg)

| | Position (pas) | Écart au foyer (pas) |
|---|---|---|
| Foyer de référence | 25 707 | |
| Premier autofocus | 25 753 | +46 |
| Deuxième autofocus | 25 721 | +14 |

![Avant le foyer, au foyer, après le foyer](figures/terrain/intra_sommet_extra.jpg)

Un troisième essai, lancé par un script avec les mêmes réglages, s'est arrêté 1 023 pas trop loin. La mesure de netteté
prévue pour les planètes cherche un objet clair sur un fond sombre ; des branches sur le ciel font l'inverse.

![Mesure de Graviton contre mesure Tenengrad](figures/terrain/limite_mesure_contraste_inverse.jpg)

La case « Cible terrestre de jour » vient de là : l'autofocus mesure alors la netteté sur toute l'image avec Tenengrad.

## Jeu du focuser

Dix balayages, cinq en montant et cinq en descendant, en alternance. Pose de 2 ms, gain 293.

| Mesure | Résultat |
|---|---|
| Foyer de référence | 25 468 ± 3 pas, largeur à mi-hauteur 271 pas |
| Jeu du focuser | 257 ± 20 pas |
| Dérive du foyer pendant la séance | −11,6 ± 1,1 pas par minute |

La dérive vient probablement de la température, qui n'a pas été relevée. L'approche finale de l'autofocus était de 120 pas,
moins que le jeu. Elle est passée à 400 pas.

## Limites de la monture

Une simulation des contacts a donné les limites, et la vraie monture les a longées deux fois, 41 trajets, sans rien toucher : AD de 94,5° à
l'est à 80,5° à l'ouest, DEC de −19,5° à 199,5°, avec des limites plus courtes à certains endroits. Berceau retourné d'un demi-tour sous le tube.
Détails et images : [butées de l'EQ5](https://github.com/nktrois/graviton-hardware/blob/main/hardware/monture/eq5/butees/README.fr.md).

Le firmware 0.4.0 connaît ces limites et s'arrête seul. Cet arrêt est essayé sur PC, pas encore sur la vraie monture.

## Ce qui reste à faire

L'autofocus et le suivi ne sont pas encore validés de nuit. Une première sortie sur la Lune, en décembre, a servi à enregistrer des vidéos,
télescope pointé à la main.
