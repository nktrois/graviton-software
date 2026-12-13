# Essais sur le terrain

Journal des essais de Graviton sur le vrai matériel, dans l'ordre. Chaque essai donne le matériel, les
chiffres, ce qui marche, ce qui reste à prouver, et la passation pour la séance suivante. Le déroulé
prévu des séances est dans [`PROTOCOLE_TERRAIN.md`](PROTOCOLE_TERRAIN.md).

## Deuxième essai — jeu du focuser et mesure de netteté de jour

Même matériel (Maksutov 150/1800, ASI585MC, focuser Graviton en USB), mêmes branches nues, ciel gris
couvert, vers midi. Pose 2 ms, gain 293. Monture non branchée.

### Chiffres

| Mesure | Résultat |
|---|---|
| Foyer de référence (Tenengrad, balayage fin ±1500 pas, pas de 50) | 25 468 ± 3 pas, largeur à mi-hauteur 271 pas, contraste ×85 |
| **Jeu du focuser** (5 balayages montants et 5 descendants alternés) | **257 ± 20 pas** |
| Dérive du foyer pendant la séance | −11,6 ± 1,1 pas/min (thermique probable, air non mesuré) |
| Mise au point à la main | 98 pas sous le foyer de référence |

Le jeu est tiré d'un ajustement commun `foyer = a + b·t + jeu·[descendant]` : l'alternance des sens fait
que la dérive du foyer pèse autant sur les deux, et l'ajustement la retire. L'écart brut entre les moyennes
montante et descendante (293 ± 73 pas) va dans le même sens. Conséquence : l'approche finale de l'autofocus,
qui était de 120 pas, ne rattrapait pas tout le jeu. Elle passe à 400 pas.

### La mesure planétaire ne convient pas à une scène qui remplit le champ

La séance testait l'image inversée (branches claires sur fond sombre) avant la mesure planétaire. Sur
793 points de balayage, cette mesure n'a aucun lien avec la netteté (corrélation −0,06 avec Tenengrad,
0,40 sans inversion). Sur les images enregistrées, la détection d'objet de la mesure prend **toute
l'image** une fois inversée, au foyer comme hors foyer : il ne reste plus de fond pour estimer le bruit.
La luminosité n'y est pour rien (corrélation proche de 0).

D'où la case **« Cible terrestre de jour »** : l'autofocus mesure alors la netteté sur toute l'image avec
Tenengrad, la mesure de référence de ces deux séances, qui a donné une courbe nette à chaque balayage.
L'affichage en négatif reste disponible pour l'œil, sans effet sur la mesure.

### Butées de la monture

L'EQ5 avec ses blocs moteurs peut toucher avant ses propres arrêts. Relevé fait aux moteurs, sans
rapporteur, avec `outils/releve_butees.py` (tube et contrepoids montés, suivi coupé, 16× au plus), en
partant de la position de départ (contrepoids en bas, tube au pôle).

| AD mécanique | DEC mécanique | Ce qui touche |
|---|---|---|
| −80,8° | 90° (pôle) | butée est : tube très proche du moteur AD |
| +65,0° | 90° (pôle) | butée ouest : moteur et support DEC à quelques mm du bouton d'embrayage AD |
| −31° à −55° | 75° à 82° | zone combinée : le moteur DEC touche le moteur AD (4 marques) |

AD positive = côté du bouton ouest. La zone combinée dépend des deux axes : des limites axe par axe ne la
décrivent pas, et un GOTO qui bouge les deux axes ensemble peut la traverser. Non relevés : la DEC
sous 75°, le côté au-delà du pôle et le bord bas de la zone.

**Sécurité de l'outil.** Une première version lançait un mouvement continu à 64× jusqu'à une deuxième
touche ; le mouvement a continué après le relâchement et des câbles ont été arrachés. Le pilote
reconfirmait le mouvement au firmware toutes les 0,4 s, ce qui annulait l'homme mort du firmware.
L'outil ne bouge plus que tant qu'une seule touche de direction est tenue, reconfirme lui-même (outil
figé : le firmware s'arrête en 0,5 s), exige de tout relâcher après chaque arrêt et coupe un mouvement au
bout de 8 s. C'est testé contre le firmware compilé pour PC, en comptant les pas émis.

## Premier essai — premier autofocus sur matériel réel, de jour

![Deux oiseaux dans les branches, image prise au foyer trouvé](figures/terrain_2026-12-12/oiseaux_au_foyer.jpg)

*Image au sommet de la courbe de mise au point (ASI585MC, pose 4 ms, réduite de 3840 à 1600 px) : deux
oiseaux posés dans l'arbre, plumage moucheté visible.*

**Résultat : l'autofocus de Graviton fait la mise au point sur le vrai matériel.** Lancé deux fois
depuis l'interface sur des branches d'arbre, il s'est posé à 14 et 46 pas du vrai foyer, pour une courbe
de 363 pas de large à mi-hauteur. Toute la chaîne fonctionne : caméra ZWO, focuser Graviton en USB,
balayage, ajustement de la courbe, retour au foyer avec rattrapage de jeu.

### Matériel et réglages

| | |
|---|---|
| Tube | Maksutov 150/1800, F/12 (sans Barlow) |
| Caméra | ZWO ASI585MC, 3840 × 2160, vidéo 8 bits, pose 4 ms, gain 328 |
| Focuser | Graviton (ESP32-C6, protocole Moonlite) en USB (CH343) |
| Monture | non branchée (EQ5 simulée dans l'interface) |
| Logiciel | Graviton 0.9.0, branche `vitesse-max`, commit `c22b31d`, Windows 11 |
| Autofocus | contraste « disque planétaire », amplitude ± 1200 pas, pas 150, 8 images par point, puis balayage fin |
| Cible | branches d'un arbre sur le ciel, fin d'après-midi (vers 15 h 40), vent léger, lumière qui baissait |

### Chiffres

Référence : balayage fin indépendant de 24 900 à 26 500 par pas de 50 (approche toujours par le bas,
4 images par point), avec une mesure de netteté Tenengrad (gradient sur l'image réduite ×4, normalisé par
la luminosité). Contraste ×12,5 entre le sommet et les bords.

![Courbe de mise au point de référence et positions trouvées par l'autofocus](figures/terrain_2026-12-12/courbe_mise_au_point_reference.jpg)

| | Position (pas) | Écart au sommet | Écart / largeur à mi-hauteur |
|---|---|---|---|
| **Sommet de référence (ajusté)** | **25 707** | — | largeur à mi-hauteur : **363 pas** |
| Autofocus interface n°1 | 25 753 | +46 | 0,13 |
| Autofocus interface n°2 | 25 721 | +14 | 0,04 |

Les deux autofocus tombent à 32 pas l'un de l'autre, tous deux dans la tolérance de mise au point.
Netteté affichée avant / après le premier : 37,1 → 72,9.

![Intra-focale, sommet, extra-focale, même étirement](figures/terrain_2026-12-12/intra_sommet_extra.jpg)

![L'interface après le 2e autofocus : courbe en cloche ajustée, oiseau à gauche de l'image](figures/terrain_2026-12-12/interface_autofocus_oiseau.jpg)

### Limite observée : cible sombre sur fond clair

La mesure de netteté planétaire (`nettete.py`) est conçue pour un objet clair sur fond sombre : elle mesure
le contraste « zone détectée moins fond » et vaut 0 quand la cible est plus sombre que le fond. Sur des
branches sur le ciel, elle est instable : sur le balayage de référence, 12 points nuls sur 33 et
corrélation de −0,08 avec la mesure Tenengrad. Une troisième course, lancée par script avec le même
algorithme (`autofocus_complet`) et les mêmes réglages, s'est arrêtée à 26 730, soit 1 023 pas trop
loin.

![Course scriptée : mesure Graviton contre mesure Tenengrad](figures/terrain_2026-12-12/limite_mesure_contraste_inverse.jpg)

Sur une planète, la Lune ou une étoile, le contraste est dans le bon sens : c'est le cas prévu, à
vérifier de nuit. On ne sait pas encore pourquoi les deux essais lancés depuis l'interface ont réussi et
la course scriptée non. Piste d'amélioration : rendre la mesure insensible au sens du contraste.

### Ce qui est prouvé, ce qui ne l'est pas encore

- **Prouvé :** la chaîne complète d'autofocus fonctionne sur le vrai matériel, et elle est reproductible
  (deux essais à 32 pas l'un de l'autre, dans la tolérance d'une référence mesurée indépendamment).
- **Pas encore prouvé :** la fiabilité sur le ciel (une seule séance, deux essais réussis sur trois, et
  aucun de nuit) et sur les cibles sombres sur fond clair.

### Incidents et réglages en cours de séance

- **Pas de mise au point à 20 m :** sur une première cible à environ 20 m, l'image restait un dégradé sans
  détail. Avec 1 800 mm de focale, le foyer recule d'environ f²/d ≈ 16 cm à cette distance, et le champ ne
  couvre qu'une dizaine de centimètres. Il faut viser plus loin.
- **Butée logicielle à 0 :** Graviton borne le focuser entre 0 et 60 000 pas, et ce 0 n'est que le zéro du
  compteur. Le compteur a été recalé à 30 000 sans mouvement (commande Moonlite `SP`). Les positions
  ci-dessus sont dans ce repère. L'interface n'a pas encore de bouton pour ce recalage.
- **Commande ignorée pendant un mouvement :** un « −10 » envoyé pendant que le focuser bougeait encore a
  été ignoré ; renvoyé à l'arrêt, il est passé.
- **Pas de journal labo :** la case « Journal labo » était décochée, donc les deux autofocus de l'interface
  n'ont pas été journalisés point par point. Leurs positions viennent des captures d'écran.

### Données

Le dossier complet (environ 2 Go, hors dépôt) est sur le PC de terrain, dans
`Documents\Graviton\article\autofocus_jour_2026-12-12\`. Il contient :

- les points de chaque balayage (CSV) et les résultats (JSON) ;
- une image pleine résolution par position, 30 images au foyer et 3 poses brutes 16 bits (Bayer RGGB) ;
- les images intra et extra-focales, les captures d'écran de l'interface ;
- les scripts d'acquisition et de figures, et un `LISEZMOI.md`.

### Passation pour la séance de ce soir (étoile brillante, Barlow possible)

1. **Cocher « Journal labo »** avant le premier autofocus.
2. **Avec une Barlow :** la profondeur de foyer croît comme le carré du rapport F/D. Avec une Barlow ×2
   (F/24), la courbe s'élargit d'environ ×4 et le foyer se décale de plusieurs milliers de pas. Faire
   d'abord une mise au point grossière à la main, et augmenter l'amplitude de l'autofocus si la courbe
   sort du balayage.
3. **Mode ciel profond pour une étoile :** l'autofocus passe par le HFR et une courbe en V (mesure
   différente de celle d'aujourd'hui). En planétaire, il passe par le contraste du disque.
4. **Répétabilité :** lancer **5 à 10 autofocus** de suite sans rien toucher, puis faire un balayage fin de
   référence (`balayage_fin.py`, dans le dossier de données) pour mesurer l'écart de chacun au vrai
   foyer.
5. **Suivi et monture :** suivre `PROTOCOLE_TERRAIN.md`, étapes 1 et 2, et rapporter les dossiers
   `Documents/Graviton/captures/labo_…`.
6. Si le focuser semble bloqué près de 0, c'est la butée logicielle : recaler le compteur (voir plus haut).
