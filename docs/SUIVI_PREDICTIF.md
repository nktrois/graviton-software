# Suivi prédictif sur une caméra (ReseauPEC)

> **Tous les chiffres de cette note viennent de simulations** (`graviton_planetaire/pec_simulation.py`).
> Ils servent à choisir et régler l'algorithme. Ils ne remplacent pas les mesures sur la monture,
> qui se font avec la campagne « article Méthode » de Graviton Lab.

## Ce qui a changé

| | Première version | Deuxième version |
|---|---|---|
| Période de la vis | 600 s | 86 164,09 s / 144 = **598,36 s** (une dent par tour de vis) |
| Partie linéaire | dérive + fondamental | dérive + **jusqu'à 4 harmoniques** (selon la durée observée) |
| Réseau | 1 MLP 8→16→1 | **ensemble de 5 MLP** 12→16→1 (phase de la vis + cycle électrique du moteur) |
| Données d'entraînement | série brute | **repliée par phase** dès 1,5 tour (bruit de seeing divisé par ~3) |
| Acceptation du réseau | sur les données d'entraînement | sur des **données non vues** (tours impairs, ou blocs entrelacés) |
| Incertitude | aucune | désaccord entre les 5 membres ; correction **atténuée** là où ils divergent |
| Commande `:Tc#` | vitesse instantanée | **vitesse moyenne sur la seconde suivante** |
| Pendant le suivi | pente seule, ajustée sur des écarts bruités | **filtre de Kalman** : décalage, dérive, **courbure**, harmoniques et poids du réseau |
| Recalage de phase | 12 s | **40 % d'un tour** (4 min) : en dessous, la phase est ambiguë |

## Le filtre pendant le suivi

État par axe : `[décalage, dérive, courbure, harmoniques…, g]`, où `g` est le poids donné au réseau.

- La **cible** est l'erreur totale depuis la référence : écart mesuré − impulsions de guidage + déplacement
  déjà retiré par `:Tc#`. Le décalage absorbe le bruit de la toute première mesure.
- La **courbure** suit la dérive qui change avec la hauteur (réfraction, mise en station). Sans elle,
  l'erreur résiduelle plafonne à ~1,5″ RMS en simulation.
- Le **bruit de mesure** est estimé sur l'écart entre deux mesures successives (l'erreur de la monture,
  lente, s'annule dans la différence) et compté double, car le seeing reste corrélé.
- Une mise à jour par seconde au plus ; mesures écrêtées à 3 σ.
- **Détection de changement** : si l'erreur reste plus grande que prévu pendant ~1 min, l'incertitude
  sur les harmoniques et sur `g` est rouverte.

## Résultats en simulation

EQ5 simulée : harmoniques de la vis (~20″ crête à crête), deux points durs, cycle électrique du moteur
(0,35″), dérive avec courbure, seeing 0,6″ blanc + 0,35″ corrélé. Moyenne sur 5 graines, suivi en boucle
ouverte sur 2 tours après l'apprentissage. RMS AD en secondes d'arc.

| Cas | Sans compensation | 1re version | 2e version | 2e version + apprentissage continu |
|---|---|---|---|---|
| A. 1 tour appris | 6,82 | 1,23 | 1,30 | **0,55** |
| B. 2 tours appris | 7,34 | 1,76 | 1,69 | **0,68** |
| C. 1 tour, puis erreur +30 % et déphasée | 8,59 | 4,20 | 4,05 | **3,70** |
| D. ½ tour appris seulement | 9,13 | 6,32 | 6,03 | 6,08 |
| E. 2 tours, ni point dur ni moteur | 7,17 | 1,73 | 1,65 | **0,58** |

Sans courbure de la dérive (graine 2, 2 tours) : 1re version **0,45″**, 2e version **0,18″**.

Déclinaison : 0,1 à 0,2″ RMS avec l'apprentissage continu.

## Ce que le réseau apporte vraiment

Mêmes simulations, avec et sans réseau (le reste identique). RMS AD en secondes d'arc, 5 graines ;
entre crochets, le nombre de graines où le réseau passe la validation.

| Cas | Sans réseau | Avec réseau | Sans réseau + Kalman | Avec réseau + Kalman |
|---|---|---|---|---|
| A. 1 tour | 1,30 | 1,27 [3] | 0,58 | **0,52** |
| B. 2 tours | 1,69 | 1,69 [1] | 0,69 | 0,68 |
| C. 1 tour + changement | 3,47 | 3,48 [3] | **3,21** | 3,49 |
| D. ½ tour | 6,05 | 5,96 [5] | **5,49** | 5,86 |
| E. ni point dur ni moteur | 1,65 | 1,65 [0] | 0,58 | 0,58 |
| F. 2 tours, points durs ×2 | 1,76 | 1,69 [4] | 1,36 | **0,85** |
| G. 3 tours, points durs ×2 | 2,15 | 2,10 [3] | 1,51 | **1,08** |

- Le réseau sert quand la vis a des **défauts localisés** (points durs) que 4 harmoniques ne suivent pas.
  Sur une erreur lisse, il est refusé et ne coûte rien.
- Sur un demi-tour ou après un changement brutal, il dégrade un peu : il a appris une forme qui n'est
  plus la bonne.
- Plus d'entrées (harmoniques 1 à 8 ou 12) ou plus de neurones (24) : gain ≤ 0,15″ sur F, mais
  demi-tour nettement moins bon. L'architecture 12→16→1 est gardée.
- Sans le Kalman, l'essentiel de l'erreur restante vient de la dérive extrapolée, pas de la vis.

## Mouvement de la cible (éphémérides)

Une planète se déplace par rapport aux étoiles : Jupiter ~11″/h, Mars jusqu'à ~65″/h, la Lune ~0,5″/s.

- `ephemerides.vitesse_apparente` donne ce mouvement ; `geometrie_cible` donne distance, diamètre,
  phase et élongation.
- **Correction d'un bug** : `_terre` renvoyait la position du Soleil vue de la Terre au lieu de celle de
  la Terre vue du Soleil. Toutes les planètes étaient fausses (le Soleil sortait à 3,5 h d'AD en novembre).
- **Signe vérifié dans le simulateur** : une cible qui avance de +v en AD (ou en Déc) fait décroître
  l'erreur mesurée de v, à toute déclinaison ; la calibration caméra prend en charge l'orientation.
- La loi retire ce mouvement connu avant l'apprentissage et l'ajoute au taux `:Tc#`. Ce qui est appris
  ne contient plus que la monture (vis, mise en station, réfraction).

| Suivi sur 2 tours, 1 tour appris | Sans éph. | + Kalman | Avec éph. | + Kalman |
|---|---|---|---|---|
| Appris et suivi sur la même cible (étoile, Jupiter, Mars ou Lune) | 1,27 | 0,52 | 1,27 | 0,52 |
| Appris sur une étoile → suivi de Mars | 5,01 | 2,52 | 1,27 | 0,52 |
| Appris sur Jupiter → suivi de la Lune | 188 | 202 | 1,27 | 0,52 |

Quand on apprend sur la cible qu'on suit, la dérive apprise contient déjà sa vitesse : les éphémérides
ne changent rien. Elles servent à **changer de cible ou recharger une loi sans réapprendre**.

### Reconnaître la cible

`identification.identifier_planete` regarde l'image avant l'apprentissage :

- **anneaux** → Saturne ; **champ rempli** → Lune ; **objet piqué au centre** → étoile ;
- **couleur** (rapport rouge/bleu) : Mars rouge, Uranus et Neptune bleus ;
- **phase** et **aplatissement**, comparés à ceux attendus ce soir-là ;
- **taille apparente** comparée au diamètre des éphémérides (turbulence ajoutée), seulement avec la vraie
  caméra : le simulateur dessine toutes les planètes à la même taille ;
- les planètes à moins de 12° du Soleil sont exclues.

Si la confiance est sous 80 %, ou si l'image ne correspond pas à la cible choisie, l'appli demande.
En mono et sans échelle, Mars, Uranus et Neptune (petits disques ronds) ne se distinguent pas : c'est
la question qui s'affiche. Vénus et Mercure ne sont jamais décidées sans échelle.

## Cartes : précision des vents

Sur un Jupiter simulé qui tourne (jet de 147 m/s vers l'ouest à 20° N, Tache rouge immobile à 22° S) :

| Version | Jet (attendu −147 m/s) | Ailleurs (attendu 0) | Latitude de la Tache rouge |
|---|---|---|---|
| Bord du disque par seuil, 1 paire | −298 | −174 | — |
| Bord ajusté (profil flouté et assombri, par secteurs) | −177 | −44 | −180 |
| + pondération vers le centre du disque | −161 | −34 | −84 |
| + médiane sur plusieurs paires (`vents_nuit`) | **−175** | **−27** | **−40** |

- Le seuil plaçait le bord 1,5 px trop loin. Or 1 px d'erreur sur le rayon donne ~100 m/s de faux vent.
  Le bord est maintenant ajusté à ~0,25 px, et le centre est recalé en même temps.
- Une grande tache près du bord est étirée par le flou et paraît bouger. La pondération et la médiane
  sur plusieurs paires réduisent l'effet sans le supprimer.
- **Incertitude de méthode : environ ±30 m/s.** Les grands jets de Jupiter (100 à 150 m/s) sortent
  nettement ; les vents faibles non.

## Essai sur les vraies images Hubble (Jupiter, WFC3, 10/12/2023)

Bandes F631N, F502N, F395N (couleur), FQ727N et FQ889N (méthane), prises sur 24 minutes.

- **Orientation du pôle** : sur ces images, les bandes sont inclinées de −47°. Les cartes supposaient
  le pôle en haut : planisphère de travers, profils plats. L'angle est maintenant mesuré sur les bandes
  (tenseur de structure) ; vérifié sur des disques simulés tournés de +25° et −40° (±1,5°).
- **Relief nuageux 3D** : un anneau apparaissait au bord, où l'indicateur méthane/IR n'est plus fiable
  et où l'ancien code coupait le relief par une érosion de 15 px. Le relief s'efface maintenant
  doucement avec l'incidence (entier pour μ > 0,55, nul sous μ = 0,25).
- **Dérotation des filtres** : les filtres sont pris à des heures différentes (jusqu'à 24 min, soit
  14,5° de rotation). `deroter_planete` tourne maintenant autour de l'axe polaire mesuré (il supposait
  le pôle en haut) avec le bord ajusté. Le sens de rotation, qui dépend du montage optique, est choisi
  par `deroter_vers` en comparant à l'image de référence. Corrélation des détails avec le filtre de
  référence : F502N (3,5 min) 0,72 → 0,83 ; F395N (6,9 min) 0,51 → 0,63. Les franges colorées
  autour des détails disparaissent.

## Essai sur les vraies images Hubble de Saturne (16/09/2025, anneaux presque par la tranche)

- Reconnaissance : « Saturne » à 94 % sur la couleur, 90 % sur le méthane.
- Relief : la ligne des anneaux devant le globe sortait comme des nuages très hauts (la glace est
  brillante en méthane). Le globe est maintenant séparé des anneaux (`_separer_anneaux`) et la bande des
  anneaux est exclue du relief. Restent les bandes claires de part et d'autre : c'est la brume
  équatoriale, réellement brillante en méthane.

## Limites connues

- Un **demi-tour** ne suffit pas : il faut au moins un tour de vis (10 min) pour apprendre sa forme.
- Un **changement brutal** de l'erreur périodique n'est rattrapé qu'en partie (cas C).
- Le **recalage de phase** demande ~4 min de mesures ; sur 12 à 60 s il se trompe souvent.
- La Lune est calculée **géocentrique** : sa parallaxe (jusqu'à ~1°) fait varier sa vitesse vue du
  site au cours de la nuit. Il faudrait la latitude et la longitude du site pour la corriger.
- La réfraction n'est pas dans les éphémérides (elle aussi demande le site) ; la courbure du filtre la suit.
- Rien n'est encore vérifié sur la vraie EQ5. Les mesures brutes de chaque apprentissage sont
  enregistrées (`mesures_apprentissage.csv`) et peuvent être rejouées avec « Rejouer des mesures »
  dans Graviton Lab pour comparer les versions sur des données réelles.

## Refaire les comparaisons

```bash
py -3.11 -m unittest tests.test_pec_ensemble
```

Les scénarios et la comparaison sont dans `graviton_planetaire/pec_simulation.py` (`comparer`).
