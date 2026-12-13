# Brumes et altitude des nuages par la rotation

> Méthode testée en simulation et sur de vraies données Hubble (programme OPAL 17495, Jupiter,
> 10/12/2023). **Pas encore sur des images amateur** : c'est l'essai à faire avec Graviton.

## Le problème

Sur une image en bande méthane (889 nm), un point brillant peut être :

- **un nuage haut**, avec peu de méthane au-dessus pour absorber la lumière ;
- **une brume**, qui renvoie la lumière avant toute absorption.

Une seule image ne permet pas de trancher. C'est le cas du relief nuageux 3D actuel, qui mélange les deux.

## L'idée

Les deux cas réagissent **à l'inverse** quand le point s'approche du bord du disque :

| | Vers le bord, le trajet dans l'atmosphère s'allonge… | Loi |
|---|---|---|
| Nuage | …la lumière traverse plus de méthane : il **s'assombrit** | a·μ0·exp(−β·m) |
| Brume fine | …elle diffuse plus de lumière : elle **s'éclaircit** | H·m |

μ et μ0 sont les cosinus des angles d'émission (vers nous) et d'incidence (depuis le Soleil), et
m = (1/μ + 1/μ0)/2 est le trajet moyen.

**La rotation fournit les angles.** En 5 h, Jupiter fait une demi-rotation : chaque nuage passe du bord
au centre, puis à l'autre bord. En suivant chaque point de la carte dans toutes les images, on ajuste sa
courbe luminosité/angle et on obtient deux cartes séparées :

- **β** : méthane au-dessus du nuage (petit = nuage haut) ;
- **H** : brume.

Le continuum (rouge ou infrarouge, sans méthane) donne l'albédo A et l'exposant de Minnaert k de chaque
point. La luminosité du nuage en méthane est liée à cet albédo par **un seul facteur pour toute la
planète** (a = s·A). Sans ce lien, nuage clair et profond et nuage sombre et haut se confondent.

## Ce qui existe déjà

- Les pros ajustent la loi de Minnaert **par bande de latitude**, sur une seule image ou une mosaïque,
  en supposant la bande homogène en longitude (Cassini/ISS, VLT/MUSE, HST).
  Exemples : [Icarus 2006 (Cassini ISS)](https://ciclops.org/media/sp/2007/2681_7443_0.pdf),
  [Irwin et al. 2021, Neptune MUSE](https://arxiv.org/pdf/2101.01063),
  [Ge et al. 2019, courbes de rotation de Jupiter](https://arxiv.org/pdf/1901.01323).
- Pour la Tache rouge, un seul coefficient moyen est appliqué
  ([Anguiano-Arteaga et al. 2021](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021JE006996)).
- Le limbe à 889 nm porte l'information sur la répartition verticale des brumes : c'est connu (MUSE),
  mais exploité par latitude, pas point par point.

Je n'ai pas trouvé de carte **point par point** obtenue par la rotation d'une nuit, ni chez les pros ni
chez les amateurs. À vérifier plus à fond avant de l'écrire dans un article.

## Résultats en simulation

Planète simulée dont on connaît la vérité : bandes, Tache rouge très haute, trois ovales, brumes
polaires, et un **piège** (plaque de brume sans nuage haut, qui ressemble à une tempête sur une seule
image). La physique de la simulation est **volontairement différente** du modèle inversé : phase de 8°,
nuage non lambertien, brume épaisse qui sature. Corrélation entre cartes retrouvées et vraies, moyenne
sur 2 tirages :

| Cas | Brume | β | Couverture (|lat| < 60°) |
|---|---|---|---|
| Même modèle (référence) | 0,99 | 0,82 | 77 % |
| Physique différente | **0,99** | 0,76 | 72 % |
| Idem, phase ignorée | 0,98 | 0,62 | 77 % |
| Idem, géométrie estimée sur les images | **0,99** | 0,77 | 72 % |
| Échantillonnage Hubble OPAL (0 h, 1 h 30, 11 h) | 0,95 | 0,95 | **20 %** |
| Nuit amateur de 2 h / 3 h / 5 h | 0,97 / 0,98 / 0,98 | 0,86 / 0,82 / 0,76 | 40 / 52 / 72 % |
| Bruit méthane S/B 15 → 80 | 0,98 → 0,99 | 0,76 | 72 % |
| Extinction terrestre ±35 % + voile + fond de ciel (sans corr.) | 0,69 | 0,41 | 72 % |
| **Extinction terrestre ±35 % + voile + fond (auto-calibré $g_t$)** | **0,98** | **0,71** | **72 %** |

- **La brume est la mesure robuste.** Le piège ressort avec 4,7 fois la brume voisine.
- **L'auto-calibration de transparence ($g_t$) sauve les nuits terrestres.** Sur une nuit réelle de 5 h, la hauteur de Jupiter varie et un voile d'humidité peut passer ; sans retrait du fond de ciel hors disque (`1,22 R → 1,55 R`) ni calibration conjointe de la transparence par image (`calibrer_transparence_minnaert` / `calibrer_transparence_brumes`), l'extinction imite un assombrissement au limbe et fait chuter la corrélation (`0,69` en brume, `0,41` en β). Avec l'auto-calibration, la courbe de transparence $g_t$ est retrouvée à `r = 0,996`, la brume remonte à **`0,98`** et `β` à **`0,71`**.
- **Le bruit ne limite pas** : une image méthane amateur (S/B ~15) suffit.
- **La durée de la nuit fait la couverture.** Une nuit amateur de 5 h voit 72 % de la planète sous des
  angles variés, contre 20 % pour l'échantillonnage Hubble OPAL. Sur cette mesure précise, l'observateur
  qui reste toute la nuit a l'avantage.
- **Limite** : quand la physique s'écarte du modèle, une partie de la brume fuit dans β. Le piège voit
  son β baisser de 0,3 à 0,5 (au lieu de rester stable), contre 1,0 pour la Tache rouge. La brume est
  bien détectée, l'altitude du nuage sous la brume est moins sûre.
- **Une image seule ne tranche pas** : rapport méthane/continuum de 0,127 pour le piège, 0,200 pour la
  Tache rouge, 0,086 pour une zone normale. Le piège passe pour un nuage moyennement haut.

![Simulation](figures/brumes_simulation.png)

## Résultats sur les vraies données Hubble OPAL

Jupiter, 10/12/2023, WFC3 : 6 images méthane FQ889N (trois séries à 08 h 22, 09 h 51 et 19 h 21 UT) et
6 images continuum F631N. Données publiques de l'archive MAST.

- **Exposant de Minnaert du continuum** : 1,01 à 1,07 dans toutes les zones de la carte. La valeur
  publiée à 631 nm est 0,999. Sans l'angle de phase (7,4°), on trouvait 0,88 à 1,24 selon la zone.
- **Tache rouge** : elle ressort seule comme le nuage le plus haut (β minimal), à −23° de latitude.
- **Zone équatoriale** : nuages plus hauts que les bandes voisines (β = 0,50).
- **Brumes polaires** : la brume augmente au-delà de ±45°.
- **Reproductibilité** entre combinaisons de séries : corrélation 0,77–0,78 pour β et 0,75–0,88 pour la
  brume (paires qui partagent une série ; 0,47 et 0,58 pour la plus indépendante).
- **Couverture** : 14 % de la carte seulement, comme prévu par la simulation (20 %).
- **Défaut restant** : la brume saute à la longitude 0°/360°, vue par des séries différentes. La brume
  point par point reste bruitée avec seulement trois angles de vue.

![Hubble OPAL](figures/brumes_hubble_opal.png)

## Pièges rencontrés en route, et corrigés

- **Fichiers FITS** : la première ligne est le bas de l'image. Lue à l'envers, l'image est en miroir,
  les latitudes s'inversent et la planète semble tourner à l'envers. `corriger_miroir` détecte le miroir
  en vérifiant que deux images à ~1 h d'écart donnent la même carte (cas aussi d'un renvoi coudé).
- **Angle de phase** : Jupiter n'est jamais vue exactement de face (jusqu'à 11°). Sans en tenir compte,
  β est nettement moins bien retrouvé (0,62 au lieu de 0,76). Le côté éclairé est choisi automatiquement
  sur le continuum (`choisir_phase`).
- **Bord du disque en méthane** : très sombre, il est placé ~1,5 px trop à l'intérieur. Les images
  méthane reprennent le rayon mesuré sur le continuum.
- **Orientation en méthane** : bandes peu contrastées, angle mesuré instable (41 à 56°). L'angle du
  continuum de la même série est repris.
- **Rotation différentielle** : l'équateur tourne ~5 min plus vite. Sur plusieurs heures, un même point de
  la carte ne désigne plus le même nuage. `echantillons_nuit` accepte une dérive par latitude, mesurée
  sur les données. Sur OPAL, la mesure des vents n'est fiable qu'entre séries à 11 h d'écart (à 89 min,
  1° de recalage vaut déjà ~200 m/s).

## Protocole pour une nuit Graviton

1. Jupiter haute, nuit de **4 à 5 h** (plus c'est long, plus la couverture est grande).
2. Alterner **continuum** (IR685 ou rouge) et **méthane** (CH4 889 nm) toutes les **5 à 10 min**, avec un
   empilement court de chaque (1 à 2 min de vidéo).
3. **Garder gain et pose stables autant que possible** (un léger changement d'extinction atmosphérique ou un passage de voile est automatiquement corrigé par l'auto-calibration de transparence $g_t$, et le fond de ciel hors disque est soustrait automatiquement).
4. Dans Graviton : « Cartes de la planète » → « Brumes et altitude des nuages », puis choisir les images continuum, puis les images méthane (l'heure UTC est lue en priorité dans l'en-tête FITS `DATE-OBS`, puis au format WinJUPOS `YYYY-MM-DD-HHMM_d` dans le nom de fichier, puis la date du fichier).

## Limites connues

- Pas encore essayé sur des images amateur.
- La valeur absolue de la brume dépend du modèle (brume épaisse sous-estimée) : la carte est relative.
- Les hautes latitudes (> ±45°) sont peu couvertes : elles ne sont jamais vues de face.
- La latitude sub-terrestre $D_E$ et sub-solaire $D_S$ sont désormais prises en compte par la projection 3D (fournies par les éphémérides), mais les anneaux ne sont pas modélisés dans l'inversion des brumes (Saturne n'est pas traitée).
- La dérive des nuages n'est pas corrigée automatiquement dans l'appli : sur 5 h, elle reste sous ~1,5° à l'équateur, c'est-à-dire sous la résolution de la carte (2°).

## Fichiers

- `graviton_planetaire/brumes.py` : retrait fond de ciel, échantillonnage 3D ($D_E$, $D_S$), Minnaert, auto-calibration de transparence $g_t$, inversion, phase, miroir, chaîne complète et planche.
- `graviton_planetaire/brumes_simulation.py` : la planète simulée et la nuit d'observation (dont extinction terrestre + fond de ciel + $D_E$).
- `tests/test_brumes.py` : 9 tests (cartes, piège, côté éclairé, miroir, chaîne complète, extinction terrestre/fond de ciel, latitude $D_E = +15^\circ$, horodatage FITS/WinJUPOS).

## Trois dates OPAL (scripts `article/`)

Résultats de `article/brumes_opal.py` sur le 10/12/2023, le 12/01/2024 et le 31/01/2024 :

| | 10/12/2023 | 12/01/2024 | 31/01/2024 |
|---|---|---|---|
| Phase | 7,4° | 11,0° | 11,4° |
| Minnaert k avec phase | 1,00 – 1,08 | 0,94 – 1,06 | 0,96 – 1,09 |
| Minnaert k sans phase | 0,86 – 1,27 | 0,79 – 1,26 | 0,80 – 1,29 |
| Nuage le plus haut au sud | −19° | −23° | −23° |
| Brume polaire / latitudes moyennes | 3,1 | 1,9 | 2,1 |
| Facteur s | 0,094 | 0,094 | 0,103 |
| Couverture | 22 % | 19 % | 23 % |

Profils en latitude retrouvés indépendamment d'une date à l'autre : corrélation 0,90 – 0,96 pour β,
0,68 – 0,83 pour la brume (|lat| < 50°).

**Rayons cosmiques** : sur les deux dates de 2024, une seule valeur aberrante (241 000 et 716 000 e-/s
contre ~320) faussait le facteur s pour toute la planète (β bloqué à la limite de la grille). Les
échantillons au-dessus de 10 fois la médiane de l'image sont maintenant écartés.
