# Guide d'utilisation — Graviton

Ce guide résume le fonctionnement complet du poste de travail **Graviton**, en planétaire comme en ciel profond, de la simulation sur PC jusqu'à l'acquisition réelle sur télescope avec focuser Graviton (protocole Moonlite) et monture équatoriale EQ5 pilotée par ESP32 (`graviton` / protocole LX200).

> **Version publique.** Les pages Science, Filtres et Dispersion (ADC), le suivi prédictif (loi de la vis,
> PEC), la roue à filtres, ASCOM Alpaca et le journal labo n'ont pas été validés sur le vrai matériel : ils
> sont cachés. `GRAVITON_EDITION_COMPLETE=1` les montre, à vos risques.

---

## 1. Démarrage et modes de connexion

Lancer l'application :

```powershell
python -m graviton_planetaire
```

Au démarrage, la mascotte Graviton tombe dans la grille de l'espace, qui se creuse sous elle, puis ouvre les yeux (3,6 s, aux trois quarts de l'écran ; un clic ou une touche la passe). Pour l'éviter : `python -m graviton_planetaire --sans-intro`.

Quatre modes de connexion sont proposés dans la page **Équipement** :

1. **Simulation complète** : simule le focuser, la monture EQ5 (avec erreur périodique et dérive), les planètes distinctes (`Jupiter`, `Saturne`, `Mars`, `Vénus`, `Mercure`, `Lune`, `Uranus`, `Neptune`), les étoiles de champ, l'ADC, les filtres et même une 2e caméra chercheur simulée.
2. **Simulation rapide (Mono)** : utile pour tester vite l'autofocus et le Lucky Imaging monochrome.
3. **Graviton Focuser (USB) + Simulation caméra/monture** : pilote un vrai boîtier focuser Moonlite USB tout en simulant la caméra et l'EQ5.
4. **Matériel réel complet** : focuser USB Moonlite + ESP32 monture EQ5 (`9600` bauds, LX200) + caméra ZWO ASI (`ASICamera2.dll`), avec détection automatique d'une éventuelle 2e caméra ZWO de guidage.

**Matériel d'autres marques : ASCOM Alpaca.** Le cadre « ASCOM Alpaca » de la page Équipement pilote par le
réseau local tout appareil qui parle Alpaca : montures (OnStep, pilotes des fabricants, ASCOM Remote sous
Windows), caméras, focusers et roues à filtres, y compris ceux d'un petit PC ou d'un serveur resté au
télescope pendant qu'on travaille depuis la maison. « Chercher sur le réseau » trouve les serveurs tout
seul ; sinon on saisit `adresse:port` puis « Lire ce serveur ». Pour chaque rôle (monture, focuser, caméra,
roue), l'appareil choisi remplace celui du mode de connexion ; « Aucun » garde le mode habituel. On peut donc
mélanger, par exemple une monture Alpaca avec une caméra ZWO en direct.

- Une monture qui travaille en J2000 est convertie automatiquement vers les coordonnées de la date.
- Une caméra Alpaca n'a pas de vidéo : l'aperçu est fait de poses courtes, et les poses longues gardent la
  matrice de Bayer en 16 bits, comme pour une ZWO.
- Les noms des filtres viennent du pilote de la roue ; Graviton y associe ses offsets de focus par nom.
- Pour essayer sans matériel : `python -m graviton_planetaire.alpaca_simule` lance une monture, une caméra,
  un focuser et une roue simulés, que « Chercher sur le réseau » trouve.

*Antivirus.* AVG, Avast et quelques autres inspectent le trafic HTTP, même sur le réseau local, et coupent
les grosses images en route. Graviton envoie les pixels en 16 bits et redemande une image coupée par bandes,
mais si les poses n'arrivent toujours pas, ajouter une exception dans le bouclier web de l'antivirus pour
l'adresse du PC du télescope (ou pour Graviton.exe et python.exe).

---

## 2. Disposition de la fenêtre

La fenêtre suit le déroulé d'une nuit, comme dans NINA :

- **La mascotte**, à gauche du nom, montre l'état d'un coup d'œil : yeux fermés quand rien n'est connecté, grands ouverts pendant un GOTO, souriants après une mise au point, un centrage ou une séquence réussis, fâchés sur une erreur, fatigués quand la nuit s'arrête à l'aube. La bulle d'aide dit pourquoi.
- **Bandeau du haut** : bascule **Planétaire / Ciel profond** et choix du **profil optique**. Le bouton **Profils…** crée ou modifie un profil (télescope + caméra), rempli depuis la caméra connectée. Le profil affiche la focale, le rapport F/D, l'échantillonnage (″/px), le champ et le pouvoir séparateur.
- **Colonne de gauche** : les étapes de la nuit (Équipement, Ciel ce soir, Cadrage & GOTO, Suivi & guidage, Filtres, Dispersion, Capture, Séquences, Traitement, Science).
- **Journal labo** (case en haut à droite, ou `--labo` au lancement) : enregistre toute la nuit en direct pour l'article (détail dans [`CIEL_PROFOND.md`](CIEL_PROFOND.md#journal-labo)).
- **Centre** : l'image en direct, avec une barre d'outils (image brute ou étirement automatique, zoom ajusté / 100 % / 200 % centré, détection des étoiles avec FWHM) et l'histogramme juste en dessous.
- **Colonne de droite**, toujours visible quelle que soit la page : la **raquette** de la monture (N/S/E/O à maintenir appuyé, arrêt, vitesses de la monture connectée (1×, 16×, 64×, 360× avec le firmware Graviton ; à 1×, E annule le suivi et le moteur AD s'arrête), suivi sidéral/lunaire/arrêt, position AD/Déc, GOTO, résoudre et centrer, **Départ** et **Parquer**) et les commandes rapides du **focuser** (±10, ±100 pas, autofocus).
- **Barre d'état** : voyants Caméra, Monture, Focuser, Roue, ASTAP, et en ciel profond le nombre d'étoiles, la FWHM (px et ″) et l'allongement des étoiles.

### Profils optiques : un Maksutov, deux usages

Le Mak 150/1800 sert aux deux. En planétaire on garde le plein échantillonnage (0,17″/px avec l'ASI715MC), en ciel profond on passe en binning 2 (0,33″/px) ou on ajoute un réducteur 0,63 pour élargir le champ. Le changement de profil règle d'un coup le gain, le temps de pose, l'étirement de l'image, le mode de guidage et d'empilement conseillés. Profils fournis :

| Profil | Échantillonnage | Usage |
|---|---|---|
| Mak 150/1800 · planétaire | 0,17″/px | lucky imaging, guidage sur le disque |
| Mak 150/1800 · ciel profond (bin 2) | 0,33″/px | petites galaxies, nébuleuses planétaires, amas globulaires |
| Mak 150 + réducteur 0,63 | 0,53″/px (bin 2) | champ plus large |
| Newton 200/1000 · ciel profond | 0,30″/px | objets plus étendus, plus lumineux à F/5 |

Les profils sont enregistrés dans `~/.graviton_profils.json` : on peut y ajouter ses propres instruments.

### Les 3 graphes du bas

Sous l'image s'affichent en continu **3 graphiques synchronisés** :

- **Netteté en direct** : évolution du piqué mesuré sur le disque planétaire (ou les cratères lunaires) pour affiner la mise au point à la main ou repérer les trous de turbulence.
- **Courbe d'autofocus** : points mesurés, ajustement en cloche et repère vertical du foyer optimal.
- **Suivi EQ5 (AD/DEC)** : erreur mesurée en secondes d'arc sur **AD (bleu)** et **DEC (rouge)** autour de `0"`, bande verte `±1,5"` et verdict instantané (**`BON`** `≤ 1,2"`, **`MOYEN`** `≤ 2,5"`, **`DÉRIVE`** `> 2,5"`).

---

**Langue** : français ou anglais (page Équipement, « Langue / Language »), en direct.

**Plugins** (page Plugins) : extensions en Python déposées dans `Documents\Graviton\plugins`. Livrés avec
Graviton, chacun avec un panneau calculé sans Internet et mis à jour quand la cible ou le profil changent :
- **Muon Planétaire** : diamètre de la planète aujourd'hui et sa taille en pixels, échantillonnage comparé
  à l'idéal (F/D ≈ 5 × pixel), Barlow conseillée, fenêtre de capture conseillée (bouton pour l'appliquer).
- **Muon Ciel profond** : taille de l'objet face au champ, mosaïque conseillée s'il déborde, conseil de
  focale s'il est petit.
Un bouton ouvre la version web de chaque Muon, préremplie, pour le dessin ou la carte du ciel (Internet). Un plugin reçoit les événements de la nuit (pose,
seeing, fin de séquence, changement de mode) ; un plugin en erreur est arrêté sans gêner le reste.

**Bascule Planétaire / Ciel profond** : reprend le dernier profil utilisé dans ce mode (sinon celui du même
télescope et de la même caméra) et les réglages laissés la dernière fois (pose, gain, étirement, source de
guidage, suivi de la planète dans la fenêtre, mode de capture).

Graviton retient les réglages d'un lancement à l'autre (ports, profil, pose, gain, paramètres de la nuit…) dans `~/.graviton_reglages.json`, sur ce PC.

## 3. Les 11 pages

### Équipement
- Connexion au boîtier focuser, à l'ESP32 monture et à la caméra ZWO.
- **Monture au départ** : où est la vraie monture quand on se connecte. Par défaut, position de départ (contrepoids en bas, tube vers le pôle) : la monture reçoit l'heure et le site, puis le premier GOTO part de là, et la résolution astrométrique corrige l'écart. Sinon : déjà pointée sur la cible choisie, ou ne rien changer.
- **Avant le premier mouvement** de la vraie monture, une fenêtre demande de cocher : moteurs alimentés et STOP à portée, embrayages serrés, rien autour du tube, monture en position de départ (son point zéro). Une fois par connexion.
- **Refroidissement** (caméras ASI Pro) : consigne, descente et remontée par paliers, anti-buée, température et puissance affichées.
- **Test des moteurs** : chaque axe de la monture tourne de 2° (réglable) dans un sens puis revient, puis le focuser fait 200 pas aller-retour. Pas de GOTO, rien ne peut taper. Le logiciel vérifie que la monture a compté le déplacement ; un axe qui ne bouge pas est marqué « à vérifier ». Le STOP de la raquette arrête tout, y compris une séquence en cours.
- Réglages d'exposition (`ms`) et gain en direct.
- Déplacements focuser (`◀◀`, `◀`, `▶`, `▶▶`, aller à, stop) et **autofocus** : en ciel profond il mesure le HFR des étoiles (courbe en V), en planétaire le contraste du disque,  avec rattrapage du jeu mécanique, élargissement automatique et **maintien actif du centrage** de la planète pendant tout le balayage.

### Mise en station
- Trois résolutions astrométriques en tournant l'axe AD : erreur en hauteur et en azimut, sens de chaque vis.
- **Suivre le réglage en direct** pendant que l'on tourne les vis. Détail dans [`CIEL_PROFOND.md`](CIEL_PROFOND.md#mise-en-station).

### Ciel ce soir
- Planètes, galaxies, nébuleuses et amas triés par hauteur au-dessus de l'horizon, avec l'heure du passage au méridien (UTC) et le cadrage pour le profil choisi.
- Recherche par nom (`M51`, `NGC 891`, `Hélice`, `Saturne`) ou par coordonnées J2000.
- **GOTO puis résoudre et centrer** : pointe, puis recentre par astrométrie. Choisir une planète passe en profil planétaire, un objet du ciel profond en profil ciel profond.
- Le site (latitude, longitude) se règle ici et reste sur le PC.
- **Nuit complète** : GOTO, autofocus sur étoiles, centrage, poses avec dithering, autofocus refait si les étoiles grossissent, arrêt automatique à l'aube ou sous 20°.
- **Méridien** : une monture qui donne son côté du pilier (OnStep) est retournée, puis la nuit continue (guidage inversé, centrage, autofocus). Sinon, arrêt au méridien.
- Tout GOTO est refusé à moins de 10° du Soleil ou sous l'horizon.
- **Lune** : phase et hauteur affichées sous le tableau ; colonne « Lune » avec la distance de chaque cible, en orange « Lune gênante » quand elle est levée, éclairée et proche.
- **Mise au point qui suit la température** : apprise à chaque autofocus réussi, appliquée pendant les poses dès que la pente est connue.
- **Qualité des poses** : chaque pose est notée (bonne, floue, nuages) sous le cadre Nuit complète ; l'**empilement en direct** se construit pendant la nuit sans les poses nuageuses (bouton de bascule de la vue).
- **File de cibles** : plusieurs cibles s'enchaînent dans la nuit ; chacune garde ses réglages, la suivante démarre quand la précédente est finie, trop basse ou au méridien.
- **Parquer à la fin** : à l'aube, quand la cible est trop basse ou si la caméra tombe en panne, la monture revient en position de départ et coupe son suivi. Une erreur caméra passagère est rattrapée (reconnexion, nouvel essai) et notée dans le journal labo.

### Suivi & guidage
1. **Trois modes d'autoguidage EQ5** :
   - **Disque planète (1 cam — Lucky Imaging)** : une seule caméra suffit ; le logiciel verrouille le centroïde de la planète entre les images vidéo et envoie les micro-impulsions `:Mg...#` pour la garder centrée.
   - **2e caméra chercheur / OAG** : si une 2e caméra ZWO est branchée en parallèle, elle guide sur une étoile en continu même pendant une pose longue de `120 s` de la caméra principale, et fournit un champ large pour le Plate Solving.
   - **Suivi prédictif 1 cam (`Apprendre loi de suivi` fait 1× + `Recaler phase (12 s)`)** : étalonnage mécanique fait **une seule fois** (même sur `10 min`, `maintenir_centre=True` garde Jupiter verrouillée au centre du capteur par micro-impulsions et reconstruit l'erreur brute de la vis EQ5 = capteur + impulsions !), sauvegardé/rechargé automatiquement dans `~/.graviton_planetaire_pec.json`. Aux sessions suivantes, un simple clic sur **`Recaler phase (12 s)`** suffit pour resynchroniser phase et dérive locale sans perdre le profil vis/moteur.
2. **Centrage & Plate Solving sans tout démonter** :
   - **Éphémérides** : calcule JNow des planètes (de Mercure à Neptune + Lune) et d'étoiles brillantes repères.
   - **`Spirale + Centrer + Sync (sans démonter)`** : explore automatiquement en spirale autour du GoTo au pas de `65 %` du capteur, accroche la planète dès qu'elle entre dans le champ, la centre au pixel près et synchronise l'EQ5 — sans jamais enlever la Barlow, l'ADC ou les filtres.
   - **`Résoudre & Centrer (Plate Solve)`** : utilise le catalogue simulé en simulation, ou **`ASTAP`** (`astap_cli` / `astap.exe` + base d'étoiles `D50`) sur vrai ciel après un empilement/stretch rapide si le champ est `< 0,8°`. Un calculateur d'échantillonnage (`Focale mm` + `Pixel µm`) prévient quand le champ réel est trop étroit pour ASTAP.
3. **Raquette manuelle EQ5** : vitesses `1x`, `16x`, `64x`, `360x`, suivi `Sidéral`, `Lunaire`, `Arrêt`. En prise directe, 16× ne fait tourner l'axe que de 4′ par seconde : prendre 360× pour voir le tube bouger.

### Filtres
- Filtres préréglés adaptés au kit planétaire : **`UV/IR-Cut`** (couleur RVB naturelle, réf. `0 pas`), **`IR685`** (`Baader IR-Pass 685 nm`), **`CH4`** (`ZWO Méthane 20 nm`), plus `L`, `R`, `G`, `B`.
- Calibrage intuitif des pas focuser : fais l'autofocus sur ton filtre principal (`UV/IR-Cut`), clique **`Définir = Réf (0 pas)`**, passe au filtre suivant (`IR685` / `CH4`), refais l'autofocus et clique **`Mémoriser écart AF`**. Option d'adaptation automatique des réglages expo/gain par filtre et sauvegarde dans `~/.graviton_planetaire_filtres.json`.

### Dispersion (ADC)
- Mesure sub-pixel temps réel du décalage chromatique Rouge/Bleu par corrélation de phase normalisée sur gradients de Sobel (`Optimal` `< 0,4 px`).
- Réticule vectoriel pour orienter les prismes d'un ADC mécanique en direct.

### Capture
- **Rapide Lucky Imaging (`.SER`, `ms`)** : enregistrement `.SER` v3 haute vitesse avec suivi dynamique optionnel de ROI `256 × 256` centré sur la planète.
- **Mode exprès Pose Longue (`.FITS`, `s`)** : boutons directs `5 s`, `15 s`, `30 s`, `60 s`, `120 s`, `Refocus auto /N poses`, `Dithering /N poses`, option **`Auto-fractionner en tranches guidées de 10 s (1 cam)`** (découpe une pose de `120 s` en `12 × 10 s` guidées et empilées par Sigma-Clipping sur une seule caméra) et export `.FITS` 16 bits/float.

### Séquences
- Enchaînement ordonné (`↑`, `↓`, `Suppr`, `Vider`) combinant `.SER` multi-filtres (`UV/IR-Cut`, `IR685`, `CH4`, `L`, `R`, `G`, `B`…) et étapes `.FITS` pose longue.
- **`Suggérer réglages (Cible + Filtre)`** : propose un couple exposition / gain / mode adapté à la planète et à la transmission du filtre (par ex. ~`350 ms` gain `440` sur Jupiter en `CH4` vs `8 ms` en `UV/IR-Cut`).
- **Darks et flats** : boutons « Faire les darks » (tube bouché) et « Faire les flats » (écran blanc, temps de pose réglé seul, puis darks de flat tube rebouché). Les maîtres sont gardés et appliqués aux poses de la nuit si la case est cochée.
- **`Tester 1 pose (Aperçu)`** : capture 1 image test avec le filtre/focus/expo/gain de l'étape pour vérifier immédiatement si c'est *Idéal*, *Sous-exposé* ou *Cramé* avant de lancer une longue séquence.

### Cadrage & GOTO (mosaïque)
- Conçue pour la **Lune** (ou grands champs solaires/planétaires dépassant le capteur).
- Planifie une grille `Colonnes × Lignes` en serpentin avec recouvrement réglable (`10–60 %`, `30 %` par défaut).
- Pointe chaque tuile, stabilise, lance l'autofocus sur la tuile 1 (optionnel), capture le `.SER`, empile en Multi-AP, recale les zones de chevauchement par corrélation de phase FFT sur gradients de Sobel + résolution globale par moindres carrés, puis fusionne par fondu en cosinus et sauvegarde `mosaique_finale.fits`.

### Traitement
- Chargement et empilement `.SER` natif **Multi-AP** avec points d'alignement locaux pondérés (Hann) et **Drizzle** `1,0× / 1,5× / 2,0×`.
- **Déconvolution Richardson-Lucy** avec masquage progressif du limbe pour rehausser les détails fins sans halo/ringing de bord, suivie des **6 niveaux d'ondelettes dyadiques** B3-spline *à trous* et **alignement RVB automatique**.
- **Traitement scientifique Multi-Bandes (`UV/IR-Cut + IR685 + CH4`) — Super-résolution guidée & Tomographie 3D ombrée** : recalage FFT + `ECC`, **super-résolution guidée signée `IR685 → CH4`** (`super_resoudre_guide`, débruite le `CH4` faible tout en récupérant le piqué des ceintures sans inventer d'artefact), fusion CIE `L*a*b*`, dérotation respectant les anneaux de Saturne, et **Tomographie 3D des nuages** (`Couleur Vraie + Relief 3D` ou `Hypsométrie + Ombres portées`, avec curseur `Relief 3D` et angle `Soleil (°)` orientable).

### Science
- Regroupe en un onglet dédié les **équations mathématiques exactes** des modèles embarqués (`ReseauPEC` `8 → 16 → 1`, règle de la chaîne `:Tc#`, boucle fermée `maintenir_centre`, super-résolution FTM, loi de Minnaert, normales 3D et lancer de rayon).
- Affiche la **télémétrie temps réel de la session** (modèle actif, `R²`, pentes de dérive, norme des poids neuronaux, bandes assignées et paramètres 3D) et ouvre directement [`docs/METHODOLOGIE_SCIENTIFIQUE.md`](METHODOLOGIE_SCIENTIFIQUE.md).
- Réglages anti-bruit, gamma, saturation et export `PNG`, `TIFF 16 bits` ou `.FITS`.
