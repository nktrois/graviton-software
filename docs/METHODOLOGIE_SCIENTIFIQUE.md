# Méthodologie Scientifique & Modèles Mathématiques — Graviton Station Planétaire

Ce document décrit les fondements mathématiques, physiques et algorithmiques des deux modules avancés de **Graviton Station Planétaire** :
1. **Loi prédictive hybride Fourier + MLP (`ReseauPEC`)** pour l'autoguidage EQ5 sur caméra unique ([`monture.py`](../graviton_planetaire/monture.py)) ;
2. **Restauration multi-bandes FTM et Tomographie atmosphérique 3D ombrée (`UV/IR-Cut + IR685 + CH4`)** ([`traitement.py`](../graviton_planetaire/traitement.py)).

---

## 1. Suivi Prédictif EQ5 sur Caméra Unique (`ReseauPEC`)

### 1.1 Modèle cinématique et mécanique de la monture

Sous suivi sidéral ou lunaire, l'écart angulaire résiduel d'une monture équatoriale de type EQ5 sur chaque axe $`\alpha`$ (AD) et $`\delta`$ (DEC) résulte de deux composantes distinctes :

```math
y(t) = \underbrace{c_0 + v_{\mathrm{lin}} \cdot t}_{y_{\mathrm{der}}(t)} + \underbrace{a_1 \cos(\omega t) + b_1 \sin(\omega t) + r_{\mathrm{NN}}(\omega t)}_{\mathrm{PEC}(t)} + \varepsilon(t), \qquad \omega = \frac{2\pi}{P_{\mathrm{vis}}}
```

où $`P_{\mathrm{vis}} \approx 600\,\mathrm{s}`$ est la période de révolution complète de la vis sans fin, $`y_{\mathrm{der}}(t) = c_0 + v_{\mathrm{lin}} \cdot t`$ modélise la dérive séculaire propre à l'alignement polaire et à la déclinaison de la cible, $`\mathrm{PEC}(t)`$ regroupe le fondamental mécanique et le résidu non linéaire $`r_{\mathrm{NN}}(\omega t)`$ (harmoniques d'engrenage d'ordre supérieur $`k = 2, 3, 4`$, asymétries dent-à-dent), et $`\varepsilon(t)`$ représente le bruit haute fréquence de turbulence.

### 1.2 Étalonnage en boucle fermée sans sortie de champ (`maintenir_centre`)

Sur une focale planétaire longue (`1 500 à 4 000 mm`), laisser l'astre dériver en boucle ouverte pendant un tour de vis (`10 min`) le ferait sortir du capteur. Durant l'étalonnage, l'autoguideur maintient la cible centrée par micro-impulsions bornées de durée $`u_k`$ (en secondes équivalentes à $`v_g = 0{,}5 \times v_{\mathrm{sid}} = 7{,}5205^{\prime\prime}/\mathrm{s}`$) et reconstruit l'erreur mécanique brute de la monture :

```math
y_{\mathrm{monture}}(t_n) = e_{\mathrm{capteur}}(t_n) - \sum_{k :\, t_k < t_n} v_g \cdot u_k
```

Les impulsions sont calibrées sur la matrice capteur ↔ ciel inverse $`\mathbf{M}^{-1}`$ :

```math
\begin{pmatrix} u_{\mathrm{RA}} \\ u_{\mathrm{DEC}} \end{pmatrix} = \mathbf{M}^{-1} \begin{pmatrix} \Delta x \\ \Delta y \end{pmatrix}, \qquad \mathbf{M} = \begin{bmatrix} \vec{v}_W & \vec{v}_N \end{bmatrix}
```

### 1.3 Réseau de neurones périodique et dérivée analytique exacte (`ReseauPEC`)

Les harmoniques périodiques jusqu'à l'ordre $`K = 4`$ sont encodées directement en entrée du perceptron multicouche NumPy (`8 → 16 → 1`, activation $`\tanh`$) afin de garantir la périodicité stricte $`\hat{r}_{\mathrm{NN}}(t + P_{\mathrm{vis}}) = \hat{r}_{\mathrm{NN}}(t)`$ :

```math
\mathbf{x}(t) = \big[\sin(k\omega t),\; \cos(k\omega t)\big]_{k=1}^{4} \in \mathbb{R}^8
```

```math
\mathbf{h}(t) = \tanh\left(\mathbf{x}(t)\mathbf{W}_1 + \mathbf{b}_1\right), \qquad \hat{r}_{\mathrm{NN}}(t) = s_y \cdot \left(\mathbf{h}(t)\mathbf{W}_2 + b_2\right)
```

Le taux de compensation en vitesse angulaire injecté en continu à l'ESP32 (`:Tc±RA,±DEC#`) s'obtient analytiquement par règle de la chaîne (zéro différence finie bruitée) :

```math
\frac{d\mathbf{x}}{dt}(t) = \big[k\omega \cos(k\omega t),\; -k\omega \sin(k\omega t)\big]_{k=1}^{4}
```

```math
\frac{d\hat{r}_{\mathrm{NN}}}{dt}(t) = s_y \cdot \sum_{j=1}^{8} \left(\sum_{m=1}^{16} (1 - h_m^2)\, W_{2,m}\, W_{1,jm}\right) \frac{dx_j}{dt}(t)
```

```math
v_{\mathrm{comp}}(t) = -\left(v_{\mathrm{lin}} - a_1 \omega \sin(\omega t) + b_1 \omega \cos(\omega t) + \frac{d\hat{r}_{\mathrm{NN}}}{dt}(t)\right)
```

### 1.4 Ré-estimation conjointe sans biais et resynchronisation rapide de phase

L'ajustement s'effectue en trois étapes robustes :

**Étape 1 — Régression Ridge avec rejet MAD** : régression linéarisée itérée `2×` (seuil `2,8 × MAD`) sur la base linéaire + fondamentale pour rejeter les pics ponctuels de turbulence.

**Étape 2 — Apprentissage du résidu par `ReseauPEC`** : entraînement sous optimiseur Adam (`220` époques) avec décroissance cosinus (*Cosine Annealing*) :

```math
\eta_e = \eta_0 \left(0{,}15 + 0{,}85 \cdot \frac{1 + \cos(\pi e / E)}{2}\right)
```

**Étape 3 — Ré-estimation conjointe de la pente linéaire** : ré-ajustement de $`(c_0, v_{\mathrm{lin}})`$ sur $`y(t) - \hat{r}_{\mathrm{NN}}(t)`$ afin de supprimer tout biais de dérive dû aux harmoniques asymétriques (`2×`, `3×`), en n'acceptant le MLP que s'il réduit l'erreur quadratique d'au moins `6 %`.

Lors d'une nouvelle session (sans codeur d'index matériel sur la vis sans fin), `resynchroniser_phase` balaie `120` déphasages candidats $`\phi \in [0, P_{\mathrm{vis}})`$ sur environ `12 s` de mesures tout en ajustant la pente locale $`(c_0, v_{\mathrm{loc}})`$ de la cible :

```math
\phi^\star = \arg\min_{\phi \in [0, P_{\mathrm{vis}})} \;\min_{c_0,\, v_{\mathrm{loc}}} \sum_{i} \left\| \mathbf{y}(t_i) - \mathbf{c}_0 - \mathbf{v}_{\mathrm{loc}}\,t_i - \mathbf{PEC}_{\mathrm{sauv}}(t_i + \phi) \right\|_2^2
```

| Stratégie (tour suivant **en aveugle**, `0` correction caméra) | R² | Erreur AD RMS | Pic max |
| :--- | :---: | :---: | :---: |
| Sans compensation (`:Tc# = 0`) | — | 5,11″ | 8,99″ |
| Linéaire + Harmonique 1× seule | 0,640 | 3,33″ | 6,26″ |
| **Hybride Fourier + MLP `ReseauPEC` (pente conjointe)** | **0,997** | **0,26″** | **0,59″** |

![Courbe de perte ReseauPEC, ajustement Tour 1 et suivi aveugle Tour 2](figures/pec_neuronal.png)

---

## 2. Traitement Multi-Bandes (`UV/IR-Cut + IR685 + CH4`) & Tomographie 3D

### 2.1 Recalage hybride rigide et protection des anneaux

Le recalage `aligner_sur_reference` gère les grands décalages, les écarts d'échelle (rayons d'inertie isotropes) et les rotations de champ :

**Étape 1 — Corrélation de phase FFT** sur gradients de Sobel normalisés (amplitude non bornée à `±40 px`).

**Étape 2 — Descripteur structurel hybride** combinant luminance normalisée et amplitude du gradient de Sobel :

```math
D(I) = 0{,}55\,\tilde{I} + 0{,}45\,\widetilde{\|\nabla I\|_2}
```

**Étape 3 — Raffinement rigide `ECC`** (`cv2.MOTION_EUCLIDEAN`, déterminant exact `= 1`) empêchant tout cisaillement des anneaux de Saturne lorsque le globe s'assombrit en bande méthane (`889 nm`).

**Étape 4 — Dérotation sphérique orthographique** sur globe pour compenser l'intervalle $`\Delta t`$ entre filtres ($`\omega_{\mathrm{rot}} = 2\pi \Delta t / P_{\mathrm{rot}}`$), automatiquement désactivée sur les géométries annulaires allongées ($`r_{\max} / r_{\min} > 1{,}32`$).

### 2.2 Restauration et super-résolution guidée inter-bandes (`IR685 → CH4`)

La bande méthane (`CH4 20 nm`) reçoit typiquement `10×` à `30×` moins de photons que l'infrarouge continu (`IR685`), entraînant flou de pose et fort bruit photonique. Le filtre guidé signé estime le transfert local entre le guide mis à l'échelle de turbulence $`G_{\mathrm{flou}} = G \ast K_{\sigma}`$ et la capture méthane bruitée $`C`$ dans chaque fenêtre $`\omega_k`$ (pour compenser l'atténuation de la FTM atmosphérique) :

```math
a_k = \mathrm{clip}\left(\frac{\mathrm{cov}_{\omega_k}(G_{\mathrm{flou}}, C)}{\mathrm{var}_{\omega_k}(G_{\mathrm{flou}}) + \varepsilon},\; -2{,}4,\; 2{,}4\right), \qquad b_k = \bar{C}_k - a_k \bar{G}_{\mathrm{flou}, k}
```

Contrairement à un filtre guidé positif standard, $`a_k`$ est **signé** : il capture aussi bien la corrélation positive (anticyclones hauts / GTR) que les **inversions de contraste** (ceintures sombres en $`\mathrm{CH}_4`$, brillantes en $`\mathrm{IR}`$). L'évaluation s'effectue ensuite directement sur le guide **net** $`G`$, pondérée par le coefficient de corrélation locale $`R_k^2`$ pour ne jamais inventer de détail sur une brume stratosphérique pure non corrélée :

```math
\hat{C}_{\mathrm{SR}} = \bar{a}_k\,G + \bar{b}_k + 0{,}55\,(C - \hat{C}_{\mathrm{base}}) \ast K_{\mathrm{BF}} + \left(0{,}45 + 0{,}55\,R_k^2\right)\mathrm{HP}(G, C)
```

Sur les données réelles **NASA/HST Jupiter `FQ889N`** dégradées en conditions amateur ($`\sigma_{\mathrm{flou}} = 2{,}4\,\mathrm{px}`$ + bruit de grenaille) :
- `CH4` brute bruitée : **PSNR `26,45 dB`** ($`r = 0{,}974`$)
- Déconvolution Richardson-Lucy classique : **PSNR `25,70 dB`** ($`r = 0{,}969`$, amplification du bruit)
- **Super-résolution guidée `IR → CH4`** : **PSNR `30,81 dB`** (`+4,36 dB`, $`r = 0{,}990`$)

### 2.3 Fusion colorimétrique CIE `L*a*b*` multi-échelle

Dans `_fusion_ir_rgb_lab`, la chrominance $`(a^\ast, b^\ast)`$ issue de `UV/IR-Cut` est préservée tandis que la luminance `IR685` (égalisée sur le globe) est scindée en basses fréquences $`L_{\mathrm{IR, BF}}`$ et hautes fréquences $`(L_{\mathrm{IR, moy}}, L_{\mathrm{IR, fin}})`$ atténuées sur la frange du limbe par $`w_{\mathrm{limbe}} = \mathrm{clip}(L_{\mathrm{IR}}/8, 0, 1)`$ :

```math
L^\ast_{\mathrm{out}} = \left(1 - 0{,}50\,p\,w_{\mathrm{limbe}}\right) L^\ast_{\mathrm{RVB}} + 0{,}50\,p\,w_{\mathrm{limbe}}\,L_{\mathrm{IR, BF}} + p\,w_{\mathrm{limbe}} \left(0{,}90\,L_{\mathrm{IR, moy}} + 1{,}25\,L_{\mathrm{IR, fin}}\right)
```

### 2.4 Photométrie de Minnaert et Tomographie 3D ombrée

Pour placer le centre du disque et le limbe sur la même base altitudinale, la loi d'assombrissement centre-limbe de **Minnaert** est ajustée en régression log-log sur l'intérieur érodé du disque ($`\mu = \sqrt{\max(1 - r^2, 0{,}04)}`$) :

```math
I(\mu) \propto \mu^{k} \implies \hat{k} = \frac{\mathrm{cov}(\ln \mu,\; \ln I)}{\mathrm{var}(\ln \mu)}, \qquad I_{\mathrm{corr}} = \frac{I}{\max(\mu, 0{,}22)^{\hat{k}}}
```

Le champ d'altitude stratifiée combine le rapport normalisé $`\mathrm{CH}_4 / \mathrm{IR}`$ (hautes brumes, `100–400 mbar`) et le pont nuageux continu `IR685` :

```math
R = \frac{\tilde{I}_{\mathrm{CH_4,\,corr}}}{\tilde{I}_{\mathrm{IR,\,corr}} + 0{,}16}, \qquad h(x,y) = \mathrm{clip}\left(0{,}68\,\tilde{R}(x,y) + 0{,}32\,\tilde{I}_{\mathrm{IR,\,corr}}(x,y),\; 0,\; 1\right)
```

Les normales 3D et le lancer de rayon rasant orientable ($`\vec{L}(\alpha, 24^\circ)`$) produisent un ombrage lambertien + ombres portées directionnelles :

```math
\vec{n}(x,y) = \frac{(-g\,\partial_x h,\; -g\,\partial_y h,\; 1)}{\sqrt{g^2\|\nabla h\|^2 + 1}}, \qquad \mathrm{ombre}(x,y) = 1 - 0{,}60 \max_{s \in \{1{,}5..7{,}5\}} \mathrm{clip}\Big(\alpha_{\mathrm{rel}} \cdot \big(h(\mathbf{p} + s\vec{L}_{xy}) - h(\mathbf{p}) - 0{,}015\,s\big),\; 0,\; 1\Big)
```

| Validation sur données réelles NASA / HST (`FQ889N`, `FQ727N`, `F689M`) |
| :---: |
| ![Validation NASA HST Jupiter et Saturne](figures/validation_nasa_hst.png) |
| ![Super-résolution guidée IR->CH4 et Tomographie 3D ombrée](figures/superres_tomographie_3d.png) |
