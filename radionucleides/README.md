# Modèle en évolution : effluents radioactifs

Copie de `../reference_comsol/` (V29) qui évolue vers les conditions des effluents radioactifs.

Ajouts par rapport à la référence :
- `transport_traceur.py` : radionucléide en traces (Cs⁺, Sr²⁺, Co²⁺…) dans le potentiel du sel porteur.
- `solveur_cellule_2d.py` : mode à courant imposé (`ED_CURRENT` en A/m²) ; la tension devient une inconnue. Sans `ED_CURRENT`, comportement identique à la référence.
- `courbe_iv.py` : courbe courant-tension et comparaison au courant limite de Lévêque. `--dossier` refait les figures sans recalculer.
- `courant_impose.py` : calcul à courant imposé (`--i` en A/m² ou `--frac` du courant limite), avec `--tracer Cs+` en option.
- `recirculation.py` : fonctionnement en recirculation (deux réservoirs, empilement de N paires) : C_sel(t), C_Cs(t), tension, énergie. Modes `courant` (constant, comme Xie), `frac` (fraction du courant limite du moment) et `tension` (constante, comme Sugimoto). Entrées de diluat et de concentrat séparées (`ED_C_INLET_CONC` dans `solveur_cellule_2d.py`, `c_in_conc` dans `transport_traceur.py`).

Par défaut : D physiques (D_Na = 1,334e-9, D_Cl = 2,032e-9 m²/s), NaCl 17,1 mol/m³ (1000 ppm), géométrie de la cellule COMSOL.

```bash
python courbe_iv.py --c0 17.1                  # ~3 min (180 x 60), --rapide pour un essai
python courant_impose.py --frac 0.6 --tracer Cs+
python recirculation.py --rapide --mode frac --frac 0.6   # conditions de Xie, ~1 min
```

Premiers résultats (cellule COMSOL, cMem = 1000 mol/m³) :
- NaCl 17,1 mol/m³ : courant limite ≈ 51 A/m² (Lévêque : 55), atteint vers 0,6 à 0,8 V par cellule ; 34,2 mol/m³ : ≈ 104 A/m² (Lévêque : 110).
- À 0,6 i_lim (33 A/m², 17,1 mol/m³) : 0,42 V par cellule, 2,0 % du sel éliminé en un passage, Cs⁺ éliminé 1,41 fois plus vite que le sel.

Plan de travail :
1. Conditions réalistes : D physiques, NaCl dilué (≈ 17 et 34 mol/m³), courbe courant-tension, courant limite, mode à courant imposé.
2. Couplage aux réservoirs (recirculation) : C_sel(t), C_Cs(t).
3. Validation : Xie et al. 2022, puis Sugimoto 1978 ; validation croisée de `transport_traceur.py` avec COMSOL (3e espèce).
4. Études de sensibilité et optimisation : courant, débit, rapport de volumes, charge des membranes, épaisseur des canaux.

Recirculation, conditions de Xie (10 paires, 108,5 cm², 5 L / 0,5 L, NaCl 34,2 mol/m³, Cs 3,76e-2 mol/m³, maillage 45 x 18) :
- courant constant 0,6 × i_lim initial : arrêt au courant limite après 15 min, 49 % du Cs retiré ;
- courant à 0,6 × i_lim(t) : saturation à 87,4 % du Cs retiré après ≈ 2,6 h, concentrat enrichi 9,7 fois, 0,46 kWh/m³ (empilement seul) ;
- matière conservée à ~1e-10 près dans tous les cas.

## Validation contre Xie et al. 2022 (validation_xie.py)

Choix retenu : **le modele s'arrete au courant limite** (`--au-dela arret`, valeur par defaut). Au-dela, Xie continue
jusqu'a 25 V en regime de surlimite (dissociation de l'eau, electroconvection), que le modele electroneutre ne represente pas.

Calcul de reference :

    python validation_xie.py --tag rend082 --rendement 0.82 --rapide

Hypotheses et parametres :
- geometrie de Xie : canal 0,95 mm, membranes 0,30 mm (tableau 1), L = 0,9 m, 10 paires, 108,5 cm2 ;
- sel porteur NaCl + Na2SO4 (2000 mg/L) modelise en NaCl equivalent, 31,2 mol/m3 (meme nombre de transport, 0,39 / 0,40) ;
- 15 H2O transportees par ion (valeur de Xie) ;
- **rendement de courant 0,82** (`--rendement`) : part du courant de l'alimentation utile au transport du sel
  (pertes non representees : retrodiffusion, transport d'eau, fuites), calee sur le flux moyen de Cs ;
- **vitesse effective = 2,23 x rendement^3 x v** (calcul automatique) : represente l'espaceur et redonne le courant
  limite mesure (0,78 A), vu par les cellules.

Resultat : 8 essais sur 9 a +-7 % du flux de Cs mesure, ecart moyen 3,5 % (dispersion experimentale ~13 %).
Le partage K du Cs (`--Kcem`), cMem et l'epaisseur des membranes n'expliquent pas le biais : le Cs suit le sel.

L'option `--au-dela plafond` (courant utile au sel plafonne a 0,85 i_lim au-dela de la limite) existe pour essai,
mais n'est pas retenue : elle sous-estime l'elimination en fin d'essai (-8 % en moyenne).

## Charge fixe des membranes de Xie (cMem)

cMem est la charge fixe par volume d'eau de la membrane : cMem = capacite d'echange x rho_eau / taux d'eau
(Elozeiri et al., eq. 1a). Xie (tableau 1) : 1,85 (CEM) et 2,70 (AEM), unite probablement meq/g sec ; taux d'eau
non donne, pris a 0,3 g/g (valeur typique de membranes homogenes, a verifier) :
CEM ~ 6200 mol/m3, AEM ~ 9000 mol/m3 (fourchette 0,2-0,4 g/g : 4600-9300 et 6800-13500).

    python validation_xie.py --tag cmem_iec --rendement 0.82 --cmem 6200 --cmem-aem 9000 --rapide
    python optimisation.py --balayage VR --valeurs 5,10,20,40 --modes frac --ratio-aem 1.46 --base cmem=6200 --suffixe _membranes_xie --objectif 0.999

## Vérification des hypothèses dans la littérature (25/11/2026)

- Rendement de courant 0,82 (vérifié le 08/12/2026) : paramètre calé sur le flux moyen de Cs, pas mesuré.
  Xie et al. (2022) définissent η (éq. 2, p. 1616) et k = 0,95 (p. 1621) sans donner η ; leurs durées prédites
  d'élimination à 98 % (p. 1624) correspondent, avec 31,2 mol/m3 et Vd = 0,5 L / VR, à k·η ≈ 0,79 à 0,88.
  Sur un petit empilement de laboratoire (5 paires, 7,84 cm2, NaCl 1 à 35 g/L), Hyder et al. (Membranes 2021,
  11, 217) mesurent plus de 80 % pour la plupart des membranes. Les brevets ne s'appliquent pas directement :
  US 12268993 donne environ 70 % (exemple 1, 250 paires, diluat NaCl 20 g/L) et environ 44 % (exemple 2,
  diluat 2 mS/cm, perte due à la rétrodiffusion) ; US 4750983 donne 80 à 90 % (glycol et eau de mer
  30 à 40 g/L, recirculé jusqu'à moins de 300 ppm).
- Taux d'eau des membranes : Neosepta CMX, capacité 1,62 meq/g, gonflement 18 %, charge fixe 8,8 mol/L d'eau ;
  Fujifilm type 10 : 1,67 meq/g, 21 %, 7,95 mol/L (Membranes 2019, 9, 145, tableau 3). Avec 1,85 meq/g (Xie),
  on obtiendrait 7400 à 10 300 mol/m3 : 6200 est une borne basse. Les résultats changent peu entre 4600 et 9300.
- Partage K pour Sr2+ : K = 3 ou 10 dans la CEM ne change rien (33,4 % retiré au courant limite dans les trois cas) :
  le transport est limité côté solution, pas par la membrane.

## Validation avec paramètres figés (10/12/2026)

Paramètres fixés hors mesures de Cs : membranes CEM 0,30 mm / AEM 0,25 mm (`--wm-aem`), cMem 8000 / 9000 mol/m3,
courant limite mesuré par Xie (0,78 A). Seul le rendement est calé.

    for r in 0.76 0.78 0.80 0.82; do
      python validation_xie.py --tag fige_r$r --rendement $r --cmem 8000 --cmem-aem 9000 --wm 0.30e-3 --wm-aem 0.25e-3 --rapide
    done
    python calage_xie.py --prefixe fige_r      # calage sur une serie (A, B ou C), prediction des deux autres

Résultat : rendement calé 0,77 à 0,79 selon la série de calage ; essais de test à 4-5 % près en moyenne (C3 : -10 à -14 %).
Rendement 0,80 pris a priori (k·η tiré des durées de Xie) : 3,1 % d'écart moyen sans calage. Maillage 180 x 60 : < 0,2 % d'écart sur A2.

Sugimoto 1978 (`validation_sugimoto.py`, données `../references/sugimoto1978_tableaux.json`) : débit et courant inconnus,
modèle à 0,6 i_lim(t), vitesse effective calée sur le dessalement de l'essai Cs 407 ppm (0,145 m/s).

    python validation_sugimoto.py --tag cal_f06 --frac 0.6 --vitesse 0.145 --rapide

Dessalement prédit dans la dispersion des 12 essais NaCl ; Cs éliminé 1,33 fois plus vite que le sel dans le modèle contre 1,5 à 2,9
mesuré ; l'ordre Cs > Sr > K de Sugimoto n'est pas reproduit. Le solveur décroche vers 95 % de dessalement
(concentrat ~80-100 fois plus concentré que le diluat).

## Espaceur représenté par une couche de diffusion imposée (12/12/2026)

Option `--espaceur film` de `validation_xie.py` (et `--film-delta` de `recirculation.py`, `ED_FILM_DELTA` du solveur).
Le long de chaque membrane, un film immobile d'épaisseur delta ; au coeur du canal, écoulement uniforme et brassage
transverse `--film-dt` (1e-5 m2/s, même valeur pour tous les ions, donc sans courant ; repris dans `transport_traceur.py`).
Le débit est le vrai (vitesse de Xie sans facteur). delta est tiré du courant limite mesuré (0,78 A x rendement) par la
formule de Nernst, multipliée par 0,934 pour que le modèle 2D lui-même atteigne ce courant à 0,19 m/s (la formule ignore
l'appauvrissement le long du canal). delta = 127 à 154 µm selon le rendement (141 µm à 0,74).

    for r in 0.68 0.70 0.72 0.74 0.76 0.78 0.80 0.82; do
      python validation_xie.py --tag film_r$r --espaceur film --rendement $r --cmem 8000 --cmem-aem 9000 --wm 0.30e-3 --wm-aem 0.25e-3 --rapide
    done
    python calage_xie.py --prefixe film_r

Résultat : rendement calé 0,73 (9 essais ; 0,70 à 0,78 selon la série), écart moyen 2,9 %. Aux mêmes instants, les courbes
C(t) sont celles de l'ancien modèle à 0,79 à 0,5 point près : le changement déplace surtout le rendement calé, car le film
favorise davantage le Cs (rapport Cs/sel 1,50 contre 1,40). C3 reste sous-estimé de 6 à 7 points de Cs retiré.
Note complète : notes/espaceur-film-xie/ (dossier partagé du projet).

## Étude paramétrique du Cs (11/12/2026)

`optimisation.py` est passé aux paramètres figés de la validation (rendement 0,79, cMem 8000 / 9000, membranes 0,30 / 0,25 mm).
Nouveaux paramètres balayables : tension par cellule (`U`, mode tension), sel initial (`c0`), épaisseur de membrane (`wm`),
Cs initial (`cr0`, contrôle de linéarité) ; cartes à deux paramètres avec front de Pareto temps / énergie (`--grille`) ;
calculs en parallèle (`--jobs`, `recirculation.py --dossier`) ; maillage fin (`--fin`).

    python optimisation.py --jobs 4 --balayage frac --valeurs 0.3,0.4,0.5,0.6,0.7,0.8,0.9 --modes frac,courant
    python optimisation.py --jobs 4 --balayage U --valeurs 0.15,0.2,0.3,0.4,0.5,0.6 --modes tension
    python optimisation.py --jobs 4 --balayage VR --valeurs 5,10,15,20,30,40      # idem v, c0, cmem, wm, wch, cr0
    python optimisation.py --jobs 4 --grille frac=0.4,0.5,0.6,0.7,0.8,0.9 v=0.10,0.14,0.19,0.23,0.30

Cas de référence (essai A2 de Xie, 0,6 i_lim(t), VR 10) : 90 % du Cs retiré en 2,0 h pour 0,24 kWh/m3 (empilement seul),
palier à 97,9 % (rétrodiffusion). Courant et vitesse règlent le compromis temps / énergie ; VR est le paramètre le plus fort
(temps proportionnel au volume, palier plus bas) ; la concentration du sel ne change pas la durée, seulement l'énergie ;
la charge et l'épaisseur des membranes ne changent que le palier. Variabilité : maillage 180 x 60 +0,5 %, pas de temps /2 +2,5 %,
rendement 0,77-0,82 ±4 %, Cs initial x10 sans effet. Domaine : frac <= 0,8, U <= 0,4 V par cellule (au-delà, courant limite
du modèle 2D). Résultats sur le Cs prudents (le modèle sous-estime son avance sur le sel, cf. Sugimoto). Pompage non compté.
