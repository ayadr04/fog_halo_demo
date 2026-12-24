# Que peut révéler un halo sur le brouillard ? Une petite démo PIML

La nuit, le brouillard crée un **halo** lumineux autour des lampadaires. Sa forme dépend de la
**taille des gouttelettes d'eau**. Ce projet estime la distribution de tailles des gouttelettes
**à partir du halo**, fournit des **barres d'erreur**, et teste **quand la physique aide** un réseau de neurones.

C'est une version simulée et simplifiée d'un problème inverse en vision par ordinateur, abordé par
l'apprentissage automatique guidé par la physique (*Physics-Informed Machine Learning*, PIML).

![modèle direct](fig1_fog_and_halo.png)

## Lancer la démo

Il faut **Python 3.11 ou plus récent**. Dans un terminal ouvert dans ce dossier :

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

L'application s'ouvre à l'adresse http://localhost:8501. `Ctrl + C` dans le terminal pour l'arrêter.
Les modèles entraînés sont inclus : aucun entraînement n'est nécessaire.

L'application a quatre onglets : **Essayer** (créer un brouillard et voir les estimations),
**Quand la physique aide-t-elle ?** (résultats), **Réseau de neurones** (architecture) et **Fonctionnement**.

Pour tout régénérer :

```bash
python demo.py           # expérience : 5 tailles de jeu x 2 modèles x 3 graines (~10 min, CPU)
python train_models.py   # les 2 réseaux utilisés par l'application (~1 min)
python plots.py          # figures
```

## Fonctionnement

**Modèle direct (physique → image)**, dans [`physics.py`](physics.py)
1. Brouillard = distribution de tailles de gouttelettes, loi gamma modifiée `n(r) ∝ r^α exp(−α r / r_mode)`.
2. La **théorie de Lorenz-Mie** (`miepython`) donne la diffusion de la lumière par chaque goutte selon l'angle.
3. Halo = fonction de phase moyenne pondérée par la lumière diffusée, de 0,5° à 20°, diffusion simple, λ = 550 nm.
   Le calcul de Mie est précalculé dans une table, et le reste est écrit en **PyTorch, donc différentiable**.

**Modèle inverse (image → physique)**, dans [`demo.py`](demo.py)
- **Données seules** : entraîné sur N brouillards étiquetés (halo + tailles mesurées).
- **Guidé par la physique** : idem, plus 4 000 halos *sans étiquette* et une perte physique :
  la distribution estimée, passée dans le modèle direct, doit redessiner le halo observé.

## Architecture du réseau de neurones

Les deux réseaux ont la même architecture. Seule la fonction de perte change.

```
profil du halo (48 angles)
   │
Dense 48 → 64 + SiLU        3 136 paramètres
   │
Dense 64 → 64 + SiLU        4 160 paramètres
   │
Dense 64 → 4                  260 paramètres
   ├── moyenne μ (r_mode, α)   → sigmoïde, reste dans la plage physique
   │       ├── perte NLL gaussienne (brouillards étiquetés)
   │       └── modèle direct Mie → perte physique ‖halo redessiné − halo observé‖² (halos sans étiquette)
   └── log-variance (r_mode, α) → incertitude, apprise par la perte NLL
                                  Total : 7 556 paramètres
```

- **Perte « données seules »** : log-vraisemblance gaussienne négative, `½ log σ² + (y − μ)² / 2σ²`.
  Le réseau apprend une estimation **et** sa propre incertitude.
- **Perte « guidé par la physique »** : NLL + perte physique (normalisée par la variance du bruit), poids 1.
- **Entraînement** : Adam, lr = 3·10⁻³, weight decay = 10⁻⁴, 2 500 itérations en batch complet, sur CPU.
- **Pourquoi si petit ?** Avec 30 exemples étiquetés, un gros réseau sur-apprendrait.

## Résultats (données simulées, 1 000 brouillards de test, moyenne de 3 entraînements)

![prédictions](fig2_predictions.png)
![efficacité en données](fig3_data_efficiency.png)

| brouillards étiquetés | erreur r_mode, données seules | erreur r_mode, physique | couverture 95 %, données seules | couverture 95 %, physique |
|---:|---:|---:|---:|---:|
| 10 | 1,13 µm | **0,98 µm** | 56 % | 65 % |
| 30 | 0,73 µm | **0,58 µm** | 72 % | 82 % |
| 100 | 0,47 µm | **0,40 µm** | 80 % | 69 % |
| 300 | 0,37 µm | 0,37 µm | 94 % | 94 % |
| 1000 | **0,34 µm** | 0,38 µm | 97 % | 95 % |

**Ce que j'en retiens**
- **La physique aide quand les étiquettes sont rares.** La perte physique rend utiles des halos non
  étiquetés, peu coûteux. À partir de 300 étiquettes, les données seules font aussi bien, puis un peu mieux.
- **Ce gain n'est pas systématique** : avec 10 étiquettes, l'erreur sur α est plus grande avec la physique
  (2,21 contre 1,90). Trois entraînements par point, c'est peu : les petits écarts sont à prendre avec prudence.
- **Le problème est mal posé.** Des brouillards différents donnent presque le même halo (voir la carte
  « vallée » dans l'application). La forme α est donc bien plus difficile à retrouver que la taille.
- **Avec peu de données, les barres d'erreur sont trop confiantes**, pour les deux modèles. Obtenir une
  incertitude calibrée avec peu de données réelles reste le problème ouvert.

## Limites et pistes
- Diffusion simple uniquement. Un brouillard dense demande la **diffusion multiple** (transfert radiatif, Monte-Carlo).
- Données simulées uniquement. Suite : de vraies images de halo avec des tailles mesurées en chambre à brouillard.
- Incertitude : ensembles profonds, inversion bayésienne (le modèle direct est différentiable), calibration conforme.
- Plusieurs longueurs d'onde (multispectral) pour réduire l'ambiguïté.

## Inspiration
Zhang et al., *Extracting particle size distribution from laser speckle with a physics-enhanced
autocorrelation-based estimator (PEACE)*, Nature Communications 14, 2023. L'article combine un modèle
physique et un réseau de neurones pour retrouver la taille de particules à partir de la lumière diffusée.
