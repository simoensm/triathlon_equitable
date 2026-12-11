# Triathlon équitable

Quelles distances de nage, de vélo et de course donneraient au meilleur nageur, au meilleur cycliste et au meilleur coureur du monde la même probabilité (1/3) de gagner un triathlon ?

## Résultat principal

| Durée de course | Nage (km) | Vélo (km) | Course (km) | Format actuel le plus proche |
| --- | --- | --- | --- | --- |
| 2 h | 2,3 | 38 | 9,6 | Olympique : 1,5 / 40 / 10 |
| 4 h | 4,3 | 70 | 17,6 | Ironman 70.3 : 1,9 / 90 / 21,1 |
| 8 h | 8,0 | 136 | 32,4 | Ironman : 3,8 / 180 / 42,2 |

Règle pratique : par rapport aux formats actuels, doubler la nage et réduire le vélo et la course d'environ un quart. La longueur de la nage est robuste aux hypothèses ; le partage vélo / course dépend fortement de la matrice de transfert entre disciplines.

## Athlètes de référence

| Discipline | Athlète | Performance |
| --- | --- | --- |
| Nage | Florian Wellbrock | 10 km eau libre, 1:59:55,5 (championnats du monde 2025) |
| Vélo | Remco Evenepoel | Contre-la-montre 32,4 km, 36:12 (JO Paris 2024) |
| Course | Sabastian Sawe | Marathon, 1:59:30 (record du monde, Londres 2026) |

## Modèle

- Loi d'endurance de Riegel par discipline : `T = T_ref * (d / d_ref) ** beta`
- Matrice de transfert `tau[k][j]` : fraction de la vitesse du meilleur spécialiste j atteinte par le spécialiste k
- Fatigue cumulée : vitesse multipliée par `exp(-gamma * heures déjà courues)`
- Équité déterministe : les trois spécialistes finissent dans le même temps H
- Équité probabiliste : Monte Carlo (20 000 tirages) sur les paramètres incertains et l'aléa du jour J, P(victoire) = 1/3 chacun

Tous les paramètres sont en tête de `model.py`.

## Structure

```
model.py                     modèle, résolution, Monte Carlo, sensibilité, validation
figures.py                   figures de l'article
optimisation/triathlon_lp.py       programme linéaire successif, API Python de FICO Xpress
optimisation/triathlon_equitable.mos  même programme linéaire en Mosel (allures figées, H = 8 h)
docs/triathlon_equitable.tex   article complet (LaTeX), figures lues dans figures/
results/results.json         sorties de model.py
figures/                     sorties de figures.py
```

## Utilisation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python model.py
python figures.py
```

Version Xpress (Python) : `pip install xpress` installe le solveur avec la licence Community gratuite, largement suffisante pour ce modèle.

```bash
python optimisation/triathlon_lp.py --hours 8 --community   # licence Community du paquet pip
python optimisation/triathlon_lp.py --hours 2 --solver scipy   # sans Xpress
```

Le script recalcule les allures `p(k,j)` avec `model.py`, résout le programme linéaire, puis recommence avec les nouvelles distances jusqu'à convergence (programmation linéaire successive, environ 10 itérations).

Version Mosel : `optimisation/triathlon_equitable.mos`, avec les allures figées au point solution H = 8 h.

## Limites

- La matrice de transfert est estimée à partir de la littérature (VO2max, économie du geste), pas mesurée sur les athlètes eux-mêmes.
- Le transfert est supposé constant avec la distance, et la fatigue identique pour tous.
- Pas de préparation spécifique, pas de transitions, ravitaillement ni thermorégulation.
