# Can pregame data predict New York Mets runs?

DS 4420 final project by Junxiang Lin and Nathaniel Yee.

We tried to predict how many runs the Mets score in a game using only what is known before first pitch: the starting lineup, the pitchers and the ballpark. Models were trained on 2022–24, checked on 2025 and tested on 2026.

## What's here

| Path | What it is |
|---|---|
| `main.ipynb` | Everything in one notebook: Mets-only models, expanded all-team models, rolling tests and report figures |
| `phase2/` | The expanded models as standalone scripts (same code as the notebook cells) |
| `phase2/results/` | Saved metrics, predictions and figures from the expanded models |
| `report/figures/` | Figures for the report |
| `prepare_lineups.py`, `build_mets_pregame.py`, `data_io.py` | Scripts that download the raw data and build the CSVs |
| `*.csv` (repo root) | Game, lineup and pitching data the notebook reads |
| `papers/` | Papers we cite |

## Models

**Mets-only**
- LSTM and CNN that read the nine starters' pregame stats in batting order
- Linear regression, Bayesian Poisson and Bayesian negative binomial, using lineup-average OBP and SLG, home/away and opposing starter ERA

**Expanded** (trained on every team's games, 8 pregame inputs including opponent pitching and park factor)
- Linear regression, Poisson GLM, gradient boosting, Bayesian negative binomial, and a hierarchical negative binomial with team effects

## Results in short

- On the 2026 Mets, every model beat the training-average baseline on MAE, but only slightly (best expanded model 2.705 vs 2.760).
- R² was slightly negative for every model, so pregame data explains very little of the game-to-game variation in runs.
- In rolling tests (train on earlier seasons, test on 2024, 2025 and 2026), the expanded negative binomial's predicted median beat always guessing 4 runs across all teams in every year. For the Mets alone the gain was smaller and not clearly above zero.

## Running it

Python 3.13. Main packages: numpy, pandas, matplotlib, scipy, scikit-learn, tensorflow, pymc, arviz.

```
python -m venv .venv
.venv\Scripts\activate
pip install numpy pandas matplotlib scipy scikit-learn tensorflow pymc arviz jupyter
```

Then open `main.ipynb` and run it top to bottom from the repo folder.

- The expanded models take about 25 minutes (mostly the hierarchical model). Set `RUN_PHASE2 = False` near the start of the Phase 2 section to skip them and use the saved results in `phase2/results/`.
- The CNN and Bayesian results can change slightly between runs.
- The CSVs are already in the repo. To rebuild them, run `python prepare_lineups.py` (it downloads Retrosheet data for 2022–25 and MLB Stats API box scores for 2026).

## Data

- 2022–25 games: [Retrosheet](https://www.retrosheet.org/)
- 2026 games: MLB Stats API
- Player IDs: the [Chadwick Bureau register](https://github.com/chadwickbureau/register)
