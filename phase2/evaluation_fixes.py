"""Phase II evaluation fixes.

1. Rolling test years: train on every season before the test year, then test on
   2024, 2025 and 2026 in turn. That gives three times as many Mets test games,
   so the Mets result can be confirmed or ruled out.
2. A tougher baseline: each team's own season-to-date runs per game (shrunk
   toward the league), next to the usual training mean.
3. Probabilistic scores: log score and ranked probability score (RPS) reward a
   model for getting the whole spread of runs right, which MAE ignores.
4. A big-miss check: how much of RMSE comes from games with 10+ runs.

Run from the repo root (about 15 minutes):
    .venv/Scripts/python.exe phase2/evaluation_fixes.py
"""
from pathlib import Path
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
from scipy import stats
from sklearn.linear_model import LinearRegression, PoissonRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, build_features, load_data, repo

warnings.filterwarnings("ignore")
pytensor.config.cxx = ""
out = repo / "phase2" / "results"
pd.set_option("display.width", 200)

games, pitching = load_data()
K = np.arange(0, 41)                     # run totals scored on the probability grid

# Sanity check: with the 2024 cutoff, the rebuilt features must give the same
# 2026 linear-regression predictions that all_team_models.py saved.
g, _ = build_features(games, pitching, 2024)
fit = (g.season <= 2024).to_numpy()
X = g[FEATURES].to_numpy(float)
Z = (X - X[fit].mean(0)) / X[fit].std(0)
check = pd.Series(LinearRegression().fit(Z[fit], g.runs_scored[fit]).predict(Z), index=g.game_id + g.team)
saved = pd.read_csv(out / "predictions_2025_2026.csv")
saved = saved[saved.season == 2026]
assert np.allclose(check.loc[saved.game_id + saved.team].to_numpy(), saved["Linear regression"].to_numpy())
print("Rebuilt features reproduce the saved Phase 2 predictions.")


def nb_pmf(mean, r):
    """Negative binomial probabilities over K for each game (mean, dispersion r)."""
    mean = np.asarray(mean, float)[:, None]
    return stats.nbinom.pmf(K[None, :], r, r / (r + mean))


def scores(pmf, y):
    """Log score (higher is better) and RPS (lower is better) for each game."""
    log_score = np.log(np.clip(pmf[np.arange(len(y)), y], 1e-12, None))
    cdf = np.cumsum(pmf, axis=1)
    rps = ((cdf - (K[None, :] >= y[:, None])) ** 2).sum(axis=1)
    return log_score, rps


records = []
for test_season in (2024, 2025, 2026):
    t0 = time.time()
    g, league_runs = build_features(games, pitching, test_season - 1)
    fit = (g.season < test_season).to_numpy()
    tst = (g.season == test_season).to_numpy()
    y = g.runs_scored.to_numpy()
    X = g[FEATURES].to_numpy(float)
    Z = (X - X[fit].mean(0)) / X[fit].std(0)

    # Spread of runs in training, used to give the two baselines an NB distribution
    m, v = y[fit].mean(), y[fit].var()
    r_base = m ** 2 / (v - m)

    preds, pmfs = {}, {}
    preds["Baseline: training mean"] = np.full(tst.sum(), m)
    pmfs["Baseline: training mean"] = nb_pmf(preds["Baseline: training mean"], r_base)
    preds["Baseline: team runs/game"] = g.off_rpg.to_numpy()[tst]
    pmfs["Baseline: team runs/game"] = nb_pmf(preds["Baseline: team runs/game"], r_base)

    preds["Linear regression"] = LinearRegression().fit(Z[fit], y[fit]).predict(Z[tst])

    glm = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(Z[fit], y[fit])
    preds["Poisson GLM"] = glm.predict(Z[tst])
    pmfs["Poisson GLM"] = stats.poisson.pmf(K[None, :], preds["Poisson GLM"][:, None])

    with pm.Model():
        intercept = pm.Normal("intercept", mu=np.log(league_runs), sigma=1)
        slopes = pm.Normal("slopes", mu=0, sigma=1, shape=Z.shape[1])
        dispersion = pm.HalfNormal("dispersion", sigma=10)
        pm.NegativeBinomial("runs", mu=pm.math.exp(intercept + pm.math.dot(Z[fit], slopes)),
                            alpha=dispersion, observed=y[fit])
        trace = pm.sample(draws=500, tune=500, chains=2, cores=1, random_seed=42, progressbar=False)
    post = trace.posterior
    b0 = post["intercept"].values.ravel()
    b = post["slopes"].values.reshape(-1, Z.shape[1])
    alpha = post["dispersion"].values.ravel()
    rate = np.exp(b0[:, None] + b @ Z[tst].T)            # draws x games
    preds["Bayesian neg. binomial"] = rate.mean(0)
    pick = np.random.default_rng(0).choice(len(b0), 200, replace=False)   # 200 draws for the pmf
    pmfs["Bayesian neg. binomial"] = np.mean([nb_pmf(rate[i], alpha[i]) for i in pick], axis=0)
    rhat = max(float(az.rhat(trace)[v].max()) for v in post.data_vars)

    rec = g.loc[tst, ["season", "game_id", "team", "runs_scored"]].reset_index(drop=True)
    yt = y[tst]
    for name, p in preds.items():
        rec[f"pred | {name}"] = p
        if name in pmfs:
            rec[f"log score | {name}"], rec[f"RPS | {name}"] = scores(pmfs[name], yt)
    records.append(rec)
    print(f"Test {test_season}: trained on {fit.sum()} rows, tested on {tst.sum()}; "
          f"NB max R-hat {rhat:.3f}; {time.time() - t0:.0f}s")

rec = pd.concat(records, ignore_index=True)
rec.to_csv(out / "rolling_predictions.csv", index=False)
models = [c.split(" | ")[1] for c in rec.columns if c.startswith("pred | ")]
prob_models = [c.split(" | ")[1] for c in rec.columns if c.startswith("log score | ")]
mets = rec.team == "NYN"

# ------------------------------------------------------------- headline metrics
rows = []
for period in (2024, 2025, 2026, "2024-26"):
    in_period = rec.season.isin([2024, 2025, 2026] if period == "2024-26" else [period])
    for scope, sub in (("All teams", in_period), ("Mets only", in_period & mets)):
        d = rec[sub]
        for name in models:
            err = d.runs_scored - d[f"pred | {name}"]
            row = {"Test years": period, "Scope": scope, "Model": name, "Games": len(d),
                   "MAE": err.abs().mean(), "Median abs. error": err.abs().median(),
                   "RMSE": np.sqrt((err ** 2).mean())}
            if name in prob_models:
                row["Log score"] = d[f"log score | {name}"].mean()
                row["RPS"] = d[f"RPS | {name}"].mean()
            rows.append(row)
metrics = pd.DataFrame(rows)
metrics.round(4).to_csv(out / "rolling_metrics.csv", index=False)
print("\n", metrics[metrics["Test years"] == "2024-26"].round(3).to_string(index=False))

# ------------------------------------------------------------- bootstrap gains
# Paired bootstrap, resampling whole games so both teams' rows move together.
# Every gain is "positive = the model is better than the baseline".
boot_rng = np.random.default_rng(7)
gain_rows = []
for period in (2024, 2025, 2026, "2024-26"):
    in_period = rec.season.isin([2024, 2025, 2026] if period == "2024-26" else [period])
    for scope, sub in (("All teams", in_period), ("Mets only", in_period & mets)):
        d = rec[sub]
        uniq, inverse = np.unique(d.game_id, return_inverse=True)
        rows_per_game = np.bincount(inverse)
        picks = boot_rng.integers(0, len(uniq), (2000, len(uniq)))
        for base in ("Baseline: training mean", "Baseline: team runs/game"):
            for name in models:
                if name.startswith("Baseline") and name != "Baseline: team runs/game":
                    continue
                if name == base:
                    continue
                diffs = {"MAE": (d.runs_scored - d[f"pred | {base}"]).abs()
                                - (d.runs_scored - d[f"pred | {name}"]).abs()}
                if name in prob_models:
                    diffs["Log score"] = d[f"log score | {name}"] - d[f"log score | {base}"]
                    diffs["RPS"] = d[f"RPS | {base}"] - d[f"RPS | {name}"]
                for metric, diff in diffs.items():
                    per_game = np.bincount(inverse, weights=diff.to_numpy())
                    boots = per_game[picks].sum(1) / rows_per_game[picks].sum(1)
                    lo, hi = np.quantile(boots, [0.05, 0.95])
                    gain_rows.append({"Test years": period, "Scope": scope, "Baseline": base, "Model": name,
                                      "Metric": metric, "Gain": diff.mean(), "90% CI low": lo,
                                      "90% CI high": hi, "P(gain > 0)": (boots > 0).mean()})
gains = pd.DataFrame(gain_rows)
gains.round(4).to_csv(out / "rolling_gains.csv", index=False)
show = gains[(gains["Test years"] == "2024-26") & (gains.Model == "Bayesian neg. binomial")]
print("\nBayesian NB gains, 2024-26 pooled:\n", show.round(3).to_string(index=False))

# ------------------------------------------------------------- big-miss check
big_rows = []
for scope, sub in (("All teams", rec.index == rec.index), ("Mets only", mets)):
    d = rec[sub]
    big = d.runs_scored >= 10
    for name in ("Baseline: training mean", "Bayesian neg. binomial"):
        sq = (d.runs_scored - d[f"pred | {name}"]) ** 2
        big_rows.append({"Scope": scope, "Model": name, "Share of games with 10+ runs": big.mean(),
                         "Share of squared error from those games": sq[big].sum() / sq.sum(),
                         "RMSE, all games": np.sqrt(sq.mean()), "RMSE, games under 10 runs": np.sqrt(sq[~big].mean()),
                         "RMSE, games with 10+ runs": np.sqrt(sq[big].mean())})
big = pd.DataFrame(big_rows)
big.round(4).to_csv(out / "rolling_big_misses.csv", index=False)
print("\nBig misses, 2024-26 pooled:\n", big.round(3).to_string(index=False))

# ------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
nb = gains[(gains.Model == "Bayesian neg. binomial") & (gains.Metric == "MAE")]
for ax, scope in zip(axes, ("All teams", "Mets only")):
    for offset, base, color in ((-0.15, "Baseline: training mean", "#2a6fdb"),
                                (0.15, "Baseline: team runs/game", "#e07b39")):
        d = nb[(nb.Scope == scope) & (nb.Baseline == base)]
        x = np.arange(len(d)) + offset
        ax.errorbar(x, d.Gain, yerr=[d.Gain - d["90% CI low"], d["90% CI high"] - d.Gain],
                    fmt="o", color=color, capsize=3, label=f"vs {base.split(': ')[1]}")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(range(4), ["2024", "2025", "2026", "2024-26\npooled"])
    ax.set(title=f"{scope}", xlabel="Test year")
axes[0].set_ylabel("MAE gain, runs per game\n(positive = model better)")
axes[0].legend(fontsize=8)
fig.suptitle("Bayesian NB: MAE gain over each baseline (90% bootstrap interval)")
fig.tight_layout()
fig.savefig(out / "fig_rolling_gains.png", dpi=300, bbox_inches="tight")
print("\nSaved rolling results to", out)
