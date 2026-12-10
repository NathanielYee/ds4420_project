"""Phase II prototype: all-team pregame features and models.

Acts on the Phase I conclusions:
  * the Mets-only lineup inputs barely correlate with runs, so try inputs
    with a stronger relationship (opponent run prevention, starter K-BB%,
    bullpen, park, team offense, recent form);
  * expand the scope from 810 Mets games to all 30 teams (~24k team-games);
  * check whether a more flexible model (gradient boosting) or a
    hierarchical Bayesian model helps once the inputs change.

Fit on 2022-24, select gradient boosting settings on 2025, test once on 2026.
Every feature uses only games on earlier dates.

Run from the repo root:  .venv/Scripts/python.exe phase2/all_team_models.py
"""
from pathlib import Path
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, PoissonRegressor

warnings.filterwarnings("ignore")
pytensor.config.cxx = ""          # no C compiler on this machine; same as main.ipynb

repo = Path(__file__).resolve().parent.parent
out = repo / "phase2" / "results"
out.mkdir(parents=True, exist_ok=True)

games = pd.read_csv(repo / "all_team_games_2022_2026_mlbam.csv")
pitching = pd.read_csv(repo / "player_pitching_2022_2026.csv")

# ---------------------------------------------------------------- cleaning
# The A's changed code from OAK to ATH in 2025: treat them as one franchise.
for col in ("team", "opponent"):
    games[col] = games[col].replace("OAK", "ATH")
pitching["team"] = pitching["team"].replace("OAK", "ATH")

# 2022-25 use Retrosheet park codes, 2026 uses MLBAM venue ids. Map each team's
# main 2026 home venue to that team's most common 2022-25 park (for the Rays
# this is Tropicana Field, STP01, not their temporary 2025 park).
home_rows = games[games.home == 1]
usual_park = (home_rows[home_rows.season <= 2025].groupby("team").ballpark
              .agg(lambda s: s.value_counts().index[0]))
main_2026 = (home_rows[home_rows.season == 2026].groupby("team").ballpark
             .agg(lambda s: s.value_counts().index[0]))
venue_map = {venue: usual_park[team] for team, venue in main_2026.items()}
games["park"] = games.ballpark.replace(venue_map)

train_mask = games.season <= 2024
league_runs = games.loc[train_mask, "runs_scored"].mean()      # per team-game


def before_date(df, keys, cols):
    """Per (keys, date): sums of cols over strictly earlier dates for those keys."""
    daily = df.groupby(keys + ["date"])[cols].sum().reset_index().sort_values(keys + ["date"])
    earlier = daily.groupby(keys)[cols].cumsum() - daily[cols]
    daily[[f"pre_{c}" for c in cols]] = earlier.to_numpy()
    return daily[keys + ["date"] + [f"pre_{c}" for c in cols]]


def shrink(total, count, prior, k):
    """Empirical-Bayes style shrinkage: (total + k*prior) / (count + k)."""
    return (total + k * prior) / (count + k)


games["n"] = 1
g = games.copy()

# Team offense, season to date (shrunk toward the league mean with 20 games).
off = before_date(games, ["team", "season"], ["runs_scored", "n"])
g = g.merge(off, on=["team", "season", "date"], how="left")
g["off_rpg"] = shrink(g.pre_runs_scored, g.pre_n, league_runs, 20)

# Recent form: runs per game over the previous 15 game-days (any season).
daily = games.groupby(["team", "date"])[["runs_scored", "n"]].sum().reset_index().sort_values(["team", "date"])
roll = daily.groupby("team")[["runs_scored", "n"]].transform(lambda s: s.shift().rolling(15, min_periods=1).sum())
daily["off_recent"] = shrink(roll.runs_scored.fillna(0), roll.n.fillna(0), league_runs, 10)
g = g.merge(daily[["team", "date", "off_recent"]], on=["team", "date"], how="left")

# Opponent run prevention, season to date.
opp = before_date(games, ["team", "season"], ["runs_allowed", "n"]).rename(
    columns={"team": "opponent", "pre_runs_allowed": "opp_pre_ra", "pre_n": "opp_pre_n"})
g = g.merge(opp, on=["opponent", "season", "date"], how="left")
g["opp_ra"] = shrink(g.opp_pre_ra, g.opp_pre_n, league_runs, 20)

# Opposing starter: ERA and (K - BB) / batters faced, all appearances since 2022.
ptrain = pitching[pitching.season <= 2024]
league_era = 27 * ptrain.earned_runs.sum() / ptrain.outs.sum()
league_kbb = (ptrain.strikeouts.sum() - ptrain.walks_allowed.sum()) / ptrain.batters_faced.sum()
sp = before_date(pitching, ["player_id"], ["earned_runs", "outs", "strikeouts", "walks_allowed", "batters_faced"])
sp = sp.rename(columns={"player_id": "opposing_starting_pitcher"})
g = g.merge(sp, on=["opposing_starting_pitcher", "date"], how="left")
for c in ["pre_earned_runs", "pre_outs", "pre_strikeouts", "pre_walks_allowed", "pre_batters_faced"]:
    g[c] = g[c].fillna(0)                                         # debut: no history
g["sp_era"] = 27 * shrink(g.pre_earned_runs, g.pre_outs, league_era / 27, 150)
g["sp_kbb"] = shrink(g.pre_strikeouts - g.pre_walks_allowed, g.pre_batters_faced, league_kbb, 200)

# Opponent bullpen ERA (non-starter appearances), season to date.
relief = pitching[pitching.games_started != 1]
rtrain = relief[relief.season <= 2024]
league_bp_era = 27 * rtrain.earned_runs.sum() / rtrain.outs.sum()
bp = before_date(relief, ["team", "season"], ["earned_runs", "outs"]).rename(
    columns={"team": "opponent", "pre_earned_runs": "bp_pre_er", "pre_outs": "bp_pre_outs"})
g = g.merge(bp, on=["opponent", "season", "date"], how="left")
g["bp_era"] = 27 * shrink(g.bp_pre_er.fillna(0), g.bp_pre_outs.fillna(0), league_bp_era / 27, 300)

# Park factor: total runs per game at this park before this date, as a ratio
# to the league average (shrunk with 81 games, i.e. half a season of home games).
park_games = games[games.home == 1].assign(total=lambda d: d.runs_scored + d.runs_allowed)
pk = before_date(park_games, ["park"], ["total", "n"]).rename(
    columns={"pre_total": "park_pre_total", "pre_n": "park_pre_n"})
g = g.merge(pk, on=["park", "date"], how="left")
g["park_factor"] = shrink(g.park_pre_total.fillna(0), g.park_pre_n.fillna(0), 2 * league_runs, 81) / (2 * league_runs)

features = ["off_rpg", "off_recent", "opp_ra", "sp_era", "sp_kbb", "bp_era", "park_factor", "home"]
labels = {"off_rpg": "Team runs/game (season)", "off_recent": "Team runs/game (last 15)",
          "opp_ra": "Opp. runs allowed/game", "sp_era": "Opp. starter ERA",
          "sp_kbb": "Opp. starter K-BB%", "bp_era": "Opp. bullpen ERA",
          "park_factor": "Park factor", "home": "Home game"}
assert g[features].notna().all().all(), g[features].isna().sum()
assert len(g) == len(games)

fit, val, test = (g.season <= 2024).to_numpy(), (g.season == 2025).to_numpy(), (g.season == 2026).to_numpy()
mets = (g.team == "NYN").to_numpy()
y = g.runs_scored.to_numpy().astype(float)
X = g[features].to_numpy(float)
mu_x, sd_x = X[fit].mean(0), X[fit].std(0)
Z = (X - mu_x) / sd_x
print(f"Rows: fit {fit.sum()}, validation {val.sum()}, test {test.sum()}; Mets test games {(test & mets).sum()}")

# Correlations on training rows (all teams) and on Mets training rows.
corr = pd.DataFrame({
    "All teams (2022-24)": g.loc[fit, features].corrwith(g.loc[fit, "runs_scored"]),
    "Mets only (2022-24)": g.loc[fit & mets, features].corrwith(g.loc[fit & mets, "runs_scored"]),
}).rename(index=labels)
corr.round(3).to_csv(out / "feature_correlations.csv")
print("\nCorrelation with runs scored:\n", corr.round(3))

# ---------------------------------------------------------------- models
predictions = {"Baseline (training mean)": np.full(len(g), y[fit].mean())}

linear = LinearRegression().fit(Z[fit], y[fit])
predictions["Linear regression"] = linear.predict(Z)

glm = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(Z[fit], y[fit])
predictions["Poisson GLM"] = glm.predict(Z)

# Gradient boosting with a Poisson loss: pick settings by 2025 MAE.
best = None
for lr in (0.03, 0.1):
    for iters in (100, 300):
        for leaves in (7, 15):
            m = HistGradientBoostingRegressor(loss="poisson", learning_rate=lr, max_iter=iters,
                                              max_leaf_nodes=leaves, min_samples_leaf=100,
                                              random_state=42).fit(X[fit], y[fit])
            mae = np.abs(y[val] - m.predict(X[val])).mean()
            if best is None or mae < best[0]:
                best = (mae, m, dict(learning_rate=lr, max_iter=iters, max_leaf_nodes=leaves))
print(f"\nGradient boosting chosen on 2025: {best[2]} (validation MAE {best[0]:.3f})")
predictions["Gradient boosting"] = best[1].predict(X)

# Bayesian negative binomial models (PyMC).
teams = sorted(g.team.unique())
team_idx = g.team.map({t: i for i, t in enumerate(teams)}).to_numpy()
opp_idx = g.opponent.map({t: i for i, t in enumerate(teams)}).to_numpy()


def fit_nb(hierarchical):
    with pm.Model():
        intercept = pm.Normal("intercept", mu=np.log(league_runs), sigma=1)
        slopes = pm.Normal("slopes", mu=0, sigma=1, shape=Z.shape[1])
        eta = intercept + pm.math.dot(Z[fit], slopes)
        if hierarchical:
            # partial pooling: each team gets its own offense and defense adjustment
            sigma_off = pm.HalfNormal("sigma_off", 0.2)
            sigma_def = pm.HalfNormal("sigma_def", 0.2)
            team_off = pm.Deterministic("team_off", sigma_off * pm.Normal("z_off", 0, 1, shape=len(teams)))
            team_def = pm.Deterministic("team_def", sigma_def * pm.Normal("z_def", 0, 1, shape=len(teams)))
            eta = eta + team_off[team_idx[fit]] + team_def[opp_idx[fit]]
        dispersion = pm.HalfNormal("dispersion", sigma=10)
        pm.NegativeBinomial("runs", mu=pm.math.exp(eta), alpha=dispersion, observed=y[fit])
        # the hierarchical model needs longer tuning and smaller steps to converge
        n = 1000 if hierarchical else 500
        trace = pm.sample(draws=n, tune=n, chains=2, cores=1, random_seed=42, progressbar=False,
                          target_accept=0.95 if hierarchical else 0.8)
    diverging = int(trace.sample_stats["diverging"].values.sum())
    rhat = max(float(az.rhat(trace)[v].max()) for v in trace.posterior.data_vars)
    ess = min(float(az.ess(trace)[v].min()) for v in trace.posterior.data_vars)
    print(f"  diagnostics: divergences {diverging}, max R-hat {rhat:.3f}, min bulk ESS {ess:.0f}")
    return trace


def nb_predict(trace, hierarchical, rng):
    post = trace.posterior
    b0 = post["intercept"].values.ravel()
    b = post["slopes"].values.reshape(-1, Z.shape[1])
    eta = b0[:, None] + b @ Z.T
    if hierarchical:
        eta += post["team_off"].values.reshape(-1, len(teams))[:, team_idx]
        eta += post["team_def"].values.reshape(-1, len(teams))[:, opp_idx]
    rate = np.exp(eta)                                     # draws x games
    alpha = post["dispersion"].values.ravel()[:, None]
    draws = rng.poisson(rng.gamma(alpha, rate / alpha))    # negative binomial draws
    lower, upper = np.quantile(draws, [0.05, 0.95], axis=0)
    return rate.mean(0), lower, upper


rng = np.random.default_rng(42)
intervals = {}
traces = {}
for name, hier in (("Bayesian neg. binomial", False), ("Hierarchical Bayesian NB", True)):
    t0 = time.time()
    traces[name] = fit_nb(hier)
    predictions[name], lo, hi = nb_predict(traces[name], hier, rng)
    intervals[name] = (lo, hi)
    print(f"{name}: sampled in {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- evaluation
def metrics(actual, pred):
    err = actual - pred
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "R²": 1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum(),
            "Mean residual": err.mean(), "Pred. min": pred.min(), "Pred. max": pred.max()}


rows = []
for split, mask in (("2025 validation", val), ("2026 test", test)):
    for scope, sub in (("All teams", mask), ("Mets only", mask & mets)):
        for name, pred in predictions.items():
            r = {"Split": split, "Scope": scope, "Model": name, "Games": int(sub.sum()), **metrics(y[sub], pred[sub])}
            if name in intervals:
                lo, hi = intervals[name]
                r["90% coverage"] = np.mean((y[sub] >= lo[sub]) & (y[sub] <= hi[sub]))
            rows.append(r)
results = pd.DataFrame(rows)
results.round(4).to_csv(out / "phase2_metrics.csv", index=False)
pd.set_option("display.width", 200)
print("\n", results.round(3).to_string(index=False))

# Save per-game predictions for 2025-26 so results can be re-checked without refitting.
keep = val | test
saved = g.loc[keep, ["season", "date", "game_id", "team", "opponent", "home", "runs_scored"]].copy()
for name, pred in predictions.items():
    saved[name] = pred[keep]
for name, (lo, hi) in intervals.items():
    saved[name + " 5%"], saved[name + " 95%"] = lo[keep], hi[keep]
saved.to_csv(out / "predictions_2025_2026.csv", index=False)

# Is the MAE gain over the baseline bigger than chance? Paired bootstrap on the
# 2026 test games, resampling whole games (both teams' rows move together).
boot_rng = np.random.default_rng(7)
gain_rows = []
for scope, sub in (("All teams", test), ("Mets only", test & mets)):
    ids = g.loc[sub, "game_id"].to_numpy()
    uniq, inverse = np.unique(ids, return_inverse=True)
    base_err = np.abs(y[sub] - predictions["Baseline (training mean)"][sub])
    for name in predictions:
        if name.startswith("Baseline"):
            continue
        diff = base_err - np.abs(y[sub] - predictions[name][sub])    # >0 means the model is better
        per_game = np.bincount(inverse, weights=diff)
        rows_per_game = np.bincount(inverse)
        boots = []
        for _ in range(2000):
            pick_games = boot_rng.integers(0, len(uniq), len(uniq))
            boots.append(per_game[pick_games].sum() / rows_per_game[pick_games].sum())
        lo_g, hi_g = np.quantile(boots, [0.05, 0.95])
        gain_rows.append({"Scope": scope, "Model": name, "MAE gain vs baseline": diff.mean(),
                          "90% CI low": lo_g, "90% CI high": hi_g, "P(gain > 0)": np.mean(np.array(boots) > 0)})
gains = pd.DataFrame(gain_rows)
gains.round(4).to_csv(out / "mae_gain_bootstrap_2026.csv", index=False)
print("\nMAE gain over the baseline on 2026 (paired game bootstrap):\n", gains.round(3).to_string(index=False))

# Bayesian NB coefficients, as % change in expected runs per +1 SD.
post = traces["Bayesian neg. binomial"].posterior
slopes = post["slopes"].values.reshape(-1, len(features))
coef = pd.DataFrame({
    "Input": [labels[f] for f in features],
    "% change per +1 SD": (np.exp(slopes.mean(0)) - 1) * 100,
    "90% lower": (np.exp(np.quantile(slopes, 0.05, axis=0)) - 1) * 100,
    "90% upper": (np.exp(np.quantile(slopes, 0.95, axis=0)) - 1) * 100,
    "P(effect > 0)": (slopes > 0).mean(0),
})
coef.round(3).to_csv(out / "nb_coefficients.csv", index=False)
print("\nBayesian NB coefficients:\n", coef.round(3).to_string(index=False))
print("dispersion", post["dispersion"].values.mean().round(3))

# ---------------------------------------------------------------- figures
# 1. Correlations: Phase I inputs vs Phase II inputs.
phase1 = pd.Series({"Lineup avg. OBP": 0.025, "Lineup avg. SLG": 0.008, "Home game (Mets)": -0.026,
                    "Opp. starter ERA (Mets)": 0.018})
fig, ax = plt.subplots(figsize=(7, 4.2))
allc = corr["All teams (2022-24)"].sort_values(key=np.abs)
ax.barh(list(phase1.index), phase1.abs(), color="#bbbbbb", label="Phase I inputs (Mets, 2022-24)")
ax.barh(list(allc.index), allc.abs(), color="#4c72b0", label="Phase II inputs (all teams, 2022-24)")
for i, v in enumerate(list(phase1) + list(allc)):
    ax.text(abs(v) + 0.002, i, f"{v:+.3f}", va="center", fontsize=8)
ax.set_xlim(0, 0.135)
ax.set(xlabel="|correlation| with runs scored in the game", title="Input strength: Phase I vs Phase II")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.savefig(out / "fig_feature_correlations.png", dpi=300); plt.close()

# 2. Mets 2026 test MAE: Phase I models vs Phase II models.
p1 = pd.read_csv(repo / "evaluation_metrics_2026.csv")[["Model", "MAE"]]
p1["Phase"] = "Phase I (Mets-only)"
p2 = results[(results.Split == "2026 test") & (results.Scope == "Mets only")][["Model", "MAE"]].copy()
p2["Phase"] = "Phase II (all-team)"
both = pd.concat([p1, p2]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 4.6))
colors = both.Phase.map({"Phase I (Mets-only)": "#bbbbbb", "Phase II (all-team)": "#4c72b0"})
ax.barh(both.Model + "  [" + both.Phase.str.split(" ").str[1] + "]", both.MAE, color=colors)
ax.invert_yaxis(); ax.set_xlim(both.MAE.min() - 0.08, both.MAE.max() + 0.03)
for i, v in enumerate(both.MAE):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
ax.set(xlabel="MAE on the Mets' 2026 games (runs)", title="Same 162 Mets test games: Phase I vs Phase II models")
plt.tight_layout(); plt.savefig(out / "fig_mets_2026_mae.png", dpi=300); plt.close()

# 3. Prediction spread on 2026 test games, all teams: Phase II best model.
pick = "Hierarchical Bayesian NB"
fig, ax = plt.subplots(figsize=(6.5, 4))
jitter = np.random.default_rng(0).uniform(-0.25, 0.25, test.sum())
ax.scatter(y[test] + jitter, predictions[pick][test], s=4, alpha=0.25, color="#4c72b0", label=pick)
ax.plot([0, 20], [0, 20], "k--", lw=1, label="Perfect prediction")
ax.set(xlim=(-0.5, 20), ylim=(0, 20), xlabel="Actual runs", ylabel="Predicted runs",
       title=f"All 2026 test games: predictions span {predictions[pick][test].min():.1f}-{predictions[pick][test].max():.1f}")
ax.legend(loc="upper left"); plt.tight_layout()
plt.savefig(out / "fig_actual_vs_predicted_2026.png", dpi=300); plt.close()
print("\nSaved results to", out)
