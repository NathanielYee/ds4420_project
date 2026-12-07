"""Phase II pregame features, rebuilt for any training cutoff.

Same features as all_team_models.py, but every league prior (league runs,
starter ERA and K-BB%, bullpen ERA) comes only from seasons up to
`last_train_season`. That lets us test on 2024, 2025 and 2026 in turn without
the test season leaking into the priors.
"""
from pathlib import Path

import numpy as np
import pandas as pd

repo = Path(__file__).resolve().parent.parent

FEATURES = ["off_rpg", "off_recent", "opp_ra", "sp_era", "sp_kbb", "bp_era", "park_factor", "home"]


def load_data():
    games = pd.read_csv(repo / "all_team_games_2022_2026_mlbam.csv")
    pitching = pd.read_csv(repo / "player_pitching_2022_2026.csv")

    # The A's changed code from OAK to ATH in 2025: treat them as one franchise.
    for col in ("team", "opponent"):
        games[col] = games[col].replace("OAK", "ATH")
    pitching["team"] = pitching["team"].replace("OAK", "ATH")

    # 2026 uses MLBAM venue ids; map each team's main 2026 venue to its usual 2022-25 park.
    home_rows = games[games.home == 1]
    usual_park = (home_rows[home_rows.season <= 2025].groupby("team").ballpark
                  .agg(lambda s: s.value_counts().index[0]))
    main_2026 = (home_rows[home_rows.season == 2026].groupby("team").ballpark
                 .agg(lambda s: s.value_counts().index[0]))
    games["park"] = games.ballpark.replace({venue: usual_park[team] for team, venue in main_2026.items()})
    games["n"] = 1
    return games, pitching


def before_date(df, keys, cols):
    """Per (keys, date): sums of cols over strictly earlier dates for those keys."""
    daily = df.groupby(keys + ["date"])[cols].sum().reset_index().sort_values(keys + ["date"])
    earlier = daily.groupby(keys)[cols].cumsum() - daily[cols]
    daily[[f"pre_{c}" for c in cols]] = earlier.to_numpy()
    return daily[keys + ["date"] + [f"pre_{c}" for c in cols]]


def shrink(total, count, prior, k):
    """Empirical-Bayes style shrinkage: (total + k*prior) / (count + k)."""
    return (total + k * prior) / (count + k)


def build_features(games, pitching, last_train_season):
    train = games.season <= last_train_season
    league_runs = games.loc[train, "runs_scored"].mean()
    g = games.copy()

    off = before_date(games, ["team", "season"], ["runs_scored", "n"])
    g = g.merge(off, on=["team", "season", "date"], how="left")
    g["off_rpg"] = shrink(g.pre_runs_scored, g.pre_n, league_runs, 20)

    daily = games.groupby(["team", "date"])[["runs_scored", "n"]].sum().reset_index().sort_values(["team", "date"])
    roll = daily.groupby("team")[["runs_scored", "n"]].transform(lambda s: s.shift().rolling(15, min_periods=1).sum())
    daily["off_recent"] = shrink(roll.runs_scored.fillna(0), roll.n.fillna(0), league_runs, 10)
    g = g.merge(daily[["team", "date", "off_recent"]], on=["team", "date"], how="left")

    opp = before_date(games, ["team", "season"], ["runs_allowed", "n"]).rename(
        columns={"team": "opponent", "pre_runs_allowed": "opp_pre_ra", "pre_n": "opp_pre_n"})
    g = g.merge(opp, on=["opponent", "season", "date"], how="left")
    g["opp_ra"] = shrink(g.opp_pre_ra, g.opp_pre_n, league_runs, 20)

    ptrain = pitching[pitching.season <= last_train_season]
    league_era = 27 * ptrain.earned_runs.sum() / ptrain.outs.sum()
    league_kbb = (ptrain.strikeouts.sum() - ptrain.walks_allowed.sum()) / ptrain.batters_faced.sum()
    sp = before_date(pitching, ["player_id"], ["earned_runs", "outs", "strikeouts", "walks_allowed", "batters_faced"])
    g = g.merge(sp.rename(columns={"player_id": "opposing_starting_pitcher"}),
                on=["opposing_starting_pitcher", "date"], how="left")
    for c in ["pre_earned_runs", "pre_outs", "pre_strikeouts", "pre_walks_allowed", "pre_batters_faced"]:
        g[c] = g[c].fillna(0)
    g["sp_era"] = 27 * shrink(g.pre_earned_runs, g.pre_outs, league_era / 27, 150)
    g["sp_kbb"] = shrink(g.pre_strikeouts - g.pre_walks_allowed, g.pre_batters_faced, league_kbb, 200)

    relief = pitching[pitching.games_started != 1]
    rtrain = relief[relief.season <= last_train_season]
    league_bp_era = 27 * rtrain.earned_runs.sum() / rtrain.outs.sum()
    bp = before_date(relief, ["team", "season"], ["earned_runs", "outs"]).rename(
        columns={"team": "opponent", "pre_earned_runs": "bp_pre_er", "pre_outs": "bp_pre_outs"})
    g = g.merge(bp, on=["opponent", "season", "date"], how="left")
    g["bp_era"] = 27 * shrink(g.bp_pre_er.fillna(0), g.bp_pre_outs.fillna(0), league_bp_era / 27, 300)

    park_games = games[games.home == 1].assign(total=lambda d: d.runs_scored + d.runs_allowed)
    pk = before_date(park_games, ["park"], ["total", "n"]).rename(
        columns={"pre_total": "park_pre_total", "pre_n": "park_pre_n"})
    g = g.merge(pk, on=["park", "date"], how="left")
    g["park_factor"] = shrink(g.park_pre_total.fillna(0), g.park_pre_n.fillna(0), 2 * league_runs, 81) / (2 * league_runs)

    assert g[FEATURES].notna().all().all()
    assert len(g) == len(games)
    return g, league_runs
