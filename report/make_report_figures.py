"""Regenerate the Phase I report figures from main.ipynb.

Runs the Phase I notebook cells as they are (nothing in the notebook is changed),
then draws every figure used in the report. The notebook's own output files
(evaluation_metrics_2026.csv/png, run_distributions_2026.png) are written to a
temporary folder so the committed copies are not overwritten.

The CNN's results depend on the TensorFlow version, so regenerated CNN numbers
can differ from the report in the third decimal (TensorFlow 2.22 gives CNN MAE
2.795; the report's run gave 2.792). Every other model reproduces exactly. The
exact images used in the report are committed in report/figures/.

Run from the repo root (several minutes: trains the CNN and LSTM, samples PyMC):
    .venv/Scripts/python.exe report/make_report_figures.py
Output: report/figures_regenerated/
"""
import json
import os
import tempfile
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
repo = Path(__file__).resolve().parent.parent
out = repo / "report" / "figures_regenerated"
sec3 = out / "section3"
sec3.mkdir(parents=True, exist_ok=True)
os.chdir(repo)

# ------------------------------------------------------------- run Phase I
nb = json.load(open(repo / "main.ipynb", encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"][:12] if c["cell_type"] == "code"]
evaluation_cell = code.pop()          # last Phase I cell: metrics table and plots
ns = {}
for i, cell in enumerate(code, 1):
    print(f"Running Phase I code cell {i}/{len(code) + 1}", flush=True)
    exec(cell, ns)

# The evaluation cell calls plt.show() nine times. Save each figure under its
# report name instead, and send the cell's own files to a temporary folder.
show_names = ["0_results_table", "8_run_distributions_2026", "1_cnn_training_curve",
              "2_lstm_training_curve", "3_cnn_learning_rate", "4_test_error_bars",
              "5_actual_vs_predicted", "6_residuals", "7_error_distributions"]
shown = iter(show_names)
original_show = plt.show
plt.show = lambda *a, **k: plt.gcf().savefig(out / f"{next(shown)}.png", dpi=300, bbox_inches="tight")
ns["data_dir"] = Path(tempfile.mkdtemp())
print(f"Running Phase I code cell {len(code) + 1}/{len(code) + 1}", flush=True)
exec(evaluation_cell, ns)
plt.show = original_show

y, test, scores = ns["y"], ns["test"], ns["scores"]
feature_names = list(ns["bayes_features"].columns)
labels = {"on_base": "Lineup avg. OBP", "slugging": "Lineup avg. SLG",
          "home": "Home game", "pitcher_era": "Opp. starter ERA"}


def save(path):
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------- coefficient table (fig 9)
rows = []
for name, (model, trace) in ns["count_models"].items():
    post = trace.posterior
    draws = {"intercept": post["intercept"].values.ravel()}
    slopes = post["slopes"].values.reshape(-1, len(feature_names))
    draws.update({f: slopes[:, j] for j, f in enumerate(feature_names)})
    if "dispersion" in post:
        draws["dispersion"] = post["dispersion"].values.ravel()
    for term, d in draws.items():
        is_slope = term in feature_names
        lo, hi = np.quantile(d, [0.05, 0.95])
        rows.append({"Model": name, "Term": term, "Posterior mean": d.mean(), "lo": lo, "hi": hi,
                     "Runs multiplier": np.exp(d.mean()) if is_slope else np.nan,
                     "P(effect > 0)": (d > 0).mean() if is_slope else np.nan})
coef = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(12, 0.45 * len(coef) + 1.5))
ax.axis("off")
ax.set_title("Bayesian count models: posterior coefficients (inputs standardized)", pad=12)
ax.table(
    cellText=[[r.Model, r.Term, f"{r['Posterior mean']:.3f}", f"[{r.lo:.3f}, {r.hi:.3f}]",
               "" if np.isnan(r["Runs multiplier"]) else f"{r['Runs multiplier']:.3f}",
               "" if np.isnan(r["P(effect > 0)"]) else f"{r['P(effect > 0)']:.2f}"] for _, r in coef.iterrows()],
    colLabels=["Model", "Term", "Posterior mean", "90% interval", "Runs multiplier", "P(effect > 0)"],
    cellLoc="center", colColours=["#e8eef7"] * 6, bbox=[0, 0, 1, 0.85],
)
fig.savefig(out / "9_coefficients.png", dpi=300, bbox_inches="tight")
fig.savefig(sec3 / "Fig4_Bayesian_Poisson_vs_NegBinomial_coefficients.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------- section III
# Fig 1: CNN and LSTM training curves side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, (name, history) in zip(axes, (("CNN", ns["cnn_history"]), ("LSTM", ns["lstm_history"]))):
    epochs = range(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="Training")
    ax.plot(epochs, history["val_loss"], label="Validation")
    ax.set(title=f"{name}: Training vs. Validation", xlabel="Epoch", ylabel="MSE (runs²)")
    ax.legend()
plt.tight_layout()
save(sec3 / "Fig1_LSTM_vs_CNN_training_curves.png")

# Fig 2: CNN and LSTM test metrics against the baseline
m = pd.DataFrame.from_dict(scores, orient="index").loc[["Baseline", "CNN", "LSTM"]]
fig, ax = plt.subplots(figsize=(6.5, 1.4))
ax.axis("off")
t = ax.table(cellText=[[k] + [f"{v:.3f}" for v in r] for k, r in m.iterrows()],
             colLabels=["Model"] + list(m.columns), loc="center", cellLoc="center",
             colWidths=[0.17, 0.14, 0.14, 0.14, 0.26])
t.auto_set_font_size(False)
t.set_fontsize(10)
t.scale(1, 1.6)
for j in range(len(m.columns) + 1):
    t[0, j].set_facecolor("#dde5f0")
    t[0, j].set_text_props(weight="bold")
ax.set_title("2026 test set: CNN and LSTM vs. constant baseline", fontsize=11)
save(sec3 / "Fig2_LSTM_vs_CNN_test_metrics.png")

# Fig 3: same figure as 8_run_distributions_2026
(sec3 / "Fig3_Bayesian_Poisson_vs_NegBinomial_run_distributions.png").write_bytes(
    (out / "8_run_distributions_2026.png").read_bytes())

# Fig 4: % change in expected runs per +1 SD, heatmap and interval plot
models, short = ["Bayesian Poisson", "Bayesian neg. binomial"], ["Poisson", "Neg. binomial"]
pct = lambda v: (np.exp(v) - 1) * 100
cell = lambda col, model, term: coef[(coef.Model == model) & (coef.Term == term)][col].item()
M = np.array([[pct(cell("Posterior mean", mo, f)) for mo in models] for f in feature_names])
L = np.array([[pct(cell("lo", mo, f)) for mo in models] for f in feature_names])
H = np.array([[pct(cell("hi", mo, f)) for mo in models] for f in feature_names])
P = np.array([[cell("P(effect > 0)", mo, f) for mo in models] for f in feature_names])

fig, ax = plt.subplots(figsize=(6.5, 3.6))
im = ax.imshow(M, cmap="RdBu", vmin=-4, vmax=4, aspect="auto")
for i in range(len(feature_names)):
    for j in range(len(models)):
        ax.text(j, i - 0.1, f"{M[i, j]:+.1f}%", ha="center", va="center", fontsize=15, weight="bold")
        ax.text(j, i + 0.23, f"P(effect > 0) = {P[i, j]:.2f}", ha="center", va="center", fontsize=9, color="#333")
ax.set_xticks(range(len(models)), short, fontsize=11)
ax.set_yticks(range(len(feature_names)), [labels[f] for f in feature_names], fontsize=11)
ax.set_xticks(np.arange(-0.5, len(models)), minor=True)
ax.set_yticks(np.arange(-0.5, len(feature_names)), minor=True)
ax.grid(which="minor", color="white", linewidth=3)
ax.tick_params(which="both", length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_title("Change in expected runs per +1 SD of each input", fontsize=11)
fig.colorbar(im, ax=ax, label="% change in expected runs")
plt.tight_layout()
save(sec3 / "Fig4_Bayesian_coefficients_heatmap_final.png")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
rows_y = np.arange(len(feature_names))
for j, (color, offset) in enumerate(zip(["#4c72b0", "#dd8452"], [-0.15, 0.15])):
    ax.errorbar(M[:, j], rows_y + offset, xerr=[M[:, j] - L[:, j], H[:, j] - M[:, j]],
                fmt="o", color=color, capsize=3, label=short[j])
ax.axvline(0, color="black", lw=0.8, ls="--")
ax.set_yticks(rows_y, [labels[f] for f in feature_names])
ax.invert_yaxis()
ax.set(xlabel="% change in expected runs per +1 SD (posterior mean, 90% interval)",
       title="Bayesian coefficients with 90% credible intervals")
ax.legend(loc="lower right")
plt.tight_layout()
save(sec3 / "Fig4_Bayesian_coefficients_intervals.png")

# Fig 5: linear regression coefficients
coefs = ns["linear"].coef_
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.barh([labels[f] for f in feature_names], coefs, color=["#4c72b0" if v > 0 else "#c44e52" for v in coefs])
ax.axvline(0, color="black", lw=0.8)
ax.invert_yaxis()
for i, v in enumerate(coefs):
    ax.text(v + (0.004 if v > 0 else -0.004), i, f"{v:+.3f}", va="center",
            ha="left" if v > 0 else "right", fontsize=9)
ax.set_xlim(-0.15, 0.15)
ax.set(xlabel="Change in predicted runs per 1 SD increase in input",
       title=f"Linear regression coefficients (intercept = {ns['linear'].intercept_:.2f} runs)")
plt.tight_layout()
save(sec3 / "Fig5_Linear_regression_coefficients.png")

print("Saved figures to", out)
print(coef.drop(columns=["lo", "hi"]).round(3).to_string(index=False))
