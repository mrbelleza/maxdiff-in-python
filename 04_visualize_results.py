# ==============================================================================
# 04_visualize_results.py
# Generates publication-grade charts for design balance, HB parameter recovery,
# individual-level preference heterogeneity (0-100 scores), and MCMC convergence.
# ==============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import CONFIG, DATA_RAW, DATA_PROC, FIG_DIR

FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)

attributes_df = pd.read_parquet(DATA_RAW / "attributes.parquet")
design_df = pd.read_parquet(DATA_RAW / "experimental_design.parquet")
df_true_betas = pd.read_parquet(DATA_PROC / "simulated_respondents_true_betas.parquet")
hb_results_df = pd.read_parquet(DATA_PROC / "hb_individual_utilities.parquet")
mu_draws_df = pd.read_parquet(DATA_PROC / "hb_mu_draws.parquet")

k_per_task = CONFIG["k_per_task"]
burn_iter = int(np.floor(CONFIG["mcmc_R"] * CONFIG["mcmc_burn_pct"]))

# Plot 1: Experimental Design Positional Balance Audit
balance_pivot = design_df.pivot_table(
    index="attr_code", columns="position", values="task", aggfunc="count", fill_value=0
)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(balance_pivot, annot=True, fmt="d", cmap="mako", linewidths=0.6, ax=ax)
ax.set_title("MaxDiff Experimental Design: Positional Balance Audit", pad=12)
ax.set_xlabel("Screen Position")
ax.set_ylabel("Attribute Code")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_design_balance_audit.png", dpi=300)
plt.close(fig)

# Plot 2: HB Aggregate Parameter Recovery vs. Ground Truth
true_mean = df_true_betas.iloc[:, 1:].mean(axis=0).to_numpy()
hb_mean = hb_results_df.iloc[:, 2:].mean(axis=0).to_numpy()
pearson_r = np.corrcoef(true_mean, hb_mean)[0, 1]

fig, ax = plt.subplots(figsize=(8, 6))
lims = [min(true_mean.min(), hb_mean.min()) - 0.15, max(true_mean.max(), hb_mean.max()) + 0.15]
ax.plot(lims, lims, "--", color="gray", linewidth=1.2)
ax.scatter(true_mean, hb_mean, color="#1f78b4", s=65, zorder=3)
for code, x_val, y_val in zip(attributes_df["attr_code"], true_mean, hb_mean):
    ax.annotate(code, (x_val, y_val), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
ax.set_title(
    f"Hierarchical Bayes Parameter Recovery (N = {CONFIG['n_respondents']:,})\nPearson r = {pearson_r:.4f}"
)
ax.set_xlabel("True Population Mean Utility (Zero-Centered)")
ax.set_ylabel("Estimated HB Mean Utility (Zero-Centered)")
fig.tight_layout()
fig.savefig(FIG_DIR / "02_hb_parameter_recovery.png", dpi=300)
plt.close(fig)

# Plot 3: Individual-Level Rescaled Scores (Sawtooth 0-100 Scale)
hb_mat = hb_results_df.iloc[:, 2:].to_numpy()
scores_100 = np.exp(hb_mat) / (np.exp(hb_mat) + (k_per_task - 1))
scores_100 = (scores_100 / scores_100.sum(axis=1, keepdims=True)) * 100.0

scores_df = pd.DataFrame(scores_100, columns=attributes_df["attr_code"])
scores_long = scores_df.melt(var_name="attr_code", value_name="score").merge(
    attributes_df, on="attr_code"
)
scores_long["attr_display"] = scores_long["attr_code"] + " - " + scores_long["attr_label"]
display_order = scores_long.groupby("attr_display")["score"].median().sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=(10, 6.5))
sns.boxplot(
    data=scores_long, x="score", y="attr_display", order=display_order,
    color="#2b8cbe", fliersize=2, ax=ax
)
ax.set_title(
    f"MaxDiff Preference Shares (Sawtooth 0-100 Rescaled Scores)\n"
    f"N = {CONFIG['n_respondents']:,} synthetic respondents"
)
ax.set_xlabel("Rescaled Preference Score (Sums to 100 per Respondent)")
ax.set_ylabel("")
fig.tight_layout()
fig.savefig(FIG_DIR / "03_rescaled_scores_distribution.png", dpi=300)
plt.close(fig)

# Plot 4: HB-MNL Convergence Traceplot (Population Mean / Alpha Draws)
mu_long = mu_draws_df.melt(id_vars="iteration", var_name="attr_code", value_name="mu_est")
fig, ax = plt.subplots(figsize=(10, 5.5))
sns.lineplot(data=mu_long, x="iteration", y="mu_est", hue="attr_code", alpha=0.75, linewidth=0.9, ax=ax)
ax.axvline(burn_iter, color="gray", linestyle="--", linewidth=1.2)
ax.text(burn_iter + CONFIG["mcmc_R"] * 0.015, mu_long["mu_est"].max(), "Burn-in end", fontsize=9)
ax.set_title("HB-MNL Convergence Diagnostic: Population Mean Draws (Traceplot)")
ax.set_xlabel("MCMC Iteration")
ax.set_ylabel("Estimated Mean Utility (Logit Scale)")
ax.legend(title="Attribute", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "04_hb_convergence_traceplot.png", dpi=300)
plt.close(fig)

print(f"All 4 figures saved to {FIG_DIR}")
