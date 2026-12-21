# ==============================================================================
# 02_simulate_respondent_choices.py
# Simulates heterogeneous respondents with known ground-truth utilities and
# generates Sequential Best-Worst choices under Gumbel(0, 1) errors.
# ==============================================================================

import numpy as np
import pandas as pd
from config import CONFIG, DATA_RAW, DATA_PROC

DATA_PROC.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(CONFIG["seed"])

attributes_df = pd.read_parquet(DATA_RAW / "attributes.parquet")
design_df = pd.read_parquet(DATA_RAW / "experimental_design.parquet")

n_resp = CONFIG["n_respondents"]
n_items = CONFIG["n_items"]

# 1. Generic ground-truth population mean utilities (last item anchored at 0.00)
mu_true = np.concatenate([np.linspace(2.0, -0.5, n_items - 1), [0.00]])

# 2. Covariance matrix with two realistic attribute correlations
sigma_true = np.eye(n_items) * 0.55
if n_items >= 9:
    sigma_true[0, 1] = sigma_true[1, 0] = 0.35
    sigma_true[2, 8] = sigma_true[8, 2] = 0.30

# Lower-triangular Cholesky factor to sample correlated multivariate normals
chol_factor = np.linalg.cholesky(sigma_true)
z_norm = rng.standard_normal((n_resp, n_items))
betas_true = z_norm @ chol_factor.T + mu_true

# Zero-center individual utilities (Sawtooth zero-centered diffs convention)
betas_true_zc = betas_true - betas_true.mean(axis=1, keepdims=True)
attr_cols = [f"ATT_{i:02d}" for i in range(1, n_items + 1)]

df_true_betas = pd.DataFrame(betas_true_zc, columns=attr_cols)
df_true_betas.insert(0, "resp_id", np.arange(1, n_resp + 1))

# 3. Assign design versions and simulate Sequential Best-Worst choices
n_versions = int(design_df["version"].max())
respondents_df = pd.DataFrame({
    "resp_id": np.arange(1, n_resp + 1),
    "version": [(i % n_versions) + 1 for i in range(n_resp)],
})


def rgumbel(size: int) -> np.ndarray:
    """Inverse-CDF sampler for standard Gumbel(0, 1) Type I Extreme Value errors."""
    return -np.log(-np.log(rng.random(size)))


sim_df = respondents_df.merge(design_df, on="version", how="inner")
sim_df = sim_df.sort_values(["resp_id", "task", "position"]).reset_index(drop=True)

sim_df["u_true"] = betas_true_zc[sim_df["resp_id"].to_numpy() - 1, sim_df["attr_id"].to_numpy() - 1]
sim_df["u_best"] = sim_df["u_true"] + rgumbel(len(sim_df))

max_best = sim_df.groupby(["resp_id", "task"])["u_best"].transform("max")
sim_df["is_best"] = (sim_df["u_best"] == max_best).astype(int)

# Exclude chosen Best item from Worst choice set (Sequential Best-Worst)
sim_df["u_worst"] = np.where(sim_df["is_best"] == 1, np.inf, sim_df["u_true"] + rgumbel(len(sim_df)))
min_worst = sim_df.groupby(["resp_id", "task"])["u_worst"].transform("min")
sim_df["is_worst"] = (sim_df["u_worst"] == min_worst).astype(int)

simulated_choices = sim_df[
    ["resp_id", "version", "task", "position", "attr_id", "attr_code", "attr_label", "is_best", "is_worst"]
]

# 4. Persist datasets as Apache Parquet
df_true_betas.to_parquet(DATA_PROC / "simulated_respondents_true_betas.parquet", index=False)
simulated_choices.to_parquet(DATA_PROC / "simulated_choices_long.parquet", index=False)
print(f"Saved true betas and {len(simulated_choices):,} choice rows to Parquet.")
