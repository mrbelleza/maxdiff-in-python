# ==============================================================================
# 03_estimate_mnl_and_hb.py
# Estimates Aggregate MNL (L-BFGS-B) and Individual-Level Hierarchical Bayes
# MNL (vectorized Random-Walk Metropolis-Hastings in pure NumPy) via Sequential
# Best-Worst explosion. Includes adaptive step-size tuning during burn-in.
# ==============================================================================

import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from config import CONFIG, DATA_RAW, DATA_PROC

rng = np.random.default_rng(CONFIG["seed"])

attributes_df = pd.read_parquet(DATA_RAW / "attributes.parquet")
df_true_betas = pd.read_parquet(DATA_PROC / "simulated_respondents_true_betas.parquet")
simulated_choices = pd.read_parquet(DATA_PROC / "simulated_choices_long.parquet")

n_items = CONFIG["n_items"]
n_params = n_items - 1
n_resp = CONFIG["n_respondents"]
n_tasks = CONFIG["n_tasks"]
k_per_task = CONFIG["k_per_task"]
attr_cols = [f"ATT_{i:02d}" for i in range(1, n_items + 1)]

# 1. Reshape Sequential Best (+1) and Worst (-1) tasks into 3D NumPy arrays
df_best = simulated_choices.sort_values(["resp_id", "task", "position"])
items_best = df_best["attr_id"].to_numpy().reshape(n_resp, n_tasks, k_per_task) - 1
chosen_best = np.argmax(df_best["is_best"].to_numpy().reshape(n_resp, n_tasks, k_per_task), axis=2)

df_worst = simulated_choices.loc[simulated_choices["is_best"] == 0].sort_values(
    ["resp_id", "task", "position"]
)
items_worst = df_worst["attr_id"].to_numpy().reshape(n_resp, n_tasks, k_per_task - 1) - 1
chosen_worst = np.argmax(df_worst["is_worst"].to_numpy().reshape(n_resp, n_tasks, k_per_task - 1), axis=2)

# Helper broadcast indices for fast array slicing
resp_idx = np.arange(n_resp)[:, None]
task_idx = np.arange(n_tasks)[None, :]


# 2. Aggregate Multinomial Logit (MNL) benchmark
def neg_log_lik_agg(params: np.ndarray) -> float:
    """Negative log-likelihood for the pooled Sequential Best-Worst MNL."""
    u = np.append(params, 0.0)
    vals_best = u[items_best]
    ll_best = vals_best[resp_idx, task_idx, chosen_best] - logsumexp(vals_best, axis=2)
    vals_worst = -u[items_worst]
    ll_worst = vals_worst[resp_idx, task_idx, chosen_worst] - logsumexp(vals_worst, axis=2)
    return -(ll_best.sum() + ll_worst.sum())


res_mnl = minimize(neg_log_lik_agg, np.zeros(n_params), method="L-BFGS-B")
mnl_raw = np.append(res_mnl.x, 0.0)
mnl_zc = mnl_raw - mnl_raw.mean()


# 3. Vectorized individual log-likelihood for all respondents simultaneously
def log_lik_all(betas_p: np.ndarray) -> np.ndarray:
    """Evaluates Sequential Best-Worst log-likelihood across all respondents in pure NumPy."""
    betas_full = np.column_stack([betas_p, np.zeros(n_resp)])  # last item anchored at 0.0

    # Best choice (+1 utility sign)
    vals_best = betas_full[resp_idx[:, :, None], items_best]
    max_best = vals_best.max(axis=2, keepdims=True)
    lse_best = np.log(np.exp(vals_best - max_best).sum(axis=2)) + max_best.squeeze(axis=2)
    ll_best = vals_best[resp_idx, task_idx, chosen_best] - lse_best

    # Worst choice (-1 utility sign)
    vals_worst = -betas_full[resp_idx[:, :, None], items_worst]
    max_worst = vals_worst.max(axis=2, keepdims=True)
    lse_worst = np.log(np.exp(vals_worst - max_worst).sum(axis=2)) + max_worst.squeeze(axis=2)
    ll_worst = vals_worst[resp_idx, task_idx, chosen_worst] - lse_worst

    return ll_best.sum(axis=1) + ll_worst.sum(axis=1)


# 4. Hierarchical Bayes (HB-MNL) via Random-Walk Metropolis-Hastings
n_iter = CONFIG["mcmc_R"]
keep_interval = CONFIG["mcmc_keep"]
n_kept = n_iter // keep_interval
burn_end = int(np.floor(n_kept * CONFIG["mcmc_burn_pct"]))

betas = np.zeros((n_resp, n_params))
mu = np.zeros(n_params)
sigma2 = np.ones(n_params)
step_size = 0.12

ll_curr = log_lik_all(betas)
beta_draws_post = np.zeros((n_resp, n_params))
n_post = 0
mu_draws = np.zeros((n_kept, n_params))
kept_idx = 0
accept_sum = 0.0

start_time = time.time()
for it in range(1, n_iter + 1):
    # Step 1: Simultaneous Metropolis-Hastings update for individual betas
    candidates = betas + rng.normal(0.0, step_size, size=(n_resp, n_params))
    ll_cand = log_lik_all(candidates)

    lp_curr = -0.5 * np.sum(((betas - mu) ** 2) / sigma2, axis=1)
    lp_cand = -0.5 * np.sum(((candidates - mu) ** 2) / sigma2, axis=1)

    accept = np.log(rng.random(n_resp)) < (ll_cand + lp_cand) - (ll_curr + lp_curr)
    betas[accept] = candidates[accept]
    ll_curr[accept] = ll_cand[accept]
    accept_sum += accept.mean()

    # Step 2: Conjugate update of population mean mu
    mu = rng.normal(betas.mean(axis=0), np.sqrt(sigma2 / n_resp))

    # Step 3: Conjugate update of diagonal variance sigma^2 (weak Inverse-Gamma)
    shape = 1.0 + 0.5 * n_resp
    scale = 1.0 + 0.5 * np.sum((betas - mu) ** 2, axis=0)
    sigma2 = 1.0 / rng.gamma(shape, 1.0 / scale)

    # Save thinned draws and accumulate post-burn-in posterior mean
    if it % keep_interval == 0:
        mu_draws[kept_idx] = mu
        kept_idx += 1
        if kept_idx > burn_end:
            beta_draws_post += betas
            n_post += 1

    # Progress log and burn-in-only adaptive step-size tuning (target: 20%-40% accept)
    if it % 500 == 0:
        acc_rate = accept_sum / 500.0
        if it <= n_iter * CONFIG["mcmc_burn_pct"]:
            if acc_rate > 0.40:
                step_size *= 1.15
            elif acc_rate < 0.20:
                step_size *= 0.85
        elapsed = time.time() - start_time
        print(f"MCMC iteration {it}/{n_iter} | {elapsed:.1f}s | accept: {acc_rate:.1%} | step: {step_size:.3f}")
        accept_sum = 0.0

betas_hb_raw = beta_draws_post / n_post
betas_hb_full = np.column_stack([betas_hb_raw, np.zeros(n_resp)])
betas_hb_zc = betas_hb_full - betas_hb_full.mean(axis=1, keepdims=True)

# 5. Parameter recovery audit & Parquet export
mat_true = df_true_betas.iloc[:, 1:].to_numpy()
indiv_cor = np.array([np.corrcoef(mat_true[i], betas_hb_zc[i])[0, 1] for i in range(n_resp)])

print(f"Aggregate Utility Correlation (MNL vs. True): {np.corrcoef(mat_true.mean(0), mnl_zc)[0, 1]:.4f}")
print(f"Aggregate Utility Correlation (HB vs. True):  {np.corrcoef(mat_true.mean(0), betas_hb_zc.mean(0))[0, 1]:.4f}")
print(f"Median Individual-Level Correlation (N={n_resp}):   {np.nanmedian(indiv_cor):.4f}")
print(f"Individual-Level RMSE:                        {np.sqrt(np.mean((mat_true - betas_hb_zc) ** 2)):.4f}")

hb_results_df = pd.DataFrame(betas_hb_zc, columns=attr_cols)
hb_results_df.insert(0, "indiv_recovery_cor", indiv_cor)
hb_results_df.insert(0, "resp_id", np.arange(1, n_resp + 1))

mu_draws_df = pd.DataFrame(mu_draws, columns=[f"ATT_{i:02d}" for i in range(1, n_items)])
mu_draws_df.insert(0, "iteration", np.arange(1, n_kept + 1) * keep_interval)

hb_results_df.to_parquet(DATA_PROC / "hb_individual_utilities.parquet", index=False)
mu_draws_df.to_parquet(DATA_PROC / "hb_mu_draws.parquet", index=False)
print("Done! HB utilities and mu draws saved to Parquet.")
