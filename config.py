# ==============================================================================
# config.py
# Central configuration file for the MaxDiff & HB-MNL Python pipeline.
# Edit n_items, n_tasks, k_per_task, and n_respondents here to scale the study.
# ==============================================================================

from pathlib import Path

CONFIG = {
    # Core Experimental Design Parameters
    "n_items": 15,         # n: Total number of attributes/items
    "n_tasks": 12,         # t: Number of choice tasks (screens) per respondent
    "k_per_task": 4,       # k: Items displayed per task (must be >= 3 and < n_items)
    "n_versions": 50,      # Number of randomized design versions

    # Simulation Parameters
    "n_respondents": 1000,
    "seed": 2026,

    # MCMC / Hierarchical Bayes Parameters
    "mcmc_R": 40000,       # Total MCMC iterations
    "mcmc_keep": 100,      # Thinning interval (analogous to Sawtooth's save skip factor)
    "mcmc_burn_pct": 0.50, # Proportion of kept draws discarded as burn-in
}

# Guardrails: ensure mathematically valid MaxDiff configuration
assert CONFIG["k_per_task"] >= 3
assert CONFIG["k_per_task"] < CONFIG["n_items"]
assert CONFIG["n_tasks"] >= 1
assert CONFIG["n_versions"] >= 1
assert CONFIG["n_respondents"] >= 1

# Reference attribute is always anchored at the last item
CONFIG["ref_code"] = f"ATT_{CONFIG['n_items']:02d}"

# Project paths (config.py sits at the repository root)
ROOT_DIR = Path(__file__).resolve().parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROC = ROOT_DIR / "data" / "processed"
FIG_DIR = ROOT_DIR / "outputs" / "figures"
