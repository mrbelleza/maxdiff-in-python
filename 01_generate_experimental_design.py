# ==============================================================================
# 01_generate_experimental_design.py
# Generates a Near-Balanced Incomplete Block Design (BIBD) for any (n, t, k)
# MaxDiff experiment using coordinate exchange and audits MNL D-efficiency.
# ==============================================================================

import numpy as np
import pandas as pd
from config import CONFIG, DATA_RAW

DATA_RAW.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(CONFIG["seed"])

n_items = CONFIG["n_items"]
k_per_task = CONFIG["k_per_task"]
n_tasks = CONFIG["n_tasks"]
n_versions = CONFIG["n_versions"]

# 1. Generic attribute dictionary (Item 01 ... Item N)
attributes_df = pd.DataFrame({
    "attr_id": np.arange(1, n_items + 1),
    "attr_code": [f"ATT_{i:02d}" for i in range(1, n_items + 1)],
    "attr_label": [f"Item {i:02d}" for i in range(1, n_items + 1)],
})

# Effects-coding matrix (n_items x (n_items - 1)), equivalent to R's contr.sum(K)
contrasts_mat = np.vstack([np.eye(n_items - 1), -np.ones((1, n_items - 1))])


def mnl_logdet(blocks: np.ndarray) -> float:
    """Computes log-determinant of the within-task centered MNL information matrix."""
    n_params = n_items - 1
    info_matrix = np.zeros((n_params, n_params))
    for task_items in blocks:
        x_task = contrasts_mat[task_items]
        x_centered = x_task - x_task.mean(axis=0, keepdims=True)
        info_matrix += (x_centered.T @ x_centered) / k_per_task
    sign, logdet = np.linalg.slogdet(info_matrix / len(blocks))
    return logdet if sign > 0 else -np.inf


def generate_maxdiff_version(version_id: int) -> pd.DataFrame:
    """Builds one near-D-optimal incomplete block design via coordinate exchange."""
    blocks = np.array([rng.choice(n_items, size=k_per_task, replace=False) for _ in range(n_tasks)])
    best_score = mnl_logdet(blocks)

    for _ in range(3):
        improved = False
        for t in range(n_tasks):
            current_block = blocks[t]
            available = np.setdiff1d(np.arange(n_items), current_block)
            for pos in range(k_per_task):
                old_item = current_block[pos]
                for candidate in available:
                    current_block[pos] = candidate
                    score = mnl_logdet(blocks)
                    if score > best_score + 1e-9:
                        best_score = score
                        available = np.setdiff1d(np.arange(n_items), current_block)
                        old_item = candidate
                        improved = True
                    else:
                        current_block[pos] = old_item
        if not improved:
            break

    # Randomize task order and item position inside each task
    task_order = rng.permutation(n_tasks)
    rows = []
    for task_idx, orig_t in enumerate(task_order, start=1):
        shuffled_items = rng.permutation(blocks[orig_t]) + 1  # 1-indexed attr_id
        for pos, attr_id in enumerate(shuffled_items, start=1):
            rows.append({
                "version": version_id,
                "task": task_idx,
                "position": pos,
                "attr_id": int(attr_id),
            })
    return pd.DataFrame(rows)


design_df = pd.concat(
    [generate_maxdiff_version(v) for v in range(1, n_versions + 1)],
    ignore_index=True,
).merge(attributes_df, on="attr_id", how="left")


# 2. Compute Relative D-Efficiency under within-task centered MNL information matrix
def compute_mnl_d_efficiency(df_design: pd.DataFrame) -> pd.DataFrame:
    """Evaluates D-criterion and relative D-efficiency against an ideal BIBD."""
    tasks = df_design.groupby(["version", "task"])["attr_id"].apply(lambda s: s.to_numpy() - 1)
    total_tasks = len(tasks)
    n_params = n_items - 1
    info_matrix = np.zeros((n_params, n_params))
    for task_items in tasks:
        x_task = contrasts_mat[task_items]
        x_centered = x_task - x_task.mean(axis=0, keepdims=True)
        info_matrix += (x_centered.T @ x_centered) / k_per_task
    d_criterion = np.linalg.det(info_matrix / total_tasks) ** (1.0 / n_params)
    d_ideal = ((k_per_task - 1) / (n_items * (n_items - 1))) * (n_items ** (1.0 / n_params))
    return pd.DataFrame([{
        "total_tasks": total_tasks,
        "d_criterion_mnl": round(d_criterion, 5),
        "d_ideal_bibd": round(d_ideal, 5),
        "relative_d_efficiency_pct": round((d_criterion / d_ideal) * 100.0, 2),
    }])


d_eff_summary = compute_mnl_d_efficiency(design_df)
print(d_eff_summary.to_string(index=False))

# 3. Persist outputs as Apache Parquet (interoperable with R)
attributes_df.to_parquet(DATA_RAW / "attributes.parquet", index=False)
design_df.to_parquet(DATA_RAW / "experimental_design.parquet", index=False)
