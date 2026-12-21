# maxdiff-in-python

Open-source, end-to-end **MaxDiff (Best-Worst Scaling)** and **Hierarchical Bayes Multinomial Logit (HB-MNL)** pipeline in Python—built as a lightweight, zero-compiler mirror of [`maxdiff-in-r`](https://github.com/mrbelleza/maxdiff-in-r) with full **Apache Parquet** interoperability.

No `PyMC`, `PyTensor`, or C++ toolchain required: the entire vectorized Random-Walk Metropolis-Hastings sampler runs in pure `NumPy`.

---

## Pipeline Structure

```text
maxdiff-in-python/
├── data/
│   ├── raw/          # attributes.parquet, experimental_design.parquet
│   └── processed/    # true betas, simulated choices, HB utilities & alpha draws
├── outputs/
│   └── figures/      # 4 diagnostic & reporting plots (300 DPI)
├── config.py
├── 01_generate_experimental_design.py
├── 02_simulate_respondent_choices.py
├── 03_estimate_mnl_and_hb.py
└── 04_visualize_results.py