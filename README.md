# MultiTCG-Ensemble: Optimized Unsupervised Ensemble Model and Columnar Data Engineering for Volatility Inference and Speculative Pattern Detection in Secondary Trading Card Game Markets

Official repository of the codebase, ETL pipeline, feature engineering scripts, experimental protocols, and supplementary material for the Master's thesis:

> **Eduardo Joel Paucarpura Sánchez**, *"Modelo de Ensamble No Supervisado Optimizado e Ingeniería de Datos para la Inferencia de Volatilidad y Detección de Patrones Especulativos en Mercados Secundarios de Juegos de Cartas Coleccionables"*, Master of Science in Systems Engineering and Computer Science (AI Mention), Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Peru, 2026.

> ⚠️ **Scope & Disclaimer.** This framework is an analytical research artifact designed to assist quantitative market risk assessment and anomaly auditing in thin collectible markets. It does not constitute financial or investment advice.

---

## Table of Contents
- [Overview](#overview)
- [Framework Architecture](#framework-architecture)
- [Dataset & Columnar Data Engineering](#dataset--columnar-data-engineering)
- [Methodology & Experimental Design](#methodology--experimental-design)
- [Main Results](#main-results)
- [Experimental Setup](#experimental-setup)
- [Installation](#installation)
- [Usage](#usage)
- [Repository Structure](#repository-structure)
- [Ethics and Data Governance](#ethics-and-data-governance)
- [License](#license)
- [Citation](#citation)

---

## Overview

Secondary markets for Trading Card Games (TCGs) operate as **thin markets** characterized by intermittent transactional illiquidity, heavy-tailed price distributions, and recurrent short-term speculative bubbles. Standard univariate filters ($Z$-Score, static IQR) and uncalibrated clustering/anomaly algorithms fail to capture anomalous volatility in low-nominal-value cards or distort return variance when illiquid days are artificially imputed.

**MultiTCG-Ensemble** integrates an automated columnar data engineering pipeline with a Bayesian-optimized sequential unsupervised ensemble across four major TCG ecosystems:

| Phase | Task | Techniques / Algorithms | Key Output |
| :--- | :--- | :--- | :--- |
| **F1** | Relational Ingestion & Filtering | HTTP/REST extraction from TCGCSV (`categoryId ∈ {1, 2, 3, 68}`), strict liquidity filtering (30-day rolling window) | Compressed Apache Parquet dataset (>80% size reduction, 0% nulls) |
| **F2** | Multivariate Feature Engineering | Log-return volatility, normalized linear drift, relative listing spread, liquidity rate, finish encoding, $Z$-score standardization | Standardized feature matrix preserving structural illiquidity |
| **F3** | Latent Volatility Regime Inference | Baseline `K-Means` ($K=3$) vs. Bayesian-tuned `GMM` / `K-Means++` (`Optuna-TPE`) | Market regime assignments & probabilities ($\gamma_{ik}$) |
| **F4** | Multivariate Speculative Anomaly Detection | Univariate baselines ($Z$-Score, IQR) vs. Bayesian-tuned `Isolation Forest` coupled to regime outputs | Normalized anomaly scores $s(x, \psi)$ & hidden bubble flags |
| **F5** | Cross-Domain Statistical Evaluation | Paired evaluation across 4 TCGs and 10 random seeds (`random_state=42` base) | Silhouette, Calinski-Harabasz, WCSS, and hidden anomalies $\le \text{IQR}$ |

### Contributions
1. **Reproducible Columnar ETL Pipeline (F1–F2):** Automated ingestion and relational join of >110,000 active product-finish combinations across four TCGs in Apache Parquet format, preserving transactional illiquidity without synthetic imputation bias.
2. **Bayesian-Optimized Unsupervised Ensemble (F3–F4):** Sequential coupling of probabilistic/partitional regime inference (`GMM` / `K-Means++`) with multivariate `Isolation Forest`, calibrated via Tree-structured Parzen Estimator (`Optuna-TPE`) on a leak-free 70%/30% split.
3. **Hidden Speculative Bubble Detection:** Empirical isolation of anomalous volatility and offer dispersion in low-nominal-value cards (below the upper IQR fence) overlooked by traditional univariate thresholds.
4. **Open Research Artifact:** Modular Python implementation, automated execution scripts, and dataset documentation (`DATASHEET.md`) adhering to DSRM and FEDS evaluation guidelines.

---

## Framework Architecture

```text
┌─────────────────────────── DATA ENGINEERING STAGE ───────────────────────────┐
│ TCGCSV API (JSON/CSV) ──► F1 Relational ETL & Liquidity Filter (30d window)  │
│ (Cat IDs: 1, 2, 3, 68)    ──► Apache Parquet Storage (>80% compression)      │
│                           ──► F2 Feature Engineering (No synthetic impute)   │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
                     Standardized Feature Matrix (70% Tune / 30% Test)
                                       ▼
┌───────────────────── UNSUPERVISED ENSEMBLE & EVALUATION ─────────────────────┐
│ Baseline A: Standard K-Means (K=3) + Default Isolation Forest + Z-Score/IQR  │
│ Model B (Proposed): Optuna-TPE Calibration ──► F3 Regime Inference (GMM/KM++)│
│                                            ──► F4 Isolation Forest Scoring   │
│                                            ──► F5 10-Seed Cross-TCG Eval     │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Dataset & Columnar Data Engineering

Data is collected from the open **TCGCSV** archive (`https://tcgcsv.com`), which consolidates daily TCGplayer market prices across four relational entities: `Categories`, `Groups`, `Products`, and `Prices`.

### Multi-Domain Scope (30-Day Rolling Window)
| Category ID | Franchise | Unit of Analysis Key | Active Product-Finish Scope |
| :---: | :--- | :--- | :--- |
| `1` | Magic: The Gathering | `(categoryId, productId, subTypeName)` | Included (100% active census) |
| `2` | Yu-Gi-Oh! | `(categoryId, productId, subTypeName)` | Included (100% active census) |
| `3` | Pokémon | `(categoryId, productId, subTypeName)` | Included (100% active census) |
| `68` | One Piece Card Game | `(categoryId, productId, subTypeName)` | Included (100% active census) |

### Engineered Multivariate Features
- `market_price_mean`: Mean effective daily market price over active trading days within the 30-day window.
- `volatility`: Sample standard deviation of daily logarithmic returns $\ln(P_t / P_{t-1})$ without zero/linear imputation on illiquid days.
- `drift`: Normalized linear slope of `marketPrice` across the observation window.
- `listing_spread`: Relative order-book spread $(\text{highPrice} - \text{lowPrice}) / \text{midPrice}$.
- `liquidity_rate`: Proportion of days with valid transactions within the 30-day window.
- `finish_encoding`: Categorical encoding of card print variants (`Normal`, `Holofoil`, `Reverse Holofoil`, `Foil`).

Full dataset documentation following Gebru et al. (2021) is available in [`data/DATASHEET.md`](data/DATASHEET.md).

---

## Methodology & Experimental Design

This study follows the **Design Science Research Methodology (DSRM)** (Peffers et al., 2007), the **FEDS** evaluation framework (Venable et al., 2016), and computational experimentation guidelines (REFORMS):

- **Design:** Paired quasi-experimental comparison between **Baseline A** (uncalibrated individual models and univariate $Z$-Score $> 3$ / IQR $Q_3 + 1.5 \times \text{IQR}$ filters) and **Model B** (Bayesian-calibrated sequential ensemble).
- **Leak-Free Partitioning:** Stratified 70% hyperparameter tuning split (`Optuna-TPE`) and 30% out-of-sample test evaluation (`random_state = 42`), using stratified subsampling ($n = 20,000$ per franchise) for computationally intensive Silhouette evaluations during TPE trials.
- **Validation Metrics:**
  - *Data Engineering (PEsp1):* Disk compression ratio ($\ge 80\%$ vs. raw CSV/JSON) and $0\%$ null values in critical variables.
  - *Regime Cohesion (HE1):* Silhouette Coefficient ($> 0.55$), Calinski-Harabasz Index ($CH$), and Inertia ($WCSS$) across 10 independent seeds.
  - *Speculative Anomaly Detection (HE2):* Percentage of hidden anomalies detected below the upper IQR fence, anomaly score stability $s(x, \psi)$, and execution runtime.

---

## Main Results

> *Note: Experimental tables are currently staged for Chapter V benchmark execution (`results/metrics_multi_tcg.csv`).*

### 1. Storage & Data Pipeline Performance (PEsp1)
| Franchise | Raw CSV/JSON Size (MB) | Apache Parquet Size (MB) | Compression Ratio (%) | Critical Null Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| Magic: The Gathering | — | — | — | `0.00%` |
| Yu-Gi-Oh! | — | — | — | `0.00%` |
| Pokémon | — | — | — | `0.00%` |
| One Piece Card Game | — | — | — | `0.00%` |

### 2. Baseline A vs. Bayesian Ensemble B (Out-of-Sample Test, 10 Seeds)
| Franchise | Model | Silhouette Score | Calinski-Harabasz | Hidden Anomalies $\le$ IQR (%) |
| :--- | :--- | :---: | :---: | :---: |
| Magic: The Gathering | Baseline A / Ensemble B | — / — | — / — | — / — |
| Yu-Gi-Oh! | Baseline A / Ensemble B | — / — | — / — | — / — |
| Pokémon | Baseline A / Ensemble B | — / — | — / — | — / — |
| One Piece Card Game | Baseline A / Ensemble B | — / — | — / — | — / — |

---

## Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **Core Libraries** | `pandas`, `pyarrow`, `numpy`, `scikit-learn`, `optuna`, `scipy`, `requests` |
| **Reproducibility** | Fixed base seed `random_state = 42`; multi-seed robustness check across 10 seeds |
| **Hardware** | Standard multi-core CPU environment (no GPU required) |

---

## Installation

```bash
git clone [https://github.com/eduardo-paucarpura/MultiTCG-Unsupervised-Ensemble-Bayesian-Volatility-Speculation.git](https://github.com/eduardo-paucarpura/MultiTCG-Unsupervised-Ensemble-Bayesian-Volatility-Speculation.git)
cd MultiTCG-Unsupervised-Ensemble-Bayesian-Volatility-Speculation

# Install dependencies
chmod +x scripts/setup_env.sh
bash scripts/setup_env.sh

# Verify installation
python3 -c "import pandas, pyarrow, sklearn, optuna; print('Environment ready!')"
```

---

## Usage

### 1. Run End-to-End Pipeline (F1 → F5)
```bash
bash scripts/run_pipeline.sh
```

### 2. Execute Individual Stages
```bash
# Phase 1: Ingest TCGCSV data and store as Apache Parquet
python3 src/phase1_etl_columnar.py --categories 1 2 3 68 --window 30 --output data/processed/

# Phase 2: Compute multivariate features preserving structural illiquidity
python3 src/phase2_feature_engineering.py --input data/processed/ --output data/processed/features.parquet

# Phase 3 & 4: Run Baseline A vs. Optuna-TPE Ensemble B
python3 src/phase3_baseline_models.py --input data/processed/features.parquet --seed 42
python3 src/phase4_bayesian_ensemble.py --input data/processed/features.parquet --n-trials 100 --seed 42

# Phase 5: Multi-seed statistical comparison and anomaly reporting
python3 src/phase5_multidomain_eval.py --input results/ --seeds 10
```

---

## Repository Structure

```text
.
├── data/
│   ├── raw/                          # Raw ingestion staging directory
│   ├── processed/                    # Partitioned Apache Parquet datasets
│   └── DATASHEET.md                  # Dataset documentation (Gebru et al., 2021)
├── src/
│   ├── phase1_etl_columnar.py        # TCGCSV REST ingestion & Parquet serialization
│   ├── phase2_feature_engineering.py # Volatility, drift, spread & liquidity features
│   ├── phase3_baseline_models.py     # Baseline K-Means & default Isolation Forest
│   ├── phase4_bayesian_ensemble.py   # Optuna-TPE GMM/K-Means++ & Isolation Forest
│   └── phase5_multidomain_eval.py    # 10-seed evaluation & hidden bubble extraction
├── results/
│   ├── metrics_multi_tcg.csv         # Consolidated evaluation metrics
│   ├── optuna_trials_history.csv     # Hyperparameter optimization logs
│   └── figures/                      # Diagnostic plots
├── scripts/
│   ├── setup_env.sh                  # Environment setup script
│   └── run_pipeline.sh               # End-to-end execution script
├── ATTRIBUTION.md                    # Data source attribution
├── LICENSE                           # MIT License
└── README.md                         # Project documentation
```

---

## Ethics and Data Governance

- **Public Secondary Data:** This research relies exclusively on publicly aggregated market pricing records from `TCGCSV` / `TCGplayer`. No human subjects, personal identifiable information (PII), or private user accounts were collected.
- **Transparency & Reproducibility:** All data transformations preserve structural market illiquidity without synthetic interpolation, and full provenance is documented in `data/DATASHEET.md` following Gebru et al. (2021).

---

## License

- **Code:** Distributed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Data:** Public pricing archives remain subject to the terms of use of `TCGCSV` and `TCGplayer` (see [`ATTRIBUTION.md`](ATTRIBUTION.md)).

---

## Citation

If you use this codebase or methodology in your research, please cite:

```bibtex
@mastersthesis{paucarpura2026multitcg,
  title   = {Modelo de Ensamble No Supervisado Optimizado e Ingenier{\'i}a de Datos para la Inferencia de Volatilidad y Detecci{\'o}n de Patrones Especulativos en Mercados Secundarios de Juegos de Cartas Coleccionables},
  author  = {Paucarpura S{\'a}nchez, Eduardo Joel},
  school  = {Universidad Nacional Mayor de San Marcos (UNMSM)},
  address = {Lima, Peru},
  year    = {2026},
  type    = {Master's Thesis}
}
```
