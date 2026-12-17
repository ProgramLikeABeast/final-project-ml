# Predicting SPY's Next-Day Direction with Machine Learning

CS 6140: Machine Learning Final Project (Northeastern University) — Yang Xu.

Supervised binary classification of the next-day open-to-close direction of SPY, $y_t = \mathbb{I}(C_{t+1} > O_{t+1})$, over `2016–2026` using daily SPY OHLCV and Cboe `^VIX` data inside a causal 84-day lookback window. Four model families (**Logistic Regression**, **Random Forest**, **XGBoost**, and a **PyTorch MLP**) are tuned across 70 hyperparameter setups on `2023–2024` validation and evaluated across 5 random seeds (`42–46`) on a frozen `2025–2026` test split against four baselines.

## Dataset & Protocol

- **Data:** Daily unadjusted `SPY` and `^VIX` from Yahoo Finance (`2016-01-04` to `2026-12-15`).
- **Features (22-D):** 19 SPY indicators (multi-horizon log returns, moving-average ratios, rolling realized volatility, relative volume, intraday range, open-to-close return) + 3 VIX indicators (`vix_close`, `vix_ret_1d`, `vix_ma_ratio_21`), standardized with a train-only Z-score scaler clipped to `[-10, 10]`.
- **Chronological Splits (after 84-day warm-up & split-boundary filtering):**
  - **Train (`2016–2022`):** 1,677 samples (53.73% up)
  - **Validation (`2023–2024`):** 501 samples (56.29% up)
  - **Frozen Test (`2025–2026`):** 489 samples (51.94% up)

## Key Results

Best validation setup per model (selected by lowest validation Brier score) evaluated on Validation (`N=501`) and Frozen Test (`N=489`, 5-seed mean ± std):

| Model / Baseline | Frozen Setup | Val Acc | Val Brier | Test Acc (5 Seeds) | Test BalAcc (5 Seeds) | Test Brier (5 Seeds) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Always Up | `p=1.0` | 0.5629 | 0.4371 | 0.5194 | 0.5000 | 0.4806 |
| Train Base Rate | `p=0.537` | 0.5629 | 0.2467 | 0.5194 | 0.5000 | 0.2499 |
| Previous Direction | day `t` dir. | 0.4970 | 0.5030 | 0.5133 | 0.5126 | 0.4867 |
| Random Guess | `seed=42` | 0.4890 | 0.2500 | 0.5337 | 0.5343 | 0.2500 |
| **Logistic Regression** | `C=0.001, cw=none` | 0.5629 | 0.2469 | 0.5194 ± 0.0000 | 0.5000 ± 0.0000 | 0.2499 ± 0.0000 |
| **Random Forest** | `n=100, d=2, leaf=5` | 0.5629 | 0.2465 | 0.5170 ± 0.0040 | 0.4978 ± 0.0038 | 0.2505 ± 0.0004 |
| **XGBoost** | `d=2, lr=0.01, lam=10` | **0.5669** | **0.2463** | **0.5260 ± 0.0037** | **0.5073 ± 0.0038** | 0.2500 ± 0.0002 |
| **PyTorch MLP (DNN)** | `h=48x32x16, drop=0.2, lr=3e-4` | 0.5629 | 0.2464 | 0.5153 ± 0.0067 | 0.5022 ± 0.0048 | **0.2497 ± 0.0002** |

## Project Structure

```text
.
├── data/
│   ├── raw/                  # Raw SPY & ^VIX CSVs + SHA-256 metadata
│   └── processed/            # Yearly CSVs under train/, val/, test/
├── src/
│   ├── configs/              # experiment.yaml (data & 70-setup grids)
│   ├── data/                 # Download and chronological split scripts
│   ├── scripts/              # trading_env, features, metrics, models/, train, validation, test, plotting
│   ├── figures/              # validation_<model>.png and 5-seed test.png
│   └── runs/                 # Saved checkpoints, scalers, predictions, and JSON/CSV summaries
└── requirements.txt
```

## Setup & Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Download and split data (already included under data/)
python src/data/download_spy_daily.py --with-vix
python src/data/split_by_year.py --with-vix

# 2. Run baselines, 70-setup training, validation, and 5-seed frozen test
python src/scripts/run_baselines.py
python src/scripts/train.py --all-setups
python src/scripts/validation.py
python src/scripts/test.py
```
