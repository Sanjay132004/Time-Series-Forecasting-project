# Advanced Time Series Forecasting with Transformers (Starter Project)

This repository is a **starter template** to help you implement your own solution
for an advanced time series forecasting project using Transformer-based models.

⚠️ **Important**
- This is **not** a finished project. You must choose your own dataset,
  tune hyperparameters, implement/modify baseline models, run experiments,
  and write your own report.
- Read all `TODO:` comments in the code and replace them with your own logic.

## Structure

- `src/dataset.py` – utilities to load and window a multivariate time series.
- `src/model.py` – a basic Transformer encoder model for forecasting.
- `src/train.py` – example training loop for the Transformer.
- `src/eval_baseline.py` – skeleton for a baseline model (e.g., SARIMA or LSTM).
- `src/utils.py` – metrics and helper functions.
- `report_template.md` – outline for your technical report.

## Quick Start

1. Put your time series CSV file in `data/` and update the path in `src/dataset.py`.
2. Configure hyperparameters in `src/config.py`.
3. Run:

```bash
python -m src.train
```

4. Implement and run your baseline model in `src/eval_baseline.py`.
5. Use the outputs (metrics, plots) to complete your report.
