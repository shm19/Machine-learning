# crypto-analysis

**#10 in the series.** First self-sourced dataset.

- `btc_analysis.ipynb` — loads raw Bitcoin OHLCV data (`btc_1d_data_2018_to_2025.csv`, `btc_4h_data_2018_to_2025.csv`, from a Kaggle Binance dataset), parses timestamps, engineers features, and produces `btc_conjecture_charts.png` / `btc_correlation_matrix.png`.
- `main.py` — a standalone CLI version of the same analysis, testing specific hypotheses ("conjectures"): does the weekend's direction predict Monday's open, does the weekday trend predict the weekend, does the US market open predict the rest of the day.
- `housing.ipynb` / `wine.ipynb` / `main.ipynb` — continued `SVR`/`SVC` pipeline practice, same pattern as the previous two projects.

**New here (vs. everything before it):** every prior project used a clean, canned dataset (Titanic, housing, wine, MNIST). This one starts from raw exchange data with no target column supplied — the feature engineering and the hypotheses being tested are both built from scratch, and the analysis is promoted from a notebook into a reusable script (`main.py`) with a documented CLI.

→ next: [dimentionality-reduction](../dimentionality-reduction/README.md), the last piece — compressing high-dimensional data before modeling.
