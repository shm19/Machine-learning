# dimentionality-reduction

**#11 in the series.** Compress first, then model.

- `main.ipynb` — applies `PCA` and `t-SNE` to MNIST digits (`fetch_openml`) before training a `RandomForestClassifier`, with `StandardScaler` and `cross_val_score`.
- `housing.ipynb` — continued `SVR` pipeline practice, same pattern as the previous few projects.

**New here (vs. [MNIST](../MNIST/README.md) + [ensamble](../ensamble/README.md)):** this revisits the exact same MNIST classification task from project #5 and the same `RandomForestClassifier` from project #9's ensemble, but now reduces the 784 pixel features down first with PCA/t-SNE — the most advanced preprocessing step in the series, which is why it's last.
