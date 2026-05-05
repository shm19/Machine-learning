# svm

**#7 in the series.** One model family, two kinds of task.

- `wine.ipynb` — `SVC` classification, wrapped in a `Pipeline` with `StandardScaler`, tuned with `GridSearchCV`/`RandomizedSearchCV`, scored with `cross_val_score`.
- `housing.ipynb` — `SVR` regression on housing data, same pipeline/tuning pattern.

**New here (vs. [chapter4](../chapter4/README.md)):** rather than picking whichever model happens to fit the task, this project takes a single family — SVMs — and runs it through both a classification problem and a regression problem, to see how the same core idea (margins / support vectors) adapts to each.

→ next: [decission-tree](../decission-tree/README.md), the same isolation exercise for tree-based models.
