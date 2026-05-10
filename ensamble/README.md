# ensamble

**#9 in the series.** Combining models instead of picking one.

- `main.ipynb` — trains `RandomForestClassifier` and `SVC` on MNIST, then combines them in a `VotingClassifier`.
- `housing.ipynb` / `wine.ipynb` — continued `SVR`/`SVC` pipeline practice (same pattern as [svm](../svm/README.md)) with `GridSearchCV`/`RandomizedSearchCV`.

**New here (vs. [decission-tree](../decission-tree/README.md) + [svm](../svm/README.md)):** this is the first project where multiple model families are combined rather than compared — a random forest (built from the decision trees in the previous project) and an SVC voted together on the same MNIST task from [MNIST](../MNIST/README.md).

→ next: [crypto-analysis](../crypto-analysis/README.md), the first project without a ready-made dataset.
