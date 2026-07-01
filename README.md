# ML Projects

Machine learning practice projects, in the order they were built. Each one adds a technique the previous ones didn't need — dates below are from the actual notebook file timestamps.

| # | Project | Adds | Date |
|---|---------|------|------|
| 1 | [first](first/README.md) | numpy / pandas / matplotlib fundamentals, no model yet | Apr 11–12 |
| 2 | [titanic](titanic/README.md) | first model (RandomForest) + hyperparameter search + confusion matrix | Apr 19 |
| 3 | [Telecom](Telecom/README.md) | preprocessing pipeline: imputing, one-hot encoding, scaling | Apr 19 |
| 4 | [insurance](insurance/README.md) | full end-to-end workflow: pipelines + model comparison + clustering-as-a-feature + persistence | Apr 25–29 |
| 5 | [MNIST](MNIST/README.md) | image data instead of tables; tuning toward a target accuracy | Apr 29 |
| 6 | [chapter4](chapter4/README.md) | back to fundamentals: linear/logistic regression, polynomial features | May 3 |
| 7 | [svm](svm/README.md) | one model family (SVM) applied to both classification and regression | May 5 |
| 8 | [decission-tree](decission-tree/README.md) | decision trees, tuned and cross-validated, on a synthetic dataset | May 7 |
| 9 | [ensamble](ensamble/README.md) | combining models: a voting ensemble of RandomForest + SVC | May 10 |
| 10 | [crypto-analysis](crypto-analysis/README.md) | self-sourced data (no canned dataset): custom feature engineering + hypothesis testing | May 11 |
| 11 | [dimentionality-reduction](dimentionality-reduction/README.md) | PCA / t-SNE to compress high-dimensional data before modeling | May 14–15 |

## Why this order

1 → 2: once the data-handling basics are down, the next step is building an actual predictive model and learning to tune it (`GridSearchCV` / `RandomizedSearchCV` appear here for the first time).

2 → 3: titanic still fed cleaned columns straight into a model. Telecom is messier (mixed numeric/categorical, missing values), so it forces a real `Pipeline` with `SimpleImputer` + `OneHotEncoder` + `StandardScaler` instead of manual cleanup.

3 → 4: insurance combines both prior skills — a tuned model (like titanic) inside a full pipeline (like Telecom) — and extends further with model comparison (linear regression vs. decision tree vs. random forest vs. SVR), `KMeans`-based feature engineering, and saving the final model to disk.

4 → 5: MNIST swaps tabular data for images and sets a concrete target (>97% test accuracy), pushing the tuning workflow from "get something working" to "hit a number."

5 → 6: chapter4 steps back to first principles — linear regression, polynomial features, logistic regression — the theory underlying the models used casually in steps 2–5.

6 → 7: svm is the first project to isolate one model family and run it through both a classification task (wine) and a regression task (housing), rather than picking whichever model fit.

7 → 8: decission-tree does the same isolation exercise for trees, on a synthetic (`make_moons`) dataset, setting up the pieces (`DecisionTreeClassifier`, cross-validated tuning) that ensembles combine next.

8 → 9: ensamble literally combines the outputs of 7 and 8 — a `VotingClassifier` stacking RandomForest and SVC together on MNIST.

9 → 10: crypto-analysis is the first project without a ready-made dataset — raw Bitcoin OHLCV data pulled from Kaggle, with hand-built features (weekend/weekday return "conjectures") and a standalone `main.py` script, not just a notebook.

10 → 11: dimentionality-reduction closes the loop by revisiting MNIST (step 5) and RandomForest (step 9), this time compressing the input with PCA/t-SNE first — the most advanced preprocessing step, so it comes last.

## Notes

- `.venv/`, notebook checkpoints, and one 139MB model file are gitignored — see [.gitignore](.gitignore).
- Each project folder has its own README with specifics on what's inside.
