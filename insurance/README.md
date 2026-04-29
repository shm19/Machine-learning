# insurance

**#4 in the series.** The full end-to-end workflow.

Two notebooks:

- `02_end_to_end_machine_learning_project.ipynb` — the complete workflow on California housing data: get the data, stratified train/test split, visualize + correlate features, `Pipeline` with `SimpleImputer`/`OneHotEncoder`/`StandardScaler`, a `KMeans`-based "cluster similarity" feature, then compares `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, and `SVR`, tuned with `GridSearchCV`/`RandomizedSearchCV` and scored with `cross_val_score`.
- `main.ipynb` — the same workflow applied to `insurance.csv` (medical cost data): stratified split, correlation analysis, a `RandomForestRegressor` pipeline tuned with `RandomizedSearchCV`.

Final models persisted to `my_california_housing_model.pkl` (gitignored — 139MB) and `best_random_forest_model.joblib`.

**New here (vs. [titanic](../titanic/README.md) + [Telecom](../Telecom/README.md)):** this is where the tuned-model habit from titanic and the pipeline habit from Telecom merge into one project, then go further — comparing several model families side by side, engineering a feature out of `KMeans` clusters, and persisting the winning model to disk.

→ next: [MNIST](../MNIST/README.md), which moves from tabular data to images.
