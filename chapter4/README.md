# chapter4

**#6 in the series.** Back to fundamentals.

`app.ipynb`: works through the mechanics of training models directly — `LinearRegression` and `PolynomialFeatures` on California housing (`fetch_california_housing`), `LogisticRegression` on Iris (`load_iris`), plus `StandardScaler`, `Pipeline`, `RandomizedSearchCV`, `cross_val_score`, and a first look at `KMeans`.

**New here (vs. [MNIST](../MNIST/README.md)):** projects 2–5 used models as black boxes (fit, tune, predict). This one slows down to look at what linear and logistic regression are actually doing — polynomial feature expansion, regularization-style tuning — before the next projects specialize into specific model families.

→ next: [svm](../svm/README.md), the first project to isolate one model family end to end.
