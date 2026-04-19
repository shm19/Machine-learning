# Telecom

**#3 in the series.** First real preprocessing pipeline.

`main.ipynb`: predicts customer churn from `telco_churn.csv` using `LogisticRegression`, with a `Pipeline` combining `SimpleImputer` (missing values), `OneHotEncoder` (categoricals), and `StandardScaler` (numeric features). Evaluated with a confusion matrix.

**New here (vs. [titanic](../titanic/README.md)):** titanic's columns were cleaned by hand; this dataset has a proper mix of numeric/categorical/missing data, so it's handled through a `Pipeline` instead — the pattern the rest of the projects build on.

→ next: [insurance](../insurance/README.md), which combines this pipeline approach with titanic's model tuning into one end-to-end project.
