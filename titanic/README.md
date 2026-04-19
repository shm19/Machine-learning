# titanic

**#2 in the series.** First real model.

`main.ipynb`: loads `titanic-data.csv`, checks missing data, drops low-value columns (`Cabin`, `Name`, `Ticket`, `PassengerId`), fills missing `Age`/`Embarked`, then trains a `RandomForestClassifier` to predict survival. Tunes it with `GridSearchCV`/`RandomizedSearchCV` and evaluates with a confusion matrix. Model saved to `titanic_model.pkl`.

**New here (vs. [first](../first/README.md)):** an actual predictive model, plus hyperparameter search and a proper evaluation metric — none of which existed in the pure pandas/numpy practice.

→ next: [Telecom](../Telecom/README.md), which needs a real preprocessing pipeline because the data is messier.
