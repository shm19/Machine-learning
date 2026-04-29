# MNIST

**#5 in the series.** First image dataset, first accuracy target.

`main.ipynb`: states the goal up front — "create a classifier model with over 97% accuracy on test set." Loads MNIST digits via `fetch_openml`, splits into the standard 60k/10k train/test, and tunes a classifier with `RandomizedSearchCV`, checking progress with `cross_val_score` and a confusion matrix.

**New here (vs. [insurance](../insurance/README.md)):** insurance worked with rows/columns of numbers; MNIST is 28x28 pixel images flattened into 784 features, and instead of "get a reasonable score," the goal is a specific accuracy bar to clear.

→ next: [chapter4](../chapter4/README.md), stepping back to the regression/classification fundamentals underneath the models used so far.
