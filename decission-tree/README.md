# decission-tree

**#8 in the series.** Trees, on synthetic data.

`main.ipynb`: generates a synthetic `make_moons` dataset (10,000 samples, noise=0.4), trains a `DecisionTreeClassifier`, then tunes `max_leaf_nodes`/`max_depth`/`min_samples_split` with `GridSearchCV` and cross-validates with `cross_val_score`.

**New here (vs. [svm](../svm/README.md)):** a different model family (trees instead of SVMs) evaluated on a synthetic, controllable dataset rather than a real-world one — isolating the model's behavior from the noise of a messy dataset.

→ next: [ensamble](../ensamble/README.md), which combines trees (as random forests) with SVMs from the previous project into a single ensemble.
