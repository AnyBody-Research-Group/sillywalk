# Methods and limitations

## Fitting

`PCAPredictor` first computes column means, standard deviations, and sample
variances on the input DataFrame (non-numeric columns become `NaN`). A column
is kept for PCA when both screening checks pass:

```text
variance >= variance_threshold
abs(std / (mean + 1e-12)) >= relative_variance_ratio
```

The defaults are `variance_threshold=1e-8` and `relative_variance_ratio=1e-3`.
Screening runs in the original column units before scaling, so check
`model.pca_columns` and `model.pca_low_variance_columns` if your features have
very small magnitudes or near-zero means.

Selected columns are transformed with `StandardScaler` by default and fitted
with `sklearn.decomposition.PCA`. By default `n_components=0.99` retains enough
components to explain 99% of variance in transformed space, or you can pass an
integer component count.

Fitting uses ordinary PCA on complete finite training data. The maximum-likelihood
terminology in the project history refers to the Gaussian-prior constrained
prediction step below, not to incomplete-data or measurement-error ML-PCA
fitting.

## Constrained prediction

Let `V` hold the retained PCA eigenvectors as rows and `y` denote the component
coordinates. Under centered preprocessing, transformed features reconstruct as
`V.T @ y`, and each equality constraint on a selected column becomes one row of
a linear system `B @ y = d`.

`predict` minimizes the inverse-eigenvalue-weighted distance to `target_pcs`
(zero by default):

```text
minimize   0.5 * (y - target).T @ diag(1 / eigenvalues) @ (y - target)
subject to B @ y = d
```

This finds the maximum-likelihood component vector under an independent
Gaussian prior on the retained components, favoring movement along directions
with larger observed variance. `sillywalk` forms the Karush-Kuhn-Tucker (KKT)
linear system, solves it with `numpy.linalg.lstsq`, maps the reconstructed
features back through `transformer.inverse_transform`, and fills excluded
columns with their training means.

Redundant parallel constraints are dropped automatically and conflicting
parallel constraints raise `ValueError`. Tiny eigenvalues are floored with a
warning to keep the KKT system finite. Because truncated PCA restricts which
feature combinations are reachable and `lstsq` can return an approximate fit for
general infeasible constraint sets, check constraint residuals in your own
units:

```python
import numpy as np

constraints = {"Height": 1.76}
prediction = model.predict(constraints)
for name, requested in constraints.items():
    if not np.isclose(prediction[name], requested, rtol=0, atol=1e-6):
        raise ValueError(f"Constraint residual too large for {name}")
```

## Component conversion

`parameters_to_components` maps a complete set of selected feature values into
retained PC coordinates, and `components_to_parameters` maps PC coordinates back
to a full feature dictionary (filling excluded columns with their training
means). When components have been truncated, a round trip projects onto the
retained subspace rather than reproducing the original input exactly.

Both prediction and component conversion assume centered transformed features
(they do not add back `pca.mean_`). The default `StandardScaler` satisfies this;
see [Preprocessing and transformers](preprocessing.md) before supplying a custom
transformer.

## Limitations

- **Complete training data:** Selected features cannot contain `NaN` or
  infinite values during fitting.
- **Linear subspace:** PCA does not enforce anatomical bounds, joint limits,
  positive frequencies, or dynamic feasibility.
- **General constraint feasibility:** Truncated models can return approximate
  least-squares solutions when constraints conflict in higher-order ways.
- **Continuous features only:** Numeric IDs and encoded categories are treated
  as continuous variables, and non-numeric metadata is returned as `NaN`.
- **No uncertainty quantification:** `predict` returns point estimates without
  confidence intervals or out-of-distribution flags.
- **Cyclic signals:** Fourier decomposition assumes uniformly spaced,
  phase-aligned cycles and is not suited to arbitrary non-periodic motion.
- **Pickle serialization:** Saved `.npz` models pickle the fitted transformer;
  load archives only from trusted sources.
- **Zero retained features:** If no column passes variance screening,
  `pca_n_components` is `0` and `predict(None)` returns column means with a
  warning.
