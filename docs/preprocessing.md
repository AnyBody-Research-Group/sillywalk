# Preprocessing and transformers

## Preparing data before fitting

Before passing a table to `PCAPredictor`:

- Keep subject identifiers, trial labels, and categorical fields in a separate
  table.
- Impute or filter missing training values using your own training split.
- Align motion cycles to a consistent phase origin and resample onto a uniform
  `[0, 1)` grid before computing Fourier coefficients.
- Inspect `model.pca_columns` and `model.pca_low_variance_columns` after fitting
  if your signals have small amplitudes or near-zero means.

## Default preprocessing

By default, `PCAPredictor` standardizes each selected feature independently with
`sklearn.preprocessing.StandardScaler`. This puts variables with different units
(such as height in metres, body mass in kilograms, and joint angles in radians)
on comparable numerical scales before PCA.

## Custom transformer requirements

You can pass a scikit-learn transformer or `Pipeline` via the `transformer`
argument. To work with partial constraints, a custom transformer must:

1. Implement `fit_transform`, `transform`, and `inverse_transform`.
2. Preserve the input array shape and column order.
3. Operate independently on each column (because unconstrained features are
   filled with training means when transforming a partial constraint dict).
4. Produce zero-mean (centered) transformed features, since reconstruction and
   projection do not add back a separate `pca.mean_` offset.

`PCAPredictor` runs a validation probe for items 1 through 3 and rejects
shape-changing or feature-mixing transforms (such as polynomial features,
one-hot encoders, or nested PCA). Item 4 is not checked automatically: a
non-centered scaler like `MinMaxScaler` will pass the probe, so wrap it with a
centering step or use a standardizing transform instead.

## Example: standardized Yeo-Johnson transform

A per-feature Yeo-Johnson transform with `standardize=True` can reduce skewness
while keeping transformed columns centered:

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sillywalk import PCAPredictor

transformer = make_pipeline(
    PowerTransformer(method="yeo-johnson", standardize=True)
)
model = PCAPredictor(table, transformer=transformer, n_components=0.99)

# Verify centering on a Polars input table
selected = table.select(model.pca_columns).to_numpy()
assert np.allclose(model.transformer.transform(selected).mean(axis=0), 0, atol=1e-10)
```

Keep in mind that transforms with restricted domains (like Box-Cox, which
requires strictly positive inputs) do not work on signed Fourier coefficients.

## Endpoint correction for periodic signals

`sillywalk.anybody` provides two helpers for signals whose start and end values
do not match:

- `linear_correction(signal)` adds a linear ramp across the full signal so the
  first and last values equal their original average.
- `windowed_correction(signal, eps=0.1)` tapers the adjustment over the first
  and last `eps` fraction of samples, leaving the middle untouched.

Only apply endpoint correction to endpoint-inclusive cycles where the first and
last sample represent the same phase instant, then drop the duplicated final
point before calling `compute_fourier_coefficients`. On an endpoint-exclusive
`[0, 1)` grid, the last sample is one step before the cycle wraps, so forcing
it to equal the first sample introduces distortion.
