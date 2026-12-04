# PCAPredictor reference

```python
from sillywalk import PCAPredictor
```

See [Methods and limitations](../methods.md) for the mathematical formulation.

## Constructor

```python
PCAPredictor(
    data,
    n_components=0.99,
    svd_solver="auto",
    variance_threshold=1e-8,
    relative_variance_ratio=1e-3,
    transformer=None,
)
```

| Argument                  | Meaning                                                                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `data`                    | Eager DataFrame supported by Narwhals (such as pandas or Polars) with named columns.                          |
| `n_components`            | Integer component count, float explained-variance ratio in `(0, 1)`, or `None`, passed to scikit-learn `PCA`. |
| `svd_solver`              | scikit-learn `PCA` solver option.                                                                             |
| `variance_threshold`      | Minimum original-column sample variance (default `1e-8`).                                                     |
| `relative_variance_ratio` | Minimum `abs(std / (mean + 1e-12))` (default `1e-3`).                                                         |
| `transformer`             | Optional per-feature, shape-preserving, invertible, centered transformer (default `StandardScaler`).          |

The constructor fits immediately on complete finite training values in the
selected columns. See [Data conventions](../data-conventions.md) and
[Custom transformer requirements](../preprocessing.md#custom-transformer-requirements).

## `predict`

```python
model.predict(constraints=None, target_pcs=None)
```

Returns a dictionary mapping every original column name to its predicted value.
Selected PCA columns are reconstructed via the constrained KKT solve; excluded
columns are filled with their training means.

- `constraints`: a mapping or single-row DataFrame of feature values in
  original units. Unknown or excluded columns raise `ValueError`. Multi-row
  DataFrames use only the first row.
- `target_pcs`: optional 1-D NumPy array of length `model.pca_n_components`
  biasing the solution toward those PC coordinates (defaults to zeros).
- `constraints=None` returns training means with a warning without updating
  `model.y_opt`. An empty mapping warns and constrains the first selected
  feature to its mean.

The latest solved component vector is stored on `model.y_opt`.

```python
prediction = model.predict({"Height": 1.76})
```

## `parameters_to_components`

```python
model.parameters_to_components(parameters)
```

Projects a mapping or single-row DataFrame containing all `model.pca_columns`
into retained PC coordinates, returning a Python list of length
`model.pca_n_components`. Extra columns are ignored; missing selected columns
raise `ValueError`.

```python
coordinates = model.parameters_to_components(prediction)
```

## `components_to_parameters`

```python
model.components_to_parameters(principal_components)
```

Reconstructs a full parameter dictionary from a 1-D sequence or NumPy array of
length `model.pca_n_components`, filling excluded columns with their training
means. Passing the wrong length raises `ValueError`.

```python
reconstructed = model.components_to_parameters(coordinates)
```

## `export_pca_data`

```python
model.export_pca_data(filename=None)
```

Writes a compressed `.npz` archive to `filename` (returning `None`) or returns
a rewound `BytesIO` buffer when `filename=None`. The archive stores `means`,
`stds`, `columns`, `pca_columns`, `pca_eigenvectors`, `pca_eigenvalues`,
`pca_explained_variance_ratio`, and the pickled `transformer`.

```python
from pathlib import Path

model.export_pca_data(Path("model.npz"))
buffer = model.export_pca_data()
```

Because the fitted transformer is pickled, only load `.npz` archives from
trusted sources.

## `from_pca_data`

```python
PCAPredictor.from_pca_data(
    filename=None,
    means=None,
    stds=None,
    columns=None,
    pca_columns=None,
    pca_eigenvectors=None,
    pca_eigenvalues=None,
    pca_explained_variance_ratio=None,
    transformer=None,
)
```

Loads a previously exported `.npz` archive (using `allow_pickle=True`):

```python
loaded = PCAPredictor.from_pca_data("model.npz")
```

Or reconstructs an instance directly from precomputed arrays and a fitted
transformer:

```python
copy = PCAPredictor.from_pca_data(
    means=model.means,
    stds=model.stds,
    columns=model.columns,
    pca_columns=model.pca_columns,
    pca_eigenvectors=model.pca_eigenvectors,
    pca_eigenvalues=model.pca_eigenvalues,
    pca_explained_variance_ratio=model.pca_explained_variance_ratio,
    transformer=model.transformer,
)
```

Archives missing the `transformer`, `pca_eigenvectors`, or `pca_eigenvalues`
entries raise `ValueError`.

## Attributes

| Attribute                      | Meaning                                                      |
| ------------------------------ | ------------------------------------------------------------ |
| `columns`                      | List of all original column names in input order             |
| `pca_columns`                  | List of selected PCA feature names                           |
| `pca_low_variance_columns`     | Set of excluded column names (including non-numeric columns) |
| `pca_n_components`             | Number of retained principal components                      |
| `means`, `stds`                | Original-column statistics (`len(columns)`)                  |
| `pca_eigenvectors`             | Array of shape `(pca_n_components, len(pca_columns))`        |
| `pca_eigenvalues`              | Retained component variances                                 |
| `pca_explained_variance_ratio` | Explained variance share of each retained component          |
| `transformer`                  | Fitted preprocessing transformer                             |
| `y_opt`                        | Latest solved component vector (`None` before first solve)   |
