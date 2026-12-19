# Fourier and AnyScript reference

```python
from sillywalk import anybody
```

All functions in `sillywalk.anybody` operate purely in Python on arrays,
DataFrames, and text files—none invoke AnyBody.

## `linear_correction`

```python
anybody.linear_correction(y)
```

Adds a linear ramp across a 1-D signal so both endpoints equal their original
average. Returns a copy as a float NumPy array (unchanged for arrays shorter
than two elements).

```python
corrected = anybody.linear_correction([0.0, 1.0, 2.0, 3.0])
```

## `windowed_correction`

```python
anybody.windowed_correction(y, eps=0.1)
```

Tapers endpoint correction over the first and last `eps` fraction of a 1-D
signal, leaving the interior untouched when a middle interval remains. Falls
back to `linear_correction` if `eps <= 0`, `eps` is non-finite, or the tapered
regions cover the entire array (`eps` is capped at `0.5`).

```python
corrected = anybody.windowed_correction(signal, eps=0.1)
```

## `compute_fourier_coefficients`

```python
anybody.compute_fourier_coefficients(df_native, n_modes=6)
```

Computes real-FFT Fourier coefficients for every column of a DataFrame holding
one uniformly sampled periodic cycle, returning a single-row DataFrame in the
input's native backend (pandas or Polars). Drop time and metadata columns
before calling.

For each column `name`, the output includes `name_a0`, `name_a1`, ...,
`name_a{k}` and `name_b1`, ..., `name_b{k}`, where `k = min(n_modes, bins) - 1`.
`n_modes` must be at least 1 (`ValueError` otherwise).

```python
import numpy as np
import polars as pl

phase = np.arange(128) / 128
signals = pl.DataFrame(
    {"DOF:Interface.Right.KneeFlexion.Pos[0]": 0.4 + 0.2 * np.sin(2 * np.pi * phase)}
)
coefficients = anybody.compute_fourier_coefficients(signals, n_modes=3)
```

See [Periodic signal tables](../data-conventions.md#periodic-signal-tables) for
the sign convention and sampling grid details.

## `write_anyscript`

```python
anybody.write_anyscript(
    data,
    targetfile="trialdata.any",
    template_file=None,
    prepfunc=...,
    create_main_file=True,
    ammr_version=None,
)
```

| Argument           | Meaning                                                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `data`             | Flat `dict[str, float]` mapping parameter/coefficient names to values.                                                                      |
| `targetfile`       | Output path (parent directories are created, existing files overwritten) or `None` to return the rendered string without writing any files. |
| `template_file`    | Optional path to a custom UTF-8 Jinja template (defaults to the packaged `model.any.jinja`).                                                |
| `prepfunc`         | Optional callable converting `data` into the template context (`scalar_data`, `fourier_data`).                                              |
| `create_main_file` | Also write a companion `sillywalk.main.any` next to `targetfile` that loads an AMMR human model and includes `targetfile` (default `True`). |
| `ammr_version`     | Optional `(major, minor, patch)` tuple passed to the templates.                                                                             |

Returns `None` when writing files, or the rendered include text when
`targetfile=None`. Raises `ValueError` if `create_main_file=True` and
`targetfile` is named `sillywalk.main.any`.

```python
data = coefficients.row(0, named=True)
data["freq"] = 1.2
text = anybody.write_anyscript(data, targetfile=None, ammr_version=(4, 0, 0))
```

The default template renders `AnyKinEqFourierDriver` blocks for keys starting
with `DOF:` using body-model-relative measure paths and `.Pos[index]` suffixes.
See [AnyBody integration](../anybody-integration.md) for template details and
AMMR version selection.
