# Data conventions

## Predictor tables

`PCAPredictor` takes an eager pandas or Polars DataFrame where each row is one
observation and each column is one feature. For motion datasets, convert each
complete cycle to one row of Fourier coefficients and join it with the
corresponding scalar features.

| Aspect                | Convention                                                                                                                       |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Column names          | Exact, case-sensitive strings. Prediction constraints must match columns in `pca_columns`.                                       |
| Training values       | Complete, finite numbers in selected columns. Missing training entries are not imputed automatically.                            |
| Units                 | Keep units consistent across training data, constraints, and outputs. No unit conversion is performed.                           |
| IDs and categories    | Exclude subject IDs, trial labels, and encoded categories from the fitted table. Numeric codes are treated as continuous values. |
| Low-variance columns  | Excluded by the variance screen and returned at their training means. They cannot be constrained.                                |
| Non-numeric columns   | Converted to `NaN` during numeric screening and returned as `NaN` in predictions.                                                |
| DataFrame constraints | Pass a mapping or a single-row DataFrame to `predict`. Multi-row DataFrames only read the first row.                             |

Bare NumPy arrays do not carry column names, so wrap them in a DataFrame first:

```python
import numpy as np
import polars as pl
from sillywalk import PCAPredictor

values = np.array([[1.65, 61.0], [1.72, 70.0], [1.80, 79.0]])
table = pl.DataFrame(values, schema=["Height", "Weight"], orient="row")
model = PCAPredictor(table, n_components=1)
prediction = model.predict({"Height": 1.75})
```

## Periodic signal tables

`compute_fourier_coefficients` expects one uniformly sampled cycle per column,
ordered by phase. Every column in the input DataFrame is transformed, so drop
time, phase, and metadata columns beforehand.

If a cycle has period `T` and `N` samples, sample on the endpoint-exclusive
phase grid `j / N` for `j = 0, ..., N - 1` (time grid `T * j / N`), without
repeating the final point. Store cycle frequency separately as `freq = 1 / T` in
Hz (cycles per second).

The returned coefficients follow:

```text
x(phase) = a0 + sum_j [a_j * cos(2 * pi * j * phase) + b_j * sin(2 * pi * j * phase)]
```

for `j >= 1`. Here `a0` is the signal mean and the sine terms use the positive
sign convention. There is no `b0` column. With `n_modes=6`, the function emits
`a0` through `a5` and `b1` through `b5` (11 columns per input signal, capped by
available FFT bins). Coefficients keep the units of the input signal (for
AnyBody measures, typically radians for angles and metres for translations).

For even sample counts `N`, the current FFT scaling doubles the Nyquist bin, so
keep `n_modes <= N // 2` unless you have verified reconstruction at the highest
frequency.

## Column names for the default AnyScript template

`compute_fourier_coefficients` appends `_a0`, `_a1`, ... and `_b1`, ... to each
input column name without rewriting prefixes. `write_anyscript` groups those
suffixes and renders `AnyKinEqFourierDriver` blocks for keys starting with
`DOF:`.

Use measure paths relative to `Main.HumanModel.BodyModel` with an explicit
`.Pos[index]` component suffix:

```text
DOF:Interface.Right.KneeFlexion.Pos[0]_a0
DOF:Interface.Right.KneeFlexion.Pos[0]_a1
DOF:Interface.Right.KneeFlexion.Pos[0]_b1
```

The default template prepends `Main.HumanModel.BodyModel.` to produce
`Main.HumanModel.BodyModel.Interface.Right.KneeFlexion` with
`MeasureOrganizer = {0}`. Including `Main.HumanModel.BodyModel.` in the key
name duplicates that prefix.

| Scalar key in default template                        | Target in AnyScript                                  |
| ----------------------------------------------------- | ---------------------------------------------------- |
| `Height`                                              | `Main.HumanModel.Anthropometrics.BodyHeight` (m)     |
| `Weight`                                              | `Main.HumanModel.Anthropometrics.BodyMass` (kg)      |
| `freq`                                                | Cycle frequency in Hz, rendered as `Period = 1/freq` |
| `Main.HumanModel.Anthropometrics.SegmentDimensions.*` | Segment dimensions (m)                               |
| `Main.ModelSetup.TrialSpecificData.*`                 | Trial-specific values                                |
| `Main.ModelSetup.SubjectSpecificData.*`               | Subject-specific values                              |

Other scalar keys are passed through in `scalar_data` for custom Jinja
templates but are ignored by the default template.
