# Offline synthetic workflow

This tutorial walks through
[examples/synthetic_workflow.py](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/examples/synthetic_workflow.py),
which uses seeded synthetic signals and anthropometry to exercise the full
Python pipeline without external datasets or AnyBody.

## Running the example

From the repository root:

```console
pixi run --locked -e docs docs-example
```

To choose a different output directory:

```console
pixi run --locked -e docs python -m examples.synthetic_workflow --output-dir my-output
```

You can also call it from Python inside the checkout:

```python
from pathlib import Path
from examples.synthetic_workflow import run

paths = run(Path("example-output"))
print(paths["report"])
```

The script creates the output directory if needed and overwrites existing files
with the same names. When all numerical checks pass, it exits with status 0 and
prints the path to `report.json`.

## Walkthrough

### 1. Generate synthetic observations

Using seed `2026`, the script draws 48 pairs of latent variables `(size, motion)`
and maps each pair to a synthetic `Height` (m), `Weight` (kg), cycle frequency
`freq` (Hz), and a knee flexion signal sampled on 128 uniform phase points:

```python
phase = np.arange(128) / 128
```

The grid covers `[0, 1)` without repeating the final endpoint, matching the FFT
convention expected by `compute_fourier_coefficients`. Each signal is built
directly from a constant term plus two cosine and two sine harmonics.

### 2. Compute Fourier coefficients

```python
from sillywalk import anybody

coefficients = anybody.compute_fourier_coefficients(
    signal_dataframe, n_modes=3
)
```

With `n_modes=3`, each signal yields five columns: `_a0`, `_a1`, `_a2`, `_b1`,
and `_b2`. The column is named `DOF:Interface.Right.KneeFlexion.Pos[0]` so the
default AnyScript template can match the `DOF:` prefix and resolve the measure
path relative to `Main.HumanModel.BodyModel`. See
[Data conventions](data-conventions.md) for the naming rules.

The resulting training table has one row per observation and eight columns
(`Height`, `Weight`, `freq`, and the five Fourier coefficients).

### 3. Fit and predict with a constraint

```python
from sillywalk import PCAPredictor

model = PCAPredictor(training, n_components=2)
prediction = model.predict({"Height": 1.76})
```

Because the synthetic data come from two latent variables, retaining two
principal components captures the full dataset structure. `predict` returns a
dictionary with all eight columns conditioned on `Height=1.76` m, and the script
verifies that the height residual is within `1e-9` m.

### 4. Save and reload the model

```python
model.export_pca_data("example-output/synthetic_model.npz")
loaded = PCAPredictor.from_pca_data("example-output/synthetic_model.npz")
reloaded_prediction = loaded.predict({"Height": 1.76})
```

The script checks that predictions from the reloaded model match within `1e-12`.
Because `.npz` exports pickle the fitted transformer, only load files you trust.

### 5. Export AnyScript files

```python
anybody.write_anyscript(
    prediction, targetfile="example-output/predicted_motion.any"
)
```

This writes `predicted_motion.any` and a companion `sillywalk.main.any` that
imports an AMMR human model and includes `predicted_motion.any`. The script
checks that the rendered files contain the expected `AnyKinEqFourierDriver`,
measure reference, and `#include`. Rendering does not run AnyBody; to simulate
the output, load `sillywalk.main.any` or include `predicted_motion.any` in a
complete AnyBody model with the remaining required drivers.

## Outputs

| File                       | Contents                                                          |
| -------------------------- | ----------------------------------------------------------------- |
| `training_data.csv`        | 48 synthetic observations with scalar and Fourier columns         |
| `signals.csv`              | Phase grid and the first synthetic knee flexion signal (rad)      |
| `fourier_coefficients.csv` | Computed Fourier coefficients for the first signal                |
| `synthetic_model.npz`      | Saved `PCAPredictor` archive                                      |
| `prediction.json`          | Predicted feature dictionary for `Height=1.76` m                  |
| `predicted_motion.any`     | Rendered AnyScript include with anthropometry and one driver      |
| `sillywalk.main.any`       | Companion AnyBody main file loading a human model and the include |
| `report.json`              | Seed, shapes, units, package versions, and numerical error checks |

The script verifies that the first signal's computed coefficients and
reconstructed waveform match their analytic values within `1e-12`.

## Adapting to measured data

When applying this workflow to real measurements:

- Keep subject IDs, trial labels, and categorical fields out of the numeric table
  passed to `PCAPredictor`.
- Align motion cycles to a consistent phase origin and resample onto a uniform
  `[0, 1)` grid before calling `compute_fourier_coefficients`.
- Split repeated trials by participant when evaluating held-out prediction error,
  and fit preprocessing on the training split only.
- Check constraint residuals, positive frequencies, and target measure paths
  before loading exported `.any` files in AnyBody.

See [Methods and limitations](methods.md), [Preprocessing](preprocessing.md),
and [AnyBody integration](anybody-integration.md) for details.
