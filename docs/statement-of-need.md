# Statement of need

Biomechanical and ergonomic studies often start with a reference dataset of body
dimensions and cyclic motions, but only a few known measurements for a new
subject or design case. Setting the unknown quantities independently ignores the
correlations between body size and movement, while adjusting motion-capture
trials by hand for each new target combination is tedious to repeat.

`sillywalk` connects the statistical and model-preparation steps in Python:

- Named pandas or Polars columns keep anthropometric scalars and Fourier
  coefficients in one table.
- `PCAPredictor` fits a reduced PCA representation and reconstructs a complete
  feature vector from partial equality constraints.
- Fourier utilities compute coefficients matching the convention used by
  AnyBody's `AnyKinEqFourierDriver`, and Jinja templates render predicted
  profiles as AnyScript files.

The package is useful both for standalone Python analyses of correlated tabular
data (for example, reconstructing full anthropometric profiles from a few
measurements in datasets like ANSUR) and for AnyBody users who need scripted
input generation.

## Background

The statistical workflow comes from work on data-based parametric biomechanical
models for cyclic motions
([Rasmussen et al., 2020](https://doi.org/10.3233/ATDE200045)) and Fourier
representations of running kinematics
([Skejø et al., 2021](https://doi.org/10.1016/j.jbiomech.2020.110187)).
`sillywalk` gathers those ideas into an installable library with a consistent
DataFrame interface and tests.

## Related tools

`sillywalk` builds on NumPy, scikit-learn, Narwhals, and Jinja2 rather than
reimplementing numerical linear algebra or DataFrames.

- Use [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
  directly if you only need unconstrained dimensionality reduction.
- Use a dedicated missing-data or probabilistic PCA method if you need to fit
  models with missing training entries, explicit measurement-error models, or
  predictive uncertainty intervals.
- Use musculoskeletal simulators such as AnyBody or OpenSim to solve kinematics
  and dynamics, and tools like AnyPyTools to orchestrate batch AnyBody runs.
  `sillywalk` prepares inputs upstream of simulation.

See [External datasets](external-data.md#shared-ansur-dataset) for notes on
using anthropometric tables and [Offline tutorial](tutorial.md) for a complete
worked example.
