# sillywalk

`sillywalk` is a Python library for constrained PCA prediction of correlated
tabular data, anthropometric measurements, and cyclic motion. You can use it
standalone on pandas or Polars DataFrames, convert periodic trajectories to
Fourier coefficients, and optionally export predicted parameters as AnyScript
include files for the AnyBody Modeling System.

Everything in the Python package runs without AnyBody. You only need an AnyBody
Modeling System installation and a compatible AMMR if you want to load or run
exported `.any` files.

## Run the offline example

After [installing from a source checkout](installation.md), run:

```console
pixi run --locked -e docs docs-example
```

This generates a seeded synthetic dataset, fits a two-component model, predicts
a profile from a height constraint, checks model save/reload and Fourier
reconstruction, and writes `predicted_motion.any` to `example-output/`. See the
[offline tutorial](tutorial.md) for a step-by-step walkthrough.

## Guides

| If you want to...                              | Read                                                                     |
| ---------------------------------------------- | ------------------------------------------------------------------------ |
| Understand the problem `sillywalk` solves      | [Statement of need](statement-of-need.md)                                |
| Install the package or set up Pixi             | [Installation](installation.md)                                          |
| Format tables, units, and Fourier columns      | [Data conventions](data-conventions.md)                                  |
| Read the PCA and KKT formulation and caveats   | [Methods and limitations](methods.md)                                    |
| Use custom transformers or endpoint correction | [Preprocessing and transformers](preprocessing.md)                       |
| Export and load files in AnyBody               | [AnyBody integration](anybody-integration.md)                            |
| See notes on example datasets                  | [External datasets](external-data.md)                                    |
| Look up function and class signatures          | [PCAPredictor](api/predictor.md) and [AnyBody utilities](api/anybody.md) |
| Run tests, linting, or docs builds             | [Development and testing](development.md)                                |

## Support and citation

Report bugs or open discussions on the
[issue tracker](https://github.com/AnyBody-Research-Group/sillywalk/issues).
Contribution steps, citation metadata, and the MIT license are in
[CONTRIBUTING.md](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/CONTRIBUTING.md),
[CITATION.cff](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/CITATION.cff),
and [LICENSE](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/LICENSE).
