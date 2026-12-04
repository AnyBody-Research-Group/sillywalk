# sillywalk

[![CI](https://img.shields.io/github/actions/workflow/status/AnyBody-Research-Group/sillywalk/ci.yml?style=flat-square&branch=main)](https://github.com/AnyBody-Research-Group/sillywalk/actions/workflows/ci.yml)
[![pypi-version](https://img.shields.io/pypi/v/sillywalk.svg?logo=pypi&logoColor=white&style=flat-square)](https://pypi.org/project/sillywalk)
[![python-version](https://img.shields.io/pypi/pyversions/sillywalk?logoColor=white&logo=python&style=flat-square)](https://pypi.org/project/sillywalk)

`sillywalk` is a Python library for constrained PCA prediction of correlated
tabular data, anthropometric measurements, and cyclic human motion. It works on
pandas and Polars DataFrames in pure Python and includes optional Fourier
utilities and AnyScript export for the AnyBody Modeling System.

You do not need AnyBody to fit models, predict missing parameters from partial
inputs, compute Fourier coefficients, or render AnyScript files. AnyBody and a
compatible AMMR installation are only needed if you load or run the exported
`.any` files.

## Installation

Python 3.11 or newer is required, along with either `polars` or `pandas`:

```console
python -m pip install sillywalk polars
```

With [Pixi](https://pixi.sh/latest/installation/):

```console
pixi add sillywalk polars
```

Or with conda:

```console
conda create -n sillywalk -c conda-forge python=3.13 sillywalk polars
```

See [installation instructions](docs/installation.md) for source checkouts and
troubleshooting.

## Quick start

Fit a `PCAPredictor` on a table of complete numeric measurements and predict all
columns from a subset of known values:

```python
import polars as pl
from sillywalk import PCAPredictor

table = pl.DataFrame(
    {
        "Height": [1.60, 1.68, 1.76, 1.84],
        "Weight": [60.0, 68.0, 76.0, 84.0],
        "StrideLength": [1.32, 1.38, 1.44, 1.50],
    }
)

model = PCAPredictor(table, n_components=1)
prediction = model.predict({"Height": 1.72})

model.export_pca_data("model.npz")
loaded = PCAPredictor.from_pca_data("model.npz")
```

Training columns selected for PCA must contain complete, finite numbers (partial
inputs are supported at prediction time, not as missing training values).
Exported `.npz` archives pickle the fitted scikit-learn transformer, so only
load model files from trusted sources.

## Offline synthetic example

To run the full workflow from a source checkout (synthetic data, Fourier
decomposition, constrained prediction, save/reload, and AnyScript export):

```console
git clone https://github.com/AnyBody-Research-Group/sillywalk.git
cd sillywalk
pixi run --locked -e docs docs-example
```

This writes outputs and a summary report to `example-output/` without
downloading external datasets or invoking AnyBody. See the
[offline tutorial](docs/tutorial.md) for details.

## Documentation

| Topic                                       | Guide                                                                           |
| ------------------------------------------- | ------------------------------------------------------------------------------- |
| Background and scope                        | [Statement of need](docs/statement-of-need.md)                                  |
| End-to-end synthetic example                | [Offline tutorial](docs/tutorial.md)                                            |
| Table structure, units, and Fourier naming  | [Data conventions](docs/data-conventions.md)                                    |
| PCA fitting, constraints, and limits        | [Methods and limitations](docs/methods.md)                                      |
| Custom transformers and endpoint correction | [Preprocessing](docs/preprocessing.md)                                          |
| Rendering AnyScript for AnyBody             | [AnyBody integration](docs/anybody-integration.md)                              |
| Example datasets                            | [External datasets](docs/external-data.md)                                      |
| API reference                               | [PCAPredictor](docs/api/predictor.md), [AnyBody utilities](docs/api/anybody.md) |
| Tests, linting, and docs build              | [Development](docs/development.md)                                              |

Build the documentation site locally:

```console
pixi run --locked -e docs docs-build
```

Then open `site/index.html` (or `site\index.html` on Windows).

## Development, support, and citation

```console
pixi run --locked test
pixi run -e lint lint
```

Report bugs or ask questions on the
[issue tracker](https://github.com/AnyBody-Research-Group/sillywalk/issues).
See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines,
[CITATION.cff](CITATION.cff) for citation metadata, and [LICENSE](LICENSE) for
the MIT license.
