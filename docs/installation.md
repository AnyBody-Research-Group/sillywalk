# Installation

## Requirements

`sillywalk` requires Python 3.11 or newer. Its runtime dependencies are NumPy,
scikit-learn, Narwhals, and Jinja2. Install either `polars` or `pandas` to pass
named DataFrames into `PCAPredictor` (bare NumPy arrays are not accepted
directly because column names are needed for constraints and export).

AnyBody and AMMR are not required to install or run the Python package.

## Install from PyPI or conda

Create a virtual environment and install `sillywalk` with your preferred
DataFrame library:

```console
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux and macOS:

```sh
. .venv/bin/activate
```

Install the packages:

```console
python -m pip install sillywalk polars
```

With Pixi:

```console
pixi add sillywalk polars
```

Or with conda:

```console
conda create -n sillywalk -c conda-forge python=3.13 sillywalk polars
conda activate sillywalk
```

Replace `polars` with `pandas` if you prefer pandas.

## Run from a source checkout with Pixi

To run the repository tests, docs build, or the `examples.synthetic_workflow`
script, clone the repo and use [Pixi](https://pixi.sh/latest/installation/)
(version 0.76.0 or newer):

```console
git clone https://github.com/AnyBody-Research-Group/sillywalk.git
cd sillywalk
pixi run --locked -e docs docs-example
```

The repository lockfile targets Windows x86-64, Linux x86-64, and macOS Apple
Silicon. The `docs` environment installs Python 3.13, the local `sillywalk`
package, Polars, and Zensical. No separate system Python is needed.

Verify the checkout:

```console
pixi run -e docs python -c "import sillywalk; print(sillywalk.__version__)"
pixi run --locked test
```

## Troubleshooting

| Problem                              | What to check                                                                                                                        |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `pixi` is not recognized             | Install Pixi and open a new terminal so it is on `PATH`.                                                                             |
| `No module named polars` or `pandas` | Install `polars` or `pandas` in your environment, or use `-e docs` in the repo.                                                      |
| `No module named examples`           | Run from the cloned repository root rather than an installed-package directory.                                                      |
| Lockfile resolution fails            | Upgrade Pixi to at least the `requires-pixi` version in `pixi.toml`.                                                                 |
| PCA fails on `NaN` or `inf`          | Impute or drop missing training values before constructing `PCAPredictor`.                                                           |
| Exported `.any` file fails to load   | Check measure paths, units, and driver setup in the [AnyBody integration guide](anybody-integration.md#verifying-output-in-anybody). |
