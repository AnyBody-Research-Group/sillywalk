# Development and testing

`sillywalk` uses [Pixi](https://pixi.sh/latest/) to manage its development,
documentation, and linting environments. Run all commands below from the
repository root.

## Running the test suite

```console
pixi run --locked test
```

To run a single test file (arguments are forwarded to pytest):

```console
pixi run test tests/test_mlpca.py
```

The default environment uses Python 3.14; environments for Python 3.11, 3.12,
and 3.13 plus coverage are also defined:

```console
pixi run --locked -e py311 test
pixi run --locked -e py313 test
pixi run --locked test-coverage
```

The default pytest suite covers PCA fitting and constrained prediction,
component conversion, `.npz` serialization, custom transformer validation,
Fourier coefficient computation, and AnyScript rendering. It excludes tests
marked `anybody`, so the entire suite runs on Linux, macOS, and Windows without
AnyBody installed.

[GitHub Actions CI](https://github.com/AnyBody-Research-Group/sillywalk/actions/workflows/ci.yml)
runs this test suite on Python 3.11, 3.12, and 3.13 across Linux, Windows, and
macOS.

## AnyBody compatibility tests

Tests marked `anybody` (`tests/test_anybody_load.py`) load a generated
standalone model in AnyBody Console via AnyPyTools and inspect the loaded study
step count, anthropometry, cycle period, and Fourier driver arrays with `Dump`.

Because running AnyBody Console requires a valid license and AMMR checkout,
these tests are executed on Windows GitHub Actions runners via
[`.github/workflows/anybody.yml`](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/.github/workflows/anybody.yml),
where the repository's `RLM_LICENSE` and `RLM_LICENSE_PASSWORD` secrets are
configured. The workflow runs on pushes to `main`, trusted same-repository pull
requests, a weekly Monday schedule, and manual dispatch (fork pull requests
cannot access license secrets).

In CI, the workflow updates `anybodycon` and `anypytools` to their latest
available releases inside the runner's `anybody` environment, fetches the
current `ammr4-beta` revision of [AMMR4-Beta](https://github.com/AnyBody/AMMR4-Beta),
runs `test-anybody`, and uploads `predicted_motion.any`, `sillywalk.main.any`,
`resolved-versions.json`, and `loader-result.json` as build artifacts.

If you have a licensed Windows machine with a local AMMR 4 checkout and want to
run the load test directly:

```powershell
$env:AMMR_PATH = "C:\path\to\AMMR4-Beta"
$env:SILLYWALK_ANYBODY_LOG_DIR = "C:\path\to\anybody-load-logs"  # optional
pixi run --locked -e anybody test-anybody
```

Set `ANYBODYCON_PATH` if you want to point at a specific `AnyBodyCon.exe`
rather than the one installed in the Pixi environment.

## Running the offline example

```console
pixi run --locked -e docs docs-example
```

This runs `examples/synthetic_workflow.py` and writes the generated CSVs, model
archive, prediction JSON, AnyScript files (`predicted_motion.any` and
`sillywalk.main.any`), and `report.json` into `example-output/`.

## Building the documentation

```console
pixi run --locked -e docs docs-build
```

This runs `zensical build --strict` using `zensical.toml` and writes the static
site to `site/`. For an interactive local preview with live reload and search:

```console
pixi run -e docs docs-serve
```

The [Documentation workflow](https://github.com/AnyBody-Research-Group/sillywalk/actions/workflows/docs.yml)
runs the synthetic example and builds the documentation on every push and pull
request.

## Linting and formatting

```console
pixi run -e lint lint
```

This runs the configured pre-commit hooks (Ruff, formatting, `ty` type
checking, Prettier, Taplo, and typos). Because hooks can reformat files in
place, review `git diff` after running.

## Dependencies and contributions

Update both `pixi.toml` and `pixi.lock` when changing dependencies. See
[CONTRIBUTING.md](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/CONTRIBUTING.md)
for contribution and issue-reporting guidelines.
