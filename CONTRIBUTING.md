# Contributing to sillywalk

Contributions are welcome across the Python library, tests, AnyScript templates,
documentation, and examples. You do not need the AnyBody Modeling System to
develop or test `sillywalk`.

## Reporting issues and asking questions

Please use the
[GitHub issue tracker](https://github.com/AnyBody-Research-Group/sillywalk/issues)
for bug reports, questions, and feature proposals. Search open issues first,
and include:

- `sillywalk` version, Python version, and operating system
- A minimal reproducible example (using synthetic data rather than restricted
  participant datasets)
- Expected vs. actual behavior or the full traceback
- For AnyBody-specific issues, the AnyBody and AMMR versions and relevant model
  snippets

## Development setup

Install [Pixi](https://pixi.sh/latest/installation/) and Git, then clone and
run the test suite from the repository root:

```sh
git clone https://github.com/AnyBody-Research-Group/sillywalk.git
cd sillywalk
pixi install --locked
pixi run test
```

Run a targeted test file or test another supported Python version:

```sh
pixi run test tests/test_mlpca.py -q
pixi run -e py311 test
```

Run the linting and formatting hooks before opening a pull request:

```sh
pixi install --locked -e lint
pixi run lint
```

Or run individual checks without modifying files:

```sh
pixi run -e lint ruff check src tests examples
pixi run -e lint typecheck-python
```

To run the offline synthetic example and verify the docs build:

```sh
pixi run --locked -e docs docs-example
pixi run --locked -e docs docs-build
```

CI runs the cross-platform test suite across Python 3.11, 3.12, and 3.13 on
Linux, macOS, and Windows (`.github/workflows/ci.yml`). The separate AnyBody
compatibility workflow (`.github/workflows/anybody.yml`) runs on Windows
GitHub Actions runners where AnyBody license secrets are configured; fork pull
requests do not have access to those secrets.

## Submitting pull requests

1. Fork the repository and create a focused branch for your change.
2. Add or update tests for behavior changes, using deterministic synthetic data
   and pytest's temporary directories (`tmp_path`).
3. Update relevant documentation and examples.
4. Open a pull request describing the motivation, changes, and checks you ran.

For larger API changes, algorithm changes, or new dependencies, please open an
issue first to discuss the approach.

All contributions are licensed under the repository's [MIT license](LICENSE).
Only contribute code, documentation, or data that you have the right to share.

## Citing sillywalk

Citation metadata is maintained in [CITATION.cff](CITATION.cff) (and available
via GitHub's "Cite this repository" button). When releasing a new version,
verify that `pyproject.toml`, `pixi.toml`, `CITATION.cff`, and `CHANGELOG.md`
match, tag the release, and update `CITATION.cff` with the resulting Zenodo DOI
once deposited.
