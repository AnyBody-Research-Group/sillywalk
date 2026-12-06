# External datasets

The [offline synthetic tutorial](tutorial.md) runs without external downloads.
When working with real anthropometric or motion-capture datasets, keep track of
column definitions, units, participant structure, and dataset licensing
separately from the `sillywalk` MIT license.

## Shared ANSUR dataset

The repository includes an ANSUR-derived anthropometric table at
[`tests/test-data/ansur_2026-01-21-21207731455.parquet`](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/tests/test-data/ansur_2026-01-21-21207731455.parquet)
(3,982 rows by 182 columns) containing `Height`, `Weight`, AnyBody anthropometric
dimensions, and original measurement columns. It can be used to experiment with
fitting a standalone anthropometric `PCAPredictor` and reconstructing a complete
profile from a subset of measurements without needing AnyBody.

When fitting a model on this table, select continuous measurement columns
explicitly and drop metadata, identifiers, and encoded categories:

- Text and provenance columns: `SubjectID`, `TrialID`, `TrialType`, `Dataset`,
  `AMMR_git_hash`, `ANSUR_git_hash`
- Numeric IDs and categorical codes: `SUBJECT_NUMBER`, `index`, `GENDER`,
  `HANDNESS_WRITING`, and acquisition metadata

Also check overlapping columns (such as `Height` vs. `STATURE` and `Weight` vs.
`WEIGHT`) so you do not mix units or duplicate variables unintentionally.

## Running motion dataset

Earlier examples referenced a remote Parquet table of running Fourier
coefficients
(`https://anybodydatasets.blob.core.windows.net/sillywalk/kso-running/kso-running-fourier-2025-12-28-0.parquet`,
114 rows by 1,317 columns). The offline tutorial and test suite do not depend on
that URL.

## Checklist for your own datasets

- Verify the dataset license, source publication, and any participant-data
  restrictions before sharing derived models or outputs.
- Know whether each row represents a unique subject or repeated trials, and
  split by participant when evaluating generalization.
- Confirm units, coordinate conventions, cycle boundaries, and phase alignment
  before computing Fourier coefficients.
- Cite the dataset and software separately in publications.
