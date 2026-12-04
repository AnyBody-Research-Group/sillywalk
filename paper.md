---
title: "sillywalk: Constrained PCA prediction of anthropometry and cyclic motion"
tags:
  - Python
  - biomechanics
  - anthropometry
  - human motion
  - principal component analysis
authors:
  - name: John Rasmussen
    orcid: 0000-0003-3257-5653
    affiliation: 1
  - name: Morten Enemark Lund
    orcid: 0000-0001-9920-4051
    affiliation: 2
  - name: Rasmus Plenge Waagepetersen
    orcid: 0000-0001-6911-0089
    affiliation: 3
affiliations:
  - name: "Department of Materials and Production, Aalborg University, Denmark"
    index: 1
  - name: "Nykredit, Denmark"
    index: 2
  - name: "Department of Mathematical Sciences, Aalborg University, Denmark"
    index: 3
date: 11 October 2026
bibliography: paper.bib
---

# Summary

Biomechanical simulations of human movement require both body dimensions and
kinematic trajectories. In practice, researchers often know only a few variables
for a new subject or scenario, such as stature, body mass, or cadence, rather
than a complete anthropometric profile and full joint motion.

`sillywalk` is a Python package for predicting complete feature vectors from
partial measurements using constrained principal component analysis (PCA). It
works on standard pandas and Polars tables of correlated numeric variables and
also converts cyclic motion trajectories into Fourier coefficients. Predictions
can be used directly in Python or exported as AnyScript include files for the
AnyBody Modeling System [@Damsgaard2006]. The statistical modeling, Fourier
utilities, and text export run purely in Python without an AnyBody installation.

# Statement of need

When setting up subject-specific or population-based simulations from incomplete
measurements, assigning missing parameters independently breaks the correlations
between body dimensions and movement. Adapting recorded motion trajectories by
hand for each new combination of target parameters is slow and error-prone.

Prior work showed how correlated anthropometric and cyclic-motion data can be
combined with Fourier representations and quadratic programming to build
parametric biomechanical models [@Rasmussen2020; @Skejo2021]. `sillywalk`
consolidates that workflow into a reusable Python package: dimensionality
reduction of labeled tabular features, equality-constrained reconstruction from
partial inputs, cyclic Fourier conversion, and optional AnyScript driver
generation. Users provide their own reference dataset and remain responsible for
cycle preprocessing and domain validation.

# State of the field

PCA is a standard tool for representing correlated variables in lower-dimensional
coordinates [@Jolliffe2016], and `scikit-learn` provides general PCA and
preprocessing implementations [@Pedregosa2011]. Rather than reimplementing PCA,
`sillywalk` builds on `scikit-learn` to add named dataframe handling,
equality-constrained reconstruction in retained component space, and Fourier
conversion tailored to cyclic motion.

Within musculoskeletal simulation, `OpenSim` [@Delp2007] and the AnyBody
Modeling System [@Damsgaard2006] solve kinematics and dynamics, while
`AnyPyTools` automates batch AnyBody runs and parameter studies [@Lund2019].
`sillywalk` sits upstream of simulation: it generates correlated anthropometric
and motion inputs from statistical reference data, and keeps the statistical
layer independent of any proprietary simulator.

# Software design

`sillywalk` separates tabular statistical prediction (`PCAPredictor`) from
cyclic-signal conversion and AnyScript templating (`sillywalk.anybody`). A
Narwhals dataframe interface supports pandas and Polars inputs while preserving
column names through fitting, prediction, and serialization.

`PCAPredictor` screens out non-numeric and low-variance columns, applies a
per-feature preprocessing transform (`StandardScaler` by default), and fits
`scikit-learn` PCA to complete finite training data. Given partial target values
at prediction time, it solves for retained component scores $z$ by minimizing a
Gaussian prior distance from optional target scores $z_0$ weighted by the
inverse component eigenvalues $\Lambda^{-1}$:

$$
\mathop{\mathrm{minimize}}_z\;
\frac{1}{2}(z-z_0)^\mathsf{T}\Lambda^{-1}(z-z_0)
\quad\mathrm{subject\ to}\quad Bz=d,
$$

where $B$ maps retained scores to the constrained features and $d$ holds their
transformed target values. The Karush-Kuhn-Tucker system is solved with
numerical least squares, favoring directions with larger observed variance.
Because truncation limits representable combinations and only collinear
conflicts are rejected automatically, callers should inspect constraint
residuals and check physical plausibility.

For periodic movement, `sillywalk.anybody` computes cosine-sine Fourier
coefficients from uniformly sampled cycles, offers optional endpoint-correction
helpers, and renders Jinja templates for AnyBody `AnyKinEqFourierDriver` inputs.
Saved `.npz` archives store the fitted arrays and pickled transformer, so model
files should only be loaded from trusted sources.

# Research impact statement

`sillywalk` packages the statistical motion-modeling methodology introduced in
@Rasmussen2020 and @Skejo2021 into an open-source, tested Python library with
continuous integration and an offline synthetic workflow that runs without
proprietary software or restricted human-subject data. It supports both
general constrained prediction on anthropometric or biomechanical tables and
scripted input generation for AnyBody models.

<!-- TODO(authors): Add concrete published or ongoing research studies using sillywalk (with package version and citation) before JOSS submission. -->

# AI usage disclosure

The original core of `sillywalk` was written without generative AI. GitHub
Copilot later assisted with documentation, regression tests, CI configuration,
and manuscript editing during submission preparation. All code, tests,
references, and text are subject to author review and verification.

<!-- TODO(authors): Confirm final human review and any other AI tools used before submission. -->

# Acknowledgements

<!-- TODO(authors): Add funding sources, grants, or non-author acknowledgements (or confirm none). -->

# Conflicts of interest

Morten Enemark Lund was previously employed by AnyBody Technology and is
currently employed by Nykredit.

<!-- TODO(authors): Confirm any additional conflicts or financial disclosures before submission. -->

# References
