# AnyBody integration

`sillywalk.anybody` computes Fourier coefficients and renders AnyScript text
files without calling the AnyBody Modeling System. To load or simulate the
exported `.any` files, you need a licensed
[AnyBody Modeling System](https://www.anybodytech.com/software/) installation
and a compatible [AMMR](https://anyscript.org/ammr/).

## Rendering an include file

```python
from pathlib import Path
from sillywalk import anybody

data = {
    "Height": 1.76,
    "Weight": 75.0,
    "freq": 1.2,
    "DOF:Interface.Right.KneeFlexion.Pos[0]_a0": 0.4,
    "DOF:Interface.Right.KneeFlexion.Pos[0]_a1": 0.08,
    "DOF:Interface.Right.KneeFlexion.Pos[0]_b1": 0.2,
}
anybody.write_anyscript(data, targetfile=Path("predicted_motion.any"))
```

This writes anthropometric assignments and a `PCA_drivers` folder containing a
`CosSin` `AnyKinEqFourierDriver` with `CType = {Hard}` and
`Reaction.Type = {Off}`. Measure paths must be relative to
`Main.HumanModel.BodyModel`, and `freq` is in Hz.

Include the file inside your AnyBody model:

```anyscript
#include "predicted_motion.any"
```

The default template also emits an `AnyMechObjectExcluder` for selected rhythm
drivers using AMMR-specific paths. Check that the include scope and exclusions
match your receiving model, and supply drivers for any remaining degrees of
freedom.

## Selecting the AMMR version

Pass `ammr_version=(major, minor, patch)` explicitly when rendering:

```python
anybody.write_anyscript(
    data,
    targetfile=Path("predicted_motion.any"),
    ammr_version=(4, 0, 0),
)
```

If `ammr_version` is omitted, `write_anyscript` checks for two full-path lumbar
marker keys (`DOF:Main.HumanModel.BodyModel.Trunk.Joints.Lumbar.SacrumPelvis.Pos[0]_a0`
for AMMR 4 and `DOF:Main.HumanModel.BodyModel.Trunk.JointsLumbar.SacrumPelvisJnt.Pos[0]_a0`
for AMMR 3) and otherwise falls back to the AMMR 3 template branch. Passing
`ammr_version` directly avoids that heuristic and lets you keep measure paths
relative to `Main.HumanModel.BodyModel`.

## Standalone human-model wrapper

Setting `create_human_model=True` wraps the generated anthropometry and drivers
in a minimal `Main` model with an AMMR human model and a kinematic study:

```python
anybody.write_anyscript(
    data,
    targetfile=Path("synthetic.main.any"),
    create_human_model=True,
    ammr_version=(4, 0, 0),
)
```

The wrapper looks for `libdef.any` in the current directory first and then in
the installed AMMR path, disables default muscle groups, and sets up a
kinematic study. A complete model still requires a full set of kinematic
drivers matching your target AMMR version.

## Custom Jinja templates

Pass a local template path with `template_file` (not the older `template`
keyword):

```python
text = anybody.write_anyscript(
    data,
    targetfile=None,
    template_file="my_model.any.jinja",
    ammr_version=(4, 0, 0),
)
```

Templates receive `scalar_data`, `fourier_data`, `create_human_model`, and
`ammr_version`. Each item in `fourier_data` provides `prefix`, `measure`,
`index`, `a`, and `b`. You can also pass a custom `prepfunc` to replace the
default key grouping. Inspect
[src/sillywalk/templates/model.any.jinja](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/src/sillywalk/templates/model.any.jinja)
as a starting point.

Jinja does not validate AnyScript syntax or reject missing keys (for example,
an omitted `freq` renders an empty denominator in `Period = 1/`). Check finite
coefficients, positive frequency, and the rendered text before loading.

## Verifying output in AnyBody

1. Check that all measure paths and driver exclusions match your installed
   AnyBody and AMMR versions.
2. Verify units, positive `freq`, component indices, and the generated `A` and
   `B` arrays.
3. Load the model in AnyBody and resolve any warnings or missing constraints.
4. Run the kinematic (and, if needed, inverse-dynamics) study and inspect the
   resulting trajectories.

## Automated AnyBody compatibility CI

The repository includes an optional Windows load test
(`tests/test_anybody_load.py`) that generates a standalone model with
`write_anyscript(..., create_human_model=True, ammr_version=(4, 0, 0))`, loads
it in AnyBody Console through AnyPyTools, and checks the loaded study step
count, anthropometry, period, and driver coefficient arrays with `Dump`.

Because running AnyBody requires a valid license and AMMR checkout, this test
is excluded from the default pytest suite and runs on GitHub Actions via
[`.github/workflows/anybody.yml`](https://github.com/AnyBody-Research-Group/sillywalk/blob/main/.github/workflows/anybody.yml),
where the repository's license secrets are configured. See
[Development and testing](development.md#anybody-compatibility-tests) for
details.
