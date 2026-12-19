import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import math

    import pandas as pd
    import polars as pl
    import pytest

    import sillywalk

    return math, pd, pl, pytest, sillywalk


@app.cell
def _(pl):
    # Create a test dataset with single zero variance column
    df_students = (
        pl.read_csv("tests/students.csv")
        .drop("Subject")
        .with_columns(
            pl.lit(1.0).alias("Zero Variance Test"),
            pl.lit("String dummy input").alias("String Column"),
        )
    )
    df_students
    return (df_students,)


@app.cell
def collection_of_tests(df_students, math, pd, pl, pytest, sillywalk):
    def test_input_polars():
        sillywalk.PCAPredictor(pl.read_csv("tests/students.csv"))

    def test_input_pandas():
        sillywalk.PCAPredictor(pd.read_csv("tests/students.csv"))

    def test_loading_model_from_npz_file():
        from pathlib import Path
        from tempfile import TemporaryDirectory

        model1 = sillywalk.PCAPredictor(pl.read_csv("tests/students.csv"))
        with TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model_params.npz"
            model1.export_pca_data(model_path)
            model2 = sillywalk.PCAPredictor.from_pca_data(str(model_path))

        assert model1.pca_columns == model2.pca_columns
        assert all(model1.pca_eigenvalues == model2.pca_eigenvalues)

    def test_simple_constraints():
        model = sillywalk.PCAPredictor(df_students)
        constraints = {
            "Sex": 2,
            "Stature": 180,
            "Bodyweight": 65,
        }
        result = model.predict(constraints)
        # Ensure constraints are met
        assert math.isclose(result["Sex"], constraints["Sex"])
        assert math.isclose(result["Stature"], constraints["Stature"])
        assert math.isclose(result["Bodyweight"], constraints["Bodyweight"])

        # Assert predicted values
        assert math.isclose(result["Age"], 25.39551, abs_tol=0.0001)
        assert math.isclose(result["Shoesize"], 39.53788, abs_tol=0.0001)

    def test_means_and_zero_pca_components():
        """Test that PCA components for mean values are zero."""
        model = sillywalk.PCAPredictor(df_students)
        components = model.parameters_to_components(df_students.mean())
        assert components == [0.0] * model.pca_n_components

    def test_roundtrip_pca_components():
        """Test that converting parameters to PCA components and back gives the original parameters."""
        model = sillywalk.PCAPredictor(df_students)
        # Select data from a single student and check roundtrip
        param_in = df_students.to_dicts()[3]
        pca_components = model.parameters_to_components(param_in)
        param_out = model.components_to_parameters(pca_components)

        # Input string values will be predicted as NaN
        assert param_in.pop("String Column") == "String dummy input"
        assert param_out.pop("String Column") == pytest.approx(
            float("nan"), nan_ok=True
        )

        assert param_in == pytest.approx(param_out)

    def test_initialize_model_from_pca_values():
        """Test that the model can be initialized from a subset"""
        model1 = sillywalk.PCAPredictor(df_students)
        model2 = sillywalk.PCAPredictor.from_pca_data(
            means=model1.means,
            stds=model1.stds,
            columns=model1.columns,
            pca_columns=model1.pca_columns,
            pca_eigenvectors=model1.pca_eigenvectors,
            pca_eigenvalues=model1.pca_eigenvalues,
            pca_explained_variance_ratio=model1.pca_explained_variance_ratio,
            transformer=model1.transformer,
        )
        constr = {"Age": 26, "Shoesize": 40}
        assert model1.predict(constr) == pytest.approx(
            model2.predict(constr), nan_ok=True
        )

    def test_save_reload_model():
        from pathlib import Path
        from tempfile import TemporaryDirectory

        model1 = sillywalk.PCAPredictor(df_students)
        with TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model1.npz"
            model1.export_pca_data(model_path)
            model2 = sillywalk.PCAPredictor.from_pca_data(str(model_path))
        constr = {"Age": 24, "Shoesize": 43}

        assert model1.predict(constr) == pytest.approx(
            model2.predict(constr), nan_ok=True
        )

    return


@app.cell
def _(pl, sillywalk):
    def test_fourier_decomposition():
        n_modes = 6
        driverdata = pl.read_parquet("tests/driver_data.parquet")
        fourier_coefficients = sillywalk.anybody.compute_fourier_coefficients(
            driverdata, n_modes
        )

        assert len(fourier_coefficients.columns) == len(driverdata.columns) * (
            n_modes * 2 - 1
        )

        assert driverdata.columns[0] + "_a0" in fourier_coefficients.columns
        assert driverdata.columns[0] + "_b1" in fourier_coefficients.columns

    return


@app.cell
def _(pl, sillywalk):
    def test_standalone_model_export(tmp_path):
        data = (
            pl.read_csv("tests/Fourier.csv")
            .with_columns((1 / pl.col("T")).alias("freq"))
            .drop("T")
        )
        data = data.rename(
            {
                name: name.replace("DOF:Main.HumanModel.BodyModel.", "DOF:", 1)
                for name in data.columns
                if name.startswith("DOF:Main.HumanModel.BodyModel.")
            }
        )

        model_gait = sillywalk.PCAPredictor(data)

        result = model_gait.predict({"Speed": 1.2})

        target = tmp_path / "trialdata.any"
        sillywalk.anybody.write_anyscript(
            result, targetfile=target, ammr_version=(3, 0, 0)
        )
        main_file = tmp_path / "sillywalk.main.any"
        text = target.read_text(encoding="utf-8")
        main_text = main_file.read_text(encoding="utf-8")
        assert "Main =" in main_text
        assert "AnyKinStudy Study" in main_text
        assert f'#include "{target.name}"' in main_text
        assert "Main =" not in text
        assert "AnyKinEqFourierDriver" in text
        assert "Main.HumanModel.BodyModel.Main.HumanModel.BodyModel" not in text

    return


if __name__ == "__main__":
    app.run()
