import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from data import load_frame, split_data


def apply_variant_transforms(train_df, val_df, test_df, variant):
    tr = train_df.copy()
    va = val_df.copy()
    te = test_df.copy()

    features = [c for c in tr.columns if c != "MedHouseVal"]
    skewed_cols = ["MedInc", "AveRooms", "AveBedrms", "Population", "AveOccup"]
    clip_cols = ["AveRooms", "AveBedrms", "Population", "AveOccup"]

    if variant == "none":
        pass
    elif variant == "log1p":
        for col in skewed_cols:
            tr[col] = np.log1p(tr[col])
            va[col] = np.log1p(va[col])
            te[col] = np.log1p(te[col])
    elif variant == "clip-q99":
        for col in clip_cols:
            q99 = tr[col].quantile(0.99)
            tr[col] = tr[col].clip(upper=q99)
            va[col] = va[col].clip(upper=q99)
            te[col] = te[col].clip(upper=q99)

    return tr, va, te, features


def run_experiment():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w01-transforms")

    df = load_frame()
    train, val, test = split_data(df)

    y_train = train["MedHouseVal"]
    y_val = val["MedHouseVal"]
    y_test = test["MedHouseVal"]

    variants = ["none", "log1p", "clip-q99", "poly2", "poly3"]

    # 1. Trening i logowanie poszczególnych wariantów (Etap Selekcji)
    for v in variants:
        with mlflow.start_run(run_name=f"transform-{v}"):
            mlflow.set_tag("stage", "selection")
            mlflow.log_param("variant", v)

            tr, va, te, features = apply_variant_transforms(
                train, val, test, v
            )

            X_tr = tr[features]
            X_va = va[features]

            if v in ["poly2", "poly3"]:
                deg = 2 if v == "poly2" else 3
                model = make_pipeline(
                    StandardScaler(),
                    PolynomialFeatures(degree=deg),
                    LinearRegression(),
                )
            else:
                model = make_pipeline(StandardScaler(), LinearRegression())

            model.fit(X_tr, y_train)

            tr_pred = model.predict(X_tr)
            va_pred = model.predict(X_va)

            train_mse = mean_squared_error(y_train, tr_pred)
            val_mse = mean_squared_error(y_val, va_pred)

            mlflow.log_metric("train_mse", train_mse)
            mlflow.log_metric("val_mse", val_mse)

            print(
                f"Variant '{v}': train_mse = {train_mse:.4f}, val_mse = {val_mse:.4f}"
            )

    # 2. Wybór wygranego wariantu zapytaniem do MLflow
    best_run = mlflow.search_runs(
        experiment_names=["w01-transforms"],
        filter_string="tags.stage = 'selection'",
        order_by=["metrics.val_mse ASC"],
        max_results=1,
    )

    best_variant = best_run.iloc[0]["params.variant"]
    best_val_mse = best_run.iloc[0]["metrics.val_mse"]
    print(
        f"\nNajlepszy wariant na walidacji: '{best_variant}' (val_mse = {best_val_mse:.4f})"
    )

    # 3. Zbudowanie i nauczenie ostatecznego modelu oraz jego rejestracja
    tr, va, te, features = apply_variant_transforms(
        train, val, test, best_variant
    )
    X_tr = tr[features]
    X_te = te[features]

    if best_variant in ["poly2", "poly3"]:
        deg = 2 if best_variant == "poly2" else 3
        final_model = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=deg),
            LinearRegression(),
        )
    else:
        final_model = make_pipeline(StandardScaler(), LinearRegression())

    final_model.fit(X_tr, y_train)

    with mlflow.start_run(run_name=f"final-test-{best_variant}"):
        mlflow.set_tag("stage", "final")
        mlflow.set_tag("test_evaluated", "true")

        # Zarejestrowanie zbioru testowego
        test_ds = mlflow.data.from_pandas(
            test, name="california-test", targets="MedHouseVal"
        )
        mlflow.log_input(test_ds, context="testing")

        # Zapis i rejestracja modelu w Model Registry
        info = mlflow.sklearn.log_model(
            final_model,
            name="model",
            input_example=X_tr.head(5),
            registered_model_name="california-linear",
        )

        # Nadanie aliasu "champion"
        client = MlflowClient()
        client.set_registered_model_alias(
            "california-linear", "champion", info.registered_model_version
        )

        # Wczytanie z rejestru i jednorazowa ocena na teście
        loaded_model = mlflow.pyfunc.load_model(
            "models:/california-linear@champion"
        )
        te_pred = loaded_model.predict(X_te)
        test_mse = mean_squared_error(y_test, te_pred)

        mlflow.log_metric("test_mse", test_mse)
        print(
            f"Ostateczny wynik modelu 'champion' ({best_variant}) na zbiorze TESTOWYM: test_mse = {test_mse:.4f}"
        )


if __name__ == "__main__":
    run_experiment()
