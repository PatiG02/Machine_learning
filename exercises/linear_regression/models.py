import mlflow
import mlflow.data
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load_frame, split_data


def run_experiment():
    # Ustawienie jawnego adresu serwera MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w01-models")

    df = load_frame()
    train, val, _ = split_data(df)

    train_ds = mlflow.data.from_pandas(
        train, name="california-train", targets="MedHouseVal"
    )
    val_ds = mlflow.data.from_pandas(
        val, name="california-val", targets="MedHouseVal"
    )

    y_train = train["MedHouseVal"]
    y_val = val["MedHouseVal"]

    all_features = [c for c in train.columns if c != "MedHouseVal"]

    model_configs = {
        "baseline-mean": [],
        "medinc": ["MedInc"],
        "no-location": [
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
        ],
        "medinc-location": ["MedInc", "Latitude", "Longitude"],
        "all": all_features,
    }

    mean_target = y_train.mean()

    for run_name, features in model_configs.items():
        with mlflow.start_run(run_name=run_name):
            mlflow.log_input(train_ds, context="training")
            mlflow.log_input(val_ds, context="validation")

            mlflow.log_param("features", features)
            mlflow.log_param("n_features", len(features))

            if run_name == "baseline-mean":
                train_pred = [mean_target] * len(y_train)
                val_pred = [mean_target] * len(y_val)
            else:
                X_train = train[features]
                X_val = val[features]

                model = make_pipeline(StandardScaler(), LinearRegression())
                model.fit(X_train, y_train)

                train_pred = model.predict(X_train)
                val_pred = model.predict(X_val)

            train_mse = mean_squared_error(y_train, train_pred)
            val_mse = mean_squared_error(y_val, val_pred)

            mlflow.log_metric("train_mse", train_mse)
            mlflow.log_metric("val_mse", val_mse)

            print(f"Run '{run_name}': val_mse = {val_mse:.4f}")


if __name__ == "__main__":
    run_experiment()
    