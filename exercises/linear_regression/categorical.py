import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import add_region, load_frame, one_hot, split_data


def run_experiment():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w01-categorical")

    # 1. Przygotowanie danych
    df = load_frame()
    df = add_region(df)
    train_raw, val_raw, _ = split_data(df)

    # Informacje kontrolne
    la_count = (train_raw["region"] == "LA").sum()
    print(f"Liczba wierszy LA w zbiorze treningowym: {la_count}")

    category_counts = train_raw["region"].value_counts().to_dict()

    # One-hot encoding bez pomijania (dla sprawdzania rzędu i wariantu full)
    train_full, val_full, full_cat_cols = one_hot(
        train_raw, val_raw, column="region", drop_first=False
    )

    # One-hot encoding z pominięciem pierwszej kategorii (drop_first=True)
    train_df, val_df, cat_cols = one_hot(
        train_raw, val_raw, column="region", drop_first=True
    )

    # Obliczenie rzędu macierzy [1 | one-hot]
    # Pełne kategorie
    X_full_with_intercept = np.hstack(
        [np.ones((len(train_full), 1)), train_full[full_cat_cols].values]
    )
    rank_full = np.linalg.matrix_rank(X_full_with_intercept)

    # Z pominiętą pierwszą kategorią
    X_drop_with_intercept = np.hstack(
        [np.ones((len(train_df), 1)), train_df[cat_cols].values]
    )
    rank_drop = np.linalg.matrix_rank(X_drop_with_intercept)

    y_train = train_df["MedHouseVal"]
    y_val = val_df["MedHouseVal"]

    num_features = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
    ]

    # Model configs: nazwa -> (lista cech numerycznych, lista cech kategorycznych 0/1)
    models = {
        "all": (num_features, []),
        "region-only": ([], cat_cols),
        "no-location+region": (
            [
                "MedInc",
                "HouseAge",
                "AveRooms",
                "AveBedrms",
                "Population",
                "AveOccup",
            ],
            cat_cols,
        ),
        "all+region": (num_features, cat_cols),
        "all+region-full": (num_features, full_cat_cols),
    }

    # 2. Przebieg nadrzędny
    with mlflow.start_run(run_name="region-onehot"):
        mlflow.log_dict(category_counts, "category_counts.json")
        mlflow.log_metric("rank_all_categories", float(rank_full))
        mlflow.log_metric("rank_drop_first", float(rank_drop))

        # 3. Przebiegi zagnieżdżone
        for run_name, (num_cols, cat_cols_selected) in models.items():
            with mlflow.start_run(run_name=run_name, nested=True):
                # Wybieramy odpowiednią ramkę (train_full/val_full dla full, train_df/val_df dla reszty)
                tr_df = train_full if "full" in run_name else train_df
                va_df = val_full if "full" in run_name else val_df

                all_selected = num_cols + cat_cols_selected

                mlflow.log_param("features", all_selected)
                mlflow.log_param("n_features", len(all_selected))
                mlflow.log_param(
                    "encoding",
                    "full"
                    if "full" in run_name
                    else ("drop_first" if cat_cols_selected else "none"),
                )

                # Budujemy preprocesor: standaryzujemy tylko numeryczne, kategoryczne 0/1 idą bez zmian
                transformers = []
                if num_cols:
                    transformers.append(
                        ("num", StandardScaler(), num_cols)
                    )
                if cat_cols_selected:
                    transformers.append(
                        ("cat", "passthrough", cat_cols_selected)
                    )

                ct = ColumnTransformer(transformers=transformers)
                pipeline = make_pipeline(ct, LinearRegression())

                pipeline.fit(tr_df[all_selected], y_train)
                val_pred = pipeline.predict(va_df[all_selected])

                val_mse = mean_squared_error(y_val, val_pred)
                mlflow.log_metric("val_mse", val_mse)

                print(f"Run '{run_name}': val_mse = {val_mse:.4f}")


if __name__ == "__main__":
    run_experiment()
