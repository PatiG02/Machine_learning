import json
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load_frame, split_data


def run_experiment():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("w01-correlation")

    # 1. Wczytanie i podział danych
    df = load_frame()
    train, val, _ = split_data(df)

    y_train = train["MedHouseVal"]
    y_val = val["MedHouseVal"]

    # Obliczenie macierzy korelacji wyłącznie na zbiorze treningowym
    corr_matrix = train.corr()
    target_corr = corr_matrix["MedHouseVal"].drop("MedHouseVal").to_dict()

    thresholds = [0.0, 0.05, 0.10, 0.15, 0.30]

    # 2. Przebieg nadrzędny
    with mlflow.start_run(run_name="correlation-selection") as parent_run:
        # Artefakt 1: Korelacje z celem jako JSON
        mlflow.log_dict(target_corr, "correlation_with_target.json")

        # Artefakt 2: Wykres macierzy korelacji za pomocą matplotlib
        fig, ax = plt.subplots(figsize=(8, 7))
        cax = ax.matshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(cax)

        cols = corr_matrix.columns
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="left")
        ax.set_yticklabels(cols)

        # Dodanie wartości liczbowych w komórkach
        for i in range(len(cols)):
            for j in range(len(cols)):
                val_corr = corr_matrix.iloc[i, j]
                ax.text(
                    j,
                    i,
                    f"{val_corr:.2f}",
                    ha="center",
                    va="center",
                    color="black" if abs(val_corr) < 0.7 else "white",
                )

        ax.set_title("Macierz korelacji (zbiór treningowy)", pad=20)
        plt.tight_layout()

        mlflow.log_figure(fig, "correlation_train.png")
        plt.close(fig)

        # 3. Przebiegi zagnieżdżone dla poszczególnych progów
        for t in thresholds:
            selected_features = [
                feature
                for feature, corr in target_corr.items()
                if abs(corr) >= t
            ]

            run_name = f"threshold-{t:.2f}"
            with mlflow.start_run(run_name=run_name, nested=True):
                mlflow.log_param("threshold", t)
                mlflow.log_param("n_features", len(selected_features))
                mlflow.log_param("features", selected_features)

                if len(selected_features) == 0:
                    mean_val = y_train.mean()
                    val_pred = [mean_val] * len(y_val)
                else:
                    X_train = train[selected_features]
                    X_val = val[selected_features]

                    model = make_pipeline(StandardScaler(), LinearRegression())
                    model.fit(X_train, y_train)

                    val_pred = model.predict(X_val)

                val_mse = mean_squared_error(y_val, val_pred)
                mlflow.log_metric("val_mse", val_mse)

                print(
                    f"Threshold {t:.2f}: features={len(selected_features)}, val_mse={val_mse:.4f}"
                )


if __name__ == "__main__":
    run_experiment()