import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def load_frame() -> pd.DataFrame:
    housing = fetch_california_housing(as_frame=True)
    return housing.frame


def split_data(
    df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val, test = train_test_split(df, test_size=0.20, random_state=seed)
    train, val = train_test_split(train_val, test_size=0.25, random_state=seed)
    return train, val, test


def add_region(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje kolumnę tekstową 'region' na podstawie odległości od 5 obszarów miejskich."""
    df_copy = df.copy()

    cities = {
        "LA": (34.05, -118.24),
        "SF": (37.77, -122.42),
        "SD": (32.72, -117.16),
        "SJ": (37.34, -121.89),
        "SAC": (38.58, -121.49),
    }

    lat = df_copy["Latitude"].values
    lon = df_copy["Longitude"].values

    min_dists = np.full(len(df_copy), np.inf)
    assigned_regions = np.full(len(df_copy), "other", dtype=object)

    for name, (c_lat, c_lon) in cities.items():
        # Odległość euklidesowa w stopniach
        dists = np.sqrt((lat - c_lat) ** 2 + (lon - c_lon) ** 2)
        mask = dists < min_dists
        min_dists[mask] = dists[mask]
        assigned_regions[mask] = name

    # Jeśli najbliższe miasto >= 0.75 stopnia -> 'other'
    assigned_regions[min_dists >= 0.75] = "other"
    df_copy["region"] = assigned_regions

    return df_copy


def one_hot(
    train: pd.DataFrame,
    other: pd.DataFrame,
    column: str,
    drop_first: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Zamienia kolumnę tekstową na kolumny 0/1 na podstawie kategorii z train."""
    train_out = train.copy()
    other_out = other.copy()

    # Kategorie brane wyłącznie z części treningowej
    categories = sorted(train_out[column].unique())

    if drop_first:
        categories = categories[1:]  # Pomijamy pierwszą (alfabetycznie)

    new_cols = []
    for cat in categories:
        col_name = f"{column}_{cat}"
        new_cols.append(col_name)

        train_out[col_name] = (train_out[column] == cat).astype(int)
        other_out[col_name] = (other_out[column] == cat).astype(int)

    train_out = train_out.drop(columns=[column])
    other_out = other_out.drop(columns=[column])

    return train_out, other_out, new_cols


if __name__ == "__main__":
    df = load_frame()
    df = add_region(df)
    train, val, test = split_data(df)
    print("Rozkład w regionach (train):")
    print(train["region"].value_counts())