"""Pobranie, czyszczenie i stały podział zbioru Chihuahua vs Muffin (60/20/20).

Użycie:
    uv run python scripts/prepare_data.py
"""

import csv
import json
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import kagglehub
import mlflow
from sklearn.model_selection import train_test_split

from mlproject.data.rules import (
    _file_md5,
    drop_corrupted_images,
    drop_exact_duplicates,
    drop_tiny_images,
    flag_non_rgb_images,
)

CLASS_MAP = {
    "chihuahua": 0,
    "muffin": 1,
}
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_raw_images(raw_dir: Path):
    """Wyszukuje wszystkie pliki graficzne w podfolderach chihuahua/ i muffin/."""
    records = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTS:
            continue
        parent_name = path.parent.name.lower()
        if parent_name in CLASS_MAP:
            records.append((path, CLASS_MAP[parent_name]))
    return records


def save_split_csv(items, csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label"])
        for path, label in items:
            writer.writerow([path.as_posix(), label])


def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("project-chihuahua-muffin")

    base_dir = Path("data/chihuahua_muffin")
    raw_dir = base_dir / "raw"
    splits_dir = base_dir / "splits"

    if not raw_dir.exists() or not any(raw_dir.iterdir()):
        print("Pobieranie zbioru 'samuelcortinhas/muffin-vs-chihuahua-image-classification'...")
        downloaded_path = Path(
            kagglehub.dataset_download("samuelcortinhas/muffin-vs-chihuahua-image-classification")
        )
        raw_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(downloaded_path, raw_dir, dirs_exist_ok=True)
        print(f"Skopiowano surowe dane do: {raw_dir}")
    else:
        print(f"Znaleziono istniejące dane w: {raw_dir}")

    records = collect_raw_images(raw_dir)
    print(f"Zebrano plików wejściowych: {len(records)}")

    reports = []
    for rule_fn in [
        drop_corrupted_images,
        flag_non_rgb_images,
        drop_tiny_images,
        drop_exact_duplicates,
    ]:
        records, rep = rule_fn(records)
        reports.append(rep)
        print(
            f"[{rep.rule}] przed: {rep.rows_before} -> po: {rep.rows_after} "
            f"(oznaczone: {rep.rows_flagged})"
        )

    # Stratyfikowany podział 60% train / 20% val / 20% test (ziarno 42)
    labels = [lbl for _, lbl in records]
    train_items, temp_items, _, temp_labels = train_test_split(
        records, labels, test_size=0.40, stratify=labels, random_state=42
    )
    val_items, test_items = train_test_split(
        temp_items, test_size=0.50, stratify=temp_labels, random_state=42
    )

    # Asercja braku wycieku danych (ścieżki oraz hashe MD5 muszą być rozłączne)
    train_paths = {p for p, _ in train_items}
    val_paths = {p for p, _ in val_items}
    test_paths = {p for p, _ in test_items}
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    train_hashes = {_file_md5(p) for p, _ in train_items}
    val_hashes = {_file_md5(p) for p, _ in val_items}
    test_hashes = {_file_md5(p) for p, _ in test_items}
    assert train_hashes.isdisjoint(val_hashes), "Wyciek duplikatów między train a val!"
    assert train_hashes.isdisjoint(test_hashes), "Wyciek duplikatów między train a test!"
    assert val_hashes.isdisjoint(test_hashes), "Wyciek duplikatów między val a test!"

    save_split_csv(train_items, splits_dir / "train.csv")
    save_split_csv(val_items, splits_dir / "val.csv")
    save_split_csv(test_items, splits_dir / "test.csv")

    counts_all = Counter(lbl for _, lbl in records)
    counts_train = Counter(lbl for _, lbl in train_items)
    counts_val = Counter(lbl for _, lbl in val_items)
    counts_test = Counter(lbl for _, lbl in test_items)

    summary = {
        "dataset": "samuelcortinhas/muffin-vs-chihuahua-image-classification",
        "class_map": CLASS_MAP,
        "total_clean_images": len(records),
        "class_counts_total": {"chihuahua_0": counts_all[0], "muffin_1": counts_all[1]},
        "splits": {
            "train": {"total": len(train_items), "chihuahua_0": counts_train[0], "muffin_1": counts_train[1]},
            "val": {"total": len(val_items), "chihuahua_0": counts_val[0], "muffin_1": counts_val[1]},
            "test": {"total": len(test_items), "chihuahua_0": counts_test[0], "muffin_1": counts_test[1]},
        },
        "rules": [asdict(r) for r in reports],
    }

    log_path = base_dir / "cleaning_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with mlflow.start_run(run_name="prepare-data") as run:
        mlflow.log_params({
            "dataset": summary["dataset"],
            "seed": 42,
            "split_ratio": "60/20/20",
        })
        mlflow.log_metrics({
            "images_clean_total": len(records),
            "images_train": len(train_items),
            "images_val": len(val_items),
            "images_test": len(test_items),
            "class_0_chihuahua": counts_all[0],
            "class_1_muffin": counts_all[1],
        })
        mlflow.log_artifact(str(log_path))
        print(f"\nZapisano podziały w {splits_dir}/")
        print(f"Zarejestrowano dziennik reguł w MLflow! run_id = {run.info.run_id}")


if __name__ == "__main__":
    main()
