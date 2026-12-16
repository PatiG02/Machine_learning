"""Data rules: every change to the data is a named function with a reason and a report (W2).

A rule never changes data silently. It returns the new data and a RuleReport, and the reports
of all rules go to MLflow as cleaning_log.json. Add your own rules below drop_above.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError


@dataclass
class RuleReport:
    rule: str
    reason: str
    rows_before: int
    rows_after: int
    rows_flagged: int = 0  # rows a rule only marks or counts, without removing them


def drop_above(df, column, threshold, reason):
    """Removes rows with df[column] > threshold. Fit the threshold on the training part only."""
    out = df[df[column] <= threshold]
    return out, RuleReport(f"drop_above:{column}>{threshold:.2f}", reason, len(df), len(out))


def count_equal(df, column, value, reason):
    """Keeps all rows and reports how many have df[column] == value, e.g. a capped value."""
    flagged = int((df[column] == value).sum())
    return df, RuleReport(f"count_equal:{column}=={value}", reason, len(df), len(df), flagged)


# --- Reguły dla zbiorów obrazów (Projekt: Chihuahua vs Muffin) ---


def drop_corrupted_images(records, reason="Usunięcie uszkodzonych lub nieczytelnych plików graficznych"):
    """Weryfikuje czy każdy plik otwiera się poprawnie w PIL (verify). Odrzuca uszkodzone."""
    valid = []
    for path, label in records:
        try:
            with Image.open(path) as img:
                img.verify()
            valid.append((path, label))
        except (UnidentifiedImageError, OSError, ValueError):
            continue
    return valid, RuleReport("drop_corrupted_images", reason, len(records), len(valid))


def flag_non_rgb_images(records, reason="Zliczenie obrazów w trybie innym niż RGB (konwertowanych w ImageDataset)"):
    """Zlicza obrazy w skali szarości (L), RGBA itp. Nie usuwa ich, bo ImageDataset konwertuje je do RGB."""
    flagged = 0
    for path, _ in records:
        with Image.open(path) as img:
            if img.mode != "RGB":
                flagged += 1
    return records, RuleReport("flag_non_rgb_images", reason, len(records), len(records), flagged)


def drop_tiny_images(records, min_size=32, reason="Odrzucenie miniatur o szerokości lub wysokości < 32 px"):
    """Usuwa obrazy mniejsze niż min_size x min_size pikseli."""
    valid = []
    for path, label in records:
        with Image.open(path) as img:
            w, h = img.size
        if w >= min_size and h >= min_size:
            valid.append((path, label))
    return valid, RuleReport(f"drop_tiny_images:<{min_size}px", reason, len(records), len(valid))


def _file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def drop_exact_duplicates(records, reason="Usunięcie identycznych duplikatów (MD5), aby uniknąć wycieku między podziałami"):
    """Usuwa dokładne duplikaty plików na podstawie sumy kontrolnej MD5."""
    seen_hashes = set()
    unique = []
    for path, label in records:
        digest = _file_md5(path)
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            unique.append((path, label))
    return unique, RuleReport("drop_exact_duplicates:md5", reason, len(records), len(unique))
