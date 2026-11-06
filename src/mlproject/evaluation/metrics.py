import numpy as np
from sklearn.metrics import recall_score, precision_score, f1_score, accuracy_score, roc_auc_score


def choose_threshold(y_true, y_prob, thresholds, min_recall=0.98):
    """Wybiera największy próg, dla którego recall >= min_recall."""
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    best_threshold = None

    for t in sorted(thresholds):
        y_pred = (y_prob >= t).astype(int)
        rec = recall_score(y_true, y_pred, zero_division=0)
        if rec >= min_recall:
            best_threshold = float(t)

    return best_threshold if best_threshold is not None else float(thresholds[0])


def binary_metrics(y_true, y_prob, threshold=0.5):
    """Zwraca słownik z metrykami dla klasyfikacji binarnej."""
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def multiclass_metrics(y_true, y_pred):
    """Metryki dla klasyfikacji wieloklasowej."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    rec_per_class = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
    
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_per_class": rec_per_class,
    }
