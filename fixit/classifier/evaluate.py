import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from fixit.classifier.config import (
    CONFIDENCE_THRESHOLD,
    CONFUSION_MATRIX_PATH,
    DATA_PATH,
    DISPLAY_NAMES,
    HOLDOUT_PATH,
    METRICS_PATH,
    TRAINING_INFO_PATH,
)
from fixit.classifier.data import (
    clean_dataset,
    dataset_fingerprint,
    encode_labels,
    load_dataset,
    load_splits,
)
from fixit.classifier.predict import Classifier
from fixit.classifier.train import to_inputs

THRESHOLD_CANDIDATES = (0.50, 0.60, 0.70, 0.80, 0.90)


def score(model: tf.keras.Model, df: pd.DataFrame) -> np.ndarray:
    return model.predict(to_inputs(df["texto"].tolist()), verbose=0)


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, labels: list[str]) -> dict:
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        "samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
    }


def threshold_analysis(y_true: np.ndarray, probabilities: np.ndarray) -> list[dict]:
    """Coverage and accuracy of the conclusive predictions at each threshold (spec section 13)."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    rows = []
    for threshold in THRESHOLD_CANDIDATES:
        conclusive = confidence >= threshold
        rows.append(
            {
                "threshold": threshold,
                "coverage": round(float(conclusive.mean()), 4),
                "accuracy_when_conclusive": round(float(correct[conclusive].mean()), 4) if conclusive.any() else None,
                "errors_flagged": int((~correct & ~conclusive).sum()),
                "errors_total": int((~correct).sum()),
            }
        )
    return rows


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    names = [DISPLAY_NAMES[label] for label in labels]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión (pruebas)")
    for i in range(len(names)):
        for j in range(len(names)):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "#0B1F33"
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=120)
    plt.close(fig)


def conclusive_analysis(classifier: Classifier, df: pd.DataFrame, probabilities: np.ndarray) -> dict:
    """Same rule as Classifier.predict: score threshold plus domain-term check."""
    y_true = encode_labels(df["categoria"])
    correct = probabilities.argmax(axis=1) == y_true
    has_terms = np.array([classifier.has_domain_terms(text) for text in df["texto"]])
    conclusive = (probabilities.max(axis=1) >= classifier.threshold) & has_terms
    return {
        "coverage": round(float(conclusive.mean()), 4),
        "accuracy_when_conclusive": round(float(correct[conclusive].mean()), 4) if conclusive.any() else None,
        "errors_flagged": int((~correct & ~conclusive).sum()),
        "errors_total": int((~correct).sum()),
    }


def measure_latency(classifier: Classifier, runs: int = 20) -> float:
    """End-to-end time of one request, including validation and the domain-term check."""
    sample = "Mi lavadora enciende, pero no centrifuga."
    classifier.predict(sample)
    start = time.perf_counter()
    for _ in range(runs):
        classifier.predict(sample)
    return (time.perf_counter() - start) / runs * 1000


def check_dataset_unchanged() -> None:
    if not TRAINING_INFO_PATH.exists():
        raise FileNotFoundError(f"{TRAINING_INFO_PATH.name} not found. Retrain with: python -m fixit.classifier.train")
    info = json.loads(TRAINING_INFO_PATH.read_text(encoding="utf-8"))
    if info["dataset_sha256"] != dataset_fingerprint(DATA_PATH):
        raise RuntimeError(
            f"{DATA_PATH.name} changed after training, so the test split would include training rows. "
            "Retrain with: python -m fixit.classifier.train"
        )


def evaluate() -> dict:
    check_dataset_unchanged()
    classifier = Classifier.load()
    model, labels = classifier.model, classifier.labels
    _, validation_df, test_df = load_splits()

    validation_true = encode_labels(validation_df["categoria"])
    validation_scores = score(model, validation_df)
    test_true = encode_labels(test_df["categoria"])
    test_scores = score(model, test_df)

    metrics: dict = {
        "test": classification_metrics(test_true, test_scores, labels),
        "validation": classification_metrics(validation_true, validation_scores, labels),
        "threshold": {
            "current": CONFIDENCE_THRESHOLD,
            "validation_analysis": threshold_analysis(validation_true, validation_scores),
            "test_with_domain_check": conclusive_analysis(classifier, test_df, test_scores),
        },
        "latency_ms": round(measure_latency(classifier), 2),
    }

    if HOLDOUT_PATH.exists():
        holdout_df = clean_dataset(load_dataset(HOLDOUT_PATH))
        holdout_true = encode_labels(holdout_df["categoria"])
        metrics["independent"] = classification_metrics(holdout_true, score(model, holdout_df), labels)

    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_confusion_matrix(test_true, test_scores.argmax(axis=1), labels)

    print_summary(metrics)
    return metrics


def print_summary(metrics: dict) -> None:
    for name in ("test", "validation", "independent"):
        if name in metrics:
            result = metrics[name]
            scores = f"accuracy {result['accuracy']:.3f}  f1_macro {result['f1_macro']:.3f}"
            print(f"{name:<12} {scores}  (n={result['samples']})")
    print(f"latency      {metrics['latency_ms']} ms per request")

    print("threshold    coverage / accuracy when conclusive / errors flagged (validation)")
    for row in metrics["threshold"]["validation_analysis"]:
        flagged = f"{row['errors_flagged']}/{row['errors_total']}"
        print(f"  {row['threshold']:.2f}       {row['coverage']:.3f} / {row['accuracy_when_conclusive']} / {flagged}")

    final = metrics["threshold"]["test_with_domain_check"]
    flagged = f"{final['errors_flagged']}/{final['errors_total']}"
    print(f"test rule    {final['coverage']:.3f} / {final['accuracy_when_conclusive']} / {flagged}")
    print(f"Saved {METRICS_PATH.name} and {CONFUSION_MATRIX_PATH.name}")


if __name__ == "__main__":
    evaluate()
