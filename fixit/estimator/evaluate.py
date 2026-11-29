import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from fixit.categories import CATEGORIES, CATEGORY_NAMES
from fixit.estimator.config import (
    ACTUAL_VS_PREDICTED_PATH,
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    TARGET_MAE_USD,
    TRAINING_INFO_PATH,
)
from fixit.estimator.data import (
    dataset_fingerprint,
    load_splits,
    to_model_inputs,
    to_targets,
)
from fixit.estimator.predict import PriceEstimator, ServiceRequest


def check_dataset_unchanged() -> None:
    if not TRAINING_INFO_PATH.exists():
        raise FileNotFoundError(f"{TRAINING_INFO_PATH.name} not found. Retrain with: python -m fixit.estimator.train")
    info = json.loads(TRAINING_INFO_PATH.read_text(encoding="utf-8"))
    if info["dataset_sha256"] != dataset_fingerprint(DATA_PATH):
        raise RuntimeError(
            f"{DATA_PATH.name} changed after training, so the test split would include training rows. "
            "Retrain with: python -m fixit.estimator.train"
        )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "samples": int(len(y_true)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def per_category_mae(df: pd.DataFrame, y_pred: np.ndarray) -> dict[str, float]:
    errors = np.abs(to_targets(df) - y_pred)
    return {
        category: round(float(errors[(df["categoria"] == category).to_numpy()].mean()), 4)
        for category in CATEGORIES
    }


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, categories: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    colors = {
        "plomeria": "#0B1F33",
        "electricidad": "#029404",
        "electrodomesticos": "#4B6A88",
        "reparaciones_menores": "#9AA9B8",
    }
    for category in CATEGORIES:
        mask = (categories == category).to_numpy()
        ax.scatter(y_true[mask], y_pred[mask], s=22, alpha=0.85, color=colors[category], label=CATEGORY_NAMES[category])
    limit = float(max(y_true.max(), y_pred.max())) * 1.05
    ax.plot([0, limit], [0, limit], linestyle="--", color="#6B7280", linewidth=1, label="Predicción perfecta")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Precio de referencia (USD)")
    ax.set_ylabel("Precio predicho (USD)")
    ax.set_title("Real vs. predicho (pruebas)")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(ACTUAL_VS_PREDICTED_PATH, dpi=120)
    plt.close(fig)


def measure_latency(estimator: PriceEstimator, runs: int = 20) -> float:
    request = ServiceRequest("plomeria", "fuga", "media", "normal", 60)
    estimator.estimate(request)
    start = time.perf_counter()
    for _ in range(runs):
        estimator.estimate(request)
    return (time.perf_counter() - start) / runs * 1000


def evaluate() -> dict:
    check_dataset_unchanged()
    model = tf.keras.models.load_model(MODEL_PATH)
    train_df, validation_df, test_df = load_splits()

    def predict(df: pd.DataFrame) -> np.ndarray:
        return model.predict(to_model_inputs(df), verbose=0).reshape(-1)

    test_true, test_pred = to_targets(test_df), predict(test_df)
    validation_true, validation_pred = to_targets(validation_df), predict(validation_df)
    baseline_value = float(np.median(to_targets(train_df)))
    baseline_mae = float(mean_absolute_error(test_true, np.full_like(test_true, baseline_value)))

    metrics: dict = {
        "test": regression_metrics(test_true, test_pred),
        "validation": regression_metrics(validation_true, validation_pred),
        "test_mae_by_category": per_category_mae(test_df, test_pred),
        "baseline_median": {
            "value_usd": round(baseline_value, 2),
            "test_mae": round(baseline_mae, 4),
        },
        "goal": {
            "mae_at_most_usd": TARGET_MAE_USD,
            "mae_met": bool(mean_absolute_error(test_true, test_pred) <= TARGET_MAE_USD),
            "beats_baseline": bool(mean_absolute_error(test_true, test_pred) < baseline_mae),
        },
        "invalid_predictions_on_test": int((~np.isfinite(test_pred) | (test_pred <= 0)).sum()),
        "latency_ms": round(measure_latency(PriceEstimator.load()), 2),
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_actual_vs_predicted(test_true, test_pred, test_df["categoria"])

    for name in ("test", "validation"):
        result = metrics[name]
        errors = f"MAE ${result['mae']:.2f}  RMSE ${result['rmse']:.2f}  R2 {result['r2']:.3f}"
        print(f"{name:<11} {errors}  (n={result['samples']})")
    print(f"baseline    MAE ${baseline_mae:.2f} (median of training: ${baseline_value:.2f})")
    goal = metrics["goal"]
    print(f"goal        MAE <= ${TARGET_MAE_USD:.0f}: {goal['mae_met']}  beats baseline: {goal['beats_baseline']}")
    print(f"latency     {metrics['latency_ms']} ms per estimate")
    print(f"Saved {METRICS_PATH.name} and {ACTUAL_VS_PREDICTED_PATH.name}")
    return metrics


if __name__ == "__main__":
    evaluate()
