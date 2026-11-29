from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "precios.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "estimator"
MODEL_PATH = ARTIFACTS_DIR / "fixit_price_model.keras"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
TRAINING_INFO_PATH = ARTIFACTS_DIR / "training_info.json"
HISTORY_PLOT_PATH = ARTIFACTS_DIR / "training_history.png"
ACTUAL_VS_PREDICTED_PATH = ARTIFACTS_DIR / "real_vs_predicho.png"

CATEGORICAL_FEATURES: tuple[str, ...] = ("categoria", "tipo_reparacion", "complejidad", "urgencia")
NUMERIC_FEATURE = "duracion_min"
TARGET = "precio_usd"
GROUP_COLUMN = "grupo_id"

SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

HIDDEN_UNITS: tuple[int, ...] = (64, 32)
LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 10

TARGET_MAE_USD = 8.0
