from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "solicitudes.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "classifier"
MODEL_PATH = ARTIFACTS_DIR / "fixit_model.keras"
LABELS_PATH = ARTIFACTS_DIR / "labels.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
HISTORY_PLOT_PATH = ARTIFACTS_DIR / "training_history.png"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"

LABELS: tuple[str, ...] = (
    "plomeria",
    "electricidad",
    "electrodomesticos",
    "reparaciones_menores",
)

SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

MAX_TOKENS = 5000
SEQUENCE_LENGTH = 40
EMBEDDING_DIM = 64
DENSE_UNITS = 32
DROPOUT_RATE = 0.2

LEARNING_RATE = 0.001
EPOCHS = 30
BATCH_SIZE = 32

CONFIDENCE_THRESHOLD = 0.70
MIN_WORDS = 3
