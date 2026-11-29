from pathlib import Path

from fixit.categories import CATEGORIES, CATEGORY_NAMES

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "solicitudes.csv"
HOLDOUT_PATH = ROOT_DIR / "data" / "solicitudes_independientes.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts" / "classifier"
MODEL_PATH = ARTIFACTS_DIR / "fixit_model.keras"
LABELS_PATH = ARTIFACTS_DIR / "labels.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
HISTORY_PLOT_PATH = ARTIFACTS_DIR / "training_history.png"
CONFUSION_MATRIX_PATH = ARTIFACTS_DIR / "confusion_matrix.png"
TRAINING_INFO_PATH = ARTIFACTS_DIR / "training_info.json"

LABELS: tuple[str, ...] = CATEGORIES
DISPLAY_NAMES: dict[str, str] = CATEGORY_NAMES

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
EARLY_STOPPING_PATIENCE = 5

CONFIDENCE_THRESHOLD = 0.60
MIN_WORDS = 3
MAX_CHARS = 500
