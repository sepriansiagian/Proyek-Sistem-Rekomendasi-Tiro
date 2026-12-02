"""Konstanta protokol beku — jangan diubah setelah eksperimen penuh dimulai."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Protocol constants
SEED = 42
K = 10                          # top-K untuk evaluasi
POOL = 100                      # jumlah kandidat yang dikirim ke reranker per user
RELEVANCE_MIN = 4.0             # rating minimum agar item dianggap relevan
HEAD_SHARE = 0.20               # proporsi item paling populer yang dianggap "head"
LONG_TAIL_MAX = 5               # interaksi training maksimum agar item dianggap "long tail"
CUTOFFS = [10, 20, 50]

# File paths
TRAIN_FILE        = DATA_DIR / "interactions_train.csv"
VALIDATION_FILE   = DATA_DIR / "interactions_validation.csv"
CANDIDATE_FILE    = DATA_DIR / "candidate_items_warm.csv"
ITEM_FILE         = DATA_DIR / "items.csv"

ALLOWED_ITEM_FIELDS  = ["item_id", "title", "content_text_basic",
                         "main_category", "store", "features", "description"]
FORBIDDEN_ITEM_FIELDS = {"average_rating", "rating_number"}

# Experiment output paths
EXP_DIR        = ROOT / "experiments"
EXP_LOG        = EXP_DIR / "experiment_log.csv"
SELECTION_FILE = EXP_DIR / "selection.json"

# Versi konfigurasi protokol — naikkan jika konstanta di atas berubah
PROTOCOL_VERSION = "1.0.0"
