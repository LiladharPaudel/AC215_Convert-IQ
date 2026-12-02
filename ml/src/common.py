"""Shared paths, constants and logging for the ML pipeline.

These scripts reproduce the original exploratory preprocessing and split.
Historical results are preserved in ml/experiments/notebook_results.md;
the Python scripts are the executable pipeline.
"""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(os.getenv("ML_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))
RAW_PATH = DATA_DIR / os.getenv("ML_RAW_FILE", "id_mea_2.json")
PROCESSED_DIR = DATA_DIR / "processed"
EXPERIMENTS_DIR = Path(os.getenv("ML_EXPERIMENTS_DIR", Path(__file__).resolve().parents[1] / "experiments"))

RANDOM_STATE = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
NUM_CLASSES = 48          # id_error 0 (healthy) + 47 fault codes
SAMPLES_PER_PHASE = 20
PHASES = 3

# Data-quality rule from EDA: values within 1% of 2**30 are rail/clipping artifacts.
SAT_VALUE = 2**30
SAT_TOL = 0.01 * SAT_VALUE


def get_logger(name: str, log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.log"
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.info("log file: %s", path)
    return log
