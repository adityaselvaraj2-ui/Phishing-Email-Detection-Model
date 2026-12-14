"""Paths and shared constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "emails.csv"
MODEL_FILE = ROOT / "models" / "phishing_model.joblib"
REPORT_DIR = ROOT / "reports"
SAMPLES_DIR = ROOT / "samples"

# Everything random is seeded so two runs give the same numbers.
SEED = 42
TEST_SIZE = 0.2

LABEL_NAMES = {0: "Legitimate", 1: "Phishing"}
