"""Paths and constants for the Sparrow / KatanaML invoice pipeline (dataset 2)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
IMG = RAW / "images"
PROC = ROOT / "data" / "processed"
OCR_DIR = PROC / "ocr"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

DATASET_REPO = "katanaml-org/invoices-donut-data-v1"
LAYOUTLM_MODEL = "microsoft/layoutlmv3-base"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
N_FOLDS = 5
SEED = 42
TOP_K = 5
