"""Paths and constants for the Cruz & Castelli (Portuguese receipts/invoices) pipeline (dataset 3)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
IMG = RAW / "1_Images"
ANN = RAW / "2_Annotations_Json"
PROC = ROOT / "data" / "processed"
OCR_DIR = PROC / "ocr"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

ZENODO_RECORD = "6371710"
LAYOUTLM_MODEL = "microsoft/layoutlmv3-base"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OCR_WIDTH = 1500
N_FOLDS = 5
SEED = 42
TOP_K = 5
