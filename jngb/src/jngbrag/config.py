"""Central paths and constants for the JNGB InvoiceBenchmark pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OCR_DIR = PROC / "ocr"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

DATASET_REPO = "jngb-labs/InvoiceBenchmark"
LAYOUTLM_MODEL = "microsoft/layoutlmv3-base"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

N_FOLDS = 5
SEED = 42
TOP_K = 5
