"""Đường dẫn chuẩn của repo (tính từ vị trí file này nên chạy ở đâu cũng đúng) và cài logging."""

import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"
# Bản tải về từ Hugging Face, giữ nguyên không sửa để luôn so lại được.
RAW_DIR = DATA_DIR / "raw" / "brand-eye"
# Bản đã kiểm và làm sạch, mỗi cách chia split một thư mục (xem scripts/prepare_data.py).
PROCESSED_ROOT = DATA_DIR / "processed"
DEFAULT_SPLIT_MODE = "regroup"

CONFIGS_DIR = REPO_ROOT / "configs"
EXPERIMENTS_DIR = CONFIGS_DIR / "experiments"
RUNS_DIR = REPO_ROOT / "runs"
REPORTS_DIR = REPO_ROOT / "reports"
AUDIT_DIR = REPORTS_DIR / "data_audit"
RESULTS_CSV = REPORTS_DIR / "results.csv"

HF_REPO_ID = "haydarkadioglu/brand-eye-dataset"


def processed_dir(split_mode: str = DEFAULT_SPLIT_MODE) -> Path:
    """Thư mục dữ liệu đã xử lý của một cách chia split (`regroup`, `drop-leaks`, `original`)."""
    return PROCESSED_ROOT / split_mode


def dataset_yaml(split_mode: str = DEFAULT_SPLIT_MODE) -> Path:
    """File `dataset.yaml` cho ultralytics của một cách chia split."""
    return processed_dir(split_mode) / "dataset.yaml"


def setup_logging(level: int = 20) -> None:
    """Bật logging và ép stdout/stderr sang UTF-8 để tiếng Việt không vỡ trên console Windows.

    Args:
        level: Mức log (mặc định 20 = INFO).
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=level, format="%(levelname)s %(message)s")
    # httpx log từng request khi tải 2.800 file từ Hugging Face, làm ngập log.
    for noisy in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
