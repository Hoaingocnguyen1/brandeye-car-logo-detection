"""Tải brand-eye-dataset từ Hugging Face về `data/raw/brand-eye/` (bản gốc, không sửa).

Chạy:
    python scripts/download_data.py
    python scripts/download_data.py --revision <commit_sha>   # chốt phiên bản dữ liệu

Tải lại khi đã có file thì `huggingface_hub` chỉ tải phần thiếu/đổi.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huggingface_hub import snapshot_download

from brandeye.paths import HF_REPO_ID, RAW_DIR, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    parser.add_argument(
        "--revision", default="main", help="Nhánh hoặc commit SHA trên HF (mặc định main)"
    )
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    args = parser.parse_args()

    setup_logging()
    args.out.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.out,
    )

    # In số ảnh mỗi split để so ngay với dataset card (1059 / 214 / 131).
    for split in ("train", "valid", "test"):
        n_images = len(list((Path(path) / split / "images").glob("*")))
        n_labels = len(list((Path(path) / split / "labels").glob("*.txt")))
        logger.info("%-5s: %4d ảnh, %4d file nhãn", split, n_images, n_labels)
    logger.info("Đã tải về %s", path)


if __name__ == "__main__":
    main()
