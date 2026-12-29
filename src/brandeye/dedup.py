"""Tìm ảnh trùng / gần trùng giữa các split bằng perceptual hash (pHash).

Bộ dữ liệu Roboflow hay có cùng một ảnh (hoặc ảnh chụp liên tiếp) nằm ở cả train lẫn
valid/test. Khi đó mAP trên valid/test bị thổi phồng vì mô hình đã "thấy" ảnh đó lúc train.
"""

from dataclasses import dataclass
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image

# Khoảng cách Hamming tối đa giữa hai pHash 64 bit để coi là "gần trùng".
# Chọn bằng cách xem tay các cặp khác split (notebook 01_eda, mục 7): bộ này có nhiều ảnh
# shutterstock bị crop lệch nhau và có/không dải watermark ở đáy, nên cùng một ảnh vẫn cách
# nhau tới 8-10 bit. Ở d <= 10 gần như mọi cặp là cùng một ảnh; ở d = 12-14 lẫn cả ảnh trùng và
# ảnh khác. Bỏ nhầm vài ảnh valid/test rẻ hơn để lọt ảnh trùng.
NEAR_DUP_MAX_DISTANCE = 10

# Vùng giữa ảnh dùng cho hash thứ hai: cắt 10% hai bên, 10% trên và 15% dưới để bỏ dải
# watermark "shutterstock.com - ..." ở đáy. Cùng một ảnh có/không dải này lệch nhau 12-14 bit
# ở hash toàn ảnh nhưng chỉ 8-10 bit ở hash vùng giữa (thêm 8 cặp trùng bắt được, xem tay).
CENTER_CROP = (0.10, 0.10, 0.90, 0.85)


@dataclass(frozen=True)
class DuplicatePair:
    """Một cặp ảnh có pHash gần nhau.

    Attributes:
        split_a, image_a: Ảnh thứ nhất.
        split_b, image_b: Ảnh thứ hai.
        distance: min(khoảng cách pHash toàn ảnh, khoảng cách pHash vùng giữa), 0..64.
    """

    split_a: str
    image_a: str
    split_b: str
    image_b: str
    distance: int


def compute_hashes(image_paths: list[tuple[str, Path]]) -> pd.DataFrame:
    """Tính pHash toàn ảnh và pHash vùng giữa (`CENTER_CROP`) cho từng ảnh.

    Args:
        image_paths: List `(split, đường_dẫn_ảnh)`.

    Returns:
        DataFrame `split, image, path, phash, phash_center` (kiểu `imagehash.ImageHash`).
    """
    rows = []
    for split, path in image_paths:
        with Image.open(path) as img:
            img = img.convert("RGB")
            width, height = img.size
            left, top, right, bottom = CENTER_CROP
            center = img.crop((
                int(left * width),
                int(top * height),
                int(right * width),
                int(bottom * height),
            ))
            rows.append({
                "split": split,
                "image": path.name,
                "path": str(path),
                "phash": imagehash.phash(img),
                "phash_center": imagehash.phash(center),
            })
    return pd.DataFrame(rows)


def find_near_duplicates(
    hashes: pd.DataFrame, max_distance: int = NEAR_DUP_MAX_DISTANCE
) -> list[DuplicatePair]:
    """So từng cặp ảnh, trả về các cặp có min(khoảng cách 2 loại hash) <= `max_distance`.

    So cặp đầy đủ O(n^2): với ~1.400 ảnh là ~1 triệu phép so bit, chạy vài giây nên không
    cần index (BK-tree, LSH).

    Args:
        hashes: Kết quả của `compute_hashes`.
        max_distance: Ngưỡng khoảng cách Hamming.

    Returns:
        Danh sách cặp, mỗi cặp xuất hiện một lần (a đứng trước b trong `hashes`).
    """
    records = hashes[["split", "image", "phash", "phash_center"]].to_records(index=False)
    pairs = []
    for i in range(len(records)):
        split_a, image_a, hash_a, center_a = records[i]
        for j in range(i + 1, len(records)):
            split_b, image_b, hash_b, center_b = records[j]
            distance = min(hash_a - hash_b, center_a - center_b)
            if distance <= max_distance:
                pairs.append(DuplicatePair(split_a, image_a, split_b, image_b, int(distance)))
    return pairs


def leaked_eval_images(pairs: list[DuplicatePair]) -> set[tuple[str, str]]:
    """Chọn ảnh valid/test cần bỏ vì có bản gần trùng trong một split "sớm hơn".

    Thứ tự ưu tiên giữ: train > valid > test. Ảnh valid trùng ảnh train thì bỏ ảnh valid;
    ảnh test trùng train hoặc valid thì bỏ ảnh test. Train giữ nguyên để không mất dữ liệu học.

    Returns:
        Tập `(split, image)` cần bỏ khỏi valid/test.
    """
    rank = {"train": 0, "valid": 1, "test": 2}
    to_drop = set()
    for pair in pairs:
        if pair.split_a == pair.split_b:
            continue
        a = (pair.split_a, pair.image_a)
        b = (pair.split_b, pair.image_b)
        later = a if rank[pair.split_a] > rank[pair.split_b] else b
        to_drop.add(later)
    return to_drop
