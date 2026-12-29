"""Chia lại train/valid/test theo nhóm ảnh trùng, giữ tỉ lệ từng lớp.

Vì sao cần: split gốc của Roboflow để cùng một ảnh (bản crop khác / có watermark khác) ở cả
train lẫn valid/test. Bỏ ảnh rò rỉ khỏi valid/test thì sạch nhưng một số lớp mất hết ảnh đánh
giá (mazda còn 0 box ở cả valid lẫn test). Chia lại theo NHÓM giải quyết cả hai: mọi bản sao
của một ảnh nằm chung một split, và mỗi lớp có mặt ở cả ba split.
"""

import random
from collections import defaultdict

import pandas as pd

from brandeye.dedup import DuplicatePair

# Lớp "giả" cho ảnh nền (không có box) khi chia theo lớp.
BACKGROUND = "__background__"


def group_duplicates(keys: list[tuple[str, str]], pairs: list[DuplicatePair]) -> dict:
    """Gom ảnh thành nhóm: hai ảnh gần trùng thì cùng nhóm (bắc cầu, union-find).

    Args:
        keys: Mọi ảnh, dạng `(split, image)`.
        pairs: Các cặp gần trùng từ `find_near_duplicates`.

    Returns:
        Dict `(split, image) -> group_id` (số nguyên, ảnh đứng một mình là nhóm riêng).
    """
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]  # nén đường đi để lần sau tìm nhanh
            k = parent[k]
        return k

    for p in pairs:
        root_a = find((p.split_a, p.image_a))
        root_b = find((p.split_b, p.image_b))
        if root_a != root_b:
            parent[root_b] = root_a

    roots = {}
    return {k: roots.setdefault(find(k), len(roots)) for k in keys}


def stratified_group_split(
    images: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> dict[int, str]:
    """Gán mỗi nhóm vào train/valid/test sao cho mỗi lớp chia gần đúng theo `ratios`.

    Mỗi nhóm được đại diện bởi lớp xuất hiện nhiều nhất trong nhóm (ảnh nhiều logo khác hãng
    rất hiếm, nên xấp xỉ này đủ dùng). Với từng lớp: xáo các nhóm theo `seed`, rồi lần lượt
    đổ vào test, valid đến khi đủ chỉ tiêu, phần còn lại vào train. Lớp có >= 3 nhóm thì
    test và valid luôn có ít nhất 1 nhóm của lớp đó; lớp ít hơn thì để hết ở train.

    Args:
        images: Một dòng mỗi ảnh, có cột `group` và `primary_class` (`BACKGROUND` nếu 0 box).
        ratios: Tỉ lệ (train, valid, test) theo số ảnh.
        seed: Hạt giống xáo trộn, để chia lại cho ra đúng kết quả cũ.

    Returns:
        Dict `group_id -> "train" | "valid" | "test"`.
    """
    rng = random.Random(seed)

    # Lớp đại diện của nhóm = lớp xuất hiện nhiều nhất giữa các ảnh trong nhóm.
    group_class = images.groupby("group")["primary_class"].agg(lambda s: s.value_counts().index[0])
    group_size = images.groupby("group").size()

    by_class = defaultdict(list)
    for group, cls in group_class.items():
        by_class[cls].append(group)

    assignment = {}
    _, valid_ratio, test_ratio = ratios
    for cls in sorted(by_class):
        groups = sorted(by_class[cls])
        rng.shuffle(groups)
        total = sum(group_size[g] for g in groups)
        quota = {"test": test_ratio * total, "valid": valid_ratio * total}
        filled = {"test": 0, "valid": 0}
        for g in groups:
            # Đổ test trước, rồi valid: split nhận nhóm khi chưa có nhóm nào của lớp này hoặc
            # nhận thêm vẫn không vượt chỉ tiêu. Lớp dưới 3 nhóm thì để hết cho train.
            target = "train"
            if len(groups) >= 3:
                for split in ("test", "valid"):
                    if filled[split] == 0 or filled[split] + group_size[g] <= quota[split]:
                        target = split
                        break
            if target != "train":
                filled[target] += group_size[g]
            assignment[g] = target
    return assignment
