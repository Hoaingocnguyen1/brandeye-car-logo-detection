"""Kiểm, làm sạch và đóng gói dữ liệu: `data/raw/brand-eye` -> `data/processed/<chế_độ>`.

Các bước:
    1. Đọc tên lớp, sửa lỗi chính tả tên (pegout -> peugeot, ...); chỉ số lớp giữ nguyên.
    2. Quét nhãn: thiếu nhãn, nhãn mồ côi, sai số cột, class ngoài khoảng, toạ độ ngoài [0, 1],
       box suy biến (cạnh < 3 px). Box lỗi bị loại khi ghi nhãn ra bản processed.
    3. Tìm ảnh gần trùng (pHash toàn ảnh + vùng giữa) trong toàn bộ 1.404 ảnh.
    4. Quyết định split theo `--split-mode`:
         - `regroup` (mặc định): gom ảnh trùng thành nhóm, chia lại 70/15/15 theo nhóm và theo
           lớp. Không rò rỉ, mọi lớp có mặt ở valid/test.
         - `drop-leaks`: giữ split gốc, bỏ ảnh valid/test trùng ảnh train. Không rò rỉ, nhưng
           một số lớp mất hết ảnh đánh giá (mazda).
         - `original`: giữ nguyên split gốc (có rò rỉ) — chỉ để đo mức thổi phồng mAP.
    5. Chép ảnh + ghi lại nhãn sang `data/processed/<chế_độ>/<split>/`, ghi `dataset.yaml`
       với đường dẫn tuyệt đối (file `data.yaml` gốc dùng `../train/images`, dễ trỏ sai).
    6. Ghi báo cáo vào `reports/data_audit/`.

Chạy:
    python scripts/prepare_data.py                              # regroup
    python scripts/prepare_data.py --split-mode drop-leaks
    python scripts/prepare_data.py --split-mode original
"""

import argparse
import json
import logging
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import yaml

from brandeye.dataset import (
    SPLITS,
    label_path_for,
    list_images,
    load_class_names,
    scan_dataset,
    size_bucket,
)
from brandeye.dedup import compute_hashes, find_near_duplicates, leaked_eval_images
from brandeye.paths import AUDIT_DIR, RAW_DIR, processed_dir, setup_logging
from brandeye.splitting import BACKGROUND, group_duplicates, stratified_group_split

logger = logging.getLogger(__name__)

SPLIT_MODES = ("regroup", "drop-leaks", "original")


def plan_splits(
    images: pd.DataFrame, boxes: pd.DataFrame, pairs: list, mode: str, seed: int
) -> pd.DataFrame:
    """Quyết định mỗi ảnh gốc đi vào split nào (hoặc bị bỏ) theo `mode`.

    Returns:
        Bảng `images` thêm cột `group` và `dst_split` (`None` = bỏ ảnh).
    """
    keys = list(zip(images["split"], images["image"]))
    group_of = group_duplicates(keys, pairs)
    plan = images.assign(group=[group_of[k] for k in keys])

    if mode == "original":
        return plan.assign(dst_split=plan["split"])

    if mode == "drop-leaks":
        drop = leaked_eval_images(pairs)
        dst = [None if k in drop else k[0] for k in keys]
        return plan.assign(dst_split=dst)

    # regroup: lớp đại diện mỗi ảnh = lớp có nhiều box nhất trong ảnh; ảnh nền là BACKGROUND.
    main_class = (
        boxes
        .groupby(["split", "image"])["class_name"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    plan["primary_class"] = [main_class.get(k, BACKGROUND) for k in keys]
    assignment = stratified_group_split(plan, seed=seed)
    return plan.assign(dst_split=plan["group"].map(assignment))


def export(plan: pd.DataFrame, boxes: pd.DataFrame, raw: Path, out: Path) -> dict[str, int]:
    """Chép ảnh theo `plan` và GHI LẠI nhãn từ bảng `boxes` đã lọc.

    Nhãn được ghi lại (không chép file gốc) để box lỗi mà `scan_dataset` đã loại không lọt
    vào dữ liệu train. Ảnh không có box nào có file nhãn rỗng = ảnh nền.

    Returns:
        Số ảnh mỗi split đích.

    Raises:
        ValueError: Hai ảnh gốc khác split trùng tên file sau khi gộp vào cùng split đích.
    """
    for split in SPLITS:
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)

    kept = plan[plan["dst_split"].notna()]
    clash = kept.duplicated(subset=["dst_split", "image"])
    if clash.any():
        raise ValueError(f"Trùng tên ảnh trong cùng split đích: {kept[clash].image.tolist()[:5]}")

    by_image = boxes.groupby(["split", "image"])
    for row in kept.itertuples():
        src = raw / row.split / "images" / row.image
        shutil.copy2(src, out / row.dst_split / "images" / row.image)

        lines = []
        if (row.split, row.image) in by_image.groups:
            for b in by_image.get_group((row.split, row.image)).itertuples():
                lines.append(f"{b.class_id} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}")
        label_out = out / row.dst_split / "labels" / label_path_for(src).name
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return kept["dst_split"].value_counts().reindex(list(SPLITS), fill_value=0).to_dict()


def write_audit(
    images: pd.DataFrame,
    boxes: pd.DataFrame,
    issues: list,
    pairs: list,
    plan: pd.DataFrame,
    out_dir: Path,
) -> dict:
    """Ghi các bảng thống kê ra `out_dir` và trả về bản tóm tắt dạng dict."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Box mỗi lớp theo split GỐC: thấy ngay lớp nào thiếu ở valid/test.
    per_class = boxes.pivot_table(
        index="class_name", columns="split", values="image", aggfunc="count", fill_value=0
    ).reindex(columns=list(SPLITS), fill_value=0)
    per_class["total"] = per_class.sum(axis=1)
    per_class.sort_values("total", ascending=False).to_csv(out_dir / "boxes_per_class.csv")

    # Box mỗi lớp theo split SAU xử lý.
    dst = plan.set_index(["split", "image"])["dst_split"]
    boxes_after = boxes.assign(dst_split=[dst[k] for k in zip(boxes["split"], boxes["image"])])
    after = (
        boxes_after
        .dropna(subset=["dst_split"])
        .pivot_table(
            index="class_name", columns="dst_split", values="image", aggfunc="count", fill_value=0
        )
        .reindex(columns=list(SPLITS), fill_value=0)
    )
    after.to_csv(out_dir / "boxes_per_class_processed.csv")

    boxes = boxes.assign(size=boxes["area"].map(size_bucket))
    pd.crosstab(boxes["split"], boxes["size"]).reindex(list(SPLITS)).to_csv(
        out_dir / "box_size_per_split.csv"
    )
    images.to_csv(out_dir / "images.csv", index=False)
    boxes.to_csv(out_dir / "boxes.csv", index=False)
    plan.to_csv(out_dir / "split_plan.csv", index=False)
    pd.DataFrame([asdict(i) for i in issues]).to_csv(out_dir / "label_issues.csv", index=False)
    pd.DataFrame([asdict(p) for p in pairs]).to_csv(out_dir / "near_duplicates.csv", index=False)

    return {
        "images_per_split": images.groupby("split").size().reindex(list(SPLITS)).to_dict(),
        "boxes_per_split": boxes.groupby("split").size().reindex(list(SPLITS)).to_dict(),
        "boxes_per_image": images["n_boxes"].value_counts().sort_index().to_dict(),
        "issues_by_kind": pd.Series([i.kind for i in issues]).value_counts().to_dict(),
        "near_duplicate_pairs": len(pairs),
        "cross_split_pairs": sum(p.split_a != p.split_b for p in pairs),
        "duplicate_groups": int((plan.groupby("group").size() > 1).sum()),
        "box_size_counts": boxes["size"].value_counts().to_dict(),
        "dropped_images": int(plan["dst_split"].isna().sum()),
        "classes_missing_after": {
            split: after.index[after[split] == 0].tolist() for split in ("valid", "test")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--split-mode", choices=SPLIT_MODES, default="regroup")
    parser.add_argument("--seed", type=int, default=0, help="Hạt giống chia lại (regroup)")
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_DIR)
    args = parser.parse_args()
    setup_logging()
    out = processed_dir(args.split_mode)

    # 1. Tên lớp.
    class_names = load_class_names(args.raw / "data.yaml", fix_names=True)
    logger.info("%d lớp: %s", len(class_names), ", ".join(class_names))

    # 2. Quét nhãn.
    images, boxes, issues = scan_dataset(args.raw, class_names)
    kinds = pd.Series([i.kind for i in issues]).value_counts().to_dict()
    logger.info("Quét xong: %d ảnh, %d box; ghi chú nhãn: %s", len(images), len(boxes), kinds)

    # 3. Ảnh gần trùng trong toàn bộ dữ liệu.
    image_paths = [(s, p) for s in SPLITS for p in list_images(args.raw / s)]
    pairs = find_near_duplicates(compute_hashes(image_paths))
    logger.info(
        "%d cặp gần trùng, %d cặp nằm ở hai split khác nhau",
        len(pairs),
        sum(p.split_a != p.split_b for p in pairs),
    )

    # 4. Quyết định split.
    plan = plan_splits(images, boxes, pairs, args.split_mode, args.seed)

    # 5. Đóng gói. Xoá bản cũ trước để không sót ảnh của lần chạy trước.
    if out.exists():
        shutil.rmtree(out)
    counts = export(plan, boxes, args.raw, out)
    dataset_yaml = {
        "path": str(out.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": dict(enumerate(class_names)),
    }
    with open(out / "dataset.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, allow_unicode=True, sort_keys=False)

    # 6. Báo cáo (mỗi chế độ một thư mục con để so sánh được).
    audit_dir = args.audit_dir / args.split_mode
    summary = write_audit(images, boxes, issues, pairs, plan, audit_dir)
    summary["split_mode"] = args.split_mode
    summary["processed_images_per_split"] = counts
    with open(audit_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=int)

    logger.info(
        "Chế độ %s: ảnh mỗi split %s, bỏ %d ảnh",
        args.split_mode,
        counts,
        summary["dropped_images"],
    )
    logger.info("Lớp thiếu sau xử lý: %s", summary["classes_missing_after"])
    logger.info("dataset.yaml: %s", out / "dataset.yaml")


if __name__ == "__main__":
    main()
