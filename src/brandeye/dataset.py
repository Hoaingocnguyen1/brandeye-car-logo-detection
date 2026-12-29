"""Đọc và kiểm nhãn YOLO của brand-eye-dataset.

Định dạng nhãn (YOLOv8, mỗi ảnh một file `.txt` cùng tên):
    `class_id cx cy w h` — toạ độ tâm và kích thước box, chuẩn hoá về [0, 1] theo ảnh.

Bộ dữ liệu xuất từ Roboflow: ảnh đã bị kéo giãn (stretch) về 640x640, nên tỉ lệ khung
của logo trong ảnh có thể đã bị méo so với ảnh gốc.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Cạnh ngắn tối thiểu của box (chuẩn hoá). 0.005 * 640 = 3,2 px: nhỏ hơn thì không thể là
# logo nhìn thấy được, thường là box vẽ nhầm (ví dụ box cao 2 px ở mép dưới ảnh trong train).
MIN_BOX_SIDE = 0.005

# Tên lớp trong data.yaml gốc có lỗi chính tả. Chỉ sửa TÊN hiển thị, giữ nguyên chỉ số lớp
# để file nhãn không phải sửa.
CLASS_NAME_FIXES = {
    "pegout": "peugeot",
    "wolksvogen": "volkswagen",
    "cherry": "chery",
}


@dataclass(frozen=True)
class LabelIssue:
    """Một lỗi tìm thấy khi kiểm nhãn.

    Attributes:
        split: Tên split (`train` / `valid` / `test`).
        file: Đường dẫn file ảnh hoặc nhãn có lỗi.
        line_no: Số dòng trong file nhãn (bắt đầu từ 1); 0 nếu lỗi ở mức file.
        kind: Mã lỗi máy đọc được, ví dụ `missing_label`, `coord_out_of_range`.
        detail: Mô tả cho người đọc.
    """

    split: str
    file: str
    line_no: int
    kind: str
    detail: str


def load_class_names(data_yaml: Path, fix_names: bool = True) -> list[str]:
    """Đọc danh sách tên lớp theo thứ tự chỉ số từ `data.yaml`.

    Args:
        data_yaml: File `data.yaml` (có khoá `names`, dạng list hoặc dict {id: tên}).
        fix_names: Áp `CLASS_NAME_FIXES` để sửa lỗi chính tả tên lớp.

    Returns:
        Danh sách tên, phần tử thứ i là tên lớp i.
    """
    with open(data_yaml, encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    names = meta["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    if fix_names:
        names = [CLASS_NAME_FIXES.get(n, n) for n in names]
    return list(names)


def list_images(split_dir: Path) -> list[Path]:
    """Liệt kê ảnh trong `<split>/images`, sắp theo tên để kết quả lặp lại được.

    Sắp theo chuỗi tên (phân biệt hoa thường), KHÔNG theo `Path`: `Path` trên Windows so sánh
    không phân biệt hoa thường còn Linux thì có, nên thứ tự ảnh — và từ đó số nhóm trùng, kết
    quả chia split `regroup` — sẽ khác giữa máy Windows và Kaggle.
    """
    image_dir = split_dir / "images"
    images = (p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return sorted(images, key=lambda p: p.name)


def label_path_for(image_path: Path) -> Path:
    """Trả về file nhãn tương ứng ảnh: `<split>/images/x.jpg` -> `<split>/labels/x.txt`."""
    return image_path.parent.parent / "labels" / (image_path.stem + ".txt")


def parse_label_lines(
    lines: Iterable[str], num_classes: int
) -> tuple[list[tuple[int, float, float, float, float]], list[tuple[int, str, str]]]:
    """Phân tích các dòng nhãn YOLO, tách box hợp lệ và lỗi.

    Dòng có 5 số nhưng toạ độ lệch ra ngoài [0, 1] một chút (box chạm mép) vẫn tính là lỗi
    để người dùng quyết định; ultralytics tự cắt (clip) những box này khi train.

    Args:
        lines: Các dòng của một file nhãn.
        num_classes: Số lớp, để kiểm `class_id` nằm trong [0, num_classes).

    Returns:
        `(boxes, issues)`: `boxes` là list `(class_id, cx, cy, w, h)` hợp lệ; `issues` là list
        `(line_no, kind, detail)`.
    """
    boxes = []
    issues = []
    for line_no, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue

        parts = line.split()
        # Nhãn segmentation (polygon) có nhiều hơn 5 cột; bộ này là detection nên coi là lỗi.
        if len(parts) != 5:
            issues.append((line_no, "bad_field_count", f"{len(parts)} cột: {line!r}"))
            continue

        try:
            class_id = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            issues.append((line_no, "not_a_number", line))
            continue

        if not 0 <= class_id < num_classes:
            issues.append((line_no, "class_out_of_range", f"class_id={class_id}"))
            continue
        if w <= 0 or h <= 0:
            issues.append((line_no, "empty_box", f"w={w}, h={h}"))
            continue
        if min(w, h) < MIN_BOX_SIDE:
            issues.append((line_no, "degenerate_box", f"w={w}, h={h}"))
            continue
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            issues.append((line_no, "coord_out_of_range", f"{cx} {cy} {w} {h}"))

        boxes.append((class_id, cx, cy, w, h))
    return boxes, issues


def scan_dataset(root: Path, class_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Quét cả 3 split: bảng ảnh, bảng box và danh sách lỗi nhãn.

    Args:
        root: Thư mục chứa `train/`, `valid/`, `test/`, mỗi split có `images/` và `labels/`.
        class_names: Tên lớp theo chỉ số (từ `load_class_names`).

    Returns:
        `(images, boxes, issues)`:
            - `images`: một dòng mỗi ảnh — `split, image, n_boxes, has_label`.
            - `boxes`: một dòng mỗi box — `split, image, class_id, class_name, cx, cy, w, h,
              area` (`area` = w*h, tỉ lệ diện tích box trên ảnh).
            - `issues`: list `LabelIssue`.
    """
    image_rows = []
    box_rows = []
    issues: list[LabelIssue] = []

    for split in SPLITS:
        split_dir = root / split
        images = list_images(split_dir)
        image_stems = {p.stem for p in images}

        # 1. Mỗi ảnh: đọc file nhãn (nếu có) và kiểm từng dòng.
        for image_path in images:
            label_path = label_path_for(image_path)
            has_label = label_path.exists()
            boxes = []
            if not has_label:
                issues.append(LabelIssue(split, str(image_path), 0, "missing_label", ""))
            else:
                lines = label_path.read_text(encoding="utf-8").splitlines()
                boxes, line_issues = parse_label_lines(lines, len(class_names))
                issues.extend(
                    LabelIssue(split, str(label_path), n, kind, detail)
                    for n, kind, detail in line_issues
                )
                # File nhãn rỗng = ảnh nền (background), KHÔNG phải lỗi: ultralytics dùng nó làm
                # mẫu âm để giảm báo nhầm. Vẫn ghi lại để xem tay có logo nào bị quên gán nhãn.
                if not boxes and not line_issues:
                    issues.append(LabelIssue(split, str(label_path), 0, "background", ""))

            image_rows.append({
                "split": split,
                "image": image_path.name,
                "n_boxes": len(boxes),
                "has_label": has_label,
            })
            for class_id, cx, cy, w, h in boxes:
                box_rows.append({
                    "split": split,
                    "image": image_path.name,
                    "class_id": class_id,
                    "class_name": class_names[class_id],
                    "cx": cx,
                    "cy": cy,
                    "w": w,
                    "h": h,
                    "area": w * h,
                })

        # 2. File nhãn mồ côi (không có ảnh) — thường do xoá ảnh mà quên xoá nhãn.
        for label_path in sorted((split_dir / "labels").glob("*.txt"), key=lambda p: p.name):
            if label_path.stem not in image_stems:
                issues.append(LabelIssue(split, str(label_path), 0, "orphan_label", ""))

    return pd.DataFrame(image_rows), pd.DataFrame(box_rows), issues


def size_bucket(area: float, image_side: int = 640) -> str:
    """Xếp box vào nhóm small/medium/large theo chuẩn COCO (tính bằng pixel trên ảnh 640).

    COCO: small < 32^2 px, medium < 96^2 px, large còn lại. mAP của nhóm small thường thấp
    nhất và là chỗ tăng `imgsz` có tác dụng.
    """
    area_px = area * image_side * image_side
    if area_px < 32**2:
        return "small"
    if area_px < 96**2:
        return "medium"
    return "large"
