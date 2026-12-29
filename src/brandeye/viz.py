"""Vẽ box nhãn hoặc box dự đoán lên ảnh bằng matplotlib."""

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


def draw_yolo_boxes(
    ax: plt.Axes,
    image_path: Path,
    boxes: pd.DataFrame,
    color: str = "lime",
    title: str | None = None,
) -> None:
    """Vẽ ảnh và các box YOLO (chuẩn hoá) lên `ax`.

    Args:
        ax: Trục matplotlib để vẽ.
        image_path: File ảnh.
        boxes: Các dòng có cột `cx, cy, w, h, class_name` (toạ độ chuẩn hoá [0, 1]).
            Có thêm cột `conf` thì in kèm độ tin cậy.
        color: Màu khung.
        title: Tiêu đề; mặc định là tên file.
    """
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        width, height = img.size
        ax.imshow(img)

    add_yolo_boxes(ax, boxes, width, height, color)
    ax.set_title(title or image_path.name, fontsize=8)
    ax.axis("off")


def add_yolo_boxes(
    ax: plt.Axes,
    boxes: pd.DataFrame,
    width: int,
    height: int,
    color: str = "lime",
    linestyle: str = "-",
) -> None:
    """Vẽ thêm box YOLO lên một ảnh đã hiển thị (để chồng nhãn và dự đoán trên cùng ảnh).

    Args:
        ax: Trục đã `imshow` ảnh.
        boxes: Các dòng có cột `cx, cy, w, h, class_name`; có `conf` thì in kèm.
        width: Chiều rộng ảnh (pixel).
        height: Chiều cao ảnh (pixel).
        color: Màu khung và nền chữ.
        linestyle: Kiểu nét khung (`"--"` để phân biệt dự đoán với nhãn).
    """
    for row in boxes.itertuples():
        # Đổi tâm + kích thước chuẩn hoá sang góc trên-trái theo pixel.
        x1 = (row.cx - row.w / 2) * width
        y1 = (row.cy - row.h / 2) * height
        rect = patches.Rectangle(
            (x1, y1),
            row.w * width,
            row.h * height,
            fill=False,
            edgecolor=color,
            linewidth=2,
            linestyle=linestyle,
        )
        ax.add_patch(rect)
        text = row.class_name
        if "conf" in boxes.columns:
            text += f" {row.conf:.2f}"
        ax.text(x1, y1 - 4, text, color="black", fontsize=8, backgroundcolor=color)
