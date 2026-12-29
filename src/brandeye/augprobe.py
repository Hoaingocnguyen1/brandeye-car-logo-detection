"""Đo xem một cấu hình augmentation thực sự đưa cho model những box như thế nào.

Mục đích: chọn augmentation bằng số đo thay vì đoán, và chỉ tốn CPU (vài chục giây mỗi cấu
hình), trước khi tốn GPU để train. Lấy mẫu ảnh train ĐÃ augment qua đúng pipeline của
ultralytics rồi so phân bố kích thước box với tập valid: nếu valid có 15% logo lớn mà ảnh
train sau augment chỉ có 3%, model hiếm khi được học logo cận cảnh.

Hai đại lượng chính cho mỗi box sau augment:
    - `side_px`: cạnh tương đương sqrt(w*h) theo pixel ở ảnh 640.
    - `touches_border`: box chạm mép ảnh — thường là logo bị mosaic/crop cắt mất một phần
      nhưng vẫn mang nhãn cả hãng.
"""

import random

import numpy as np
import pandas as pd

BORDER_TOL = 0.002  # box cách mép < 0.2% ảnh (~1 px) coi như chạm mép


def sample_augmented_boxes(
    data_yaml: str, overrides: dict, n_images: int = 300, seed: int = 0
) -> tuple[pd.DataFrame, list[dict]]:
    """Lấy mẫu ảnh train qua pipeline augment của ultralytics, trả về box sau augment.

    Args:
        data_yaml: `dataset.yaml` của split đang dùng.
        overrides: Tham số augment ghi đè lên mặc định ultralytics (`{"scale": 0.7}`...).
        n_images: Số ảnh augment cần lấy mẫu.
        seed: Hạt giống để các cấu hình được so trên cùng chuỗi ảnh gốc.

    Returns:
        `(boxes, samples)`: `boxes` một dòng mỗi box (`side_px`, `touches_border`, `class_id`,
        `sample`), `samples` vài ảnh đầu dạng `{"img": HxWx3 uint8 RGB, "boxes": xywh chuẩn hoá,
        "cls": ...}` để vẽ minh hoạ.
    """
    # Import trong hàm: ultralytics + torch nặng, các phần khác của brandeye không cần.
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    random.seed(seed)
    np.random.seed(seed)
    cfg = get_cfg(overrides={"imgsz": 640, **overrides})
    data = check_det_dataset(data_yaml)
    dataset = build_yolo_dataset(cfg, data["train"], batch=16, data=data, mode="train")

    rows, samples = [], []
    order = np.random.permutation(len(dataset))[:n_images]
    for k, idx in enumerate(order):
        item = dataset[int(idx)]
        img = item["img"]  # tensor 3xHxW, RGB (bước Format của ultralytics đã đổi từ BGR)
        height, width = img.shape[1:]
        xywh = item["bboxes"].numpy().reshape(-1, 4)  # chuẩn hoá, tâm + kích thước
        cls = item["cls"].numpy().reshape(-1).astype(int)
        x1, y1 = xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2
        x2, y2 = xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2
        touches = (
            (x1 <= BORDER_TOL)
            | (y1 <= BORDER_TOL)
            | (x2 >= 1 - BORDER_TOL)
            | (y2 >= 1 - BORDER_TOL)
        )
        side = np.sqrt(xywh[:, 2] * width * xywh[:, 3] * height)
        for c, s, t in zip(cls, side, touches):
            rows.append({"sample": k, "class_id": c, "side_px": s, "touches_border": bool(t)})
        if k < 8:
            samples.append({
                "img": img.numpy().transpose(1, 2, 0).copy(),  # HxWx3 RGB
                "boxes": xywh,
                "cls": cls,
            })
    return pd.DataFrame(rows), samples


def size_profile(side_px: pd.Series) -> dict[str, float]:
    """Tỉ lệ box nhỏ / vừa / lớn theo ngưỡng COCO (32 px, 96 px) và trung vị cạnh."""
    side = np.asarray(side_px, dtype=float)
    return {
        "small": float((side < 32).mean()),
        "medium": float(((side >= 32) & (side < 96)).mean()),
        "large": float((side >= 96).mean()),
        "median_px": float(np.median(side)),
    }
