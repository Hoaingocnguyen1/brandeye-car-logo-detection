"""Phân tích lỗi của một model detection để chọn thí nghiệm tiếp theo.

mAP chỉ cho biết model tốt đến đâu, không cho biết hỏng ở đâu. Module này ghép từng box nhãn
(GT) với box dự đoán trong cùng ảnh rồi gán mỗi box một loại kết quả, để trả lời các câu hỏi
quyết định hướng đi:

    - Bỏ sót (`missed`) nhiều, nhất là box nhỏ        -> tăng `imgsz`, model lớn hơn.
    - Nhận đúng chỗ nhưng sai hãng (`wrong_class`)    -> lỗi phân loại: augment (fliplr), model.
    - Đúng hãng nhưng khung lệch (`poor_localization`, IoU thấp) -> độ phân giải, train lâu hơn.
    - Báo nhầm trên nền (`background`)                -> có thể là logo chưa gán nhãn (lỗi data).

Quy ước ghép (giống mAP50): dự đoán xếp theo độ tin cậy giảm dần, mỗi dự đoán lấy GT cùng lớp
chưa ghép có IoU cao nhất, IoU >= 0.5 thì là đúng (TP).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from brandeye.dataset import label_path_for, parse_label_lines, size_bucket

MATCH_IOU = 0.5
# IoU dưới mức này coi như không chạm box nào (dự đoán nằm trên nền).
TOUCH_IOU = 0.1

GT_OUTCOMES = ("correct", "wrong_class", "poor_localization", "missed")
PRED_OUTCOMES = ("tp", "wrong_class", "localization", "duplicate", "background")


@dataclass(frozen=True)
class ImageMatch:
    """Kết quả ghép của một ảnh.

    Attributes:
        gt_outcome: Loại kết quả của từng GT (một giá trị trong `GT_OUTCOMES`).
        gt_iou: IoU tốt nhất với một dự đoán CÙNG lớp (0 nếu không có).
        gt_conf: Độ tin cậy của dự đoán đã ghép đúng (NaN nếu GT không được ghép).
        gt_confused_with: Lớp của dự đoán sai hãng đè lên GT (-1 nếu không có).
        pred_outcome: Loại kết quả của từng dự đoán (một giá trị trong `PRED_OUTCOMES`).
    """

    gt_outcome: list[str]
    gt_iou: np.ndarray
    gt_conf: np.ndarray
    gt_confused_with: list[int]
    pred_outcome: list[str]


def yolo_to_xyxy(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Đổi box YOLO chuẩn hoá `(cx, cy, w, h)` sang pixel `(x1, y1, x2, y2)`."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    cx, cy = boxes[:, 0] * width, boxes[:, 1] * height
    w, h = boxes[:, 2] * width, boxes[:, 3] * height
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU giữa mọi cặp box `a[i]`, `b[j]` (định dạng xyxy). Trả về mảng `(len(a), len(b))`."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_image(
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    pred_conf: np.ndarray,
) -> ImageMatch:
    """Ghép GT với dự đoán của một ảnh và phân loại lỗi.

    Args:
        gt_boxes: GT dạng xyxy pixel, `(n, 4)`.
        gt_classes: Lớp của từng GT, `(n,)`.
        pred_boxes: Dự đoán dạng xyxy pixel, `(m, 4)`, đã lọc theo ngưỡng độ tin cậy.
        pred_classes: Lớp dự đoán, `(m,)`.
        pred_conf: Độ tin cậy, `(m,)`.

    Returns:
        `ImageMatch` với một nhãn kết quả cho mỗi GT và mỗi dự đoán.
    """
    gt_classes = np.asarray(gt_classes, dtype=int).reshape(-1)
    pred_classes = np.asarray(pred_classes, dtype=int).reshape(-1)
    pred_conf = np.asarray(pred_conf, dtype=float).reshape(-1)
    n_gt, n_pred = len(gt_classes), len(pred_classes)
    iou = iou_matrix(gt_boxes, pred_boxes)  # (n_gt, n_pred)
    same_class = gt_classes[:, None] == pred_classes[None, :]

    # 1. Ghép tham lam theo độ tin cậy giảm dần, chỉ với GT cùng lớp chưa ghép (như mAP50).
    gt_match = np.full(n_gt, -1)
    pred_outcome = [""] * n_pred
    for j in np.argsort(-pred_conf, kind="stable"):
        candidates = np.where(same_class[:, j] & (gt_match < 0), iou[:, j], -1.0)
        if n_gt and candidates.max() >= MATCH_IOU:
            i = int(candidates.argmax())
            gt_match[i] = j
            pred_outcome[j] = "tp"

    # 2. Dự đoán không ghép được: vì sao sai.
    for j in range(n_pred):
        if pred_outcome[j]:
            continue
        col = iou[:, j] if n_gt else np.zeros(0)
        if n_gt and (col[same_class[:, j]] >= MATCH_IOU).any():
            pred_outcome[j] = "duplicate"  # GT đó đã có dự đoán tin cậy hơn
        elif n_gt and (col[~same_class[:, j]] >= MATCH_IOU).any():
            pred_outcome[j] = "wrong_class"
        elif n_gt and col.max() >= TOUCH_IOU:
            pred_outcome[j] = "localization"
        else:
            pred_outcome[j] = "background"

    # 3. GT: được ghép đúng, hay bị đè bởi dự đoán sai hãng / khung lệch / bỏ sót hẳn.
    gt_outcome, gt_confused = [], []
    gt_iou = np.zeros(n_gt)
    gt_conf = np.full(n_gt, np.nan)
    for i in range(n_gt):
        row = iou[i] if n_pred else np.zeros(0)
        same = row[same_class[i]] if n_pred else np.zeros(0)
        gt_iou[i] = same.max() if same.size else 0.0
        confused = -1
        if gt_match[i] >= 0:
            outcome = "correct"
            gt_iou[i] = iou[i, gt_match[i]]
            gt_conf[i] = pred_conf[gt_match[i]]
        elif n_pred and (row[~same_class[i]] >= MATCH_IOU).any():
            outcome = "wrong_class"
            other = np.where(~same_class[i], row, -1.0)
            confused = int(pred_classes[int(other.argmax())])
        elif gt_iou[i] >= TOUCH_IOU:
            outcome = "poor_localization"
        else:
            outcome = "missed"
        gt_outcome.append(outcome)
        gt_confused.append(confused)

    return ImageMatch(gt_outcome, gt_iou, gt_conf, gt_confused, pred_outcome)


def outcome_table(
    df: pd.DataFrame, by: str, outcome_col: str, order: tuple[str, ...]
) -> pd.DataFrame:
    """Tỉ lệ từng loại kết quả theo nhóm `by` (mỗi dòng cộng lại = 1), kèm cột số lượng `n`."""
    table = pd.crosstab(df[by], df[outcome_col], normalize="index").reindex(
        columns=list(order), fill_value=0.0
    )
    table["n"] = df.groupby(by).size()
    return table


def analyze_split(
    model,
    image_paths: list,
    class_names: list[str],
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy model trên các ảnh rồi ghép với nhãn, trả về bảng kết quả từng GT và từng dự đoán.

    Dự đoán lấy ở conf 0.001 (như khi tính mAP) để biết thêm "trần recall": GT có được model
    tìm thấy ở BẤT KỲ độ tin cậy nào không. Phân loại lỗi thì chỉ dùng dự đoán có conf >= `conf`,
    tức những gì người dùng thực sự thấy khi chạy model.

    Args:
        model: Model ultralytics đã nạp (`YOLO(weights)`); truyền vào để test/notebook tự chọn.
        image_paths: Ảnh cần chạy; nhãn đọc từ `../labels/<tên>.txt` cạnh thư mục ảnh.
        class_names: Tên lớp theo chỉ số.
        imgsz: Kích thước ảnh lúc suy luận.
        conf: Ngưỡng độ tin cậy để phân loại lỗi.
        device: Thiết bị suy luận (`"cpu"`, `"0"`); None để ultralytics tự chọn.

    Returns:
        `(gt, preds)`: `gt` một dòng mỗi box nhãn (outcome, IoU, conf, kích thước, trần recall),
        `preds` một dòng mỗi dự đoán có conf >= `conf` (outcome, lớp, conf).
    """
    gt_rows, pred_rows = [], []
    results = model.predict(
        [str(p) for p in image_paths],
        imgsz=imgsz,
        conf=0.001,
        device=device,
        stream=True,
        verbose=False,
    )
    for path, result in zip(image_paths, results):
        height, width = result.orig_shape
        label_file = label_path_for(path)
        lines = label_file.read_text().splitlines() if label_file.exists() else []
        labels, _ = parse_label_lines(lines, num_classes=len(class_names))
        gt_cls = np.array([b[0] for b in labels], dtype=int)
        gt_yolo = np.array([b[1:] for b in labels], dtype=float).reshape(-1, 4)
        gt_xyxy = yolo_to_xyxy(gt_yolo, width, height)

        all_xyxy = result.boxes.xyxy.cpu().numpy()
        all_cls = result.boxes.cls.cpu().numpy().astype(int)
        all_conf = result.boxes.conf.cpu().numpy()
        keep = all_conf >= conf
        match = match_image(gt_xyxy, gt_cls, all_xyxy[keep], all_cls[keep], all_conf[keep])

        # Trần recall: dự đoán cùng lớp, IoU >= 0.5, ở bất kỳ conf nào >= 0.001.
        iou_all = iou_matrix(gt_xyxy, all_xyxy)
        for i, cls in enumerate(gt_cls):
            hits = (all_cls == cls) & (iou_all[i] >= MATCH_IOU) if len(all_cls) else []
            best_conf = float(all_conf[hits].max()) if np.any(hits) else 0.0
            area = gt_yolo[i, 2] * gt_yolo[i, 3]
            confused = match.gt_confused_with[i]
            gt_rows.append({
                "image": path.name,
                "class_name": class_names[cls],
                "w": gt_yolo[i, 2],
                "h": gt_yolo[i, 3],
                "cx": gt_yolo[i, 0],
                "cy": gt_yolo[i, 1],
                "side_px": float(np.sqrt(area * width * height)),
                "size": size_bucket(area, image_side=int(np.sqrt(width * height))),
                "outcome": match.gt_outcome[i],
                "iou": float(match.gt_iou[i]),
                "conf": float(match.gt_conf[i]),
                "confused_with": class_names[confused] if confused >= 0 else "",
                "best_conf_any": best_conf,
            })
        for j, (box, cls, score) in enumerate(zip(all_xyxy[keep], all_cls[keep], all_conf[keep])):
            pred_rows.append({
                "image": path.name,
                "class_name": class_names[cls],
                "conf": float(score),
                "outcome": match.pred_outcome[j],
                "cx": (box[0] + box[2]) / 2 / width,
                "cy": (box[1] + box[3]) / 2 / height,
                "w": (box[2] - box[0]) / width,
                "h": (box[3] - box[1]) / height,
            })
    return pd.DataFrame(gt_rows), pd.DataFrame(pred_rows)
