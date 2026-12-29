"""Test phần ghép GT - dự đoán dùng để phân tích lỗi (`brandeye.analysis`).

Bảo vệ: mỗi loại lỗi được gán đúng, vì kết luận "nên chạy thí nghiệm nào tiếp" dựa trên tỉ lệ
các loại lỗi này.

Chạy:
    python -m pytest -q tests/test_analysis.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from brandeye.analysis import iou_matrix, match_image, yolo_to_xyxy

BOX = [100, 100, 200, 200]


def test_iou_box_trung_nhau_bang_1_va_tach_roi_bang_0():
    iou = iou_matrix([BOX], [BOX, [300, 300, 400, 400], [150, 100, 250, 200]])
    assert np.allclose(iou, [[1.0, 0.0, 1 / 3]])


def test_doi_toa_do_yolo_sang_pixel():
    assert np.allclose(yolo_to_xyxy([[0.5, 0.5, 0.25, 0.5]], 640, 640), [[240, 160, 400, 480]])


def test_du_doan_dung_lop_dung_cho_la_correct():
    m = match_image([BOX], [3], [BOX], [3], [0.9])
    assert m.gt_outcome == ["correct"]
    assert m.pred_outcome == ["tp"]
    assert m.gt_conf[0] == 0.9


def test_dung_cho_sai_hang_la_wrong_class_va_ghi_hang_bi_nham():
    m = match_image([BOX], [3], [BOX], [7], [0.9])
    assert m.gt_outcome == ["wrong_class"]
    assert m.gt_confused_with == [7]
    assert m.pred_outcome == ["wrong_class"]


def test_dung_hang_nhung_khung_lech_la_poor_localization():
    m = match_image([BOX], [3], [[150, 150, 260, 260]], [3], [0.9])
    assert m.gt_outcome == ["poor_localization"]
    assert m.pred_outcome == ["localization"]
    assert 0.1 < m.gt_iou[0] < 0.5


def test_khong_co_du_doan_la_missed_va_du_doan_tren_nen_la_background():
    m = match_image([BOX], [3], [[400, 400, 500, 500]], [3], [0.9])
    assert m.gt_outcome == ["missed"]
    assert m.pred_outcome == ["background"]


def test_hai_du_doan_cung_mot_gt_thi_cai_kem_tin_cay_la_duplicate():
    m = match_image([BOX], [3], [BOX, [102, 102, 200, 200]], [3, 3], [0.5, 0.9])
    assert m.pred_outcome == ["duplicate", "tp"]
    assert m.gt_conf[0] == 0.9


def test_anh_khong_co_gt_hoac_khong_co_du_doan():
    empty = np.zeros((0, 4))
    m = match_image(empty, [], [BOX], [3], [0.9])
    assert m.pred_outcome == ["background"]
    m = match_image([BOX], [3], empty, [], [])
    assert m.gt_outcome == ["missed"]
