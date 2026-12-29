"""Test các phần thuần (không cần dữ liệu thật, không cần GPU) của brandeye.

Bảo vệ:
    - Đọc nhãn YOLO: box hợp lệ được giữ, box lỗi bị tách ra với mã lỗi đúng.
    - Chuỗi `parent` của cấu hình thí nghiệm: gộp đúng thứ tự, chặn vòng lặp.
    - Chống rò rỉ: ảnh trùng không bao giờ nằm ở hai split khác nhau sau khi chia lại.

Chạy:
    python -m pytest -q
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from brandeye.dataset import list_images, parse_label_lines, size_bucket
from brandeye.dedup import DuplicatePair, leaked_eval_images
from brandeye.experiments import ExperimentConfigError, load_experiment
from brandeye.splitting import BACKGROUND, group_duplicates, stratified_group_split


def test_thu_tu_anh_giong_nhau_tren_windows_va_linux(tmp_path):
    # Path của Windows so sánh không phân biệt hoa thường, Linux thì có: sort theo Path làm thứ
    # tự ảnh (và do đó số nhóm, kết quả chia split) khác nhau giữa máy và Kaggle.
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for name in ("b.jpg", "B_2.jpg", "a.jpg", "notes.txt"):
        (image_dir / name).touch()
    assert [p.name for p in list_images(tmp_path)] == ["B_2.jpg", "a.jpg", "b.jpg"]


def test_nhan_hop_le_duoc_giu():
    boxes, issues = parse_label_lines(["3 0.5 0.5 0.1 0.2", ""], num_classes=33)
    assert boxes == [(3, 0.5, 0.5, 0.1, 0.2)]
    assert issues == []


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("3 0.5 0.5 0.1", "bad_field_count"),
        ("x 0.5 0.5 0.1 0.2", "not_a_number"),
        ("33 0.5 0.5 0.1 0.2", "class_out_of_range"),
        ("3 0.5 0.5 0 0.2", "empty_box"),
        ("3 0.65 0.998 0.02 0.003", "degenerate_box"),
    ],
)
def test_nhan_loi_bi_tach_rieng(line, kind):
    boxes, issues = parse_label_lines([line], num_classes=33)
    assert boxes == []
    assert issues[0][1] == kind


def test_box_cham_mep_van_giu_nhung_co_ghi_chu():
    boxes, issues = parse_label_lines(["1 0.99 0.5 0.03 0.1"], num_classes=33)
    assert len(boxes) == 1
    assert issues == []
    boxes, issues = parse_label_lines(["1 1.01 0.5 0.03 0.1"], num_classes=33)
    assert len(boxes) == 1
    assert issues[0][1] == "coord_out_of_range"


def test_nhom_kich_thuoc_theo_coco():
    assert size_bucket((20 / 640) ** 2) == "small"
    assert size_bucket((50 / 640) ** 2) == "medium"
    assert size_bucket((200 / 640) ** 2) == "large"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def test_cau_hinh_con_ghi_de_cha(tmp_path):
    _write(tmp_path / "a.yaml", "model: m.pt\ntrain:\n  epochs: 10\n  fliplr: 0.5\n")
    _write(tmp_path / "b.yaml", "parent: a\nhypothesis: tat lat\ntrain:\n  fliplr: 0.0\n")
    _write(tmp_path / "c.yaml", "parent: b\nmodel: big.pt\ndata: original\n")

    exp = load_experiment(str(tmp_path / "c.yaml"))
    assert exp.model == "big.pt"
    assert exp.data == "original"
    assert exp.train_args == {"epochs": 10, "fliplr": 0.0}
    assert exp.changes == {"model": "big.pt", "data": "original"}

    exp_b = load_experiment(str(tmp_path / "b.yaml"))
    assert exp_b.changes == {"fliplr": 0.0}
    assert exp_b.data == "regroup"


def test_chuoi_parent_bi_vong_thi_bao_loi(tmp_path):
    _write(tmp_path / "a.yaml", "parent: b\nmodel: m.pt\n")
    _write(tmp_path / "b.yaml", "parent: a\n")
    with pytest.raises(ExperimentConfigError):
        load_experiment(str(tmp_path / "a.yaml"))


def test_cau_hinh_that_cua_repo_deu_doc_duoc():
    experiments = Path(__file__).resolve().parents[1] / "configs" / "experiments"
    for path in experiments.glob("*.yaml"):
        assert load_experiment(str(path)).model


def test_bo_anh_valid_test_trung_train():
    pairs = [
        DuplicatePair("train", "a.jpg", "valid", "a2.jpg", 0),
        DuplicatePair("valid", "b.jpg", "test", "b2.jpg", 4),
        DuplicatePair("train", "c.jpg", "train", "c2.jpg", 0),
    ]
    assert leaked_eval_images(pairs) == {("valid", "a2.jpg"), ("test", "b2.jpg")}


def test_nhom_trung_bac_cau():
    keys = [("train", "a"), ("valid", "b"), ("test", "c"), ("train", "d")]
    pairs = [
        DuplicatePair("train", "a", "valid", "b", 2),
        DuplicatePair("valid", "b", "test", "c", 8),
    ]
    groups = group_duplicates(keys, pairs)
    assert groups[("train", "a")] == groups[("valid", "b")] == groups[("test", "c")]
    assert groups[("train", "d")] != groups[("train", "a")]


def test_chia_lai_khong_tach_nhom_va_lop_nao_cung_co_mat():
    # 3 lớp x 20 ảnh; mỗi lớp có 2 nhóm trùng 3 ảnh, còn lại đứng riêng.
    rows = []
    group = 0
    for cls in ("audi", "bmw", "kia"):
        for i in range(20):
            if i in (0, 1, 2) or i in (3, 4, 5):
                g = group + (0 if i < 3 else 1)
            else:
                g = group + i
            rows.append({"image": f"{cls}{i}", "group": g, "primary_class": cls})
        group += 100
    rows.append({"image": "bg", "group": 999, "primary_class": BACKGROUND})
    images = pd.DataFrame(rows)

    assignment = stratified_group_split(images, seed=0)
    images["dst"] = images["group"].map(assignment)

    assert images.groupby("group")["dst"].nunique().max() == 1
    for cls in ("audi", "bmw", "kia"):
        splits = set(images.loc[images.primary_class == cls, "dst"])
        assert splits == {"train", "valid", "test"}
    assert images.loc[images.primary_class == BACKGROUND, "dst"].item() == "train"
    assert (images["dst"] == "train").mean() > 0.6


def test_ten_run_giong_nhau_giua_train_va_kaggle():
    from brandeye.experiments import parse_overrides, run_name_for

    overrides = parse_overrides(["epochs=5", "plots=true"])
    assert overrides == {"epochs": 5, "plots": True}
    assert run_name_for("e01_baseline") == "e01_baseline"
    assert run_name_for("e01_baseline", 1, overrides) == "e01_baseline_seed1_set-epochs5-plotsTrue"


def test_set_sai_dang_thi_bao_loi():
    from brandeye.experiments import parse_overrides

    with pytest.raises(ExperimentConfigError):
        parse_overrides(["epochs"])
