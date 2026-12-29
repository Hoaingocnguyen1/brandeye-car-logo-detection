"""Cấu hình thí nghiệm theo kiểu "bậc thang": mỗi thí nghiệm = thí nghiệm cha + một thay đổi.

Mỗi file `configs/experiments/<tên>.yaml` có dạng:

    parent: e01_baseline          # (tuỳ chọn) kế thừa toàn bộ tham số của thí nghiệm cha
    hypothesis: "Tắt lật ngang vì logo là chữ, lật tạo ra logo không tồn tại"
    model: yolo11n.pt             # (tuỳ chọn nếu cha đã có)
    data: regroup                 # (tuỳ chọn) cách chia split: regroup | drop-leaks | original
    train:                        # tham số truyền thẳng vào `YOLO.train()`, ghi đè lên cha
      fliplr: 0.0

Nhờ chuỗi `parent`, bảng kết quả luôn biết mỗi thí nghiệm khác cha ở đúng tham số nào, nên
đọc được chênh lệch mAP là do thay đổi nào gây ra.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from brandeye.paths import DEFAULT_SPLIT_MODE, EXPERIMENTS_DIR


class ExperimentConfigError(ValueError):
    """Cấu hình thí nghiệm sai: thiếu file cha, vòng lặp `parent`, thiếu `model`."""


@dataclass(frozen=True)
class Experiment:
    """Cấu hình đã gộp hết chuỗi cha.

    Attributes:
        name: Tên thí nghiệm (= tên file không đuôi), cũng là tên thư mục trong `runs/`.
        parent: Tên thí nghiệm cha, `None` nếu là gốc.
        hypothesis: Giả thuyết đang kiểm, ghi vào bảng kết quả.
        model: Trọng số (`yolo11n.pt`) hoặc file kiến trúc (`yolo11n.yaml` = train từ đầu).
        data: Cách chia split dùng để train/đánh giá (thư mục trong `data/processed/`).
        train_args: Tham số cuối cùng truyền vào `YOLO.train()` (đã gộp từ gốc tới đây).
        changes: Tham số mà thí nghiệm này đổi so với cha (để in bảng so sánh).
    """

    name: str
    parent: str | None
    hypothesis: str
    model: str
    data: str = DEFAULT_SPLIT_MODE
    train_args: dict[str, Any] = field(default_factory=dict)
    changes: dict[str, Any] = field(default_factory=dict)


def _read_yaml(name: str, experiments_dir: Path) -> dict[str, Any]:
    path = experiments_dir / f"{name}.yaml"
    if not path.exists():
        raise ExperimentConfigError(f"Không thấy cấu hình thí nghiệm: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_experiment(name: str, experiments_dir: Path = EXPERIMENTS_DIR) -> Experiment:
    """Đọc thí nghiệm `name` và gộp tham số từ thí nghiệm gốc xuống.

    Args:
        name: Tên thí nghiệm, hoặc đường dẫn tới file `.yaml` của nó.
        experiments_dir: Thư mục chứa các file cấu hình.

    Returns:
        `Experiment` đã gộp.

    Raises:
        ExperimentConfigError: Thiếu file, chuỗi `parent` bị vòng, hoặc không có `model`.
    """
    if name.endswith(".yaml"):
        path = Path(name)
        experiments_dir = path.parent
        name = path.stem

    # 1. Đi ngược chuỗi parent tới gốc, chặn vòng lặp.
    chain = []
    current: str | None = name
    while current is not None:
        if current in (n for n, _ in chain):
            raise ExperimentConfigError(f"Chuỗi parent bị vòng tại {current}")
        cfg = _read_yaml(current, experiments_dir)
        chain.append((current, cfg))
        current = cfg.get("parent")

    # 2. Gộp từ gốc xuống: thí nghiệm con ghi đè cha.
    model = None
    data = DEFAULT_SPLIT_MODE
    train_args: dict[str, Any] = {}
    for _, cfg in reversed(chain):
        model = cfg.get("model", model)
        data = cfg.get("data", data)
        train_args.update(cfg.get("train") or {})

    if model is None:
        raise ExperimentConfigError(f"{name}: không có `model` trong cả chuỗi cha")

    own = chain[0][1]
    changes = dict(own.get("train") or {})
    if own.get("parent") is not None:
        for key in ("model", "data"):
            if key in own:
                changes[key] = own[key]

    return Experiment(
        name=name,
        parent=own.get("parent"),
        hypothesis=str(own.get("hypothesis", "")).strip(),
        model=model,
        data=data,
        train_args=train_args,
        changes=changes,
    )


def run_name_for(experiment: str, seed: int = 0, overrides: dict[str, Any] | None = None) -> str:
    """Tên thư mục trong `runs/` cho một lần chạy.

    Lần chạy có seed khác 0 hoặc có `--set` được đặt tên riêng để không đè lên kết quả chính
    thức. `train.py` và `kaggle_job.py` cùng dùng hàm này nên luôn ra cùng một tên.

    Args:
        experiment: Tên thí nghiệm.
        seed: Seed huấn luyện.
        overrides: Tham số ghi đè đã ép kiểu (`{"epochs": 5}`), giữ thứ tự nhập.
    """
    name = experiment
    if seed != 0:
        name += f"_seed{seed}"
    if overrides:
        name += "_set-" + "-".join(f"{k}{v}" for k, v in overrides.items())
    return name


def parse_overrides(items: list[str]) -> dict[str, Any]:
    """Đổi `["epochs=5", "fliplr=0.0"]` thành dict, ép kiểu bằng YAML (5 -> int, 0.0 -> float).

    Raises:
        ExperimentConfigError: Một phần tử không có dạng `key=value`.
    """
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ExperimentConfigError(f"--set cần dạng key=value, nhận được: {item!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides
