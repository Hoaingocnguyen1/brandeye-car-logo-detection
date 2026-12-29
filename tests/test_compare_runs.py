"""Bảo vệ cách `compare_runs.py` kết luận một thí nghiệm thắng hay thua thí nghiệm cha.

Sự cố: cha chạy 3 seed nhưng bảng chỉ so với seed 0 (điểm thấp nhất), nên một thay đổi nằm trong
nhiễu (e06a, +0.011) bị ghi "tốt hơn -> giữ". Đúng ra phải so với trung bình các seed của cha và
dùng ngưỡng 2σ ≈ 0.02.

Chạy: python -m pytest tests/test_compare_runs.py -q
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from compare_runs import build_table  # noqa: E402


def _results(rows: list[tuple[str, str | None, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "experiment": name,
                "parent": parent,
                "changes": "{}",
                "val_map50": 0.8,
                "val_map50_95": score,
                "epochs_run": 100,
                "train_minutes": 20.0,
                "hypothesis": "",
                "finished_at": f"2026-12-29T00:00:{i:02d}",
            }
            for i, (name, parent, score) in enumerate(rows)
        ]
    )


def _verdicts(results: pd.DataFrame) -> dict[str, tuple[float, str]]:
    table = build_table(results).set_index("experiment")
    return {k: (v["delta_map50_95"], v["verdict"]) for k, v in table.iterrows()}


def test_so_voi_trung_binh_cac_seed_cua_cha():
    results = _results(
        [
            ("e01", None, 0.490),
            ("e01_seed1", None, 0.506),
            ("e01_seed2", None, 0.509),
            ("e06a", "e01", 0.501),
        ]
    )
    delta, verdict = _verdicts(results)["e06a"]
    assert round(delta, 3) == -0.001
    assert verdict == "trong nhiễu"


def test_chenh_duoi_002_la_trong_nhieu_tren_002_moi_giu():
    results = _results(
        [("e01", None, 0.50), ("e03", "e01", 0.515), ("e05", "e01", 0.53), ("e06", "e01", 0.47)]
    )
    verdicts = _verdicts(results)
    assert verdicts["e03"][1] == "trong nhiễu"
    assert verdicts["e05"][1] == "tốt hơn -> giữ"
    assert verdicts["e06"][1] == "kém hơn -> bỏ"


def test_seed_cua_chinh_thi_nghiem_khong_bi_coi_la_cha():
    results = _results([("e01", None, 0.50), ("e01_seed1", None, 0.51)])
    verdicts = _verdicts(results)
    assert verdicts["e01_seed1"][1] == "gốc"
