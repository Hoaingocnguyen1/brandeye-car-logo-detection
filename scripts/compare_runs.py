"""In bảng so sánh các thí nghiệm, kèm chênh lệch mAP so với thí nghiệm cha.

Đọc `reports/results.csv` (do train.py ghi), lấy lần chạy mới nhất của mỗi thí nghiệm, tính
`delta` = mAP50-95(valid) của nó trừ **trung bình các seed** của cha, rồi ghi `reports/results.md`.

Chạy:
    python scripts/compare_runs.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from brandeye.paths import REPORTS_DIR, RESULTS_CSV, setup_logging

# Với ~200 ảnh valid, mAP50-95 lệch chuẩn ~0,01 giữa các seed (e01: 3 seed, σ = 0,010). Một thí
# nghiệm 1 seed phải chênh hơn ~2σ = 0,02 so với trung bình của cha mới coi là thật.
NOISE_LEVEL = 0.02
SEED_SUFFIX = r"_seed\d+$"


def build_table(results: pd.DataFrame) -> pd.DataFrame:
    """Bảng một dòng mỗi thí nghiệm, có cột `delta_map50_95` và `verdict` so với cha."""
    latest = results.sort_values("finished_at").groupby("experiment").tail(1)
    # Điểm của cha = trung bình mọi seed của nó (e01_baseline, e01_baseline_seed1, ...), không
    # phải chỉ seed 0: seed 0 có thể rơi vào đầu thấp của khoảng nhiễu.
    base = latest["experiment"].str.replace(SEED_SUFFIX, "", regex=True)
    score = latest.groupby(base)["val_map50_95"].mean()

    def delta(row: pd.Series) -> float | None:
        parent = row["parent"]
        if pd.isna(parent) or parent not in score:
            return None
        return round(row["val_map50_95"] - score[parent], 4)

    table = latest.assign(delta_map50_95=latest.apply(delta, axis=1))

    def verdict(value: float | None) -> str:
        if value is None or pd.isna(value):
            return "gốc"
        if value > NOISE_LEVEL:
            return "tốt hơn -> giữ"
        if value < -NOISE_LEVEL:
            return "kém hơn -> bỏ"
        return "trong nhiễu"

    table["verdict"] = table["delta_map50_95"].map(verdict)
    columns = [
        "experiment",
        "parent",
        "changes",
        "val_map50",
        "val_map50_95",
        "delta_map50_95",
        "verdict",
        "epochs_run",
        "train_minutes",
        "hypothesis",
    ]
    table = table[columns].copy()
    table["parent"] = table["parent"].astype(object).where(table["parent"].notna(), "-")
    return table.sort_values("experiment")


def seed_noise_table(results: pd.DataFrame) -> pd.DataFrame:
    """Gom các lần chạy cùng thí nghiệm khác seed: số lần, trung bình, độ lệch chuẩn mAP50-95.

    Độ lệch chuẩn giữa các seed là "mức nhiễu": chênh lệch giữa hai thí nghiệm nhỏ hơn khoảng
    2 lần độ lệch chuẩn thì chưa đủ để kết luận.
    """
    latest = results.sort_values("finished_at").groupby("experiment").tail(1)
    base = latest["experiment"].str.replace(SEED_SUFFIX, "", regex=True)
    grouped = latest.groupby(base)["val_map50_95"].agg(["count", "mean", "std", "min", "max"])
    return grouped[grouped["count"] > 1].round(4).rename_axis("experiment")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=RESULTS_CSV)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR / "results.md")
    args = parser.parse_args()
    setup_logging()

    if not args.csv.exists():
        raise SystemExit(f"Chưa có {args.csv}. Chạy scripts/train.py trước.")

    results = pd.read_csv(args.csv)
    markdown = build_table(results).to_markdown(index=False)
    noise = seed_noise_table(results)
    if not noise.empty:
        markdown += "\n\n**Mức nhiễu giữa các seed (mAP50-95 valid):**\n\n" + noise.to_markdown()
    args.out.write_text(markdown + "\n", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
