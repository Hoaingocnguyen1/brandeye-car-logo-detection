"""Chạy tay trên web Kaggle khi job chạy nền (kaggle_job.py push) bị kẹt hàng đợi GPU.

Hai bước:
    1. `notebook`: tạo một notebook .ipynb tự chứa (code repo nhúng sẵn). Bạn tải nó lên
       kaggle.com (Create -> Import Notebook), bật GPU T4 x2 + Internet, bấm Run All. Notebook
       train mọi cặp (thí nghiệm, seed) — 2 job song song trên 2 GPU, job sau chạy khi có GPU
       rảnh — đánh giá trên valid, rồi nén kết quả thành `/kaggle/working/brandeye_outputs.zip`.
    2. `import`: tải file zip đó về máy, rồi nhập vào `runs/` và `reports/results.csv`.

Chạy:
    python scripts/kaggle_manual.py notebook e01_baseline --seeds 0 1 2
    python scripts/kaggle_manual.py notebook e06a_close_mosaic30 e06b_geometric --name aug_r1
    python scripts/kaggle_manual.py import C:/Users/<bạn>/Downloads/brandeye_outputs.zip
    python scripts/kaggle_manual.py import --hub <user>/brandeye-runs --name aug_round1

Phiên Kaggle bị tắt giữa chừng: nếu notebook có secret HF_TOKEN (quyền WRITE), checkpoint đã được
đẩy lên repo riêng tư `<user>/brandeye-runs` mỗi vài epoch. Mở lại notebook và Run All: job xong
rồi được bỏ qua, job dở train tiếp (`train.py --resume`). Xem `src/brandeye/hub_sync.py`.
"""

import argparse
import logging
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nbformat as nbf
import pandas as pd
from kaggle_job import (
    BUILD_DIR,
    OUTPUT_ZIP,
    load_dotenv,
    merge_results,
    package_code,
    warn_if_split_differs,
)

from brandeye.experiments import load_experiment
from brandeye.paths import REPO_ROOT, RESULTS_CSV, RUNS_DIR, setup_logging

logger = logging.getLogger(__name__)

SETUP_CELL = """\
# 1. Cấu hình + giải nén code repo (đã nhúng sẵn) + cài thư viện
# Mỗi job = (thí nghiệm, seed). Mỗi GPU chạy một job; hết job thì GPU rảnh nhận job kế.
JOBS = {jobs!r}
NOTEBOOK_NAME = {notebook_name!r}
SYNC_EVERY = {sync_every!r}  # đẩy checkpoint lên HF Hub mỗi N epoch (Hub ~128 commit/giờ)
CACHE = {cache!r}  # "disk": giải mã ảnh một lần, lưu .npy; nhanh hơn, kết quả không đổi
HUB_REPO_NAME = "brandeye-runs"
SPLIT_MODE = {split_mode!r}
ULTRALYTICS_VERSION = {ultralytics_version!r}
PAYLOAD = "{payload}"

import base64, io, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

REPO = Path("/tmp/brandeye")
WORK = Path("/kaggle/working")
shutil.rmtree(REPO, ignore_errors=True)
REPO.mkdir(parents=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
os.chdir(REPO)
sys.path.insert(0, str(REPO / "src"))

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                f"ultralytics=={{ULTRALYTICS_VERSION}}", "huggingface_hub", "imagehash",
                "tabulate"], check=True)
print(subprocess.run("nvidia-smi --query-gpu=index,name,memory.total --format=csv",
                     shell=True, capture_output=True, text=True).stdout)

# Nạp HF_TOKEN từ Kaggle Secrets (Add-ons -> Secrets, label HF_TOKEN, tick bật cho notebook)
# để tải dữ liệu nhanh hơn. Không có secret vẫn chạy được: dataset công khai, tải ẩn danh.
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("Đã nạp HF_TOKEN từ Kaggle Secrets")
except Exception:  # không chạy trên Kaggle, chưa thêm secret, hoặc chưa tick bật
    print("Không có secret HF_TOKEN -> tải ẩn danh (vẫn chạy được, chỉ chậm hơn)")

# Repo model RIÊNG TƯ trên HF Hub giữ checkpoint ngoài phiên: phiên bị tắt thì Run All lại,
# job nào đã xong được bỏ qua, job dở được train tiếp từ checkpoint gần nhất.
HUB_REPO = None
if os.environ.get("HF_TOKEN"):
    from huggingface_hub import HfApi
    from brandeye.hub_sync import HubSync
    try:
        HUB_REPO = f"{{HfApi().whoami()['name']}}/{{HUB_REPO_NAME}}"
        HubSync(HUB_REPO).ensure_repo()
        print(f"Checkpoint đẩy lên https://huggingface.co/{{HUB_REPO}} (riêng tư) mỗi "
              f"{{SYNC_EVERY}} epoch")
    except Exception as e:  # token chỉ có quyền đọc, hoặc lỗi mạng
        print(f"Không dùng được HF Hub để giữ checkpoint ({{e}}). Token cần quyền WRITE.")
        HUB_REPO = None
if HUB_REPO is None:
    print("CẢNH BÁO: không giữ checkpoint ngoài phiên -> phiên tắt giữa chừng là mất kết quả.")
"""

DATA_CELL = """\
# 2. Tải dữ liệu từ Hugging Face và chia split giống hệt trên máy (~1-2 phút)
subprocess.run([sys.executable, "scripts/download_data.py"], check=True)
subprocess.run([sys.executable, "scripts/prepare_data.py", "--split-mode", SPLIT_MODE],
               check=True)
"""

TRAIN_CELL = """\
# 3. Train các job: mỗi GPU chạy một job cùng lúc (T4 x2 -> 2 job song song)
import csv
import re
import torch
from brandeye.experiments import run_name_for
from brandeye.hub_sync import HubSync, run_state

n_gpu = max(torch.cuda.device_count(), 1)
log_dir = REPO / "logs"
log_dir.mkdir(exist_ok=True)
pending = list(JOBS)
running = {{}}   # gpu -> (run, process, log_path)
exit_codes = {{}}   # run -> mã thoát

def epoch_status(run, log_path):
    # Epoch đang chạy: lấy từ thanh tiến độ trong log ("12/100  2.31G ...").
    hits = re.findall(r"(\\d+)/(\\d+)\\s+[\\d.]+G", log_path.read_text(errors="ignore"))
    status = f"epoch {{hits[-1][0]}}/{{hits[-1][1]}}" if hits else "đang khởi động"

    # Số liệu epoch vừa xong: ultralytics ghi một dòng vào results.csv sau mỗi epoch
    # (loss train, loss val, P/R/mAP trên valid).
    csv_path = REPO / "runs" / run / "results.csv"
    if not csv_path.exists():
        return status
    try:
        rows = [{{k.strip(): float(v) for k, v in row.items()}}
                for row in csv.DictReader(csv_path.open(encoding="utf-8"))]
        last = rows[-1]
        best = max(rows, key=lambda r: r["metrics/mAP50-95(B)"])
        return (
            f"{{status}} | best mAP50-95 {{best['metrics/mAP50-95(B)']:.3f}} "
            f"@ep {{best['epoch']:.0f}}\\n"
            f"      ep {{last['epoch']:.0f}} train box {{last['train/box_loss']:.3f}} "
            f"cls {{last['train/cls_loss']:.3f}} dfl {{last['train/dfl_loss']:.3f}} | "
            f"val box {{last['val/box_loss']:.3f}} cls {{last['val/cls_loss']:.3f}} | "
            f"P {{last['metrics/precision(B)']:.3f}} R {{last['metrics/recall(B)']:.3f}} "
            f"mAP50 {{last['metrics/mAP50(B)']:.3f}} "
            f"mAP50-95 {{last['metrics/mAP50-95(B)']:.3f}}"
        )
    except (IndexError, KeyError, TypeError, ValueError):  # file rỗng hoặc đang ghi dở dòng
        return status

def start_next_job(gpu):
    # Lấy job kế tiếp còn phải train; job đã xong ở phiên trước (có trên Hub) thì bỏ qua.
    while pending:
        experiment, seed = pending.pop(0)
        run = run_name_for(experiment, seed)
        if HUB_REPO and HubSync(HUB_REPO).pull_run(run, REPO / "runs"):
            print(f"{{run}}: tải trạng thái từ Hub")
        state = run_state(REPO / "runs" / run)
        if state == "done":
            exit_codes[run] = 0
            print(f"{{run}}: đã xong ở phiên trước, bỏ qua train")
            continue
        log_path = log_dir / f"{{run}}.log"
        cmd = [sys.executable, "scripts/train.py", experiment, "--device", str(gpu),
               "--seed", str(seed)]
        if state == "resume":
            cmd.append("--resume")
        if HUB_REPO:
            cmd += ["--hub-repo", HUB_REPO, "--sync-every", str(SYNC_EVERY)]
        if CACHE:
            cmd += ["--cache", CACHE]
        proc = subprocess.Popen(cmd, stdout=open(log_path, "a"), stderr=subprocess.STDOUT)
        running[gpu] = (run, proc, log_path)
        how = "train tiếp từ checkpoint" if state == "resume" else "từ đầu"
        print(f"Bắt đầu {{run}} trên GPU {{gpu}}, {{how}} (còn {{len(pending)}} job chờ)")
        return


while pending or running:
    for gpu in range(n_gpu):
        if gpu not in running:
            start_next_job(gpu)
    if not running:
        break
    time.sleep(60)
    for gpu, (run, proc, log_path) in list(running.items()):
        if proc.poll() is not None:
            exit_codes[run] = proc.returncode
            print(f"{{run}} xong, mã thoát {{proc.returncode}}")
            print(f"  {{run}}: {{epoch_status(run, log_path)}}")
            del running[gpu]
    print(time.strftime("%H:%M:%S"))
    for run, _, log_path in running.values():
        print(f"  {{run}}: {{epoch_status(run, log_path)}}")

print("Mã thoát:", exit_codes)
for run, code in exit_codes.items():
    if code != 0:
        print(f"--- {{run}} lỗi, 40 dòng cuối log ---")
        print("\\n".join((log_dir / f"{{run}}.log").read_text().splitlines()[-40:]))
"""

EVAL_CELL = """\
# 4. Đánh giá từng run trên valid, rồi nén runs/ + reports/ + logs/ để tải về
import json
import pandas as pd

# Các job chạy song song cùng ghi reports/results.csv nên có thể đè nhau: dựng lại bảng từ
# runs/<run>/experiment.json (mỗi run một file, không tranh chấp).
records = []
for info in sorted((REPO / "runs").glob("*/experiment.json")):
    record = json.loads(info.read_text(encoding="utf-8"))
    record.pop("train_args", None)
    records.append(record)
pd.DataFrame(records).to_csv(REPO / "reports" / "results.csv", index=False)

for run, code in exit_codes.items():
    if code == 0:
        subprocess.run([sys.executable, "scripts/evaluate.py", run, "--split", "val",
                        "--device", "0"], check=False)

archive = WORK / "{output_zip}"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
    for folder in ("runs", "reports", "logs"):
        if (REPO / folder).exists():
            for path in sorted((REPO / folder).rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(REPO).as_posix())
print(f"Đã ghi {{archive}} ({{archive.stat().st_size / 1e6:.1f}} MB)")
if HUB_REPO:
    hub = HubSync(HUB_REPO)
    hub.push_file(archive, f"outputs/{{NOTEBOOK_NAME}}.zip")
    hub.squash_history()  # bỏ các bản last.pt cũ, chỉ giữ bản cuối -> đỡ tốn dung lượng
    print(f"Đã đẩy lên https://huggingface.co/{{HUB_REPO}}/blob/main/outputs/{{NOTEBOOK_NAME}}.zip")

display(pd.read_csv(REPO / "reports" / "results.csv")[
    ["experiment", "seed", "epochs_run", "train_minutes", "val_map50", "val_map50_95"]])

from IPython.display import FileLink
FileLink("{output_zip}")
"""

INTRO = """\
# brandeye · chạy tay {n_jobs} job

{jobs_table}

Notebook sinh tự động bởi `scripts/kaggle_manual.py`. Code repo đã nhúng sẵn trong ô 1.

**Trước khi chạy** (panel bên phải → *Session options* / *Settings*):
1. **Accelerator: GPU T4 x2**
2. **Internet: On** (cần để tải dữ liệu từ Hugging Face và trọng số YOLO)
3. **Add-ons → Secrets**: secret label `HF_TOKEN` = token Hugging Face **quyền WRITE**, tick bật
   cho notebook này. Dùng để giữ checkpoint ngoài phiên (repo riêng tư `<bạn>/brandeye-runs`):
   cứ {sync_every} epoch đẩy một lần. **Phiên bị tắt thì mở lại và Run All**: job đã xong được bỏ
   qua, job dở train tiếp từ checkpoint gần nhất. Không có token thì vẫn chạy, nhưng tắt là mất.

Ô 3 in tiến độ mỗi phút: epoch đang chạy, loss train/val và P/R/mAP trên valid của epoch vừa
xong, cùng mAP50-95 tốt nhất tới lúc đó.

Sau đó bấm **Run All** và **giữ tab mở** đến khi ô 4 in ra `Đã ghi ...brandeye_outputs.zip`.
Mỗi job (YOLO11n, ảnh 640) mất khoảng 15–25 phút; 2 job chạy song song trên 2 GPU, job sau
tự chạy khi có GPU rảnh. Ước tính tổng: {eta}.

**Khi xong:** panel *Output* (hoặc link ở cuối ô 4) → tải `brandeye_outputs.zip` về máy, rồi:

```
python scripts/kaggle_manual.py import <đường_dẫn>/brandeye_outputs.zip
python scripts/compare_runs.py
```
"""


def parse_job_specs(specs: list[str], default_seeds: list[int]) -> list[tuple[str, int]]:
    """Đổi `["e03_yolo11s:1,2", "e04_yolo26s"]` thành danh sách job (thí nghiệm, seed).

    Thí nghiệm có `:<seed>,<seed>` thì dùng các seed đó; không có thì dùng `default_seeds`
    (`--seeds`). Nhờ vậy một notebook chạy được, ví dụ, seed 1-2 của e03 cùng seed 0 của e04.

    Raises:
        SystemExit: Seed không phải số nguyên.
    """
    jobs = []
    for spec in specs:
        name, _, seed_text = spec.partition(":")
        try:
            seeds = [int(x) for x in seed_text.split(",")] if seed_text else default_seeds
        except ValueError:
            raise SystemExit(f"Seed không hợp lệ trong '{spec}': dùng dạng e03_yolo11s:1,2")
        jobs += [(name, seed) for seed in seeds]
    return jobs


def cmd_notebook(args: argparse.Namespace) -> None:
    """Tạo build/kaggle/manual/<tên>.ipynb chạy mọi (thí nghiệm, seed) để tải lên kaggle.com."""
    import ultralytics  # chỉ để lấy số phiên bản, ghim cùng bản trên Kaggle

    jobs = parse_job_specs(args.experiments, args.seeds)
    names = list(dict.fromkeys(name for name, _ in jobs))  # giữ thứ tự, bỏ trùng
    experiments = [load_experiment(name) for name in names]
    # Cả notebook dùng chung MỘT lần chia dữ liệu (ô 2), nên mọi thí nghiệm phải cùng split.
    split_modes = {exp.data for exp in experiments}
    if len(split_modes) > 1:
        raise SystemExit(f"Các thí nghiệm dùng split khác nhau {split_modes}: tạo notebook riêng.")
    hypotheses = {exp.name: exp.hypothesis for exp in experiments}
    table_rows = [
        f"| {i} | `{name}` | {seed} | {hypotheses[name]} |"
        for i, (name, seed) in enumerate(jobs, start=1)
    ]
    jobs_table = "\n".join(
        ["| Job | Thí nghiệm | Seed | Giả thuyết |", "|---|---|---|---|"] + table_rows
    )
    rounds = -(-len(jobs) // 2)  # 2 GPU
    name = args.name or "__".join(exp.name for exp in experiments)
    fmt = {
        "jobs": jobs,
        "notebook_name": name,
        "sync_every": args.sync_every,
        "cache": None if args.cache == "none" else args.cache,
        "split_mode": split_modes.pop(),
        "ultralytics_version": ultralytics.__version__,
        "payload": package_code(),
        "output_zip": OUTPUT_ZIP,
    }
    intro = INTRO.format(
        n_jobs=len(jobs),
        jobs_table=jobs_table,
        eta=f"~{rounds * 25} phút ({rounds} lượt)",
        sync_every=args.sync_every,
    )
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(intro),
        nbf.v4.new_code_cell(SETUP_CELL.format(**fmt)),
        nbf.v4.new_code_cell(DATA_CELL.format(**fmt)),
        nbf.v4.new_code_cell(TRAIN_CELL.format(**fmt)),
        nbf.v4.new_code_cell(EVAL_CELL.format(**fmt)),
    ]
    nb["metadata"]["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    out_dir = BUILD_DIR / "manual"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"brandeye_{name}.ipynb"
    nbf.write(nb, path)
    logger.info("Đã tạo %s (%.0f KB)", path, path.stat().st_size / 1024)


def cmd_import(args: argparse.Namespace) -> None:
    """Nhập brandeye_outputs.zip (tải tay từ Kaggle, hoặc lấy từ HF Hub) vào runs/, reports/."""
    if args.hub:
        # Notebook đã đẩy zip lên repo riêng tư: tải bằng HF_TOKEN trong .env, không cần mở Kaggle.
        from huggingface_hub import hf_hub_download

        load_dotenv(REPO_ROOT / ".env")
        if not args.name:
            raise SystemExit("Cần --name (tên notebook, ví dụ aug_round1) khi dùng --hub")
        archive = Path(hf_hub_download(args.hub, f"outputs/{args.name}.zip"))
    elif args.archive:
        archive = Path(args.archive)
    else:
        raise SystemExit("Cần đường dẫn zip, hoặc --hub <user>/brandeye-runs --name <notebook>")
    if not archive.exists():
        raise SystemExit(f"Không thấy {archive}")

    with tempfile.TemporaryDirectory() as tmp:
        extracted = Path(tmp)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)

        # 1. Mọi run có trong zip (một zip có thể chứa nhiều seed).
        remote_csv = extracted / "reports" / "results.csv"
        if not remote_csv.exists():
            raise SystemExit("Zip không có reports/results.csv — train lỗi? Xem logs/ trong zip.")
        run_names = pd.read_csv(remote_csv)["experiment"].unique().tolist()

        for run_name in run_names:
            src_run = extracted / "runs" / run_name
            if src_run.exists():
                shutil.copytree(src_run, RUNS_DIR / run_name, dirs_exist_ok=True)
            merge_results(remote_csv, run_name)
            logger.info("Đã nhập %s", run_name)

        # 2. Báo cáo đánh giá + log train.
        src_eval = extracted / "reports" / "eval"
        if src_eval.exists():
            shutil.copytree(src_eval, REPO_ROOT / "reports" / "eval", dirs_exist_ok=True)
        if (extracted / "logs").exists():
            shutil.copytree(extracted / "logs", BUILD_DIR / "logs", dirs_exist_ok=True)
        warn_if_split_differs(extracted / "reports" / "data_audit")

    logger.info("Xong. Kết quả ở %s. Xem: python scripts/compare_runs.py", RESULTS_CSV)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("notebook", help="Tạo notebook để tải lên kaggle.com")
    p.add_argument(
        "experiments",
        nargs="+",
        help="Một hoặc nhiều thí nghiệm (cùng split); seed riêng: e03_yolo11s:1,2",
    )
    p.add_argument(
        "--seeds", type=int, nargs="+", default=[0], help="Seed khi không ghi seed riêng"
    )
    p.add_argument("--name", default=None, help="Tên file notebook (mặc định ghép tên thí nghiệm)")
    p.add_argument("--sync-every", type=int, default=5, help="Đẩy checkpoint lên HF mỗi N epoch")
    p.add_argument(
        "--cache",
        choices=["disk", "ram", "none"],
        default="disk",
        help="Cache ảnh của dataloader (mặc định disk: tất định, nhanh hơn ~1/5 phần nạp ảnh)",
    )
    p.set_defaults(func=cmd_notebook)

    p = sub.add_parser("import", help="Nhập brandeye_outputs.zip tải từ Kaggle")
    p.add_argument("archive", nargs="?", help="File zip đã tải về máy")
    p.add_argument("--hub", default=None, help="Lấy zip từ repo HF này (<user>/brandeye-runs)")
    p.add_argument("--name", default=None, help="Tên notebook khi dùng --hub (ví dụ aug_round1)")
    p.set_defaults(func=cmd_import)

    args = parser.parse_args()
    setup_logging()
    args.func(args)


if __name__ == "__main__":
    main()
