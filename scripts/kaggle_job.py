"""Chạy một thí nghiệm trên GPU của Kaggle từ terminal, rồi kéo kết quả về máy.

Cách làm: đóng gói code của repo (src/, scripts/, configs/) thành một file zip nhúng vào một
script Kaggle duy nhất (`run.py`), đẩy lên bằng Kaggle API với GPU T4 và Internet bật. Trên
Kaggle, script giải nén code, tải dữ liệu từ Hugging Face, chạy prepare -> train -> evaluate
(valid), rồi nén `runs/` + `reports/` thành `brandeye_outputs.zip`. Lệnh `pull` tải file zip đó
về, giải nén vào `runs/` và gộp dòng kết quả vào `reports/results.csv` ở máy.

Không cần đẩy repo lên GitHub; mỗi thí nghiệm là một kernel riêng (private) trên Kaggle, chạy
lại cùng thí nghiệm thì tạo version mới của kernel đó.

Cần làm một lần trước: `kaggle auth login` (hoặc đặt token vào ~/.kaggle/access_token), và tài
khoản Kaggle đã xác minh số điện thoại (bắt buộc để dùng GPU + Internet).

Chạy:
    python scripts/kaggle_job.py build e01_baseline           # chỉ tạo build/kaggle/..., xem trước
    python scripts/kaggle_job.py push e01_baseline
    python scripts/kaggle_job.py push e01_baseline --seed 1
    python scripts/kaggle_job.py push e02_no_flip --set epochs=50
    python scripts/kaggle_job.py status e01_baseline
    python scripts/kaggle_job.py pull e01_baseline --wait     # chờ chạy xong rồi tải về
"""

import argparse
import base64
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from brandeye.experiments import load_experiment, parse_overrides, run_name_for
from brandeye.paths import AUDIT_DIR, REPO_ROOT, RESULTS_CSV, RUNS_DIR, setup_logging

logger = logging.getLogger(__name__)

BUILD_DIR = REPO_ROOT / "build" / "kaggle"
OUTPUT_ZIP = "brandeye_outputs.zip"
# GPU T4 x2 (P100 đã bị Kaggle ngừng; đặt P100 thì Kaggle tự đổi sang T4).
ACCELERATOR = "NvidiaTeslaT4"
# Chỉ đóng gói code cần để chạy; data/, runs/, notebooks/ thì Kaggle tự tạo hoặc không cần.
PACKAGED_DIRS = ("src", "scripts", "configs")
PACKAGED_FILES = ("pyproject.toml", "requirements.txt")
# Trạng thái kernel đã kết thúc (giá trị `status` của Kaggle API, so không phân biệt hoa thường).
FINISHED_STATUSES = ("complete", "error", "cancel")
POLL_SECONDS = 60

RUNNER_TEMPLATE = '''"""Sinh tự động bởi scripts/kaggle_job.py — đừng sửa tay."""

import base64
import csv
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

EXPERIMENT = {experiment!r}
TRAIN_ARGS = {train_args!r}
SPLIT_MODE = {split_mode!r}
ULTRALYTICS_VERSION = {ultralytics_version!r}
PAYLOAD = "{payload}"

REPO = Path("/tmp/brandeye")
WORK = Path("/kaggle/working")


def run(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=REPO)


def main():
    # 1. Giải nén code vào /tmp: dữ liệu và runs ở ngoài /kaggle/working nên không bị lưu
    #    thành output; chỉ file zip kết quả ở bước 4 được lưu.
    shutil.rmtree(REPO, ignore_errors=True)
    REPO.mkdir(parents=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)

    # 2. Thư viện: torch có sẵn trên Kaggle; ghim ultralytics cùng bản với máy để kết quả khớp.
    run(sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={{ULTRALYTICS_VERSION}}",
        "huggingface_hub", "imagehash", "tabulate")

    try:
        # 3. Dữ liệu -> train -> đánh giá trên valid.
        run(sys.executable, "scripts/download_data.py")
        run(sys.executable, "scripts/prepare_data.py", "--split-mode", SPLIT_MODE)
        run(sys.executable, "scripts/train.py", EXPERIMENT, "--device", "0", *TRAIN_ARGS)
        last = (REPO / "reports" / "results.csv").read_text(encoding="utf-8").splitlines()
        run_name = list(csv.DictReader(last))[-1]["experiment"]
        run(sys.executable, "scripts/evaluate.py", run_name, "--split", "val", "--device", "0")
    finally:
        # 4. Luôn nén kết quả (kể cả khi lỗi giữa chừng) để kéo về xem log/đồ thị.
        buffer = WORK / "{output_zip}"
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for folder in ("runs", "reports"):
                if not (REPO / folder).exists():
                    continue
                for path in sorted((REPO / folder).rglob("*")):
                    if path.is_file():
                        zf.write(path, path.relative_to(REPO).as_posix())
        print("Đã ghi", buffer, flush=True)


main()
'''


def load_dotenv(path: Path) -> list[str]:
    """Nạp biến dạng `KEY=VALUE` từ file `.env` vào môi trường, không ghi đè biến đã có.

    Bỏ dòng trống, dòng `#`, và dấu nháy bao quanh giá trị. KHÔNG log giá trị (là token).

    Returns:
        Tên các biến đã nạp.
    """
    if not path.exists():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def get_api():
    """Trả về Kaggle API đã xác thực; báo cách đăng nhập nếu chưa có thông tin xác thực.

    Thứ tự Kaggle tìm thông tin xác thực: biến `KAGGLE_API_TOKEN` (có thể đặt trong `.env` ở
    gốc repo), `~/.kaggle/access_token`, `KAGGLE_USERNAME` + `KAGGLE_KEY`, rồi `kaggle auth login`.
    """
    loaded = load_dotenv(REPO_ROOT / ".env")
    if loaded:
        logger.info("Nạp từ .env: %s", ", ".join(loaded))
    # Import trong hàm: package `kaggle` tự xác thực ngay khi import, nên chỉ import khi cần.
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except (Exception, SystemExit) as exc:
        raise SystemExit(
            "Chưa đăng nhập Kaggle: đặt KAGGLE_API_TOKEN trong .env (xem .env.example) hoặc "
            "chạy `kaggle auth login` rồi thử lại."
        ) from exc
    return api


def kernel_slug(run_name: str) -> str:
    """Tên kernel trên Kaggle: chữ thường, gạch ngang, tối đa 50 ký tự."""
    slug = "brandeye-" + "".join(c if c.isalnum() else "-" for c in run_name.lower())
    return slug[:50].strip("-")


def build_run_name(experiment: str, seed: int, overrides: list[str]) -> str:
    """Tên run đúng như `train.py` sẽ đặt, để `pull` tìm đúng thư mục trong runs/."""
    return run_name_for(experiment, seed, parse_overrides(overrides))


def package_code() -> str:
    """Nén các thư mục code thành zip và trả về chuỗi base64 để nhúng vào script."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in PACKAGED_DIRS:
            for path in sorted((REPO_ROOT / folder).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    zf.write(path, path.relative_to(REPO_ROOT).as_posix())
        for name in PACKAGED_FILES:
            zf.write(REPO_ROOT / name, name)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_kernel_folder(
    experiment: str, seed: int, overrides: list[str], username: str
) -> tuple[Path, str]:
    """Tạo build/kaggle/<slug>/ gồm `run.py` (có nhúng code) và `kernel-metadata.json`.

    Returns:
        `(thư_mục_kernel, tên_run)`.
    """
    import ultralytics  # chỉ để lấy số phiên bản, ghim cùng bản trên Kaggle

    exp = load_experiment(experiment)
    run_name = build_run_name(exp.name, seed, overrides)
    slug = kernel_slug(run_name)
    train_args = []
    if seed != 0:
        train_args += ["--seed", str(seed)]
    if overrides:
        train_args += ["--set", *overrides]

    # 1. Script chạy trên Kaggle, có nhúng code.
    folder = BUILD_DIR / slug
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    runner = RUNNER_TEMPLATE.format(
        experiment=exp.name,
        train_args=train_args,
        split_mode=exp.data,
        ultralytics_version=ultralytics.__version__,
        payload=package_code(),
        output_zip=OUTPUT_ZIP,
    )
    (folder / "run.py").write_text(runner, encoding="utf-8")

    # 2. Metadata: private, GPU T4, Internet bật (tải dữ liệu HF + trọng số YOLO).
    metadata = {
        "id": f"{username}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": ACCELERATOR,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder, run_name


def cmd_build(args: argparse.Namespace) -> None:
    """Chỉ tạo thư mục kernel để xem trước, không cần đăng nhập, không đẩy lên."""
    folder, run_name = build_kernel_folder(args.experiment, args.seed, args.set, "<username>")
    logger.info("Đã tạo %s cho run %s", folder, run_name)


def cmd_push(args: argparse.Namespace) -> None:
    """Tạo thư mục kernel và đẩy lên Kaggle để chạy ngay."""
    api = get_api()
    username = api.get_config_value(api.CONFIG_NAME_USER)
    folder, run_name = build_kernel_folder(args.experiment, args.seed, args.set, username)

    logger.info("Đẩy %s (%s) lên Kaggle với GPU %s", run_name, folder.name, ACCELERATOR)
    result = api.kernels_push(str(folder), acc=ACCELERATOR)
    if result is None or result.error:
        raise SystemExit(f"Kaggle từ chối: {getattr(result, 'error', 'không rõ lỗi')}")
    logger.info("Đã đẩy. Xem trên web: %s", result.url)
    extra = (f" --seed {args.seed}" if args.seed else "") + (
        " --set " + " ".join(args.set) if args.set else ""
    )
    logger.info(
        "Chờ xong rồi tải về: python scripts/kaggle_job.py pull %s%s --wait",
        args.experiment,
        extra,
    )


def get_status(api, ref: str) -> tuple[str, str]:
    """Trả về `(trạng_thái, thông_báo_lỗi)` của kernel, trạng thái viết thường."""
    response = api.kernels_status(ref)
    status = str(response.status).split(".")[-1].lower()
    return status, response.failure_message or ""


def cmd_status(args: argparse.Namespace) -> None:
    """In trạng thái kernel của một thí nghiệm."""
    api = get_api()
    username = api.get_config_value(api.CONFIG_NAME_USER)
    slug = kernel_slug(build_run_name(args.experiment, args.seed, args.set))
    status, message = get_status(api, f"{username}/{slug}")
    print(f"{slug}: {status}" + (f" — {message}" if message else ""))


def merge_results(downloaded_csv: Path, run_name: str) -> None:
    """Gộp dòng kết quả của `run_name` từ CSV tải về vào reports/results.csv ở máy.

    Đường dẫn `weights` được đổi sang đường dẫn ở máy. Dòng cũ cùng `experiment` và cùng
    `finished_at` bị bỏ để `pull` chạy lại nhiều lần không sinh dòng trùng.
    """
    remote = pd.read_csv(downloaded_csv)
    rows = remote[remote["experiment"] == run_name].copy()
    rows["weights"] = str(RUNS_DIR / run_name / "weights" / "best.pt")
    rows["trained_on"] = "kaggle"

    if RESULTS_CSV.exists():
        local = pd.read_csv(RESULTS_CSV)
        keys = set(zip(rows["experiment"], rows["finished_at"]))
        local = local[[k not in keys for k in zip(local["experiment"], local["finished_at"])]]
        rows = pd.concat([local, rows], ignore_index=True)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(RESULTS_CSV, index=False)


def warn_if_split_differs(remote_audit: Path) -> None:
    """Cảnh báo nếu cách chia split trên Kaggle khác ở máy.

    pHash có thể lệch 1 bit giữa hai bản Pillow/imagehash khác nhau, làm một cặp ảnh ở sát
    ngưỡng đổi nhóm và đổi split. Khi đó `evaluate.py` ở máy chấm trên tập valid hơi khác tập
    Kaggle đã dùng: số liệu trong results.csv (từ Kaggle) vẫn đúng, chỉ cần biết để không so lẫn.
    """
    for remote_plan in remote_audit.glob("*/split_plan.csv"):
        local_plan = AUDIT_DIR / remote_plan.parent.name / "split_plan.csv"
        if not local_plan.exists():
            continue
        cols = ["split", "image", "dst_split"]
        remote = pd.read_csv(remote_plan)[cols].fillna("-")
        local = pd.read_csv(local_plan)[cols].fillna("-")
        merged = remote.merge(local, on=["split", "image"], suffixes=("_kaggle", "_local"))
        n_diff = int((merged["dst_split_kaggle"] != merged["dst_split_local"]).sum())
        if n_diff:
            logger.warning(
                "Split %s trên Kaggle khác ở máy %d ảnh: evaluate.py ở máy sẽ hơi khác số "
                "trên Kaggle. Chép reports/data_audit từ Kaggle hoặc chạy evaluate trên Kaggle.",
                remote_plan.parent.name,
                n_diff,
            )
        else:
            logger.info("Split %s trên Kaggle khớp với máy.", remote_plan.parent.name)


def cmd_pull(args: argparse.Namespace) -> None:
    """(Tuỳ chọn chờ xong) tải output của kernel, giải nén vào runs/ và reports/eval/."""
    api = get_api()
    username = api.get_config_value(api.CONFIG_NAME_USER)
    run_name = build_run_name(args.experiment, args.seed, args.set)
    ref = f"{username}/{kernel_slug(run_name)}"

    # 1. Chờ kernel chạy xong (nếu có --wait).
    status, message = get_status(api, ref)
    while args.wait and not status.startswith(FINISHED_STATUSES):
        logger.info("%s đang %s, kiểm lại sau %d giây...", ref, status, POLL_SECONDS)
        time.sleep(POLL_SECONDS)
        status, message = get_status(api, ref)
    logger.info("%s: %s %s", ref, status, message)

    # 2. Tải output về thư mục tạm, chép log ra build/ để xem khi lỗi.
    with tempfile.TemporaryDirectory() as tmp:
        files, _ = api.kernels_output(ref, path=tmp, force=True)
        log_dir = BUILD_DIR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.endswith(".log"):
                shutil.copy2(f, log_dir / Path(f).name)
                logger.info("Log: %s", log_dir / Path(f).name)

        archive = Path(tmp) / OUTPUT_ZIP
        if not archive.exists():
            raise SystemExit("Kernel chưa có output (chưa chạy xong, hoặc lỗi trước khi ghi).")

        # 3. Giải nén vào một thư mục tạm khác rồi chép đúng phần cần.
        extracted = Path(tmp) / "out"
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extracted)

        src_run = extracted / "runs" / run_name
        if src_run.exists():
            shutil.copytree(src_run, RUNS_DIR / run_name, dirs_exist_ok=True)
            logger.info("Đã chép %s", RUNS_DIR / run_name)
        src_eval = extracted / "reports" / "eval"
        if src_eval.exists():
            shutil.copytree(src_eval, REPO_ROOT / "reports" / "eval", dirs_exist_ok=True)
        warn_if_split_differs(extracted / "reports" / "data_audit")
        remote_csv = extracted / "reports" / "results.csv"
        if remote_csv.exists():
            merge_results(remote_csv, run_name)
            logger.info("Đã gộp kết quả vào %s. Xem: python scripts/compare_runs.py", RESULTS_CSV)
        else:
            logger.warning("Không có results.csv — train lỗi? Xem log ở %s", log_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    commands = (
        ("build", cmd_build),
        ("push", cmd_push),
        ("status", cmd_status),
        ("pull", cmd_pull),
    )
    for name, func in commands:
        p = sub.add_parser(name)
        p.add_argument("experiment", help="Tên thí nghiệm, ví dụ e01_baseline")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
        p.set_defaults(func=func)
    sub.choices["pull"].add_argument(
        "--wait", action="store_true", help="Chờ kernel chạy xong rồi mới tải"
    )
    args = parser.parse_args()
    setup_logging()
    args.func(args)


if __name__ == "__main__":
    main()
