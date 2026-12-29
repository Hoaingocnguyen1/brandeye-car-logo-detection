"""Đẩy checkpoint lên Hugging Face Hub trong lúc train, để phiên Kaggle bị tắt vẫn train tiếp được.

Vấn đề: ultralytics đã lưu `weights/last.pt` sau MỖI epoch, nhưng trên Kaggle file đó nằm trong ổ
của phiên (`/tmp`, `/kaggle/working`) và mất sạch khi phiên tắt (đóng tab, máy ngủ, hết giờ).
Cách giải: cứ vài epoch đẩy `last.pt` + `results.csv` lên một repo model RIÊNG TƯ trên HF Hub;
phiên mới tải về rồi `train(resume=True)` từ đúng epoch đó.

Vì sao không đẩy mỗi epoch: Hub giới hạn số commit mỗi giờ cho một repo (~128). Hai job song
song, mỗi epoch 15–30 giây, nếu commit mỗi epoch sẽ vượt giới hạn và bị từ chối; mỗi 5 epoch là
~80 commit/giờ. Bị tắt thì mất tối đa `sync_every - 1` epoch (~1–2 phút).

Bố cục trên repo:
    runs/<run>/weights/last.pt, runs/<run>/results.csv, runs/<run>/args.yaml   (trong lúc train)
    runs/<run>/...  (cả thư mục, kèm experiment.json, khi train xong)
    outputs/<notebook>.zip                                                     (cuối notebook)
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# File cần để train tiếp: last.pt có trọng số + optimizer + epoch; results.csv giữ lịch sử
# metric (ultralytics ghi tiếp vào cuối file khi resume); args.yaml để đọc lại cấu hình.
CHECKPOINT_FILES = ("weights/last.pt", "results.csv", "args.yaml")


def run_state(run_dir: Path) -> str:
    """Trạng thái một run trong `runs/`.

    Returns:
        `"done"` nếu đã train xong (`train.py` ghi `experiment.json` ở bước cuối), `"resume"`
        nếu có `weights/last.pt` để train tiếp, ngược lại `"new"`.
    """
    if (run_dir / "experiment.json").exists():
        return "done"
    if (run_dir / "weights" / "last.pt").exists():
        return "resume"
    return "new"


class HubSync:
    """Đọc / ghi checkpoint của các run trên một repo model riêng tư của Hugging Face Hub.

    Cần biến môi trường `HF_TOKEN` có quyền WRITE (huggingface_hub tự đọc).

    Args:
        repo_id: Repo dạng `<user>/<tên>`.
        api: Đối tượng `HfApi`; truyền vào để test bằng API giả.
    """

    def __init__(self, repo_id: str, api: Any = None) -> None:
        if api is None:
            from huggingface_hub import HfApi  # import trễ: chỉ cần khi thật sự đồng bộ

            api = HfApi()
        self.repo_id = repo_id
        self.api = api

    def ensure_repo(self) -> None:
        """Tạo repo riêng tư nếu chưa có (idempotent)."""
        self.api.create_repo(self.repo_id, private=True, exist_ok=True)

    def push_checkpoint(self, run_dir: Path, run_name: str, epoch: int) -> int:
        """Đẩy các file cần để train tiếp (`CHECKPOINT_FILES`) trong MỘT commit.

        Returns:
            Số file đã đẩy (0 nếu chưa có file nào, khi đó không tạo commit).
        """
        from huggingface_hub import CommitOperationAdd

        operations = [
            CommitOperationAdd(path_in_repo=f"runs/{run_name}/{rel}", path_or_fileobj=str(path))
            for rel in CHECKPOINT_FILES
            if (path := run_dir / rel).exists()
        ]
        if operations:
            self.api.create_commit(
                repo_id=self.repo_id,
                operations=operations,
                commit_message=f"{run_name}: checkpoint epoch {epoch}",
            )
        return len(operations)

    def push_run(self, run_dir: Path, run_name: str) -> None:
        """Đẩy cả thư mục run (weights, đồ thị, experiment.json) khi đã train xong."""
        self.api.upload_folder(
            repo_id=self.repo_id,
            folder_path=str(run_dir),
            path_in_repo=f"runs/{run_name}",
            commit_message=f"{run_name}: xong",
        )

    def push_file(self, path: Path, path_in_repo: str) -> None:
        """Đẩy một file lẻ (ví dụ zip kết quả của notebook)."""
        self.api.upload_file(
            repo_id=self.repo_id,
            path_or_fileobj=str(path),
            path_in_repo=path_in_repo,
            commit_message=f"thêm {path_in_repo}",
        )

    def squash_history(self) -> None:
        """Gộp lịch sử repo thành một commit, để Hub xoá các bản last.pt cũ (tiết kiệm dung lượng).

        Chỉ gọi khi không còn job nào đang đẩy checkpoint (cuối notebook).
        """
        self.api.super_squash_history(repo_id=self.repo_id)

    def pull_run(self, run_name: str, runs_dir: Path) -> bool:
        """Tải `runs/<run>/` từ Hub về `runs_dir/<run>/` nếu có.

        Returns:
            True nếu trên Hub có file của run này.
        """
        prefix = f"runs/{run_name}/"
        files = [f for f in self.api.list_repo_files(self.repo_id) if f.startswith(prefix)]
        for name in files:
            self.api.hf_hub_download(
                repo_id=self.repo_id, filename=name, local_dir=str(runs_dir.parent)
            )
        return bool(files)


def make_sync_callback(sync: HubSync, run_name: str, every: int) -> Callable[[Any], None]:
    """Tạo callback `on_model_save` của ultralytics: cứ `every` epoch đẩy checkpoint một lần.

    Đẩy lỗi (mạng, hết hạn mức commit...) chỉ ghi cảnh báo và train vẫn chạy tiếp: mất một lần
    đồng bộ rẻ hơn nhiều so với mất cả lượt train.
    """

    def on_model_save(trainer: Any) -> None:
        epoch = int(trainer.epoch) + 1  # trainer.epoch đếm từ 0
        if epoch % every:
            return
        try:
            n = sync.push_checkpoint(Path(trainer.save_dir), run_name, epoch)
            logger.info("Đã đẩy checkpoint epoch %d của %s lên Hub (%d file)", epoch, run_name, n)
        except Exception:  # ranh giới: lỗi đồng bộ không được làm hỏng lượt train
            logger.warning("Không đẩy được checkpoint epoch %d lên Hub", epoch, exc_info=True)

    return on_model_save
