"""Test đồng bộ checkpoint lên Hugging Face Hub (`brandeye.hub_sync`) bằng API giả, không cần mạng.

Bảo vệ:
    - Phiên Kaggle mới nhận đúng trạng thái run: xong rồi thì bỏ qua, có last.pt thì train tiếp.
    - Chỉ đẩy mỗi N epoch (giới hạn commit của Hub), và lỗi mạng không làm sập lượt train.
    - Đường dẫn trên repo đúng bố cục `runs/<run>/...` để phiên sau tải về đúng chỗ.

Chạy:
    python -m pytest -q tests/test_hub_sync.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brandeye.hub_sync import HubSync, make_sync_callback, run_state


class FakeApi:
    """Ghi lại các lời gọi thay cho `HfApi`."""

    def __init__(self, files=()):
        self.files = list(files)
        self.commits = []
        self.downloads = []

    def create_commit(self, repo_id, operations, commit_message):
        self.commits.append([op.path_in_repo for op in operations])

    def list_repo_files(self, repo_id):
        return self.files

    def hf_hub_download(self, repo_id, filename, local_dir):
        self.downloads.append((filename, local_dir))


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")


def test_trang_thai_run_moi_train_tiep_va_da_xong(tmp_path):
    run = tmp_path / "e06b_geometric"
    assert run_state(run) == "new"
    _touch(run / "weights" / "last.pt")
    assert run_state(run) == "resume"
    _touch(run / "experiment.json")
    assert run_state(run) == "done"


def test_day_checkpoint_chi_gom_file_dang_co_trong_mot_commit(tmp_path):
    _touch(tmp_path / "weights" / "last.pt")
    _touch(tmp_path / "results.csv")
    api = FakeApi()

    n = HubSync("u/r", api=api).push_checkpoint(tmp_path, "e06c_mixup", epoch=5)

    assert n == 2
    assert api.commits == [["runs/e06c_mixup/weights/last.pt", "runs/e06c_mixup/results.csv"]]


def test_chua_co_file_thi_khong_tao_commit(tmp_path):
    api = FakeApi()
    assert HubSync("u/r", api=api).push_checkpoint(tmp_path, "e06c_mixup", epoch=5) == 0
    assert api.commits == []


def test_callback_chi_day_moi_n_epoch(tmp_path):
    _touch(tmp_path / "weights" / "last.pt")
    api = FakeApi()
    callback = make_sync_callback(HubSync("u/r", api=api), "run", every=5)

    for epoch in range(12):  # trainer.epoch đếm từ 0 -> đẩy ở epoch 5 và 10
        callback(SimpleNamespace(epoch=epoch, save_dir=str(tmp_path)))

    assert len(api.commits) == 2


def test_loi_mang_khi_day_khong_lam_sap_luot_train(tmp_path):
    _touch(tmp_path / "weights" / "last.pt")

    class BrokenApi(FakeApi):
        def create_commit(self, *args, **kwargs):
            raise ConnectionError("mất mạng")

    callback = make_sync_callback(HubSync("u/r", api=BrokenApi()), "run", every=1)
    callback(SimpleNamespace(epoch=0, save_dir=str(tmp_path)))  # không được ném lỗi


def test_tai_ve_chi_file_cua_run_do_vao_dung_thu_muc(tmp_path):
    api = FakeApi(
        files=["runs/a/weights/last.pt", "runs/a/results.csv", "runs/ab/x.pt", "outputs/z.zip"]
    )
    found = HubSync("u/r", api=api).pull_run("a", tmp_path / "runs")

    assert found
    assert [f for f, _ in api.downloads] == ["runs/a/weights/last.pt", "runs/a/results.csv"]
    assert {d for _, d in api.downloads} == {str(tmp_path)}
    assert not HubSync("u/r", api=api).pull_run("missing", tmp_path / "runs")
