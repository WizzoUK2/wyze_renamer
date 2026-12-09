"""Unit tests for wyze_timestamps.py (OCR timestamp extraction and video renaming)."""

from __future__ import annotations

import csv
import importlib
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest


def _install_fake_cv2(monkeypatch: pytest.MonkeyPatch):
    """Provide a lightweight cv2 stub so tests run without OpenCV installed."""
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.COLOR_BGR2GRAY = 6
    fake_cv2.INTER_LINEAR = 1
    fake_cv2.THRESH_BINARY = 0
    fake_cv2.THRESH_OTSU = 8

    class _FakeArray:
        shape = (100, 100)

        def __getitem__(self, _item):
            return self

    fake_cv2.imread = lambda path: _FakeArray() if Path(path).exists() else None
    fake_cv2.cvtColor = lambda img, _code: img
    fake_cv2.resize = lambda img, _dsize, **_kw: img
    fake_cv2.threshold = lambda img, _t, _m, _flags: (0, img)
    fake_cv2.fastNlMeansDenoising = lambda img, *_a, **_kw: img

    def _imwrite(path, _img):
        Path(path).write_bytes(b"processed")
        return True

    fake_cv2.imwrite = _imwrite
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    return fake_cv2


@pytest.fixture()
def wyze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Import wyze_timestamps in an isolated temporary working directory."""
    monkeypatch.chdir(tmp_path)
    _install_fake_cv2(monkeypatch)
    sys.modules.pop("wyze_timestamps", None)
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        monkeypatch.syspath_prepend(repo_root)
    mod = importlib.import_module("wyze_timestamps")
    for k in mod.results:
        mod.results[k] = 0
    return mod


def test_preprocess_image_missing_file_returns_original_path(wyze, tmp_path: Path):
    missing = str(tmp_path / "does_not_exist.jpg")
    assert wyze.preprocess_image(missing) == missing


def test_preprocess_image_writes_processed_copy(wyze, tmp_path: Path):
    img = tmp_path / "frame_0.jpg"
    img.write_bytes(b"raw")
    out = wyze.preprocess_image(str(img))
    assert out == str(tmp_path / "frame_0_processed.jpg")
    assert Path(out).exists()


def test_extract_timestamp_valid_date_and_time(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    frame = tmp_path / "frame_0.jpg"
    frame.write_bytes(b"raw")

    def fake_run(*_args, **_kwargs):
        (tmp_path / "output.txt").write_text("2025-04-12 09:30:45\n", encoding="utf-8")

    monkeypatch.setattr(wyze.subprocess, "run", fake_run)
    ts = wyze.extract_timestamp(str(frame), fallback_name="clip_t0")
    assert ts == "2025-04-12 09:30:45"
    assert (tmp_path / wyze.OCR_DUMP_DIR / "clip_t0.txt").read_text(encoding="utf-8") == "2025-04-12 09:30:45"


def test_extract_timestamp_corrects_garbled_025_year(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    frame = tmp_path / "frame_0.jpg"
    frame.write_bytes(b"raw")

    def fake_run(*_args, **_kwargs):
        (tmp_path / "output.txt").write_text("9025-05-01 14:22:09", encoding="utf-8")

    monkeypatch.setattr(wyze.subprocess, "run", fake_run)
    ts = wyze.extract_timestamp(str(frame), fallback_name="clip_t0")
    assert ts == "2025-05-01 14:22:09"
    assert wyze.results["corrected_year"] == 1


def test_extract_timestamp_rejects_unrealistic_year_and_saves_failed_frame(
    wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    frame = tmp_path / "frame_0.jpg"
    frame.write_bytes(b"raw")

    def fake_run(*_args, **_kwargs):
        (tmp_path / "output.txt").write_text("1899-01-01 00:00:00", encoding="utf-8")

    monkeypatch.setattr(wyze.subprocess, "run", fake_run)
    ts = wyze.extract_timestamp(str(frame), fallback_name="bad_year_t0")
    assert ts is None
    assert (tmp_path / wyze.FAILED_FRAME_DIR / "bad_year_t0.jpg").exists()


def test_extract_timestamp_time_only_uses_mtime_fallback_when_enabled(
    wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    frame = tmp_path / "frame_0.jpg"
    frame.write_bytes(b"raw")

    def fake_run(*_args, **_kwargs):
        (tmp_path / "output.txt").write_text("18:45:10", encoding="utf-8")

    monkeypatch.setattr(wyze.subprocess, "run", fake_run)
    mod_dt = datetime(2025, 6, 15, 19, 0, 0)

    assert wyze.extract_timestamp(str(frame), mod_datetime=mod_dt, use_mtime_fallback=False) is None
    assert wyze.results["partial_time_only"] == 0

    ts = wyze.extract_timestamp(str(frame), mod_datetime=mod_dt, use_mtime_fallback=True)
    assert ts == "2025-06-15 18:45:10"
    assert wyze.results["partial_time_only"] == 1


def test_extract_timestamp_handles_tesseract_timeout(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    frame = tmp_path / "frame_0.jpg"
    frame.write_bytes(b"raw")

    def fake_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="tesseract", timeout=10)

    monkeypatch.setattr(wyze.subprocess, "run", fake_run)
    assert wyze.extract_timestamp(str(frame)) is None


def test_extract_frame_timeout_returns_false(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def fake_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=10)

    monkeypatch.setattr(wyze.subprocess, "run", fake_run)
    assert wyze.extract_frame(tmp_path / "a.mp4", tmp_path / "f.jpg", 0.5) is False


def test_rename_video_renames_file_and_writes_csv(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")

    monkeypatch.setattr(wyze, "extract_frame", lambda _v, out, _off: (Path(out).write_bytes(b"f"), True)[1])
    monkeypatch.setattr(wyze, "extract_timestamp", lambda *_a, **_kw: "2025-07-04 12:34:56")

    wyze.rename_video(video, dry_run=False, frame_depth=0.5)

    expected = tmp_path / "2025-07-04_12-34-56.mp4"
    assert expected.exists()
    assert not video.exists()
    assert wyze.results["examined"] == 1
    assert wyze.results["renamed"] == 1
    assert wyze.results["failed"] == 0

    rows = list(csv.reader((tmp_path / wyze.CSV_LOG).open(encoding="utf-8")))
    assert rows == [[str(video), "2025-07-04 12:34:56", "0.0s"]]


def test_rename_video_dry_run_leaves_file_untouched(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")

    monkeypatch.setattr(wyze, "extract_frame", lambda _v, out, _off: (Path(out).write_bytes(b"f"), True)[1])
    monkeypatch.setattr(wyze, "extract_timestamp", lambda *_a, **_kw: "2025-07-04 12:34:56")

    wyze.rename_video(video, dry_run=True, frame_depth=0.5)

    assert video.exists()
    assert not (tmp_path / "2025-07-04_12-34-56.mp4").exists()
    assert wyze.results["examined"] == 1
    assert wyze.results["renamed"] == 0


def test_rename_video_records_failed_video_in_bak_log(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video = tmp_path / "unreadable.mp4"
    video.write_bytes(b"video")

    monkeypatch.setattr(wyze, "extract_frame", lambda _v, out, _off: (Path(out).write_bytes(b"f"), True)[1])
    monkeypatch.setattr(wyze, "extract_timestamp", lambda *_a, **_kw: None)

    wyze.rename_video(video, dry_run=False, frame_depth=0.5)

    assert video.exists()
    assert wyze.results["failed"] == 1
    assert (tmp_path / wyze.BAK_LOG).read_text(encoding="utf-8").strip() == str(video)


def test_process_directory_only_processes_mp4_files(wyze, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    scan_dir = tmp_path / "videos"
    scan_dir.mkdir()
    (scan_dir / "a.mp4").write_bytes(b"1")
    (scan_dir / "B.MP4").write_bytes(b"2")
    (scan_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    seen: list[str] = []
    monkeypatch.setattr(wyze, "rename_video", lambda path, **_kw: seen.append(Path(path).name))

    wyze.process_directory(str(scan_dir), dry_run=True)
    assert sorted(seen) == ["B.MP4", "a.mp4"]
