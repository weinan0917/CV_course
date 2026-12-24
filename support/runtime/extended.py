"""Upload handling and project-local workers for point clouds and video."""
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from common import SUPPORT, import_file, load_json, save_json

MODES = {
    "bev-registration": "bev", "yolo11": "yolo11", "fall-detection": "fall",
    "alphapose": "01", "openpose": "02", "i3d": "03", "optical-flow": "04",
    "kalman": "05", "joint-kalman": "06", "deep-sort": "07",
}

IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
UPLOAD_TYPES = {
    "pcd": ({".pcd"}, 24),
    "video": (VIDEOS, 100),
    "image-video": (IMAGES | VIDEOS, 100),
}


async def media_upload(upload, folder, field, kind):
    if upload is None or not upload.filename:
        return None
    extensions, limit_mb = UPLOAD_TYPES[kind]
    ext = Path(upload.filename).suffix.lower()
    if ext not in extensions:
        raise ValueError(f"允许的素材格式：{', '.join(sorted(extensions))}")
    path = folder / (field + ext)
    limit = limit_mb * 1024 * 1024
    size = 0
    with path.open("wb") as stream:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise ValueError(f"单份素材不能超过 {limit_mb} MB")
            stream.write(chunk)
    if not size:
        raise ValueError("上传文件为空")
    return path


SCRIPT = SUPPORT / "scripts/extended_worker.py"


@lru_cache(maxsize=1)
def yolo_runner():
    return import_file("local_yolo_display", SCRIPT).yolo11


def run_subprocess(module, first, second, result):
    command = [sys.executable, str(SCRIPT), MODES[module], str(result.folder)]
    for option, path in (("--first", first), ("--second", second)):
        if path:
            command += [option, str(path)]
    with (result.folder / "worker.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=SUPPORT, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=600, env={**os.environ, "PYTHONUTF8": "1",
                                                     "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"})
    if completed.returncode:
        relative = f"support/outputs/{result.folder.name}/worker.log"
        raise RuntimeError(f"算法执行失败。请检查素材格式，并查看本地日志 {relative}。")
    return load_json(result.folder / "extended.json")


def run_extended(module, first, second, params, result):
    save_json(result.folder / "params.json", params)
    if module == "yolo11":
        contents = yolo_runner()(first, params, result.folder)
    else:
        contents = run_subprocess(module, first, second, result)
    for key in ("images", "videos", "files"):
        for item in contents.get(key, []):
            item["url"] = f"/outputs/{result.folder.name}/{item.pop('file')}"
    result.data.update(contents)
