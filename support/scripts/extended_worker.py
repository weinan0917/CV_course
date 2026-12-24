"""Run bundled algorithms in a fresh process so upstream imports stay isolated."""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

SUPPORT = Path(__file__).resolve().parents[1]
SOURCES = SUPPORT / "sources"
WEIGHTS = SUPPORT / "weights"
SAMPLES = SUPPORT / "samples"


def image(path):
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("无法读取输入图像")
    return frame


def save_image(path, frame):
    import cv2

    ok, payload = cv2.imencode(".png", frame)
    if not ok:
        raise ValueError(f"无法编码图像 {path.name}")
    payload.tofile(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def browser_video(raw, target):
    from imageio_ffmpeg import get_ffmpeg_exe

    # Let Python open the destination. Native encoders may be denied direct writes
    # in protected Windows folders even when the application can write there.
    try:
        with target.open("wb") as stream:
            subprocess.run(
                [get_ffmpeg_exe(), "-loglevel", "error", "-i", str(raw), "-an",
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "fast",
                 "-pix_fmt", "yuv420p", "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                 "-frag_duration", "1000000", "-f", "mp4", "pipe:1"],
                check=True, timeout=180, stdout=stream,
            )
    except (OSError, subprocess.SubprocessError):
        target.unlink(missing_ok=True)
        raise
    raw.unlink()


def bev(a_path, b_path, params, out):
    import cv2
    import numpy as np

    cv2.setNumThreads(2)
    source = SOURCES / "sift_bev"
    sys.path[:0] = [str(source / "innovation"), str(source / "ori")]
    from adaptive_sift import extract
    from bev import project, read_pcd, stitch
    from compare_original import original_demo, original_features
    from evaluate import assess, reference
    from registration import match, robust_fit

    a_path = a_path or source / "sample/a.pcd"
    b_path = b_path or source / "sample/b.pcd"
    sample_dir = source / "sample"
    is_sample = all(path.resolve().is_relative_to(sample_dir.resolve()) for path in (a_path, b_path))
    resolution = 0.15
    a, b = (project(read_pcd(path), resolution, 60.) for path in (a_path, b_path))
    with ThreadPoolExecutor(max_workers=1) as executor:
        baseline = executor.submit(original_features, [a, b])
        key_a = extract(a.image, window=int(params["window"]), resolution=resolution)
        key_b = extract(b.image, window=int(params["window"]), resolution=resolution)
        baseline_a, baseline_b = baseline.result()
    x0, y0, h0, mask0 = original_demo(baseline_b, baseline_a)
    x1, y1 = match(key_b, key_a)
    h1, mask1 = robust_fit(x1, y1, resolution)
    gt = reference(a_path, b_path) if is_sample else None
    save_image(out / "input_bev.png", np.hstack((a.image, b.image)))
    visuals = [{"title": "输入 BEV｜左 A，右 B", "file": "input_bev.png"}]
    rows = []
    for name, key, first, second, x, y, h, mask in (
        ("原版", "original", baseline_a, baseline_b, x0, y0, h0, mask0),
        ("改进版", "improved", key_a, key_b, x1, y1, h1, mask1),
    ):
        paired = cv2.cvtColor(np.hstack((a.image, b.image)), cv2.COLOR_GRAY2BGR)
        for pa, pb in zip(y[mask], x[mask]):
            cv2.line(paired, tuple(np.rint(pa).astype(int)),
                     tuple(np.rint(pb + [a.image.shape[1], 0]).astype(int)),
                     (85, 220, 70), 1, cv2.LINE_AA)
        save_image(out / f"{key}_matches.png", paired)
        visuals.append({"title": f"{name}｜几何内点", "file": f"{key}_matches.png"})
        if h is not None:
            wb = cv2.warpPerspective(b.image, h, a.image.shape[::-1])
            overlay = np.dstack([a.image, cv2.addWeighted(a.image, .7, wb, .3, 0), wb])
            save_image(out / f"{key}_overlay.png", overlay)
            visuals.append({"title": f"{name}｜同画布对齐", "file": f"{key}_overlay.png"})
        result = assess(a, b, x, y, mask, h, gt, key == "original")
        rows.append([name, len(first[0]), len(second[0]), len(x), int(mask.sum()),
                     result["correct_inliers"], result["median_warp_m"]])
    if h1 is not None:
        mosaic, _, _ = stitch(a.image, b.image, h1)
        save_image(out / "mosaic.png", mosaic)
        visuals.append({"title": "改进版｜扩展画布拼接", "file": "mosaic.png"})
    notes = [
        "原版使用 PythonSIFT、FLANN、比率检验和 RANSAC 单应估计。",
        "改进版采用局部纹理阈值、米制描述子、双向匹配和 SE(2) 刚体配准。",
    ]
    if not is_sample:
        notes.append("上传点云没有标注相对位姿，真值列显示为缺失。")
    return {"images": visuals, "notes": notes, "tables": [
        {"title": "本次点云配准", "columns": ["版本", "关键点 A", "关键点 B", "候选匹配",
          "几何内点", "真值正确内点", "中位投影误差（m）"], "rows": rows},
    ]}


@lru_cache(maxsize=1)
def yolo_type():
    source = SOURCES / "yolo11"
    sys.path.insert(0, str(source))
    os.environ["YOLO_CONFIG_DIR"] = str(SUPPORT / "cache/yolo11")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO
    return YOLO


@lru_cache(maxsize=2)
def yolo_model(weight, version):
    return yolo_type()(str(weight))


def yolo11(a_path, params, out):
    import numpy as np
    import torch

    torch.set_num_threads(4)

    frame = image(a_path or SAMPLES / "extension/yolo11.jpg")
    save_image(out / "source.png", frame)
    visuals = [{"title": "输入图像", "file": "source.png"}]
    counts, detections = [], []
    for key, label in (("original", "原版"), ("improved", "改进版")):
        weight = WEIGHTS / f"yolo11/{key}.pt"
        stat = weight.stat()
        model = yolo_model(weight, (stat.st_mtime_ns, stat.st_size))
        pred = model.predict(frame.copy(), imgsz=640, conf=params["confidence"], iou=params["nms"],
                             device="cpu", verbose=False)[0]
        save_image(out / f"{key}.png", pred.plot())
        visuals.append({"title": f"{label}｜检测结果", "file": f"{key}.png"})
        counts.append([label, len(pred.boxes)])
        for box, label_id, conf in zip(pred.boxes.xyxy.tolist(), pred.boxes.cls.tolist(),
                                       pred.boxes.conf.tolist()):
            detections.append([label, pred.names[int(label_id)], round(conf, 4),
                               ", ".join(map(str, np.round(box, 1)))])
    return {"images": visuals, "notes": [
        "两版使用相同 YOLO11n 推理架构与阈值。改进版训练时在浅层特征上增加相位一致性约束。",
    ], "tables": [
        {"title": "本次检测", "columns": ["版本", "目标数"], "rows": counts},
        {"title": "检测框", "columns": ["版本", "类别", "置信度", "XYXY"], "rows": detections},
    ]}


def fall(a_path, out):
    source = SOURCES / "fall_detector"
    a_path = a_path or SAMPLES / "extension/fall.mp4"
    raw = out / "skeleton_raw.mp4"
    scores = out / "scores.csv"
    subprocess.run([
        sys.executable, str(source / "demo.py"), "--source", str(a_path), "--device", "cpu",
        "--checkpoint", str(WEIGHTS / "fall/best.pt"),
        "--pose-model", str(WEIGHTS / "fall/pose_landmarker_full.task"),
        "--save", str(raw), "--scores", str(scores), "--no-display",
    ], check=True, cwd=source, timeout=540)
    browser_video(raw, out / "skeleton.mp4")
    with scores.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    alarms = [float(row["time_s"]) for row in rows if row["alarm_started"] == "1"]
    return {
        "videos": [{"title": "姿态骨架与告警", "file": "skeleton.mp4"}],
        "files": [{"title": "下载逐时刻分数 CSV", "file": "scores.csv"}],
        "metrics": {"有效决策": sum(bool(row["score_normal"]) for row in rows), "报警次数": len(alarms)},
        "plots": [{"title": "跌倒中与跌倒后概率之和", "kind": "line",
                   "x": [round(float(row["time_s"]), 3) for row in rows],
                   "series": [{"name": "检测分数", "values": [
                       round(float(row["score_fall"]) + float(row["score_fallen"]), 4)
                       if row["score_fall"] else None for row in rows]},
                       {"name": "阈值 0.94", "values": [0.94] * len(rows)}]}],
        "tables": [{"title": "本视频告警", "columns": ["序号", "触发时刻（s）"],
                    "rows": [[i, round(t, 3)] for i, t in enumerate(alarms, 1)]}],
    }


def motion(lab, a_path, params, out):
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    sys.path.insert(0, str(SOURCES / "motion_labs/support"))
    import torch
    import engine

    def encode_lab_video(raw):
        raw = Path(raw)
        target = raw.with_name(raw.stem.removesuffix("_raw") + ".mp4")
        browser_video(raw, target)
        return target

    engine.encode_video = encode_lab_video
    torch.set_num_threads(4)
    bundled_pose = SAMPLES / "motion/06-pose.mp4"
    keypoints = SAMPLES / "motion/06-keypoints.json" if lab == "06" and a_path in (None, bundled_pose) else None
    a_path = a_path or {
        "01": SAMPLES / "motion/01-person-1.jpg", "02": SAMPLES / "motion/02-person-2.jpg",
        "03": SAMPLES / "motion/03-archery.mp4", "04": SAMPLES / "motion/04-vtest.mp4",
        "06": SAMPLES / "motion/06-pose.mp4", "07": SAMPLES / "motion/07-vtest.mp4",
    }.get(lab)
    bundle = out / "motion"
    options = dict(input_path=a_path, device="cpu", max_frames=int(params.get("frames", 0)),
                   keypoints=keypoints, notebook=params.get("notebook"))
    report = engine.run(lab, output_dir=bundle, **options)
    info = report["summary"]
    names = {"frames": "帧数", "items": "处理项", "people_item_detections": "人体检测数",
             "input_frames": "输入帧", "output_frames": "输出帧", "joints": "关节点",
             "unique_track_ids": "轨迹 ID", "track_rows": "轨迹记录", "total_figures": "图表数",
             "duration_s": "时长（秒）", "people": "人体数"}
    result = {
        "images": [{"title": f"算法输出 {i}", "file": path.relative_to(out).as_posix()}
                   for i, path in enumerate(sorted(p for p in bundle.rglob("*")
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                       and "input" not in p.relative_to(bundle).parts), 1)],
        "videos": [{"title": "处理结果视频", "file": path.relative_to(out).as_posix()}
                   for path in sorted(bundle.glob("*.mp4")) if path.name != "input_clip.mp4"],
        "files": [{"title": f"下载 {path.name}", "file": path.relative_to(out).as_posix()}
                  for path in sorted(bundle.glob("*.csv"))],
        "metrics": {label: info[key] for key, label in names.items() if isinstance(info.get(key), (int, float))},
    }
    if lab == "03":
        predictions = read_json(bundle / "predictions.json")
        result["tables"] = [{"title": "I3D 动作概率", "columns": ["类别", "概率"],
                             "rows": [[row["label"], round(row["probability"], 4)] for row in predictions]}]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode")
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=Path)
    parser.add_argument("--second", type=Path)
    args = parser.parse_args()
    out = args.out
    params = read_json(out / "params.json")
    if args.mode == "bev":
        result = bev(args.first, args.second, params, out)
    elif args.mode == "yolo11":
        result = yolo11(args.first, params, out)
    elif args.mode == "fall":
        result = fall(args.first, out)
    else:
        result = motion(args.mode, args.first, params, out)
    (out / "extended.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
