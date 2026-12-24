import argparse
import csv
import hashlib
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import HORIZONS, ROOT
from detector import DetectionAlarm, STARTUP_FRAMES, pose_window, usable_pose
from forecast import choose_device, load_model, usable_window
from pose import PoseFeatures, PoseReader, sampled_frames


EDGES = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
    (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32),
)


def overlay(frame, pose, state, status_line, alarm):
    height, width = frame.shape[:2]
    points = np.nan_to_num(pose[:, :2]) * [width, height]
    for a, b in EDGES:
        if min(pose[a, 3], pose[b, 3]) >= 0.4:
            cv2.line(frame, tuple(points[a].astype(int)), tuple(points[b].astype(int)), (210, 230, 85), 2)
    color = (65, 80, 245) if alarm else (235, 235, 235)
    cv2.rectangle(frame, (0, 0), (width, 54), (24, 27, 32), -1)
    cv2.putText(frame, state, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cv2.putText(frame, status_line, (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Run the fall detection demo on a video or webcam")
    parser.add_argument("--source", default="0", help="video file or camera index")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/detection/best.pt"))
    parser.add_argument("--pose-model", type=Path, default=ROOT / "assets" / "pose_landmarker_full.task")
    parser.add_argument("--horizon", type=float, choices=HORIZONS, default=2.0, help="forecast checkpoints only")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--save", type=Path, help="write an annotated MP4")
    parser.add_argument("--scores", type=Path, help="write decision timestamps and scores to CSV")
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()
    live = args.source.isdecimal()
    if live and args.no_display:
        parser.error("Use a display for webcam mode so you can stop it with Q")
    if not live and any(out and out.resolve() == Path(args.source).resolve() for out in (args.save, args.scores)):
        parser.error("Output path cannot overwrite the input video")
    if args.save and args.scores and args.save.resolve() == args.scores.resolve():
        parser.error("Use different paths for the annotated video and score CSV")
    cv2.setNumThreads(1)
    device = choose_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    detection = checkpoint.get("task") == "detection"
    config = checkpoint["settings"]
    if hashlib.sha256(args.pose_model.read_bytes()).hexdigest() != config["pose_sha256"]:
        parser.error("Use the MediaPipe pose model used to prepare the training cache")
    sample_hz, stride = config["sample_hz"], checkpoint["stride"]
    if detection:
        history = checkpoint["history"]
        first = STARTUP_FRAMES - 1
        threshold = checkpoint["threshold"]
        alarm_logic = DetectionAlarm(threshold, stride / sample_hz, checkpoint["consecutive"])
        score_names = ["score_normal", "score_fall", "score_fallen"]
        alert_label = "FALL DETECTED"
    else:
        history = checkpoint["model"]["history"]
        first = history - 1
        horizon_col = HORIZONS.index(args.horizon)
        threshold = checkpoint["thresholds"][horizon_col]
        score_names = [f"score_{h:g}s" for h in HORIZONS]
        alert_label = f"EARLY WARNING ({args.horizon:g}s)"
    features = PoseFeatures(kalman=config["kalman"])
    pose_history = deque(maxlen=history)
    validity = deque(maxlen=history)
    times = deque(maxlen=history)
    source = int(args.source) if live else args.source
    scores, consecutive, alarm = None, 0, False
    decisions, alerts = 0, 0
    with ExitStack() as stack:
        capture = cv2.VideoCapture(source)
        stack.callback(capture.release)
        if not capture.isOpened():
            raise ValueError(f"Cannot open source: {source}")
        reader = stack.enter_context(PoseReader(args.pose_model))
        writer = None
        if not args.no_display:
            stack.callback(cv2.destroyAllWindows)
        if args.scores:
            args.scores.parent.mkdir(parents=True, exist_ok=True)
            table = csv.writer(stack.enter_context(args.scores.open("w", newline="", encoding="utf-8")))
            table.writerow(["time_s", *score_names, "alarm", "alarm_started"])
        for i, (timestamp, frame) in enumerate(sampled_frames(capture, sample_hz, live=live)):
            pose = reader.read(frame, timestamp)
            x, valid = features.step(pose, timestamp, frame.shape[1] / frame.shape[0])
            pose_history.append(x)
            validity.append(valid)
            times.append(timestamp)
            if i >= first and (i - first) % stride == 0:
                usable = usable_pose if detection else usable_window
                scores = None
                if usable(np.asarray(validity), np.asarray(times), sample_hz):
                    with torch.inference_mode():
                        inputs = torch.from_numpy(pose_window(np.asarray(pose_history), history)[None]).to(device)
                        logits = model(inputs)
                        scores = (logits.softmax(-1) if detection else logits.sigmoid()).cpu().numpy()[0]
                    decisions += 1
                if detection:
                    score = float(scores[1:].sum()) if scores is not None else float("nan")
                    alarm, started = alarm_logic.step(score)
                else:
                    score = float(scores[horizon_col]) if scores is not None else float("nan")
                    consecutive = consecutive + 1 if score >= threshold else 0
                    started = not alarm and consecutive >= checkpoint["consecutive"]
                    alarm = consecutive >= checkpoint["consecutive"]
                if started:
                    alerts += 1
                    print(f"{timestamp:.3f}s  {alert_label}  score={score:.3f}", flush=True)
                if args.scores:
                    table.writerow([f"{timestamp:.6f}", *(scores if scores is not None else [""] * 3),
                                    int(alarm), int(started)])
            if args.save or not args.no_display:
                state = alert_label if alarm else "Monitoring" if scores is not None else "Waiting for usable pose"
                labels = ("Normal", "Falling", "Fallen") if detection else [f"{h:g}s" for h in HORIZONS]
                info = "" if scores is None else "  ".join(f"{label} {score:.2f}" for label, score in zip(labels, scores))
                overlay(frame, pose, state, info, alarm)
            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    fps = sample_hz if live else min(sample_hz, capture.get(cv2.CAP_PROP_FPS))
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise ValueError(f"Cannot write output video: {args.save}")
                writer.write(frame)
            if not args.no_display:
                cv2.imshow("Fall detection demo", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    print(f"Usable decisions: {decisions}, alarm episodes: {alerts}")


if __name__ == "__main__":
    main()

