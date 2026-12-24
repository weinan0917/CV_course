import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
HORIZONS = (0.5, 1.0, 2.0)
MIN_LEAD = 0.12
FEATURE_VERSION = 1
SCENES = {
    "videoscoffeeroom01": "Coffee_room_01", "videoscoffeeroom02": "Coffee_room_02",
    "videoshome01": "Home_01", "videoshome02": "Home_02", "coffeeroom": "Coffee_room_02",
    "home": "Home_02", "lectureroom": "Lecture_room", "office": "Office",
}


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def video_index(root):
    indexed = defaultdict(list)
    for folder, activity in (("videos_ADL", "ADL"), ("videos_FALL", "Fall")):
        for source in ("Le2iadl", "Le2i", "GMDCSA24"):
            for file in sorted((root / folder / source).glob("*/*")):
                if file.suffix.lower() not in {".avi", ".mp4"}:
                    continue
                if source == "GMDCSA24":
                    group = re.fullmatch(r"(?:fall|adl)([1-4])", file.parent.name, re.I)
                    if group and file.stem.isdecimal():
                        key = f"Subject_{group[1]}/{activity}/{int(file.stem):02d}"
                        indexed[("GMDCSA24", key)].append(file)
                    continue
                scene = SCENES.get(re.sub(r"[^a-z0-9]", "", file.parent.name.lower()))
                number = re.fullmatch(r"video\s*\((\d+)\)", file.stem, re.I)
                if scene and number:
                    # These two ADL folders contain the continuation of the original numbered scene.
                    if file.parent.name.lower() == "home" and int(number[1]) <= 30:
                        scene = "Home_01"
                    indexed[("le2i", f"{scene}/video_{int(number[1])}")].append(file)
    return indexed


def match_annotations(root, include_segments=False):
    indexed = video_index(root)
    matched, rejected = [], []
    for source in ("le2i", "GMDCSA24"):
        grouped = defaultdict(list)
        with (ROOT / "data" / f"{source}.csv").open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                grouped[row["path"]].append(row)
        for key, rows in sorted(grouped.items()):
            video_id = f"{source}/{key}"
            videos = indexed.get((source, key), [])
            falls = [float(r["start"]) for r in rows if r["label"] == "1"]
            # Prefer an unambiguous copy from the corresponding activity folder.
            expected = "videos_FALL" if falls else "videos_ADL"
            preferred = [v for v in videos if v.relative_to(root).parts[0] == expected]
            videos = preferred or videos
            if len(videos) != 1 or (not falls and any(r["label"] == "2" for r in rows)):
                rejected.append({"id": video_id, "reason": "missing/ambiguous video or no observed onset"})
                continue
            match = {
                "id": video_id, "path": videos[0].relative_to(root).as_posix(),
                "group": f"{source}:{rows[0]['subject']}", "source": source,
                "onset": min(falls) if falls else None,
                "start": min(float(r["start"]) for r in rows),
                "stop": max(float(r["end"]) for r in rows),
            }
            if include_segments:
                match["segments"] = sorted(
                    (float(r["start"]), float(r["end"]), int(r["label"])) for r in rows
                    if float(r["end"]) > float(r["start"])
                )
            matched.append(match)
    return matched, rejected


def make_split(clips, seed):
    """Hold out people, with both sources represented in all three splits."""
    rng = np.random.default_rng(seed)
    selected = {}
    for source in sorted({clip["source"] for clip in clips}):
        groups = defaultdict(list)
        for clip in clips:
            if clip["source"] == source:
                groups[clip["group"]].append(clip)
        names = sorted(groups)
        if len(names) < 3:
            raise ValueError(f"{source}: need at least three subjects for train/val/test")
        counts = np.array([
            [sum(c["onset"] is None for c in groups[name]),
             sum(c["onset"] is not None and c["onset"] - c["start"] >= 1.9 for c in groups[name])]
            for name in names
        ])
        # Pick groups with comparable counts of normal clips and falls with usable history.
        n_holdout = max(1, round(len(names) * 0.2))
        target = np.array([0.60, 0.20, 0.20])[:, None] * counts.sum(axis=0)
        best = None
        best_loss = float("inf")
        for _ in range(1500):
            order = rng.permutation(len(names))
            candidate = (order[2 * n_holdout:], order[:n_holdout], order[n_holdout:2 * n_holdout])
            totals = np.array([counts[part].sum(axis=0) for part in candidate])
            if np.any(totals == 0):
                continue
            loss = (((totals - target) / np.maximum(target, 1)) ** 2).sum()
            if loss < best_loss:
                best, best_loss = candidate, loss
        if best is None:
            raise ValueError(f"{source}: could not split subjects with usable falls and ADL")
        for split, part in zip(("train", "val", "test"), best):
            selected.update({names[i]: split for i in part})
    return {split: [c for c in clips if selected[c["group"]] == split] for split in ("train", "val", "test")}

