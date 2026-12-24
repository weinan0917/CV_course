import json
import sys
import argparse
from pathlib import Path

SUPPORT = Path(__file__).resolve().parent
ROOT = SUPPORT.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from darknet import YoloNet
from utils import postprocessing


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """Read Windows paths containing non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


cv2.imread = imread_unicode


WEIGHTS = ROOT / "weights" / "yolov3.weights"


def main():
    parser = argparse.ArgumentParser(description="YOLO v3 inference helper")
    parser.add_argument("--image", required=True, type=Path,
                        help="path to one input image (CVAT data is supplied separately)")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--out-dir", type=Path, default=SUPPORT / "outputs")
    args = parser.parse_args()
    image_path = args.image.resolve()
    weights_path = args.weights.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    original = image.copy()
    rgb = cv2.cvtColor(cv2.resize(image, (416, 416)), cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1).div(255).unsqueeze(0)

    net = YoloNet(416, numClass=80).to(device)
    net.loadWeight(str(weights_path), format="darknet")
    net.eval()
    with torch.no_grad():
        outputs = net(tensor, None)
        detections = postprocessing(torch.cat(outputs, 1), 80, obj_conf_thr=0.25,
                                    nms_thr=0.45, is_eval=False, use_nms=True)[0]

    result = []
    if len(detections):
        sx, sy = original.shape[1] / 416, original.shape[0] / 416
        for row in detections.tolist():
            x1, y1, x2, y2, obj, score, cls = row
            box = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
            result.append({"class_id": int(cls), "confidence": round(float(score), 6), "box_xyxy": box})
            cv2.rectangle(original, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(original, f"class_{int(cls)} {score:.3f}", (box[0], max(15, box[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    output_image = out_dir / "yolov3_prediction.jpg"
    output_json = out_dir / "yolov3_prediction.json"
    ok, encoded = cv2.imencode(".jpg", original)
    if not ok:
        raise RuntimeError("OpenCV could not encode the prediction image")
    encoded.tofile(str(output_image))
    output_json.write_text(json.dumps({"image": str(image_path), "count": len(result),
                                       "detections": result}, indent=2), encoding="utf-8")
    print("image", image_path)
    print("detections", len(result))
    print("saved_image", output_image)
    print("saved_json", output_json)


if __name__ == "__main__":
    main()
