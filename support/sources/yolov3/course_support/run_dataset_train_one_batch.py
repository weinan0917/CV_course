import sys
import argparse
from pathlib import Path

SUPPORT = Path(__file__).resolve().parent
ROOT = SUPPORT.parent
sys.path.insert(0, str(ROOT))

import torch
import cv2
import numpy as np


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """Patch the original dataset's cv2.imread for Windows Unicode paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, flags) if data.size else None


cv2.imread = imread_unicode

from dataset import CVATDataset
from darknet import YoloNet
from transforms import Compose, IaaAugmentations, IaaLetterbox, ToTensor


def make_transform(dim):
    return Compose([IaaAugmentations([IaaLetterbox(dim)]), ToTensor()])


def main():
    parser = argparse.ArgumentParser(description="Train YOLO v3 for one CVAT batch")
    parser.add_argument("--images-dir", required=True, type=Path,
                        help="directory containing CVAT images")
    parser.add_argument("--annotation", required=True, type=Path,
                        help="CVAT XML annotation file")
    parser.add_argument("--out", type=Path,
                        default=SUPPORT / "outputs" / "yolov3_cvat_one_batch.pth")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset = CVATDataset(
        str(args.images_dir.resolve()),
        str(args.annotation.resolve()),
        batch_size=1,
        shuffle=False,
        cyclic=False,
        dim=(64, 64),
        trans_fn=make_transform,
    )
    sample = dataset[0]
    image = sample["img"].unsqueeze(0)
    target = sample["label"].unsqueeze(0)
    net = YoloNet(64, numClass=2).cpu().train()
    optimizer = torch.optim.SGD(net.parameters(), lr=1e-4)
    before = next(net.parameters()).detach().clone()
    loss = net(image, target)
    loss.backward()
    optimizer.step()
    changed = not torch.equal(before, next(net.parameters()).detach())
    torch.save(net.state_dict(), args.out)
    reloaded = YoloNet(64, numClass=2).cpu()
    reloaded.load_state_dict(torch.load(args.out, map_location="cpu"))
    print("dataset_images", len(dataset))
    print("image_shape", tuple(image.shape), "target_shape", tuple(target.shape))
    print("loss", float(loss))
    print("parameter_updated", changed)
    print("checkpoint", args.out.resolve())
    print("reload_ok", True)


if __name__ == "__main__":
    main()
