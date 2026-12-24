from pathlib import Path
import sys

SUPPORT = Path(__file__).resolve().parent
ROOT = SUPPORT.parent
sys.path.insert(0, str(ROOT))

import torch

from darknet import YoloNet


OUT = SUPPORT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
CHECKPOINT = OUT / "yolov3_cpu_one_batch.pth"


def main():
    torch.manual_seed(0)
    net = YoloNet(64, numClass=1).cpu().train()
    optimizer = torch.optim.SGD(net.parameters(), lr=1e-4)
    image = torch.rand(1, 3, 64, 64)
    target = torch.zeros(1, 90, 5)
    target[0, 0] = torch.tensor([0.0, 0.5, 0.5, 0.25, 0.25])
    before = next(net.parameters()).detach().clone()
    loss = net(image, target)
    loss.backward()
    optimizer.step()
    changed = not torch.equal(before, next(net.parameters()).detach())
    torch.save(net.state_dict(), CHECKPOINT)
    reloaded = YoloNet(64, numClass=1).cpu()
    reloaded.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    print("loss", float(loss))
    print("parameter_updated", changed)
    print("checkpoint", CHECKPOINT)
    print("reload_ok", True)


if __name__ == "__main__":
    main()
