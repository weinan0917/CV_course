"""Small CPU smoke test for the YOLO v1 teaching repository.
It loads one generated-shapes sample, performs one forward/loss pass, and
saves the labelled input image. It is intended as a first run before training.
"""
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import ToTensor

import config
from dataset import Dataset
from model import Yolo
from loss import YoloLoss

config.device = 'cpu'
config.num_workers = 0
config.pin_memory = False
dataset = Dataset('shape', 'test.csv', transform=lambda image, boxes: (ToTensor()(image), boxes))
image, target = dataset[0]
model = Yolo().to('cpu').eval()
with torch.no_grad():
    output = model(image.unsqueeze(0))
loss, box_loss, obj_loss, noobj_loss, class_loss = YoloLoss()(output, target.unsqueeze(0))
source = Image.open(Path('dataset') / 'shape' / 'images' / '9000.png').convert('RGB')
draw = ImageDraw.Draw(source)
for gx in range(config.S):
    for gy in range(config.S):
        cell = target[gx, gy]
        if float(cell[config.C]) == 0:
            continue
        _, cx, cy, w, h = [float(v) for v in cell[config.C:config.C + 5]]
        cx = (gx + cx) / config.S
        cy = (gy + cy) / config.S
        x1, y1 = (cx - w / 2) * source.width, (cy - h / 2) * source.height
        x2, y2 = (cx + w / 2) * source.width, (cy + h / 2) * source.height
        draw.rectangle((x1, y1, x2, y2), outline='red', width=3)
source.save('demo_labelled.png')
print('device=cpu')
print('input_shape=', tuple(image.shape), 'output_shape=', tuple(output.shape))
print('loss=', float(loss), 'box_loss=', float(box_loss), 'class_loss=', float(class_loss))
print('saved demo_labelled.png')
