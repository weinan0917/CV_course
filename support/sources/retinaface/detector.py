"""Reusable RetinaFace inference using this repository's model and decoders."""
from pathlib import Path
import cv2
import numpy as np
import torch
from data import cfg_mnet
from models.retinaface import RetinaFace
from layers.functions.prior_box import PriorBox
from utils.box_utils import decode, decode_landm
from utils.nms.py_cpu_nms import py_cpu_nms


class Detector:
    def __init__(self, weights=None, confidence=0.6, nms=0.4, device='cpu'):
        self.device = torch.device(device)
        if self.device.type == 'cpu':
            torch.set_num_threads(4)
        self.cfg = dict(cfg_mnet, pretrain=False)
        self.confidence, self.nms = confidence, nms
        self.model = RetinaFace(cfg=self.cfg, phase='test')
        weights = weights or Path(__file__).parent / 'weights/mobilenet0.25_Final.pth'
        state = torch.load(str(weights), map_location='cpu', weights_only=True)
        state = state.get('state_dict', state)
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def detect(self, image):
        if image is None or image.ndim != 3:
            raise ValueError('Expected a BGR color image')
        h, w = image.shape[:2]
        tensor = torch.from_numpy((image.astype(np.float32) - (104, 117, 123)).astype(np.float32).transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        loc, conf, landmarks = self.model(tensor)
        priors = PriorBox(self.cfg, image_size=(h, w)).forward().to(self.device)
        boxes = decode(loc[0], priors, self.cfg['variance'])
        boxes *= torch.tensor([w, h, w, h], device=self.device)
        points = decode_landm(landmarks[0], priors, self.cfg['variance'])
        points *= torch.tensor([w, h] * 5, device=self.device)
        boxes, scores, points = boxes.cpu().numpy(), conf[0, :, 1].cpu().numpy(), points.cpu().numpy()
        chosen = np.where(scores >= self.confidence)[0]
        chosen = chosen[np.argsort(scores[chosen])[::-1][:5000]]
        if not len(chosen):
            return np.empty((0, 15), dtype=np.float32)
        dets = np.column_stack([boxes[chosen], scores[chosen]]).astype(np.float32)
        keep = py_cpu_nms(dets, self.nms)[:750]
        return np.column_stack([dets[keep], points[chosen][keep]])


def annotate(image, detections):
    result = image.copy()
    for d in detections:
        x1, y1, x2, y2 = np.rint(d[:4]).astype(int)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(result, '{:.4f}'.format(d[4]), (x1, max(15, y1)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
        for x, y in d[5:].reshape(5, 2):
            cv2.circle(result, (int(x), int(y)), 2, (255, 0, 255), -1)
    return result
