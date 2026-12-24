import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from dataset import HORIZONS, ROOT
from vendor.motionbert.DSTformer import DSTformer


PRETRAINED = ROOT / "assets" / "motionbert_lite.bin"
PRETRAINED_SHA256 = "6a6ad0055c7ad50da083af0549a24c52ec1c21f89e440912645054d74be0a461"


def h36m_input(x):
    """Convert the causal MediaPipe cache to x, y, confidence in H36M joint order."""
    xy = x[..., :99].unflatten(-1, (33, 3))[..., :2]
    landmarks = torch.cat((xy, x[..., 198:231].unsqueeze(-1)), dim=-1)
    hips = landmarks[..., (23, 24), :]
    shoulders = landmarks[..., (11, 12), :]
    hip = hips.mean(dim=-2)
    shoulder = shoulders.mean(dim=-2)
    head = landmarks[..., (7, 8), :].mean(dim=-2)
    right_leg = landmarks[..., (24, 26, 28), :]
    left_leg = landmarks[..., (23, 25, 27), :]
    left_arm = landmarks[..., (11, 13, 15), :]
    right_arm = landmarks[..., (12, 14, 16), :]
    trunk = torch.stack((0.5 * (hip + shoulder), shoulder, landmarks[..., 0, :], head), dim=-2)
    motion = torch.cat((hip.unsqueeze(-2), right_leg, left_leg, trunk, left_arm, right_arm), dim=-2)
    # The cache measures positions in torso lengths. Place them in the encoder's normalized image range.
    confidence = motion[..., 2:3].clamp(0, 1)
    xy = (0.45 * motion[..., :2]).clamp(-1.5, 1.5)
    return torch.cat((torch.where(confidence >= 0.3, xy, 0.0), confidence), dim=-1)


def create_encoder():
    return DSTformer(dim_feat=256, dim_rep=512, depth=5, num_heads=8, mlp_ratio=4)


def load_pretrained_encoder(encoder, path):
    if not path.is_file():
        raise FileNotFoundError(f"MotionBERT-Lite weights missing: {path}. See the project README.")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != PRETRAINED_SHA256:
        raise ValueError("The MotionBERT-Lite weights differ from the pinned official checkpoint.")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    encoder.load_state_dict({k.removeprefix("module."): v for k, v in raw["model_pos"].items()})


class RiskHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pose = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(0.35), nn.Linear(1024, width), nn.GELU())
        self.motion = nn.Sequential(nn.LayerNorm(35), nn.Linear(35, max(8, width // 2)), nn.GELU())
        self.output = nn.Sequential(nn.Dropout(0.30), nn.Linear(width + max(8, width // 2), len(HORIZONS)))

    def forward(self, inputs):
        pose, motion = inputs.split((1024, 35), dim=-1)
        raw = self.output(torch.cat((self.pose(pose), self.motion(motion)), dim=-1))
        return torch.cat((raw[:, :1], raw[:, :1] + F.softplus(raw[:, 1:]).cumsum(1)), dim=1)


class MotionBERTForecaster(nn.Module):
    def __init__(self, input_dim, history, width):
        super().__init__()
        if input_dim != 237 or not 3 <= history <= 243:
            raise ValueError("MotionBERT-Lite needs the 237-feature MediaPipe cache and 3–243 history frames")
        self.encoder = create_encoder()
        self.encoder.requires_grad_(False).eval()
        self.risk_head = RiskHead(width)

    def load_pretrained(self, path):
        load_pretrained_encoder(self.encoder, path)

    def encode(self, x):
        # Attention can mix frames inside this window. At inference it ends at the current decision time.
        with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.is_cuda):
            embedding = self.encoder.get_representation(h36m_input(x)).float().mean(dim=2)
        segment = max(1, x.shape[1] // 3)
        recent = embedding[:, -segment:].mean(dim=1)
        change = recent - embedding[:, :segment].mean(dim=1)

        # Kalman hip motion, torso orientation, height and mean keypoint confidence.
        motion = torch.cat((x[..., -6:], x[..., 198:231].mean(dim=-1, keepdim=True)), dim=-1)
        physical = torch.cat((
            motion[:, -1], motion[:, -segment:].mean(dim=1), motion.mean(dim=1),
            motion.std(dim=1, unbiased=False), motion[:, -segment:].mean(dim=1) - motion[:, :segment].mean(dim=1),
        ), dim=-1)
        return torch.cat((recent, change, physical), dim=-1)

    def forward(self, x):
        return self.risk_head(self.encode(x))

