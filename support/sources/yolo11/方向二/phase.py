"""Training-only phase regularization of existing YOLO11 stride-two convolutions."""

import torch

from ultralytics.nn.tasks import DetectionModel


def phase_sums(w):
    """Sum corners, vertical pair, horizontal pair and center, independently per channel pair."""
    return torch.stack(
        (w[..., ::2, ::2].sum((-2, -1)), w[..., ::2, 1].sum(-1), w[..., 1, ::2].sum(-1), w[..., 1, 1]), -1
    )


class PhaseModel(DetectionModel):
    """YOLO11 detector with a weight-only phase penalty, retaining the original inference path."""

    def configure(self, layers, fraction=0.5, gain=1.0):
        """Select downsampling layers, output-channel share and loss scale."""
        self.phase_layers = layers
        self.phase_fraction = fraction
        self.phase_gain = gain
        for i in layers:
            conv = self.model[i].conv
            if conv.kernel_size != (3, 3) or conv.stride != (2, 2):
                raise ValueError(f"Layer {i} is not a 3x3 stride-2 convolution")

    def phase_loss(self):
        """Average squared phase imbalance over selected kernels and then layers."""
        penalties = []
        for i in self.phase_layers:
            weight = self.model[i].conv.weight
            selected = weight[: round(len(weight) * self.phase_fraction)].float()
            groups = phase_sums(selected)
            penalties.append((groups - groups.mean(-1, keepdim=True)).square().sum(-1).mean())
        return self.phase_gain * torch.stack(penalties).mean()

    def loss(self, batch, preds=None):
        """Use the same batch scaling and logging convention as the detector."""
        loss, items = super().loss(batch, preds)
        penalty = self.phase_loss()
        items["phase_loss"] = penalty.detach()
        return torch.cat((loss, (penalty * len(batch["img"])).view(1))), items


VARIANTS = {
    "baseline": (DetectionModel, {}),
    "p1": (PhaseModel, {"layers": (0,)}),
    "p2": (PhaseModel, {"layers": (1,)}),
    "p3": (PhaseModel, {"layers": (3,)}),
    "p2_p3": (PhaseModel, {"layers": (1, 3)}),
    "p2_p3_all": (PhaseModel, {"layers": (1, 3), "fraction": 1.0}),
    "p4_p5": (PhaseModel, {"layers": (5, 7)}),
}
