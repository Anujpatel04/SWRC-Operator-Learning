import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LOSS_CONFIG

class PhysicsInformedLoss(nn.Module):

    def __init__(
        self,
        monotonicity_weight: float = LOSS_CONFIG["monotonicity_weight"],
        smoothness_weight: float = LOSS_CONFIG["smoothness_weight"],
        theta_min_weight: float = LOSS_CONFIG["theta_min_weight"],
    ):
        super().__init__()
        self.monotonicity_weight = monotonicity_weight
        self.smoothness_weight = smoothness_weight
        self.theta_min_weight = theta_min_weight
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred[:, 1:] - pred[:, :-1]
        second_diff = diff[:, 1:] - diff[:, :-1]
        return (
            self.mse(pred, target)
            + self.monotonicity_weight * F.relu(diff).mean()
            + self.smoothness_weight * (second_diff ** 2).mean()
            + self.theta_min_weight * F.relu(-pred).mean()
        )

class ThetaSCeilingLoss(nn.Module):

    def __init__(self, theta_s_weight: float = 1.0):
        super().__init__()
        self.curve_loss = PhysicsInformedLoss()
        self.theta_s_weight = theta_s_weight

    def forward(self, outputs, target: torch.Tensor) -> torch.Tensor:
        theta, theta_s = outputs
        return (self.curve_loss(theta, target[:, :-1])
                + self.theta_s_weight * F.mse_loss(theta_s, target[:, -1:]))
