import torch
import torch.nn as nn

class SqueezeExcitation(nn.Module):
    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        self.excitation = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.excitation(x)

def _hidden_activation_module(name: str) -> nn.Module:
    n = (name or "relu").strip().lower()
    if n == "tanh":
        return nn.Tanh()
    return nn.ReLU()

class ResidualBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        expansion: int = 2,
        dropout: float = 0.2,
        activation: str = "relu",
    ):
        super().__init__()
        hidden_dim = dim * expansion

        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.se = SqueezeExcitation(dim)
        self.act = _hidden_activation_module(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        x = self.norm2(x)
        x = self.fc2(x)
        x = self.se(x)
        return x + residual
