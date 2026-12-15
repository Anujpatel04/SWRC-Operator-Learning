import torch
import torch.nn as nn

from ..config import MODEL_CONFIG, STANDARD_SUCTIONS
from .components import ResidualBlock, _hidden_activation_module

class SoilHydraulicNN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = MODEL_CONFIG["hidden_dim"],
        num_blocks: int = MODEL_CONFIG["num_blocks"],
        dropout: float = MODEL_CONFIG["dropout"],
        activation: str = "relu",
        theta_s_ceiling: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.activation_name = (str(activation) or "relu").strip().lower()
        self.theta_s_ceiling = bool(theta_s_ceiling)

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            _hidden_activation_module(self.activation_name),
            nn.Dropout(dropout),
        )

        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout=dropout, activation=self.activation_name)
            for _ in range(num_blocks)
        ])

        self.output_norm = nn.LayerNorm(hidden_dim)

        self.register_buffer(
            "pf_values",
            torch.log10(torch.tensor(STANDARD_SUCTIONS, dtype=torch.float32)),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            _hidden_activation_module(self.activation_name),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            _hidden_activation_module(self.activation_name),
            nn.Linear(hidden_dim // 2, 1),
        )
        if self.theta_s_ceiling:
            self.theta_s_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, with_theta_s: bool = False):

        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        hidden = self.output_norm(x)

        B = hidden.shape[0]
        N = self.output_dim
        hidden_exp = hidden.unsqueeze(1).expand(-1, N, -1)
        pf = self.pf_values.unsqueeze(0).expand(B, -1).unsqueeze(-1)
        decoder_input = torch.cat([hidden_exp, pf], dim=-1)
        theta = torch.sigmoid(self.decoder(decoder_input).squeeze(-1))
        if not self.theta_s_ceiling:
            return theta

        theta_s = torch.sigmoid(self.theta_s_head(hidden))
        theta = theta_s * theta
        return (theta, theta_s) if with_theta_s else theta

    @torch.no_grad()
    def predict_theta_s(self, x: torch.Tensor) -> torch.Tensor:

        return self.forward(x, with_theta_s=True)[1].squeeze(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"SoilHydraulicNN(input_dim={self.input_dim}, "
            f"output_dim={self.output_dim}, "
            f"parameters={self.count_parameters():,})"
        )
