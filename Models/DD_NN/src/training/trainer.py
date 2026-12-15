from typing import Dict, Literal, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader

from ..config import TRAINING_CONFIG
from .losses import PhysicsInformedLoss, ThetaSCeilingLoss
from .utils import mixup_data

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device = torch.device("cpu"),
        learning_rate: float = TRAINING_CONFIG["learning_rate"],
        weight_decay: float = TRAINING_CONFIG["weight_decay"],
        use_physics_loss: bool = True,
        use_mixup: bool = TRAINING_CONFIG["use_mixup"],
        mixup_alpha: float = TRAINING_CONFIG["mixup_alpha"],
        gradient_clip: float = TRAINING_CONFIG["gradient_clip"],
        optimizer_name: str = "adamw",
    ):
        self.model = model.to(device)
        self.device = device
        self.use_mixup = use_mixup
        self.mixup_alpha = mixup_alpha
        self.gradient_clip = gradient_clip

        self.theta_s_head = bool(getattr(model, "theta_s_ceiling", False))
        if self.theta_s_head:
            self.criterion = ThetaSCeilingLoss()
        else:
            self.criterion = PhysicsInformedLoss() if use_physics_loss else nn.MSELoss()

        opt_cls = optim.Adam if str(optimizer_name).strip().lower() == "adam" else optim.AdamW
        self.optimizer = opt_cls(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=15, min_lr=1e-6,
        )

        self.history: Dict[str, list] = {
            "train_loss": [], "val_loss": [],
            "train_rmse": [], "val_rmse": [],
            "learning_rate": [],
        }
        self.best_val_loss = float("inf")
        self.best_model_state = None

    def _curve(self, outputs):
        return outputs[0] if self.theta_s_head else outputs

    def _curve_target(self, y_batch):
        return y_batch[:, :-1] if self.theta_s_head else y_batch

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        all_preds, all_targets = [], []

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            if self.use_mixup and np.random.random() > 0.5:
                X_batch, y_batch = mixup_data(X_batch, y_batch, self.mixup_alpha)

            self.optimizer.zero_grad()
            outputs = self.model(X_batch, with_theta_s=True) if self.theta_s_head else self.model(X_batch)
            loss = self.criterion(outputs, y_batch)
            loss.backward()

            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clip)
            self.optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            all_preds.append(self._curve(outputs).detach().cpu().numpy())
            all_targets.append(self._curve_target(y_batch).cpu().numpy())

        avg_loss = total_loss / len(train_loader.dataset)
        rmse = np.sqrt(mean_squared_error(
            np.vstack(all_targets).flatten(), np.vstack(all_preds).flatten()
        ))
        return avg_loss, rmse

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_targets = [], []

        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            outputs = self.model(X_batch, with_theta_s=True) if self.theta_s_head else self.model(X_batch)
            loss = self.criterion(outputs, y_batch)

            total_loss += loss.item() * X_batch.size(0)
            all_preds.append(self._curve(outputs).cpu().numpy())
            all_targets.append(self._curve_target(y_batch).cpu().numpy())

        avg_loss = total_loss / len(val_loader.dataset)
        rmse = np.sqrt(mean_squared_error(
            np.vstack(all_targets).flatten(), np.vstack(all_preds).flatten()
        ))
        return avg_loss, rmse

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = TRAINING_CONFIG["num_epochs"],
        patience: int = TRAINING_CONFIG["patience"],
        verbose: bool = True,
        print_every: int = 25,
        early_stop_metric: Literal["val_loss", "val_rmse"] = "val_loss",
    ) -> Dict:
        patience_counter = 0
        best_monitor = float("inf")

        for epoch in range(num_epochs):
            train_loss, train_rmse = self.train_epoch(train_loader)
            val_loss, val_rmse = self.validate(val_loader)

            monitor_val = val_rmse if early_stop_metric == "val_rmse" else val_loss
            self.scheduler.step(monitor_val)

            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_rmse"].append(train_rmse)
            self.history["val_rmse"].append(val_rmse)
            self.history["learning_rate"].append(current_lr)

            if monitor_val < best_monitor:
                best_monitor = monitor_val
                self.best_val_loss = val_loss
                self.best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose and (epoch + 1) % print_every == 0:
                print(
                    f"Epoch {epoch+1}/{num_epochs}: "
                    f"Train RMSE={train_rmse:.4f}, "
                    f"Val RMSE={val_rmse:.4f}, "
                    f"LR={current_lr:.6f}"
                )

            if patience_counter >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch+1}")
                break

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        return self.history

    def get_model(self) -> nn.Module:
        return self.model
