from typing import List, Tuple, Union

import numpy as np
import torch

from .network import SoilHydraulicNN

class EnsembleModel:
    def __init__(self, models: List[SoilHydraulicNN]):
        self.models = models
        self.n_models = len(models)

    def predict(
        self,
        X: np.ndarray,
        device: torch.device = torch.device("cpu"),
        return_std: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        X_tensor = torch.FloatTensor(X).to(device)
        predictions = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                predictions.append(model(X_tensor).cpu().numpy())

        predictions = np.array(predictions)
        mean_pred = predictions.mean(axis=0)
        if return_std:
            return mean_pred, predictions.std(axis=0)
        return mean_pred

    def predict_theta_s(self, X: np.ndarray, device: torch.device = torch.device("cpu")) -> np.ndarray:

        X_tensor = torch.FloatTensor(X).to(device)
        return np.mean([m.eval().predict_theta_s(X_tensor).cpu().numpy() for m in self.models], axis=0)

    def __len__(self) -> int:
        return self.n_models

    def __repr__(self) -> str:
        return f"EnsembleModel(n_models={self.n_models})"
