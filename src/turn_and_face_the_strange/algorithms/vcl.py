"""
Implementation of Variational Continual Learning (VCL) as per Nguyen et al. (2018) [arXiv:1710.10628v3]

In this implementation, we use a Mean Field Gaussian approximation (i.e. a Gaussian with a diagonal covariance
matrix).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from turn_and_face_the_strange.algorithms.algorithm import VariationalAlgorithm


class VCL(VariationalAlgorithm):
    """Implementation of Variational Continual Learning (VCL)."""

    def __init__(self, model: nn.Module, dataloaders: list[DataLoader]):
        super().__init__(model=model, dataloaders=dataloaders)

        self.model.parameters()

        # Initialize VCL with mean 0 and variance 1
        self._initialize_distribution()
        self.coreset = []

    def _initialize_distribution(self) -> None:
        """Initialize distribution to Gaussian with 0 mean and unit variance."""

        # Initialize means
        self.mus = [
            torch.full_like(input=p.data, fill_value=0) for p in self.model.parameters()
        ]

        # Inisitalize variances
        self.vs = [
            torch.full_like(input=p.data, fill_value=1) for p in self.model.parameters()
        ]

    def _get_gradients(self) -> None:
        pass

    def _update_coreset(self):
        raise NotImplementedError

    def _sample_network_weights() -> None:
        raise NotImplementedError

    def _update_dist_params(self):
        raise NotImplementedError

    def _train_single_task(self, n_epochs, dataloader, task_idx, device):
        for epoch in range(1, n_epochs + 1):
            epoch_loss = 0.0
            for imgs, labels in dataloader:
                imgs.to(device)
                labels.to(device)
                logits = self.model(imgs)

                # Loss = L_CE + L_EWC
                loss = F.cross_entropy(logits, labels)
                self._update_dist_params()
                epoch_loss += loss.item()

        if epoch == 1 or epoch % 5 == 0:
            print(f"Loss at epoch {epoch}, task {task_idx}: {epoch_loss}")

    def run_continual_learning_loop(self, epochs_per_task, device):
        for i, d_loader in enumerate(self.dataloaders):
            self._train_single_task(
                n_epochs=epochs_per_task, dataloader=d_loader, task_idx=i, device=device
            )

            self._update_coreset()
