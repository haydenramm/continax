from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.utils.data import DataLoader


class Algorithm(ABC):
    """Base class for algorithms."""

    def __init__(self, model: nn.Module, dataloaders: list[DataLoader]):
        super().__init__()
        self.model = model
        self.dataloaders = dataloaders

    def run_continual_learning_loop(self, epochs_per_task: int, device) -> None:
        """Runs the continual learning loop across multiple tasks.

        @param epochs_per_task: The number of epochs of gradient descent which we will perform on each task.
        @param device: Either GPU via cuda or the cpu depending on availability.
        """

        for i, d_loader in enumerate(self.dataloaders):
            self._train_single_task(
                n_epochs=epochs_per_task, dataloader=d_loader, task_idx=i, device=device
            )

    @abstractmethod
    def _train_single_task(self, n_epochs, dataloader, task_idx, device):
        pass


class VariationalAlgorithm(Algorithm, ABC):
    """Base class for variational algorithms that define a distribution over"""

    def __init__(self, model, dataloaders):
        super().__init__(model, dataloaders)
        self._initialize_distribution()

    def _sample_network_weights(self) -> None:
        """Uses the reparametrization trick to sample network weights and perform backprop"""
        for i, p in enumerate(self.model.parameters()):
            p_sample = self.mus[i] + torch.sqrt(self.vs[i]) * torch.randn_like(p.data)
            assert p_sample.shape == p.data.shape
            p.data = p_sample

    @abstractmethod
    def _initialize_distribution(self) -> None:
        pass

    @abstractmethod
    def _update_dist_params(self) -> None:
        pass
