from abc import ABC, abstractmethod

from torch import nn
from torch.utils.data import DataLoader


class Algorithm(ABC):
    """Base class for algorithms."""

    def __init__(self, model: nn.Module, dataloaders: list[DataLoader]):
        super().__init__()
        self.model = model
        self.dataloaders = dataloaders

    @abstractmethod
    def run_tasks(self):
        pass

    @abstractmethod
    def _run_single_task(self):
        pass


class VariationalAlgorithm(Algorithm, ABC):
    @abstractmethod
    def _sample_network_weights(self) -> None:
        pass

    @abstractmethod
    def _initialize_distribution(self) -> None:
        pass

    @abstractmethod
    def _update_dist_params(self) -> None:
        pass
