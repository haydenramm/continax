from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.utils.data import DataLoader


class Algorithm(ABC):
    """Base class for algorithms."""

    def __init__(
        self, model: nn.Module, dataloader_dict: dict[int, DataLoader]
    ) -> None:
        """Initialization function for algorithms. All of our algorithms are structured the same basic way—
        they get (a) a model and (b) a list of dataloaders, one dataloader per task.

        There will be algorithm-specific deviations from this.
        """
        super().__init__()
        self.model = model
        self.dataloader_dict = dataloader_dict

    def run_continual_learning_loop(self, epochs_per_task: int, device) -> None:
        """Runs the continual learning loop across multiple tasks.

        @param epochs_per_task: The number of epochs of gradient descent which we will perform on each task.
        @param device:          Either GPU via cuda or the cpu depending on availability.
        """

        for i, d_loader in self.dataloader_dict.items():
            self._train_single_task(
                n_epochs=epochs_per_task, dataloader=d_loader, task_idx=i, device=device
            )

    @abstractmethod
    def _train_single_task(
        self, n_epochs: int, dataloader: DataLoader, task_idx: int, device
    ):
        """Function calling algorithm training on a single task.

        @param n_epochs:   Number of epochs for which we optimize on the single task.
        @param dataloader: Task-specific dataloader.
        @param task_idx:   Useful integer index to keep track of how many tasks we have performed.
        @param device:     Device onto which we cast our data and labels.
        """
        raise NotImplementedError


class VariationalAlgorithm(Algorithm, ABC):
    """Base class for variational algorithms that define a distribution over parameters."""

    def __init__(self, model: nn.Module, dataloader_dict: dict[int, DataLoader]):
        super().__init__(model, dataloader_dict)
        self._initialize_distribution()

    def _sample_network_weights(self) -> None:
        """Uses the reparametrization trick to sample network weights and perform backprop"""

        # Sample parameters from each layer via theta = mu + sigma * eps where
        # eps is drawn from a uniform Gaussian.
        self.params = {}
        for i, (name, weight) in enumerate(self.model.parameters()):
            sampled_param = self.mus[i] + torch.sqrt(self.vs[i]) * torch.randn_like(
                self.vs[i]
            )
            self.params[name] = sampled_param
            assert sampled_param.shape == weight.data.shape
        self.model.load_state_dict(state_dict=self.params)

    def _initialize_distribution(self):
        """We need m, mu, and sigma associated with each parameter. M is the biased estimate of the mean,
        mu is the estimate of the mean after bias correction. Sigma is the variance."""
        self.mus = {
            n: torch.full_like(input=p.data, fill_value=0)
            for n, p in self.model.named_parameters()
        }
        self.vs = {
            n: torch.full_like(input=p.data, fill_value=1 / self.delta)
            for n, p in self.model.named_parameters()
        }

    @abstractmethod
    def _update_dist_params(self) -> None:
        """For variational methods, we update the parameters of the distribution."""
        raise NotImplementedError
