"""
Implementation of Variational Continual Learning (VCL) as per Nguyen et al. (2018) [arXiv:1710.10628v3]

In this implementation, we use a Mean Field Gaussian approximation (i.e. a Gaussian with a diagonal covariance
matrix).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call
from torch.utils.data import ConcatDataset, DataLoader, random_split

from turn_and_face_the_strange.algorithms.algorithm import VariationalAlgorithm


class VCL(VariationalAlgorithm):
    """Implementation of Variational Continual Learning (VCL)."""

    def __init__(
        self,
        model: nn.Module,
        dataloader_dict: dict[DataLoader],
        *,
        lr: float = 1e-3,
        coreset_number: int | None = None,
        coreset_fraction: float | None = None,
    ):
        """Initialization function for VCL algorithm.

        @param model:            The model to be optimized using VCL.
        @param dataloaders:      List of dataloader objects, one per task, used to optimize the model.
        @lr:                     Learning rate for descent on mu and sigma (note: **NOT** the model parameters.)
        @param coreset_fraction: Fraction of the dataset that will be left in the coreset.
        """
        super().__init__(model=model, dataloader_dict=dataloader_dict)

        self.lr = lr
        self.coreset_fraction = coreset_fraction
        self.coreset_number = coreset_number

        if coreset_fraction is None and coreset_number is None:
            raise ValueError(
                "Error: must specify coreset size as either a fraction of the dataset or in absolute terms."
            )

        # Initialize empty coreset
        self.coreset = None

        self._initialize_distribution()

    def _initialize_distribution(self) -> None:
        """Initialize distribution to Gaussian with 0 mean and unit variance."""

        # Initialize means and variances
        self.mus = [
            torch.full_like(input=p.data, fill_value=0, requires_grad=True)
            for p in self.model.parameters()
        ]
        self.vs = [
            torch.full_like(input=p.data, fill_value=1, requires_grad=True)
            for p in self.model.parameters()
        ]

        # Initialize cache; these will be used to keep track of distribution params from previous tasks
        # which we will use to calculate the KL divergence.
        self.mus_cached = [
            torch.full_like(input=p.data, fill_value=0, requires_grad=True)
            for p in self.model.parameters()
        ]
        self.vs_cached = [
            torch.full_like(input=p.data, fill_value=1, requires_grad=True)
            for p in self.model.parameters()
        ]

    def _update_coreset(self, addition: DataLoader) -> None:
        """Updates the VCL coreset containing examples from previous datasets.

        @param addition: Dataloader object containing additional data from new task
                         to be added to the coreset.
        """
        self.coreset = DataLoader(
            ConcatDataset([self.coreset.dataset, addition.dataset])
        )

    def _update_dist_params(self, loss: torch.Tensor) -> None:
        """Updates the mean and variance of parameters for the distribution.

        @param loss: The total loss (ce + kld) for the batch.
        """

        # Calculate gradient wrt mu and sigma and then do stochastic gradient descent.
        for i, _ in enumerate(self.model.parameters()):
            dL_dmu = torch.autograd.grad(loss, self.mus[i])
            dL_dv = torch.autograd.grad(loss, self.vs[i])

            self.mus[i] -= self.lr * dL_dmu
            self.vs[i] -= self.lr * dL_dv

    def _update_parameter_cache(self):
        """At the end of each task, update the cache to store the present values of mu, sigma"""
        self.mus_cached = self.mus
        self.vs_cached = self.vs

    def _get_mc_cross_entropy_estimate(
        self, imgs: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Monte carlo estimate for cross-entropy loss for m samples of the weights."""
        ce = torch.tensor([0.0])
        for _ in range(self.mc_weight_sample_no):
            self._sample_network_weights()
            logits = functional_call(self.model, self.params, imgs)
            ce += F.cross_entropy(logits, labels) * self.mc_weight_sample_no**-1

        return ce

    def _calculate_kld(self) -> torch.Tensor:
        """KL Divergence between the current distribution, q_t, and the distribution obtained
        after training on the previous task, q_t-1."""

        kld = -0.5 * torch.sum(
            1
            + torch.log(self.vs / self.vs_cached)
            - self.vs / self.vs_cached
            - ((self.mus - self.mus_cached) ** 2 / self.vs_cached)
        )
        return kld

    def _train_single_task(
        self, n_epochs: int, dataloader: DataLoader, task_idx: int, device
    ):
        """Performs optimization on a single task in the CL curriculum.

        @param n_epochs:   Number of epochs for which we perform optimization.
        @param dataloader: Dataloader object containing the data for the current run. This will include
                           the coreset in addition to data from the new task.
        @param task_idx:   Integer index used to keep track of which task we are on.
        @param device:     Device onto which we cast cata (images, labels.)
        """
        for epoch in range(1, n_epochs + 1):
            epoch_loss = 0.0
            for imgs, labels in dataloader:
                imgs.to(device)
                labels.to(device)

                # Loss = -ELBO
                ce = self._get_mc_cross_entropy_estimate(imgs=imgs, labels=labels)
                kld = self._calculate_kld()
                loss = ce + kld
                self._update_dist_params(loss)
                epoch_loss += loss.item()

            if epoch == 1 or epoch % 5 == 0:
                print(f"Loss at epoch {epoch}, task {task_idx}: {epoch_loss}")

    def _prep_data(self, d_t_minus_coreset: DataLoader, batch_size: int) -> DataLoader:
        """Combines two dataloaders into a single dataloader, which is so groundbreaking I can't even say.

        @param d_t_minus_coreset: Dataloader containing some data from the latest task, minus
                                  whatever data was added to the coreset.
        @param batch_size:        Size of the batch for this new dataloader.
        """
        concatenated_dataset = ConcatDataset(d_t_minus_coreset.dataset, self.coreset)
        concatenated_loader = DataLoader(concatenated_dataset, batch_size=batch_size)
        return concatenated_loader

    def _partition_loader(
        self, dataloader: DataLoader
    ) -> tuple[DataLoader, DataLoader]:
        r"""Partitions a dataloader into two parts:

        D_t -> C' + D_t \ C' = C' + D_t_minus_coreset
        where C' will be added to the VCL coreset, and D_t_prime will be used to train on the task.

        @param dataloader: Dataloader containing all training data for a new task.
        """

        full_dataset = dataloader.dataset

        fraction = (
            self.coreset_fraction
            if self.coreset_fraction is not None
            else self.coreset_number / len(full_dataset)
        )

        if not 0 < fraction < 1:
            raise ValueError(
                f"Error: fraction must be value between 0 and 1, got {fraction}"
            )

        d_t_minus_coreset_dataset, coreset_addition_dataset = random_split(
            dataset=full_dataset,
            lengths=[1 - fraction, fraction],
        )

        return DataLoader(d_t_minus_coreset_dataset), DataLoader(
            coreset_addition_dataset
        )

    def run_continual_learning_loop(self, epochs_per_task: int, device) -> None:
        """Runs the continual learning curriculum, performing optimization across all tasks.

        @param epochs_per_task: Number of epochs of optimization performed for each task in the curriculum.
        @param device:          Device onto which we cast data (images, labels)
        """
        for i, d_loader in self.dataloader_dict.items():
            d_t_minus_coreset, coreset_addition = self._partition_loader(d_loader)

            d_loader_prime = self._prep_data(
                d_t_minus_coreset, batch_size=d_loader.batch_size
            )

            # Add heldout data to coreset
            self._update_coreset(coreset_addition)

            self._train_single_task(
                n_epochs=epochs_per_task,
                dataloader=d_loader_prime,
                task_idx=i,
                device=device,
            )

            # Need to keep track of distribution parameters from previous task.
            self._update_parameter_cache()
