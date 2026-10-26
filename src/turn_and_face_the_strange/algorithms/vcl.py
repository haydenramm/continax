"""
Implementation of Variational Continual Learning (VCL) as per Nguyen et al. (2018) [arXiv:1710.10628v3]

In this implementation, we use a Mean Field Gaussian approximation (i.e. a Gaussian with a diagonal covariance
matrix).
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, random_split

from turn_and_face_the_strange.algorithms.algorithm import VariationalAlgorithm


class VCL(VariationalAlgorithm):
    """Implementation of Variational Continual Learning (VCL)."""

    def __init__(
        self,
        model: nn.Module,
        dataloaders: list[DataLoader],
        lr: float,
        coreset_fraction: float,
    ):
        super().__init__(model=model, dataloaders=dataloaders)

        self.lr = lr
        self.coreset_fraction = coreset_fraction

        # Initialize VCL with mean 0 and variance 1
        self._initialize_distribution()
        self.coreset = None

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

        # Initialize cachce
        self.mus_cached = [
            torch.full_like(input=p.data, fill_value=0) for p in self.model.parameters()
        ]
        self.vs_cached = [
            torch.full_like(input=p.data, fill_value=1) for p in self.model.parameters()
        ]

    def _update_coreset(self, addition: DataLoader) -> None:
        """Updates the VCL coreset containing examples from previous datasets."""
        self.coreset = DataLoader(ConcatDataset(self.coreset.dataset, addition.dataset))

    def _update_dist_params(self, loss):
        for i, _ in enumerate(self.model.parameters()):
            dL_dmu = torch.autograd.grad(loss, self.mus[i])
            dL_dv = torch.autograd.grad(loss, self.vs[i])

            self.mus[i] -= self.lr * dL_dmu
            self.vs[i] -= self.lr * dL_dv

    def _update_parameter_cache(self):
        self.mus_cached = self.mus
        self.vs_cached = self.vs

    def _get_mc_cross_entropy_estimate(self, imgs, labels) -> torch.Tensor:
        ce = torch.tensor([0.0])
        for _ in range(self.mc_weight_sample_no):
            self._sample_network_weights()
            logits = self.model(imgs)
            ce += F.cross_entropy(logits, labels) * self.mc_weight_sample_no**-1
        return ce

    def _calculate_kld(self) -> torch.Tensor:
        kld = torch.tensor([0.0])
        for i in range(len(self.model.parameters())):
            kld += -0.5 * torch.sum(
                1
                + torch.log(self.vs[i] / self.vs_cached[i])
                - self.vs[i] / self.vs_cached[i]
                - ((self.mus[i] - self.mus_cached[i]) ** 2 / self.vs_cached[i])
            )
        return kld

    def _train_single_task(self, n_epochs, dataloader, task_idx, device):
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
        """Combines two dataloaders (?)"""
        concatenated_dataset = ConcatDataset(d_t_minus_coreset.dataset, self.coreset)
        concatenated_loader = DataLoader(concatenated_dataset, batch_size=batch_size)
        return concatenated_loader

    def _parition_loader(self, dataloader: DataLoader) -> tuple[DataLoader, DataLoader]:
        r"""Partitions a dataloader into two parts:

        D_t -> C' + D_t \ C' = C' + D_t_minus_coreset
        where C' will be added to the VCL coreset, and D_t_prime will be used to train on the task.
        """

        full_dataset = dataloader.dataset
        d_t_minus_coreset, coreset_addition = random_split(
            dataset=full_dataset,
            lengths=[1 - self.coreset_fraction, self.coreset_fraction],
        )

        return d_t_minus_coreset, coreset_addition
        raise NotImplementedError

    def run_continual_learning_loop(self, epochs_per_task, device):
        for i, d_loader in enumerate(self.dataloaders):
            d_t_minus_coreset, coreset_addition = self._parition_loader(d_loader)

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
