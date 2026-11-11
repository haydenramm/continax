"""
Implementation of the Variational Online Gauss-Newton (VOGN) algorithm
for training an exponential family distribution over model parameters
via natural gradient variational inference (NGVI).

Based on the work of ME Khan, K Osawa et al. in these papers:
[arXiv:1806.04854v3]
[arXiv:1906.02506v2]

Essentially, we are just performing an ADAM-esque gradient descent optimizer
to the natural parameters of a distribution, rather than performing (e.g.) ADAM
directly on the parameters of the model.

LEARNING RATE SCHEDULE, AS PER ADAM / VOGN PAPERS
- The VOGN paper by Osawa and Khan uses the same scheduler as ADAM.
- This schedule is

"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from turn_and_face_the_strange.algorithms.algorithm import VariationalAlgorithm


class VOGN(VariationalAlgorithm):
    def __init__(
        self,
        model: nn.Module,
        dataloader_dict: dict[DataLoader],
        *,
        alpha: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        mc_samples: int = 5,
        gamma: float = 1e-3,
        tau_init: float = 0.1,
        tau_final: float = 1,
        delta: float = 0.5,
        alpha_schedule: list[int] | None = None,
    ) -> None:
        """Initialization function for the VOGN optimizer.

        @param model:          The model whom we aim to optimize.
        @param dataloaders:    List of dataloader objects for each task.
        @param alpha:          The learning rate for gradient descent.
        @param beta1:          Momentum parameter for the mean gradients.
        @param beta2:          Momentum parameter for the variance estimate.
        @param mc_samples:     Number of stochastic samples of weights; an average over this number of
                               samples is the estimate of the gradient.
        @param gamma:          External damping factor, empirically observed to limit the step size.
        @param tau:            Tempering parameter for EMA variance updates.
        @param delta:          Prior precision estimate for weight distribution.
        @param alpha_schedule: Learning rate is decayed by factor of 10 at each epoch included
                               in the list.
        """

        super().__init__(model=model, dataloader_dict=dataloader_dict)

        self.alpha = alpha
        self.tau_init = tau_init
        self.tau_final = tau_final
        self.tau = tau_init
        self.delta = delta
        self.alpha_schedule = alpha_schedule
        self.beta1 = beta1
        self.beta2 = beta2
        self.gamma = gamma
        self.mc_samples = mc_samples
        self.delta = delta

    def _initialize_distribution(self):
        """We need m, mu, and sigma associated with each parameter. M is the biased estimate of the mean,
        mu is the estimate of the mean after bias correction. Sigma is the variance."""
        self.ms = [
            torch.full_like(input=p.data, fill_value=0) for p in self.model.parameters()
        ]
        self.mus = [
            torch.full_like(input=p.data, fill_value=0) for p in self.model.parameters()
        ]
        self.vs = [
            torch.full_like(input=p.data, fill_value=1 / self.delta)
            for p in self.model.parameters()
        ]

    def _decay_alpha(self):
        """Schedule for decaying learning rate; here, we decay learning rate by a factor of 10 each time."""
        self.alpha = self.alpha / 10

    def _move_tau(self, epoch: int, n_epochs: int):
        """Linearly scales up tau, the tempering parameter, over the course of the run.

        @param epoch:    The current epoch number.
        @param n_epochs: The total number of epochs over which descent will run.
        """
        self.tau = ((self.tau_final - self.tau_init) / n_epochs) * epoch + self.tau_init

    def _get_gradients(
        self, batch_loss: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Computes gradients and squared gradients with respect to the model parameters.

        @param batch_loss:             The total loss for the batch, as a tensor.
        @return avg_gradients:         Average of gradients obtained from monte carlo samples.
        @return avg_squared_gradients: Average of squared gradients for the GGN approximation.
        """

        avg_gradients = [torch.zeros_like(p.data) for p in self.model.parameters()]
        avg_squared_gradients = [
            torch.zeros_like(p.data) for p in self.model.parameters()
        ]

        # Gradients and squared gradients are averaged over multiple MC samples of the weights.
        for m in range(self.mc_samples):
            self._sample_network_weights()
            gradients = torch.autograd.grad(
                outputs=batch_loss, inputs=self.model.parameters()
            )
            for i in range(len(avg_gradients)):
                avg_gradients[i] += m**-1 * gradients[i]
                avg_squared_gradients[i] += m**-1 * gradients[i] ** 2

        return avg_gradients, avg_squared_gradients

    def _update_dist_params(
        self, gradients: list[torch.Tensor], squared_gradients: list[torch.Tensor]
    ) -> None:
        """Updates the parameters describing the distribution (mean and variance for the distribution over parameters).

        @param gradients:         Gradients from the batch, averaged over multiple MC samples.
        @param squared_gradients: Squared gradients from the batch, averaged over multiple MC samples.
        """

        # Scaled prior, using tempering parameter and dataset size.
        delta_twiddle = self.tau * self.delta * self.N**-1
        for i, m in enumerate(self.ms):
            # Update each biased mean estimate for every parameter.
            m = self.beta1 * m
            +(delta_twiddle * self.mus[i] + gradients[i])

        for i, s in enumerate(self.ss):
            # Update variance for each parameter.
            s = (1 - self.tau * self.beta2) * s
            +self.beta2 * squared_gradients

        for i, mu in enumerate(self.mus):
            # Update bias-corrected mean estimate for every parameter.
            mu = mu - self.alpha * self.ms[i] / (
                delta_twiddle + self.ss[i] + self.gamma
            )

    def _train_single_task(
        self,
        n_epochs: int,
        dataloader: DataLoader,
        device,
        task_idx: int | str | None = None,
    ) -> None:
        """Runs optimization for a single task.

        @param n_epochs:   Number of epochs over which optimization will be performed for the single task.
        @param dataloader: Dataloader containing data for the current task.
        @param device:     Device onto which we are casting data (imgs, labels)
        @param task_idx:   Integer index used to keep track of which task we are currently on.
        """
        self.N = len(dataloader.dataset)

        # Outer loop: each epoch involves cycling throught the whole dataset.
        for epoch in range(1, n_epochs + 1):
            epoch_loss = 0.0

            # Inner loop: each run of the loop is one batch.
            for imgs, labels in dataloader:
                imgs.to(device)
                labels.to(device)
                logits = self.model(imgs)

                # Loss = L_CE + L_EWC
                batch_loss = F.cross_entropy(logits, labels)

                # Perform optimization step on parameters mu, sigma
                self._update_dist_params(*self._get_gradients(batch_loss=batch_loss))

                epoch_loss += batch_loss.item()

            # Learning rate scheduler.
            if self.alpha_schedule is not None and epoch in self.alpha_schedule:
                self._decay_alpha()

            # Anneal tau towards final value.
            self._move_tau(epoch, n_epochs)

            if epoch == 1 or epoch % 5 == 0:
                print(f"Loss at epoch {epoch}, task {task_idx}: {epoch_loss}")
