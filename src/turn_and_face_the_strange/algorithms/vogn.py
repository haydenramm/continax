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
"""

import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


class VOGNOptimizer:
    """VOGN optimizer itself. I know I have overloaded naming here, but I didn't expect to have to implement VOGN from scratch, by-hand."""

    def __init__(self, model: nn.Module, dataset_size: int):
        raise NotImplementedError

    def zero_grad(self):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError


class VOGN:
    """VOGN algorithm class, including training loops, etc."""

    def __init__(self, model: nn.Module, dataloaders: list[DataLoader]) -> None:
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

    def _train_single_task(
        self,
        n_epochs: int,
        dataloader: DataLoader,
        device,
        task_idx: int | str | None = None,
    ) -> None:
        optimizer = VOGNOptimizer(self.model, dataset_size=len(DataLoader.dataset))

        for epoch in range(1, n_epochs + 1):
            for imgs, labels in dataloader:
                imgs.to(device)
                labels.to(device)
                optimizer.zero_grad()
                logits = self.model(imgs)

                # Loss = L_CE + L_EWC
                loss = F.cross_entropy(logits, labels)

                loss.backward()
                optimizer.step()

            if epoch == 1 or epoch % 5 == 0:
                print(f"Loss at epoch {epoch}, task {task_idx}:")
