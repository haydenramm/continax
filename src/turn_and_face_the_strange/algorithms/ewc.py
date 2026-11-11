"""
Implementation of Elastic Weight Consolidation (EWC) as per Kirkpatrick et al. (2017) [arXiv:1612.00796v2]
Using some help (with significant modifications) from Moskomule (https://github.com/moskomule/ewc.pytorch/tree/master)
"""

import torch
import torch.nn.functional as F
from nngeometry import FIM
from nngeometry.object.pspace import PMatDiag, PVector
from torch import nn
from torch.utils.data import DataLoader

from turn_and_face_the_strange.algorithms.algorithm import Algorithm


class EWC(Algorithm):
    def __init__(
        self, model: nn.Module, dataloader_dict: dict[DataLoader], *, lamda: float
    ):
        """Initialization function for Elastic Weight Consolidation.

        @param model: The model which we want to train via EWC.
        @param dataloaders: List of dataloaders, with one dataloader per task.
        @param lamda: Hyperparameter for balancing CE loss and regularization terms.
        """
        super().__init__(model=model, dataloaders=dataloader_dict)
        self.parameter_history: dict[str, PVector] = {}
        self.lamda = lamda
        self.fisher = self._diag_fisher()

    def _diag_fisher(self, loader: DataLoader, device) -> PMatDiag:
        """Calculates the (diagonal) Fisher information matrix for the parameters.

        @param loader: Dataloader object containing training data.
        @param device: Either GPU via cuda or the cpu depending on availability.
        """
        diag_fisher = FIM(
            model=self.model,
            loader=loader,
            variant="classif_logits",  # interpreting model output as logits.
            representation=PMatDiag,
        )
        diag_fisher.to(device)
        return diag_fisher

    def run_continual_learning_loop(self, epochs_per_task: int, device) -> None:
        """Runs the continual learning loop across multiple tasks.

        @param epochs_per_task: The number of epochs of gradient descent which we will perform on each task.
        @param device: Either GPU via cuda or the cpu depending on availability.
        """

        for i, d_loader in self.dataloader_dict.items():
            self._train_single_task(
                n_epochs=epochs_per_task, dataloader=d_loader, task_idx=i, device=device
            )

            # Store parameter values at end of task for future EWC objectives.
            self.parameter_history[i] = PVector.from_model(self.model)

    def regularization_penalty(self, loader: DataLoader, device) -> torch.Tensor:
        """Calculates the classic EWC regularization penalty term using the diagonal Fisher information matrix.

        @param loader: Dataloader object containing training set, used to calculate FIM.
        @param device: Either GPU via cuda or the cpu depending on availability.
        @returns: loss: Loss from regularization penalties.
        """
        loss = 0

        # Convert model weights to vector.
        w = PVector.from_model(self.model)

        # Get diagonal approximation of fisher matrix.
        fisher_diag = self._diag_fisher(loader=loader, device=device)
        for theta in self.parameter_history.values():
            # One regularization penalty per previous obtained value of theta.
            loss += fisher_diag.vTMv(w - theta)

        return loss

    def _train_single_task(
        self,
        n_epochs: int,
        dataloader: DataLoader,
        device,
        task_idx: str | int | None = None,
    ) -> None:
        """Performs optimization for a single task in the continual learning regimen.

        @param n_epochs: Number of epochs of gradient descent.
        @param dataloader: Dataloader object containing training data.
        @param device: Either GPU via cuda or CPU. Data will be loaded onto this device.
        @param task_idx: Label to index the task. This is entirely for our benefit.
        """

        optimizer = torch.optim.SGD(params=self.model.parameters())
        for epoch in range(1, n_epochs + 1):
            for imgs, labels in dataloader:
                imgs.to(device)
                labels.to(device)
                optimizer.zero_grad()
                logits = self.model(imgs)

                # Loss = L_CE + L_EWC
                loss = F.cross_entropy(logits, labels)
                loss += (
                    0.5
                    * self.lamda
                    * self.regularization_penalty(loader=dataloader, device=device)
                )

                loss.backward()
                optimizer.step()

            if epoch == 1 or epoch % 5 == 0:
                print(f"Loss at epoch {epoch}, task {task_idx}:")
