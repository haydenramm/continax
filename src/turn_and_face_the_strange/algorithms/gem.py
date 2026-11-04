"""
Implementation of Gradient Episodic Memory (GEM) based on the work by Lopez-Paz and Ranzato

Paper:
"Graidient Episodic Memory for Continual Learning" (2017) [arXiv:1706.08840v6]

Gradient updates for the current task are projected down into a direction that does not increase
loss on data from memory sets filled with examples from previous tasks.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import SGD
from torch.utils.data import DataLoader

from turn_and_face_the_strange.algorithms import Algorithm


class GEM(Algorithm):
    """Algorithm subclass for Gradient Episodic Memory."""

    def __init__(self, model: nn.Module, dataloaders: list[DataLoader]) -> None:
        """Initialization function for GEM class.

        @param model: The model which we wish to train.
        @param dataloaders: List of dat
        """
        super().__init__(model, dataloaders)

        # Attribute which keeps track of data from previous tasks ("memory")
        self.memory_sets = []

    def _train_single_task(
        self, n_epochs: int, dataloader: DataLoader, task_idx: int, device: torch.Device
    ) -> None:

        optimizer = SGD(params=self.model.parameters())
        for epoch in range(1, n_epochs + 1):
            loss = 0
            for imgs, labels in dataloader:
                imgs.to(device)
                labels.to(device)

                logits = self.model(imgs)

                batch_loss = F.cross_entropy(input=logits, targets=labels)
                loss += batch_loss.item()

                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()

            if epoch == 1 or epoch % 5 == 0:
                print(f"Loss at epoch {epoch}, task {task_idx}:")

    def _project_gradients(self):
        raise NotImplementedError
