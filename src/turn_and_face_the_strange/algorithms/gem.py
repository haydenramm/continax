"""
Implementation of Gradient Episodic Memory (GEM) based on the work by Lopez-Paz and Ranzato

Paper:
"Graidient Episodic Memory for Continual Learning" (2017) [arXiv:1706.08840v6]

Gradient updates for the current task are projected down into a direction that does not increase
loss on data from memory sets filled with examples from previous tasks.
"""

import numpy as np
import quadprog
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import SGD
from torch.utils.data import DataLoader, Subset

from turn_and_face_the_strange.algorithms import Algorithm


class GEM(Algorithm):
    def __init__(
        self,
        model: nn.Module,
        dataloader_dict: dict[DataLoader],
        *,
        memoryset_size: int,
    ) -> None:
        """Initialization function for GEM class.

        @param model:          The model which we wish to train.
        @param dataloaders:    List of dataloader objects, with one dataloader object allocated per task.
        @param memoryset_size: The size we want memory sets, which store data from previous tasks, to be.
        """
        super().__init__(model, dataloader_dict)

        # Attribute which keeps track of data from previous tasks ("memory")
        self.memoryset_size = memoryset_size
        self.memory_loaders: dict[DataLoader] = {}
        self._initialize_memory_sets()

    def _initialize_memory_sets(self):
        for idx, loader in self.dataloader_dict.items():
            indices = torch.from_numpy(
                np.random.choice(
                    len(loader.dataset), size=(self.memoryset_size), replace=False
                )
            )
            memory_set = Subset(loader.dataset, indices=indices)
            memory_loader = DataLoader(
                dataset=memory_set, shuffle=True, batch_size=self.memoryset_size
            )
            self.memory_loaders[idx] = memory_loader

    def _get_gradient_from_model(self) -> torch.Tensor:
        grads = []
        for param in self.model.parameters():
            grads.append(param.grad.view(-1))
        grads = torch.cat(grads)
        return grads

    def project_gradients(
        self, gradient: torch.Tensor, *, idx: int, device, margin: float = 0.5
    ):
        """Performs the gradient projection step.

        @param gradient: p-dimensional tensor, where p is the number of model parameters.
        """
        memory_loaders = [
            self._memory_loaders[i]
            for i in range(len(self.memory_loaders))
            if i != idx and i < idx
        ]
        memory_gradients: list[torch.Tensor] = []

        t = len(memory_loaders)

        for m_loader in memory_loaders:
            for imgs, labels in m_loader:  # only one batch in each memory loader
                imgs.to(device)
                labels.to(device)

                logits = self.model(imgs)
                m_loader_loss = F.cross_entropy(logits, labels)

                self.model.zero_grad()
                m_loader_loss.backward()
                ptask_gradient = self._get_gradient_from_model()
                memory_gradients.append(ptask_gradient)

        memory_gradients = torch.vstack(memory_gradients)
        G = memory_gradients @ memory_gradients.T
        a = -1 * gradient.T @ memory_gradients.T
        C = np.eye(t)
        b = np.zeros(t) + margin

        v = torch.tensor(quadprog.solve_qp(G=G, a=a, C=C, b=b)[0])

        g_tilde = G.T @ v + gradient

        gradient.copy_(g_tilde)

    def _train_single_task(
        self,
        *,
        n_epochs: int,
        dataloader: DataLoader,
        task_idx: int,
        device: torch.Device,
    ):
        optimizer = SGD(params=self.model.parameters())
        for epoch in range(1, n_epochs):
            loss = 0.0
            accuracy = 0
            for imgs, labels in dataloader:
                imgs.to(device)
                labels.to(device)
                logits = self.model(imgs)
                batch_loss = F.cross_entropy(input=logits, target=labels)

                correct = torch.zeros_like(labels)
                correct[torch.argmax(logits, dim=1) == labels] = 1
                batch_accuracy = correct.sum() / len(labels)
                accuracy += batch_accuracy / len(dataloader)

                loss += batch_loss.item()

                # Before we step, we need to check previous tasks and project
                optimizer.zero_grad()
                batch_loss.backward()
                gradient = self._get_gradient_from_model()
                self.project_gradients(gradient, idx=task_idx, device=device)
                optimizer.step()

            print(
                f"Epoch {epoch}, task {task_idx} --- Loss: {loss / len(dataloader):.4f}, Acc: {accuracy * 100:.0f}%"
            )
