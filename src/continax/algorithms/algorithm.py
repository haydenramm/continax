from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp


class Algorithm(ABC):
    def __init__(self, model, dataloader_dict, optimizer):
        super().__init__()
        self.model = model
        self.dataloader_dict = dataloader_dict
        self.opt = optimizer

    @abstractmethod
    def train_single_task(loader, epochs):
        pass

    def _collate_stats(self):
        raise NotImplementedError

    def validate_single_task(self, loader):
        acc = 0.0
        for imgs, labels in loader:
            logits = jax.jit(jax.vmap(self.model))(imgs)
            acc += jax.jit(jnp.mean)(jnp.argmax(logits, 1) == labels)
        return acc / len(loader)

    def run_continual_learning_loop(self, epochs: int | list):

        if isinstance(epochs, int):
            epochs = [epochs for i in range(len(self.dataloader_dict))]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        for i, loader in self.dataloader_dict.items():
            print(f"task {i}")
            self.train_single_task(loader, epochs[i])

            for j, previous_loader in self.dataloader_dict.items():
                if j < i:
                    val_accuracy = self.validate_single_task(loader=previous_loader)
                    print(f"Accuracy on task {j}: {val_accuracy:.4f}")

        return (self.model, self._collate_stats())
