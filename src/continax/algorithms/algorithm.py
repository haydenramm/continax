from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import optax

from continax.visual import Visualizer


class Algorithm(ABC):
    def __init__(self, model, dataloader_dict, optimizer):
        super().__init__()
        self.model = model
        self.dataloader_dict = dataloader_dict
        self.opt = optimizer

    @abstractmethod
    def train_single_task(self, idx, loader, epochs):
        pass

    def display_stats(self):
        if self.stats is None:
            raise ValueError(
                "Error: no statistics found. Have you run the training loop yet?"
            )
        vi = Visualizer(self.stats, self.epochs)
        vi.plot()

    def validate_single_task(self, loader):
        acc = 0.0
        loss = 0.0
        for imgs, labels in loader:
            y = jax.nn.one_hot(labels, self.model.cfg.layer_sizes[-1])
            logits = jax.jit(jax.vmap(self.model))(imgs)

            acc += jax.jit(jnp.mean)(jnp.argmax(logits, 1) == jnp.argmax(y, 1))

            loss += jax.jit(jnp.mean)(optax.softmax_cross_entropy(logits, y))

        acc = acc / len(loader)
        loss = loss / len(loader)
        return (acc, loss)

    def run_continual_learning_loop(self, epochs: int | list):

        no_tasks = len(self.dataloader_dict)
        if isinstance(epochs, int):
            epochs = [epochs for i in range(no_tasks)]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        stats = {k: {"accs": [], "losses": []} for k in range(no_tasks)}

        for i, loader in self.dataloader_dict.items():
            print(f"task {i}")
            accs, losses, old_task_stats = self.train_single_task(i, loader, epochs[i])
            stats[i]["accs"] += accs
            stats[i]["losses"] += losses

            for j in range(i):
                stats[j]["accs"] += old_task_stats[j]["accs"]
                stats[j]["losses"] += old_task_stats[j]["losses"]

        self.stats = stats
        self.epochs = epochs
        return self.model
