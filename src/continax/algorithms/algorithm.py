from abc import ABC, abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from torch.utils.data import DataLoader

from continax.visual import Visualizer


class Algorithm(ABC):
    def __init__(
        self, model: eqx.Module, dataloader_dict: dict[DataLoader], optimizer: callable
    ):
        super().__init__()
        self.model = model
        self.dataloader_dict = dataloader_dict
        self.opt = optimizer

        self.stats = {
            k: {"accs": [], "losses": []} for k in range(len(dataloader_dict))
        }

    def display_stats(self):
        if self.stats is None:
            raise ValueError(
                "Error: no statistics found. Have you run the training loop yet?"
            )
        vi = Visualizer(self.stats, self.epochs)
        vi.plot()

    def validate_single_task(self, loader: DataLoader):
        acc = 0.0
        loss = 0.0
        for imgs, labels in loader:
            y = self.one_hot(labels)
            logits = jax.jit(jax.vmap(self.model))(imgs)

            acc += jax.jit(jnp.mean)(jnp.argmax(logits, 1) == jnp.argmax(y, 1))

            loss += jax.jit(jnp.mean)(optax.softmax_cross_entropy(logits, y))

        acc = acc / len(loader)
        loss = loss / len(loader)
        return (acc, loss)

    def validate_other_tasks(self, idx: int):
        # VALIDATE ON OLD TASK
        for j in range(len(self.dataloader_dict)):
            if j != idx:
                acc_j, loss_j = self.validate_single_task(
                    loader=self.dataloader_dict[j]
                )
                self.stats[j]["accs"].append(acc_j)
                self.stats[j]["losses"].append(loss_j)

    def one_hot(self, labels: jax.Array):
        return jax.nn.one_hot(labels, self.model.cfg.no_classes)

    @staticmethod
    @eqx.filter_jit
    def ce_loss(model: eqx.Module, X: jax.Array, y: jax.Array):
        logits = jax.vmap(model)(X)
        acc = jnp.mean(jnp.argmax(logits, 1) == jnp.argmax(y, 1))
        return jnp.mean(optax.softmax_cross_entropy(logits, y)), acc

    @abstractmethod
    def train_single_task(self, idx: int, loader: DataLoader, epochs: int):
        pass

    def visualize(self):
        raise NotImplementedError

    def run_continual_learning_loop(self, epochs: int | list) -> eqx.Module:

        no_tasks = len(self.dataloader_dict)
        if isinstance(epochs, int):
            epochs = [epochs for i in range(no_tasks)]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        for i, loader in self.dataloader_dict.items():
            print(f"task {i}")
            current_accs, current_losses = self.train_single_task(i, loader, epochs[i])
            self.stats[i]["accs"] += current_accs
            self.stats[i]["losses"] += current_losses

        self.epochs = epochs
        return self.model
