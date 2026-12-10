from functools import partial

import equinox as eqx
import jax
import jax.random as jr
import optax
from jax import lax
from torch.utils.data import DataLoader, Subset
import jax.numpy as jnp
import quadprog

from .algorithm import Algorithm


class GEM(Algorithm):
    def __init__(self, model, dataloader_dict, optimizer, *, memoryset_size: int):
        super().__init__(model, dataloader_dict, optimizer)
        self.memory_loaders = self._initialize_memory_loaders(
            dataloader_dict, memoryset_size
        )

    @staticmethod
    @eqx.filter_jit
    def _initialize_memory_loaders(
        dataloader_dict: dict[DataLoader], memoryset_size: int
    ) -> dict[DataLoader]:

        task_no = len(dataloader_dict)

        def generate_loader(carry: int, idx):

            loader = dataloader_dict[carry]

            indices = jr.choice(
                key, len(loader.dataset), size=memoryset_size, replace=False
            )
            memory_set = Subset(loader.dataset, indices=indices)
            memory_loader = DataLoader(
                memory_set, shuffle=True, batch_size=memoryset_size
            )

            return carry + 1, memory_loader

        _, memory_loaders = lax.scan(generate_loader, init=0, length=task_no)

        return {i: loader for i, loader in enumerate(memory_loaders)}

    @staticmethod
    @partial(eqx.filter_jit, static_argnames="margin")
    def project_gradient(gradient, loader_dict, idx, margin=0.5):

        def sample_loaders(carry, idx):
            loader = loader_dict[carry]
            return carry + 1, loader

        _, memory_loaders = lax.scan(sample_loaders, init=0, length=idx)
        
        memory_gradients = 


        G = memory_gradients @ memory_gradients.T
        a = -1 * gradient.T @ memory_gradients.T
        C = jnp.eye(idx)
        b = jnp.zeros(idx) + margin

        v = quadprog.solve_qp(G=G, a=a, C=C, b=b)[0]
        g_tilde = G.T @ v + gradient

        return g_tilde

    def train_single_task(self, idx, loader, epochs):

        @eqx.filter_jit
        def step(model, state, X, y):

            loss, g = jax.value_and_grad(self.ce_loss, armnums=0)(model, X, y)

            g = self.project_gradient(
                g,
                self.dataloader_dict,
                idx,
            )

            updates, state = self.opt.update(g, state)
            return optax.apply_updates(model, updates), state, loss

        current_accs = []
        current_losses = []

        state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            epoch_acc = 0.0

            for imgs, labels in loader:
                y = jax.nn.one_hot(labels, self.model.cfg.layer_sizes[-1])

                self.model, state, batch_loss, acc = step(self.model, state, imgs, y)

                epoch_loss += batch_loss
                epoch_acc += acc

            epoch_loss = epoch_loss / len(loader)
            epoch_acc = epoch_acc / len(loader)

            current_accs.append(epoch_acc)
            current_losses.append(epoch_acc)

            if epoch % 10 == 0 or epoch == 1:
                print(f"epoch {epoch} --- loss: {epoch_loss:.4f}, acc: {epoch_acc}")
