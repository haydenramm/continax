import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxopt import OSQP
from torch.utils.data import DataLoader, Subset

from continax.algorithms import Algorithm


class GEM(Algorithm):
    algorithm_name: str = "GEM"

    def __init__(
        self,
        model,
        dataloader_dict,
        optimizer,
        *,
        memoryset_size: int,
        model_state: tuple | None = None,
    ):
        super().__init__(model, dataloader_dict, optimizer, model_state=model_state)
        self.memory_loaders = self._initialize_memory_loaders(
            dataloader_dict, memoryset_size, k_val=0
        )

    @staticmethod
    def _initialize_memory_loaders(
        dataloader_dict: dict[DataLoader], memoryset_size: int, k_val: int
    ) -> dict[DataLoader]:

        memory_loaders = []
        for i, loader in dataloader_dict.items():
            indices = jr.choice(
                jr.key(k_val + i),
                memoryset_size,
                shape=(memoryset_size,),
                replace=False,
            )
            memory_set = Subset(loader.dataset, indices=indices)
            memory_loader = DataLoader(
                memory_set, shuffle=True, batch_size=memoryset_size
            )
            memory_loaders.append(memory_loader)

        return {i: loader for i, loader in enumerate(memory_loaders)}

    def train_single_task(self, idx, loader, epochs):

        @eqx.filter_jit
        def project_gradient(gradient, loader_dict: dict, margin=-0.5):

            memory_loaders = [l for l in list(loader_dict.values())[:idx]]
            memory_gradients = []

            for m_loader in memory_loaders:
                imgs, labels = next(iter(m_loader))
                # One batch per memory set
                y = jax.nn.one_hot(labels, self.model.cfg.layer_sizes[-1])
                grads, _ = eqx.filter_grad(self.ce_loss, has_aux=True)(
                    self.model, imgs, y
                )

                flat_grads, _ = jax.flatten_util.ravel_pytree(grads)
                memory_gradients.append(flat_grads)

            memory_gradients = jnp.vstack(memory_gradients)
            gradient, unflatten_fn = jax.flatten_util.ravel_pytree(gradient)

            Q = memory_gradients @ memory_gradients.T
            c = gradient.T @ memory_gradients.T
            G = -jnp.eye(memory_gradients.shape[0])
            h = jnp.zeros(memory_gradients.shape[0]) + margin

            qp = OSQP()
            sol = qp.run(params_obj=(Q, c), params_eq=None, params_ineq=(G, h)).params

            g_tilde = memory_gradients.T @ sol.primal + gradient

            g_tilde = unflatten_fn(g_tilde)
            return g_tilde

        @eqx.filter_jit
        def step(model, opt_state, model_state, X, y):

            (loss, (acc, model_state)), g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, X, y, model_state)

            if idx != 0:
                g = project_gradient(
                    g,
                    self.dataloader_dict,
                    idx,
                )

            updates, opt_state = self.opt.update(g, opt_state)
            return eqx.apply_updates(model, updates), opt_state, model_state, loss, acc

        current_accs = []
        current_losses = []

        opt_state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            epoch_acc = 0.0

            for imgs, labels in loader:
                y = jax.nn.one_hot(labels, self.model.cfg.layer_sizes[-1])

                self.model, opt_state, self.model_state, batch_loss, acc = step(
                    self.model, opt_state, self.model_state, imgs, y
                )

                epoch_loss += batch_loss
                epoch_acc += acc

            self.validate_other_tasks(idx)

            epoch_loss = epoch_loss / len(loader)
            epoch_acc = epoch_acc / len(loader)

            current_accs.append(epoch_acc)
            current_losses.append(epoch_acc)

            if epoch % 10 == 0 or epoch == 1:
                print(f"epoch {epoch} --- loss: {epoch_loss:.4f}, acc: {epoch_acc:.4f}")

        return current_accs, current_losses
