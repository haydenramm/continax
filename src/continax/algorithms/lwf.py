import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from .algorithm import Algorithm


class LWF(Algorithm):
    def __init__(
        self,
        model,
        dataloader_dict,
        optimizer,
        *,
        shared_params_key: jax.Array | None = None,
    ):
        super().__init__(model, dataloader_dict, optimizer)

        no_tasks = len(dataloader_dict)

        if shared_params_key is None:
            shared_params_key = jr.key(0)
        keys = jr.split(shared_params_key, no_tasks)
        self.shared_model_params = [
            eqx.nn.Linear(
                self.model.cfg.layer_sizes[-2],
                self.model.cfg.layer_sizes[-1],
                use_bias=False,
                key=keys[i],
            )
            for i in range(no_tasks)
        ]

    def train_single_task(self, idx, loader, epochs):

        @eqx.filter_jit
        def step_ce(model, state, imgs, labels):
            (batch_loss, acc), g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, labels)
            updates, state = self.opt.update(g, state)
            return eqx.apply_updates(model, updates), state, batch_loss, acc

        current_accs = []
        current_losses = []

        model = self.model
        model.layers[-1] = self.shared_model_params[idx]
        state = self.opt.init(eqx.filter(model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            epoch_acc = 0.0
            for imgs, labels in loader:
                y = self.one_hot(labels)

                model, state, batch_loss, acc = step_ce(model, state, imgs, y)

                epoch_loss += jnp.mean(batch_loss)
                epoch_acc += acc

            self.validate_other_tasks(idx)
            epoch_acc = epoch_acc / len(loader)
            loss = epoch_loss / len(loader)
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch} --- loss: {loss:.4f}, acc: {epoch_acc:.4f}")

            current_accs.append(epoch_acc)
            current_losses.append(loss)

        self.shared_model_params[idx] = model.layers[-1]
        self.model = model

        return current_accs, current_losses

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
        self.model.layers[-1] = self.shared_model_params[-1]
        return (self.model, self.shared_model_params[:-1])
