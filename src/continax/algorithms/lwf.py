import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from .algorithm import Algorithm


class LWF(Algorithm):
    def __init__(
        self,
        model,
        dataloader_dict,
        optimizer,
        *,
        shared_params_key: jax.Array | None = None,
        temperature: int = 2,  # for modified labels
        lam_o: float = 1,  # for weighting the loss function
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

        self.temperature = temperature
        self.lam_o = lam_o
        raise NotImplementedError

    @staticmethod
    @eqx.filter_jit
    def modified_ce_loss(model: eqx.Module, X: jax.Array, y: jax.Array, temperature):
        logits = jax.vmap(model)(X) / temperature
        acc = jnp.mean(jnp.argmax(logits, 1) == jnp.argmax(y, 1))
        return jnp.mean(optax.softmax_cross_entropy(logits, y)), acc

    @staticmethod
    def r2_penalty(model_pytree):
        model_params = eqx.filter(model_pytree, eqx.is_array)
        return sum(jax.tree.leaves(model_params))

    def train_single_task(self, idx, loader, epochs):

        @eqx.filter_jit
        def step(model, state, imgs, y):
            batch_loss = 0.0
            g = jax.tree.map(lambda p: 0, eqx.filter(model, eqx.is_array))

            (new_task_loss, acc), new_g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, y, self.temperature)
            batch_loss += new_task_loss
            g = jax.tree.map(lambda g, ng: g + ng, g, new_g)

            for shared_param in self.shared_model_params[:idx]:
                model.layers[-1] = shared_param
                modify_labels = True
                (old_task_loss, acc), new_g = eqx.filter_value_and_grad(
                    self.modified_ce_loss, has_aux=True
                )(model, imgs, y, modify_labels)
                batch_loss += old_task_loss
                g = jax.tree.map(lambda g, ng: g + self.lam_o * ng, g, new_g)

            updates, state = self.opt.update(g, state)
            return eqx.apply_updates(model, updates), state, batch_loss, acc

        current_accs = []
        current_losses = []

        model = self.model
        state = self.opt.init(eqx.filter(model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            epoch_acc = 0.0
            for imgs, labels in loader:
                model.layers[-1] = self.shared_model_params[idx]
                y = self.one_hot(labels)

                model, state, batch_loss, acc = step(model, state, imgs, y)

                epoch_loss += batch_loss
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
