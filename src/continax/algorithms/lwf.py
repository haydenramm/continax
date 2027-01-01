from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from torch.utils.data import DataLoader

from continax.benchmarks.timing import timer

from .algorithm import Algorithm


class LWFConfig(eqx.Module):
    temperature: int = 2
    lam_o: float = 1
    apply_r2_penalty: bool = True
    warmup_epochs: int = 0
    lam_l2: int = 1


class LWF(Algorithm):
    """Implementation of the Learning Without Forgetting (LwF) algorithm, as per Li & Hoem (2017).

    Attributes:
        algorithm_name (str):       String identifier for current algorithm.
        model (eqx.Module):         Jax PyTree representing the model to be trained by the algorithm.
        dataloader_dict (dict):     Dictionary of dataloaders, keyed by an integer index denoting each task.
        opt (callable):             Instance of an optax optimizer function used to update the model parameters.
        stats (dict):               Dictionary of loss and accuracy statistics for each task at each epoch.
        cfg (dict):                 Dictionary of hyperparameter configuration information for LwF.
        shared_model_params (list): List of Equinox module instances representing the shared model parameter layers.
    """

    algorithm_name: str = "LwF"

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict,
        optimizer: callable,
        *,
        shared_params_key: jax.Array | None = None,
        cfg: LWFConfig | dict,
        model_state: tuple | None = None,
    ) -> None:
        """Initialization function for the Learning Without Forgetting Algorithm.

        Args:
            model (eqx.Module):            Jax PyTree representing the model to be trained by the algorithm.
            dataloader_dict (dict):        Dictionary of dataloaders, keyed by an integer index denoting each task.
            optimizer (callable):          Instance of an optax optimizer function used to update the model parameters.
            shared_params_key (jax.Array): PRNG key for generating shared parameter modules for LwF.
            cfg (dict):                    Dictionary of hyperparameters for the LWF algorithm.
        """
        super().__init__(model, dataloader_dict, optimizer, model_state=model_state)

        no_tasks = len(dataloader_dict)

        if cfg is None:
            self.cfg = LWFConfig()
        else:
            self.cfg = replace(LWFConfig(), **cfg.__dict__)

        # Initilize random shared model parameter modules.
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

    @staticmethod
    @eqx.filter_jit
    def ce_loss_with_temperature(
        model: eqx.Module,
        model_state: tuple,
        X: jax.Array,
        y: jax.Array,
        temperature: float,
    ) -> float:
        """Cross-entropy loss calculation with temperature hyperparameter. This is recommended by the
        original authors when calculating predictions on the current task by old parameters.

        Args:
            model (eqx.Module): Model PyTree for model on whose predictions we want to calculate CE loss.
            model_state (tuple):
            X (jax.Array):      Data examples which we will use to calculate the CE loss.
            y (jax.Array):      Ground truth labels for the examples used to calculate the CE loss.
            temperature (float):

        Returns:
            ce_loss (float):    Loss on the batch as a floating point value.
            acc (float):
            model_state:
        """

        logits, model_state = jax.vmap(
            model, in_axes=(0, None), out_axes=(0, None), axis_name="batch"
        )(X, model_state)
        logits = logits / temperature  # rescale logits with temperature parameter.
        acc = jnp.mean(jnp.argmax(logits, 1) == jnp.argmax(y, 1))
        return jnp.mean(optax.softmax_cross_entropy(logits, y)), (acc, model_state)

    @staticmethod
    def r2_penalty(model_pytree: eqx.Module) -> float:
        """Calculates regularization penalty for the model parameters. This is the sum of the squared values
        of all model parameters.

        Args:
            model_pytree (eqx.Module): Model PyTree used to calculate the L2 regularization penalty.

        Returns:
            penalty (float):           L2 regularization penalty.
        """
        model_params = eqx.filter(model_pytree, eqx.is_array)
        flat_params, _ = jax.flatten_util.ravel_pytree(model_params)
        return sum(flat_params)

    def validate_single_task(self, idx: int, loader: DataLoader):
        acc = 0.0
        loss = 0.0
        model = self.model
        model.layers[-1] = self.shared_model_params[idx]
        for imgs, labels in loader:
            y = self.one_hot(labels)
            logits = self.evaluate_step(self.model, self.model_state, imgs)
            acc += jax.jit(jnp.mean)(jnp.argmax(logits, 1) == jnp.argmax(y, 1))

            loss += jax.jit(jnp.mean)(optax.softmax_cross_entropy(logits, y))

        acc = acc / len(loader)
        loss = loss / len(loader)
        return (acc, loss)

    def validate_tasks(self, excluded_idx: int | None = None):
        # VALIDATE ON OLD TASK
        for j in range(len(self.dataloader_dict)):
            if j != excluded_idx:
                acc_j, loss_j = self.validate_single_task(
                    excluded_idx, loader=self.dataloader_dict[j]
                )
                self.stats[j]["accs"].append(acc_j)
                self.stats[j]["losses"].append(loss_j)

    def train_single_task(self, idx, loader, epochs):
        self.shared_param_labels = {i: [] for i in range(idx)}

        @eqx.filter_jit
        def apply_r2_penalty(model, batch_loss, g):
            batch_loss += self.r2_penalty(model)
            g = jax.tree.map(
                lambda g, p: g + self.cfg.lam_l2 * p,
                g,
                eqx.filter(model, eqx.is_array),
            )
            return batch_loss, g

        @eqx.filter_jit
        def step_warmup(model, opt_state, model_state, imgs, y):
            """Warmup steps only optimize on the new task until convergence."""
            (batch_loss, (acc, model_state)), g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, y, model_state)

            if self.cfg.apply_r2_penalty:
                batch_loss, g = apply_r2_penalty(model, batch_loss, g)

            updates, opt_state = self.opt.update(g, opt_state)
            return (
                eqx.apply_updates(model, updates),
                opt_state,
                model_state,
                batch_loss,
                acc,
            )

        # @eqx.filter_jit
        def step(model, opt_state, model_state, imgs, y, batch_no):

            batch_loss = 0.0
            g = jax.tree.map(lambda p: 0, eqx.filter(model, eqx.is_array))

            # NEW TASK LOSS
            (new_task_loss, (acc, model_state)), new_g = eqx.filter_value_and_grad(
                self.ce_loss, has_aux=True
            )(model, imgs, y, model_state)
            batch_loss += new_task_loss
            g = jax.tree.map(lambda g, ng: g + ng, g, new_g)

            if self.cfg.apply_r2_penalty:
                batch_loss, g = apply_r2_penalty(model, batch_loss, g)

            # OLD TASK LOSS
            new_shared_model_params = [model.layers[-1]]
            for i, final_layer in enumerate(self.shared_model_params[:idx]):
                old_model = model
                old_model.layers[-1] = final_layer
                old_labels = self.shared_param_labels[i][batch_no]
                old_opt = self.opt
                s = self.opt.init(final_layer)

                (old_task_loss, _), new_g = eqx.filter_value_and_grad(
                    self.ce_loss_with_temperature, has_aux=True
                )(old_model, model_state, imgs, old_labels, self.cfg.temperature)

                new_g_old_params = new_g.layers[-1]
                if self.cfg.apply_r2_penalty:
                    old_task_loss, new_g_old_params = apply_r2_penalty(
                        old_model.layers[-1],
                        batch_loss=old_task_loss,
                        g=new_g_old_params,
                    )

                batch_loss += old_task_loss

                updates, s = old_opt.update(new_g_old_params, s)
                new_shared_model_params.append(eqx.apply_updates(final_layer, updates))

            updates, opt_state = self.opt.update(g, opt_state)
            return (
                eqx.apply_updates(model, updates),
                new_shared_model_params,
                opt_state,
                model_state,
                batch_loss,
                acc,
            )

        current_accs = []
        current_losses = []

        # Get labels from old parameters for KD objective.
        def single_task_label(i):
            old_model = self.model
            old_model.layers[-1] = self.shared_model_params[i]
            old_task_labels = []
            for imgs, _ in loader:
                old_labels_batch, self.model_state = jax.vmap(
                    old_model, in_axes=(0, None), out_axes=(0, None)
                )(imgs, self.model_state)

                old_task_labels.append(old_labels_batch)
            return old_task_labels

        if idx > 0:
            shared_param_labels_list = []
            for i in range(idx):
                shared_param_labels_list.append(single_task_label(i))

            self.shared_param_labels = {
                i: o_label for i, o_label in enumerate(shared_param_labels_list)
            }

        self.model.layers[-1] = self.shared_model_params[idx]

        opt_state = self.opt.init(eqx.filter(self.model, eqx.is_array))
        for epoch in range(1, epochs + 1):
            if epoch == self.cfg.warmup_epochs + 1 and idx > 0:
                print("Warmup complete.")

            epoch_loss = 0.0
            epoch_acc = 0.0
            for batch_no, (imgs, labels) in enumerate(loader):
                y = self.one_hot(labels)

                if epoch > self.cfg.warmup_epochs and idx > 0:
                    (
                        self.model,
                        self.shared_model_params,
                        opt_state,
                        self.model_state,
                        batch_loss,
                        acc,
                    ) = step(self.model, opt_state, self.model_state, imgs, y, batch_no)
                else:
                    self.model, opt_state, self.model_state, batch_loss, acc = (
                        step_warmup(self.model, opt_state, self.model_state, imgs, y)
                    )

                epoch_loss += batch_loss
                epoch_acc += acc

            self.validate_tasks(idx)
            epoch_acc = epoch_acc / len(loader)
            loss = epoch_loss / len(loader)
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch} --- loss: {loss:.4f}, acc: {epoch_acc:.4f}")

            current_accs.append(epoch_acc)
            current_losses.append(loss)

        self.shared_model_params[idx] = self.model.layers[-1]

        return current_accs, current_losses

    @timer
    def run_continual_learning_loop(self, epochs: int | list) -> eqx.Module:

        no_tasks = len(self.dataloader_dict)
        if isinstance(epochs, int):
            epochs = [epochs for i in range(no_tasks)]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        self.validate_tasks()
        for i, loader in self.dataloader_dict.items():
            print(f"task {i}")
            current_accs, current_losses = self.train_single_task(i, loader, epochs[i])
            self.stats[i]["accs"] += current_accs
            self.stats[i]["losses"] += current_losses

        self.epochs = epochs
        self.model.layers[-1] = self.shared_model_params[-1]

    def get_model(self):
        return (self.model, self.shared_model_params[:-1])
