import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import lax
from torch.utils.data import ConcatDataset, DataLoader, random_split

from continax.algorithms import VariationalAlgorithm
from continax.benchmarks import numpy_collate
from continax.benchmarks.timing import timer


class VCLCfg(eqx.Module):
    """Configuration class for VCL hyperparameters.

    Attributes:
        mc_sample_no (int):       The number of weight samples we will take when computing the cross-entropy loss.
        coreset_fraction (float): The fraction of each new task dataloader we will apppend to the coreset. Used
                                  if the coreset_number attributeg is set to None.
        coreset_number (int):     The absolute number of training examples from each new task dataloader which we will
                                  append to the coreset. Used if the coreset_fraction attribute is set to None.
    """

    mc_sample_no: int = 5
    coreset_fraction: float = 0.1
    coreset_number: None | int = None


class VCL(VariationalAlgorithm):
    """Implementation of the Variational Continual Learning algorithm as per Nguyen et al. 2017.

    Attributes:
        algorithm_name (str):   The name of VCL for display purposes.
        model (eqx.Module):     Jax PyTree representing the model to be trained by the algorithm.
        dataloader_dict (dict): Dictionary of dataloaders, keyed by an integer index denoting each task.
        opt (callable):         Instance of an optax optimizer function used to update the model parameters.
        stats (dict):           Dictionary of loss and accuracy statistics for each task at each epoch.
        cfg (eqx.Module):       Configuration object for the VCL algorithm.
        mus (callable):         Pytree of means for each parameter in the network.
        simgas (callable):      Pytree of standard deviations for each parameter in the network.
        rhos (callable):        Parameter for calculating the sigmas using a softplus. During optimization, we cannot constrain the parameter-to-be-optimized
                                to the nonnegative half of the real line, which is of course necessary for variances / standard deviations. Rho we allow to
                                freely vary between positive and negative values.
        coreset (DataLoader):   Coreset of examples from previous tasks.
    """

    algorithm_name: str = "VCL"
    mus: callable
    sigmas: callable
    rhos: callable

    def __init__(
        self,
        model: eqx.Module,
        dataloader_dict: dict,
        optimizer: callable,
        *,
        cfg: VCLCfg | None = None,
        model_state: tuple | None = None,
    ) -> None:
        super().__init__(model, dataloader_dict, optimizer, model_state=model_state)

        if cfg is None:
            self.cfg = VCLCfg()
        else:
            self.cfg = cfg

        if self.cfg.coreset_fraction is None and self.cfg.coreset_number is None:
            raise ValueError(
                "Error: must specify coreset size as either a fraction of the dataset or in absolute terms."
            )

        self.mus = jax.tree.map(
            lambda p: jnp.zeros_like(p), eqx.filter(self.model, eqx.is_array)
        )
        self.rhos = jax.tree.map(
            lambda p: jnp.zeros_like(p), eqx.filter(self.model, eqx.is_array)
        )

        self.mus_cached = self.mus
        self.rhos_cached = self.rhos

        self.coreset = None

    def _update_parameter_cache(self) -> None:
        """At the end of each task, updates the cache to store the present values of mu, sigma before beginning training on next task."""
        self.mus_cached = self.mus
        self.rhos_cached = self.rhos

    def _partition_loader(
        self, dataloader: DataLoader
    ) -> tuple[DataLoader, DataLoader]:
        r"""Partitions a dataloader into two parts:

        D_t -> C' + D_t \ C' = C' + D_t_minus_coreset
        where C' will be added to the VCL coreset, and D_t_prime will be used to train on the task.

        Args:
            dataloader (DataLoader): Dataloader containing all training data for a new task.

        Returns:
            d_t_minus_coreset (DataLoader): Dataloader for current task without examples that have gone into the coreset.
            coreset_addition (DataLoader):  Dataloader filled with examples from current task that will go into the coreset.
        """

        # Get full dataset object from dataloader.
        full_dataset = dataloader.dataset

        fraction = (
            self.cfg.coreset_fraction
            if self.cfg.coreset_fraction is not None
            else self.cfg.coreset_number / len(full_dataset)
        )

        if not 0 < fraction < 1:
            raise ValueError(
                f"Error: fraction must be value between 0 and 1, got {fraction}"
            )

        # Split current task dataloader into two parts: the segement to be added to the coreset, and the segment for training.
        d_t_minus_coreset_dataset, coreset_addition_dataset = random_split(
            dataset=full_dataset,
            lengths=[1 - fraction, fraction],
        )

        return DataLoader(
            d_t_minus_coreset_dataset, collate_fn=numpy_collate
        ), DataLoader(coreset_addition_dataset, collate_fn=numpy_collate)

    def _prep_data(self, d_t_minus_coreset: DataLoader, batch_size: int) -> DataLoader:
        """Combines two dataloaders into a single dataloader, which is so groundbreaking I can't even say.
        Takes the d_t_minus loader from the current task and coreset elements from previous tasks.

        Args:
            d_t_minus_coreset (DataLoader):   Dataloader containing some data from the latest task, minus
                                              whatever data was added to the coreset.
            batch_size (int):                 Size of the batch for this new dataloader.

        Returns:
            concatenated_loader (DataLoader): Combination of coreset before the current task and the partitioned
                                              examples from the current task that we selected for the coreset.
        """

        if self.coreset is None:
            return DataLoader(
                d_t_minus_coreset.dataset,
                batch_size=batch_size,
                collate_fn=numpy_collate,
            )

        concatenated_dataset = ConcatDataset(
            [d_t_minus_coreset.dataset, self.coreset.dataset]
        )
        concatenated_loader = DataLoader(
            concatenated_dataset, batch_size=batch_size, collate_fn=numpy_collate
        )
        return concatenated_loader

    def _update_coreset(self, addition: DataLoader) -> None:
        """Updates the VCL coreset containing examples from previous datasets.

        Args:
            addition (DataLoader): Dataloader object containing additional data from new task
                                   to be added to the coreset.
        """

        if self.coreset is not None:
            self.coreset = DataLoader(
                ConcatDataset([self.coreset.dataset, addition.dataset]),
                collate_fn=numpy_collate,
            )

        else:
            # In cases where we have not yet performed optimization on any task.
            self.coreset = addition

    def validate_single_task(
        self, model: eqx.Module, loader: DataLoader, key: jax.Array
    ) -> None:
        """Performs validation on a single task's dataloader object. Used to check performance on a certain task
        when training on another one.

        Args:
            model (eqx.Module):  Model pytree. For VCL, we need access to the model directly as we need to perform
                                 parameter sampling.
            loader (DataLoader): Dataloader object for the task on which we perform validation. This can be a previously
                                 observed task, or a future task on which we haven't yet trained.
            key (jax.Array):     PRNG key for sampling weights from the distribution.

        Returns:
            loss (float):        Gross mean batch loss loss on the previous task as a float.
        """

        loss = 0.0
        for imgs, labels in loader:
            y = self.one_hot(labels)

            loss += jax.jit(jnp.mean)(
                self.total_loss(
                    mus_and_rhos=(self.mus, self.rhos),
                    model_pytree=model,
                    mus_cached=self.mus_cached,
                    rhos_cached=self.rhos_cached,
                    mc_sample_no=self.cfg.mc_sample_no,
                    ce_loss=self.ce_loss,
                    model_state=self.model_state,
                    X=imgs,
                    y=y,
                    key=key,
                )[0]
            )

        loss = loss / len(loader)
        return loss

    def validate_tasks(
        self,
        model: eqx.Module,
        excluded_idx: int | None = None,
        key: jax.Array | None = None,
    ) -> None:
        """Loop for performing validation on all tasks except the current task. This includes both
        future and previous tasks. We need access to the model

        Args:
            model (eqx.Module):  Model pytree. For VCL, we need access to the model directly as we need to perform
                                 parameter sampling.
            excluded_idx (int):           Index of the current task, which we will exclude from the validation loop.
            key (jax.Array):     PRNG key for sampling weights from the distribution.
        """
        if key is None:
            key = jr.key(0)

        # VALIDATE ON OLD TASK
        for j in range(len(self.dataloader_dict)):
            if j != excluded_idx:
                loss_j = self.validate_single_task(
                    model=model, loader=self.dataloader_dict[j], key=key
                )
                self.stats[j]["losses"].append(loss_j)

    @staticmethod
    @eqx.filter_jit
    def total_loss(
        mus_and_rhos: tuple,
        model_pytree: eqx.Module,
        mus_cached: eqx.Module,
        rhos_cached: eqx.Module,
        mc_sample_no: int,
        ce_loss: callable,
        model_state,
        X: jax.Array,
        y: jax.Array,
        key: jax.Array,
    ):
        (mus, rhos) = mus_and_rhos

        @eqx.filter_jit
        def calculate_kld():
            tree1 = jax.tree.map(
                lambda r, rc: (
                    jnp.log(jax.nn.softplus(r) / (jax.nn.softplus(rc) + 1e-8) + 1e-8)
                    - jax.nn.softplus(r) / (jax.nn.softplus(rc) + 1e-8)
                ),
                rhos,
                rhos_cached,
            )
            tree2 = jax.tree.map(
                lambda m, mc, rc: (m - mc) ** 2 / (jax.nn.softplus(rc) + 1e-8),
                mus,
                mus_cached,
                rhos_cached,
            )

            # KL divergence for two Gaussians.
            kld = -0.5 * sum(
                [
                    jnp.sum(l)
                    for l in jax.tree.leaves(
                        jax.tree.map(lambda t1, t2: 1 + t1 - t2, tree1, tree2)
                    )
                ]
            )
            return kld

        @eqx.filter_jit
        def mc_est_ce_loss():
            def sample_and_loss(model_state, key):
                sampled_model_params = jax.tree.map(
                    lambda m, r: (
                        m
                        + jr.normal(key, shape=r.shape)
                        * jnp.sqrt(jax.nn.softplus(r) + 1e-8)
                    ),
                    mus,
                    rhos,
                )
                model_params, model_static = eqx.partition(model_pytree, eqx.is_array)
                sampled_model_params = jax.tree.map(
                    lambda sp, p: sp, sampled_model_params, model_params
                )
                sampled_model = eqx.combine(sampled_model_params, model_static)
                ce, model_state = ce_loss(sampled_model, X, y, model_state)
                return model_state, ce

            keys = jr.split(key, mc_sample_no)
            final_model_state, ces = lax.scan(sample_and_loss, model_state, keys)
            return sum(ces) / len(ces), final_model_state

        mc_loss, model_state = mc_est_ce_loss()
        kl_loss = calculate_kld()
        return mc_loss + kl_loss, model_state

    def train_single_task(self, idx, loader, epochs):

        @eqx.filter_jit
        def step(mus, rhos, opt_state, model_state, X, y, key):
            ((loss, model_state), g) = eqx.filter_value_and_grad(
                self.total_loss, has_aux=True
            )(
                (mus, rhos),
                self.model,
                self.mus_cached,
                self.rhos_cached,
                self.cfg.mc_sample_no,
                self.ce_loss,
                model_state,
                X,
                y,
                key,
            )
            updates, opt_state = self.opt.update(g, opt_state)
            return eqx.apply_updates((mus, rhos), updates), opt_state, model_state, loss

        current_losses = []

        opt_state = self.opt.init((self.mus, self.rhos))
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            print(f"Epoch {epoch}")
            for imgs, labels in loader:
                key = jr.key(int(time.time_ns() - round(time.time_ns())))
                y = jax.nn.one_hot(labels, self.model.cfg.layer_sizes[-1])
                (self.mus, self.rhos), opt_state, self.model_state, batch_loss = step(
                    self.mus, self.rhos, opt_state, self.model_state, imgs, y, key
                )

                epoch_loss += jnp.mean(batch_loss)

            key = jr.key(int(time.time_ns() - round(time.time_ns())))
            self.validate_tasks(self.model, idx, key=key)

            epoch_loss = epoch_loss / len(loader)

            if epoch == 1 or epoch % 5 == 0:
                print(f"Loss at epoch {epoch}: {epoch_loss}")

            current_losses.append(epoch_loss)
        return current_losses

    @timer
    def run_continual_learning_loop(self, epochs):

        no_tasks = len(self.dataloader_dict)

        if isinstance(epochs, int):
            epochs = [epochs for i in range(no_tasks)]
        if isinstance(epochs, list) and len(epochs) != len(self.dataloader_dict):
            raise ValueError(
                "If passing epoch numbers as list, list have same number of entries as tasks in the dataloader."
            )

        self.validate_tasks(model=self.model)
        for i, loader in self.dataloader_dict.items():
            print(f"Task {i}")

            loader_minus_coreset, coreset_addition = self._partition_loader(loader)
            loader_prime = self._prep_data(
                loader_minus_coreset, batch_size=loader.batch_size
            )

            current_losses = self.train_single_task(
                idx=i, loader=loader_prime, epochs=epochs[i]
            )

            self.stats[i]["losses"] += current_losses
            self._update_coreset(coreset_addition)
            self._update_parameter_cache()

        self.epochs = epochs

        self.sigmas = jax.tree.map(
            lambda r: jnp.sqrt(jax.nn.softplus(r) + 1e-8), self.rhos
        )
