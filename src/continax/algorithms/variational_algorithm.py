from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from torch.utils.data import DataLoader

from .algorithm import Algorithm


class VariationalAlgorithm(Algorithm):
    """Derivative of the Algorithm class for variational methods. In this case, we need to create two copies
    of the underlying model: a PyTree for the means (mus), and a PyTree for the standard deviations (sigmas).

    Attributes:
        algorithm_name (str):   String identifier for current algorithm.
        model (eqx.Module):     Jax PyTree representing the model to be trained by the algorithm.
        dataloader_dict (dict): Dictionary of dataloaders, keyed by an integer index denoting each task.
        opt (callable):         Instance of an optax optimizer function used to update the model parameters.
        stats (dict):           Dictionary of loss and accuracy statistics for each task at each epoch.
        mus (eqx.Module):       Mean-field-Gaussian estimates for the mean of each parameter's univarate Gaussian.
        sigmas (eqx.Module):    Mean-field-Gaussian estimates for the standard deviation of each parameter's univarate Gaussian.
        model_state (tuple):
    """

    algorithm_name: str
    mus: eqx.Module
    sigmas: eqx.Module
    model_state: tuple

    @staticmethod
    @eqx.filter_jit
    def ce_loss(
        model: eqx.Module, X: jax.Array, y: jax.Array, model_state
    ) -> tuple[float, tuple]:
        """Cross-entropy loss function. Unlike the implementation in the base algorithm class, this does not
        give an accuracy calculation.

        Args:
            model (eqx.Module): Model on which we are performing optimization.
            X (jax.Array):      Samples from the training set.
            y (jax.Array):      One-hot encoded ground truth labels for the samples from the dataset.
            model_state (tuple):

        Returns:
            loss (float):       Loss on the samples.
            model_state (tuple):
        """
        logits, model_state = jax.vmap(
            model, in_axes=(0, None), out_axes=(0, None), axis_name="batch"
        )(X, model_state)
        return jnp.mean(optax.softmax_cross_entropy(logits, y)), model_state

    def validate_single_task(self, loader: DataLoader) -> tuple[float, float]:
        """Performs validation on a single task's dataloader object. Used to check performance on a certain task
        when training on another one.

        Args:
            loader (DataLoader): Dataloader object for the task on which we perform validation. This can be a previously
                                 observed task, or a future task on which we haven't yet trained.

        Returns:
            acc (float):  Task accuracy as a fraction between 0.0 and 1.0 on the previous task.
            loss (float): Gross mean batch loss loss on the previous task as a float.
        """
        acc = 0.0
        loss = 0.0

        # Iterate over batches in dataloader.s
        for imgs, labels in loader:
            y = self.one_hot(labels)
            logits = self.evaluate_step(self.model, self.model_state, imgs)
            loss += jax.jit(jnp.mean)(optax.softmax_cross_entropy(logits, y))

        # Take mean of accuracy and loss across batches.
        loss = loss / len(loader)
        return (acc, loss)

    def validate_tasks(self, excluded_idx: int | None = None) -> None:
        """Loop for performing validation on all tasks except the current task. This includes both
        future and previous tasks.

        Args:
            excluded_idx (int): Index of the current task, which we will exclude from the validation loop.
        """

        # Loop through all other tasks.
        for j in range(len(self.dataloader_dict)):
            if j != excluded_idx:
                loss_j = self.validate_single_task(loader=self.dataloader_dict[j])

                # Append loss and accuracy at current epoch to stats attribute.
                self.stats[j]["losses"].append(loss_j)

    @abstractmethod
    def run_continual_learning_loop(self, epochs):
        pass

    def get_model(self):
        return (self.mus, self.sigmas)

    def save_model(self, path):
        eqx.tree_serialise_leaves(path_or_file=f"{path}_mus", pytree=self.mus)
        eqx.tree_serialise_leaves(path_or_file=f"{path}_sigmas", pytree=self.mus)

    def visualize(self):
        raise NotImplementedError
