from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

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
