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
        mus (eqx.Module)
        sigmas (eqx.Module)
    """

    algorithm_name: str
    mus: eqx.Module
    sigmas: eqx.Module

    @staticmethod
    @eqx.filter_jit
    def ce_loss(model: eqx.Module, X: jax.Array, y: jax.Array):
        logits = jax.vmap(model, in_axes=0)(X)
        return jnp.mean(optax.softmax_cross_entropy(logits, y))

    @abstractmethod
    def run_continual_learning_loop(self, epochs):
        return self.mus, self.sigmas

    def save_model(self, path):
        eqx.tree_serialise_leaves(path_or_file=f"{path}_mus", pytree=self.mus)
        eqx.tree_serialise_leaves(path_or_file=f"{path}_sigmas", pytree=self.mus)

    def visualize(self):
        raise NotImplementedError
