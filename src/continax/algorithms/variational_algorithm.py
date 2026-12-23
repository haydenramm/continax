from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .algorithm import Algorithm


class VariationalAlgorithm(Algorithm):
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
