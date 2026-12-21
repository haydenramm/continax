from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .algorithm import Algorithm


class VariationalAlgorithm(Algorithm):
    @staticmethod
    @eqx.filter_jit
    def ce_loss(model: eqx.Module, X: jax.Array, y: jax.Array):
        logits = jax.vmap(model, in_axes=0)(X)
        return jnp.mean(optax.softmax_cross_entropy(logits, y))

    @abstractmethod
    def run_continual_learning_loop(self, epochs):
        return self.mus, self.sigmas

    def visualize(self):
        raise NotImplementedError
