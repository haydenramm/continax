from dataclasses import replace

import equinox as eqx
import jax
import jax.random as jr

# Dictionary of mappings from activation selection to nn Module

__all__ = ["MLP", "MLPCfg"]


class MLPCfg(eqx.Module):
    layer_sizes: tuple[int] = eqx.field(static=True, default=(784, 512, 512, 10))
    no_classes: int = eqx.field(default=10, static=True)
    activation: callable = eqx.field(default=jax.nn.relu, static=True)


class MLP(eqx.Module):
    layers: list
    cfg: MLPCfg

    def __init__(
        self,
        key: jax.Array | None = None,
        cfg: MLPCfg | dict | None = None,
    ) -> None:
        """Initialization function for Multilayer Perceptron Model."""

        if key is None:
            key = jr.key(0)

        if cfg is not None:
            self.cfg = replace(
                MLPCfg(),
                **cfg.__dict__,
            )
        else:
            self.cfg = MLPCfg()

        if not self.cfg.no_classes == self.cfg.no_classes:
            raise ValueError("Final layer size must be same as number of classes.")

        self.layers = self._build_net(key)

    def _build_net(self, key) -> None:
        """Constructs the network as a nn.Sequential module."""

        flatten = eqx.nn.Lambda(lambda x: x.flatten())

        keys = jr.split(key, len(self.cfg.layer_sizes))
        layers = [flatten]

        for i in range(len(self.cfg.layer_sizes) - 2):
            layers.append(
                eqx.nn.Linear(
                    self.cfg.layer_sizes[i], self.cfg.layer_sizes[i + 1], key=keys[i]
                )
            )
            layers.append(self.cfg.activation)

        layers.append(
            eqx.nn.Linear(
                self.cfg.layer_sizes[-2],
                self.cfg.no_classes,
                use_bias=False,
                key=keys[-1],
            )
        )

        return layers

    def __call__(self, x: jax.Array, state=None) -> jax.Array:
        """
        Forward pass for the network. Note: returns the logits,
        not the probabilities.

        @param x:    Input (data) tensor.
        """
        for layer in self.layers:
            x = layer(x)
        return x, state
