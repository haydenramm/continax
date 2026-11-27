from dataclasses import dataclass, replace

import equinox as eqx
import jax
import jax.random as jr

# Dictionary of mappings from activation selection to nn Module


@dataclass
class MLPCfg:
    layer_sizes: tuple[int] = (784, 512, 512, 10)
    activation: callable = jax.nn.relu


class MLP(eqx.Module):
    layers: list
    cfg: MLPCfg

    def __init__(
        self,
        key,
        cfg: MLPCfg | dict | None = None,
    ) -> None:
        """Initialization function for Multilayer Perceptron Model."""

        if cfg is not None:
            self.cfg = replace(
                MLPCfg(),
                **cfg.__dict__,
            )
        else:
            self.cfg = MLPCfg()

        self.layers = self._build_net(key)

    def _build_net(self, key) -> None:
        """Constructs the network as a nn.Sequential module."""

        keys = jr.split(key, len(self.cfg.layer_sizes))
        layers = []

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
                self.cfg.layer_sizes[-1],
                use_bias=False,
                key=keys[-1],
            )
        )

        return layers

    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Forward pass for the network. Note: returns the logits,
        not the probabilities.

        @param x:    Input (data) tensor.
        """
        x = x.flatten()
        for layer in self.layers:
            x = layer(x)
        return x
