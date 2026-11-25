import equinox as eqx
import jax
import jax.numpy as jnp

from continax.models.config import AttrDict
from continax.models.model import Model

# Dictionary of mappings from activation selection to nn Module


class MLP(Model):
    def __init__(
        self,
        cfg: AttrDict | None = None,
    ) -> None:
        """Initialization function for Multilayer Perceptron Model. Note that the final layer has NO bias."""

        self.cfg = AttrDict(
            {
                "layer_sizes": [784, 512, 512, 10],
                "activation": jax.nn.relu,
            }
        )
        super().__init__(cfg)

        self._build_net()

    def __repr__(self):
        return f"MLP nn.Module --- {self.layer_sizes=}"

    def _build_net(self) -> None:
        """Constructs the network as a nn.Sequential module."""

        layers = []

        for i in range(len(self.cfg.layer_sizes) - 2):
            layers.append(
                eqx.nn.Linear(self.cfg.layer_sizes[i], self.cfg.layer_sizes[i + 1])
            )
            layers.append(self.cfg.activation)
        layers.append(
            eqx.nn.Linear(
                self.cfg.layer_sizes[-2], self.cfg.layer_sizes[-1], bias=False
            )
        )

        self.sequential = eqx.nn.Sequential(*layers)

    def forward(self, x: jax.Array) -> jax.Array:
        """
        Forward pass for the network. Note: returns the logits,
        not the probabilities.

        @param x:    Input (data) tensor.
        @return out: Logits (pre-softmax) across all classes.
        """
        out = x.view(x.shape[0], -1)
        out = self.sequential(out)
        return out


if __name__ == "__main__":
    model = MLP()
    out = model(jnp.randn(size=(10, 28, 28)))
    assert out.shape == jnp.Size((10, 10))
