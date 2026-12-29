"""
Custom implementation of the LeNet 5 architecture.
"""

import logging
from dataclasses import replace

import equinox as eqx
import jax
import jax.random as jr

__all__ = ["LeNet5", "LeNet5Cfg"]


class LeNet5Cfg(eqx.Module):
    img_size: int = eqx.field(default=28, static=True)
    in_channels: int = eqx.field(default=1, static=True)
    activation: callable = eqx.field(default=jax.nn.relu, static=True)
    no_classes: int = eqx.field(default=10, static=True)
    layer_sizes: tuple[int] = eqx.field(default=(120, 84, 10), static=True)


class LeNet5(eqx.Module):
    """Implementation of the LeNet5 CNN."""

    cfg: LeNet5Cfg
    layers: list

    logger = logging.getLogger(__name__)

    def __init__(self, key: jax.Array | None = None, cfg: dict | None = None) -> None:
        """LeNet5 Initialization method"""

        if key is None:
            key = jr.key(0)

        if cfg is not None:
            self.cfg = replace(LeNet5Cfg(), **cfg.__dict__)
        else:
            self.cfg = LeNet5Cfg()

        self._check_cfg()

        self.layers = self._build_network(key)

    def _build_network(self, key):
        kc1, kc2, kl1, kl2, kl3 = jr.split(key, 5)
        conv1 = eqx.nn.Conv2d(
            key=kc1,
            in_channels=self.cfg.in_channels,
            out_channels=6,
            kernel_size=5,
            stride=1,
        )
        conv2 = eqx.nn.Conv2d(
            key=kc2, in_channels=6, out_channels=16, kernel_size=5, stride=1
        )

        flatten = eqx.nn.Lambda(lambda x: x.flatten())
        # self.fc1 = nn.Linear(in_features=16 * 4 * 4, out_features=120)
        fc1 = eqx.nn.Linear(
            key=kl1, in_features=self._calculate_fc_features(), out_features=120
        )
        fc2 = eqx.nn.Linear(key=kl2, in_features=120, out_features=84)
        fc3 = eqx.nn.Linear(
            key=kl3, in_features=84, use_bias=False, out_features=self.cfg.no_classes
        )
        pool = eqx.nn.AvgPool2d(kernel_size=2, stride=2)

        return [
            conv1,
            self.cfg.activation,
            pool,
            conv2,
            self.cfg.activation,
            pool,
            flatten,
            fc1,
            self.cfg.activation,
            fc2,
            self.cfg.activation,
            fc3,
        ]

    def _check_cfg(self):
        if (
            self.cfg.img_size is None
            or self.cfg.in_channels is None
            or self.cfg.no_classes is None
        ):
            raise ValueError(
                "Error: must specify image size, image channels, and number of classes."
            )

    def __call__(self, x: jax.Array, state=None) -> jax.Array:
        for layer in self.layers:
            x = layer(x)
        return x, state

    def _convolution_width_change(self, wi: int, kernel_size: int, stride: int) -> int:

        wf = 1 + (wi - kernel_size) / stride

        return wf

    def _calculate_fc_features(self) -> int:
        wf = self.cfg.img_size
        if wf != int(wf):
            raise ValueError("Input images must be square.")
        wf = self._convolution_width_change(wi=wf, kernel_size=5, stride=1)
        wf = wf // 2
        wf = self._convolution_width_change(wi=wf, kernel_size=5, stride=1)
        wf = wf // 2

        fc_features = wf * wf * 16  # number of channels before FC1 is 16

        if (fc_features // 1) != fc_features:
            raise ValueError(
                f"Error: calculated decimal number of features {fc_features} for LENET5"
            )

        fc_features = int(fc_features)
        self.logger.info(f"LENET FC1 Features: {fc_features}")

        return fc_features


if __name__ == "__main__":
    lenet5_cfg = {"in_channels": 1, "no_classes": 10, "img_size": 784}
    net = LeNet5(key=jr.key(0), cfg=lenet5_cfg)
