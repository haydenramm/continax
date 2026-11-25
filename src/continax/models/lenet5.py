"""
Custom implementation of the LeNet 5 architecture.
"""

import logging
from dataclasses import dataclass, replace

import equinox as eqx
import jax


@dataclass
class LeNet5Cfg:
    img_size: int | None = None
    in_channels: int | None = None
    activation: callable = jax.nn.relu
    no_classes: int | None = None


class LeNet5(eqx.Module):
    """Implementation of the LeNet5 CNN."""

    cfg: LeNet5Cfg
    layers: list

    logger = logging.getLogger(__name__)

    def __init__(self, key, cfg: dict | None = None) -> None:
        """LeNet5 Initialization method"""

        if cfg is not None:
            self.cfg = replace(LeNet5Cfg(), **cfg)
        else:
            self.cfg = LeNet5Cfg()

        self._check_cfg()

        self.layers = self._build_network(key)

    def _build_network(self, key):
        kc1, kc2, kl1, kl2, kl3 = jax.random.split(key, 5)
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
        # self.fc1 = nn.Linear(in_features=16 * 4 * 4, out_features=120)
        fc1 = eqx.nn.Linear(
            key=kl1, in_features=self._calculate_fc_features(), out_features=120
        )
        fc2 = eqx.nn.Linear(key=kl2, in_features=120, out_features=84)
        fc3 = eqx.nn.Linear(key=kl3, in_features=84, out_features=self.cfg.no_classes)
        pool = eqx.nn.AvgPool2d(kernel_size=2, stride=2)

        return [
            conv1,
            self.cfg.activation,
            pool,
            conv2,
            self.cfg.activation,
            pool,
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

    def __repr__(self):
        return "LENET5 nn.Module"

    def __call__(self, x: jax.Array) -> jax.Array:
        for layer in self.layers:
            x = layer(x)
        return x

    def _convolution_width_change(self, wi: int, kernel_size: int, stride: int) -> int:

        wf = 1 + (wi - kernel_size) / stride

        return wf

    def _calculate_fc_features(self) -> int:
        wf = self._convolution_width_change(
            wi=self.cfg.img_size, kernel_size=5, stride=1
        )
        wf = wf / 2
        wf = self._convolution_width_change(wi=wf, kernel_size=5, stride=1)
        wf = wf / 2

        fc_features = wf * wf * 16  # number of channels before FC1 is 16

        if (fc_features // 1) != fc_features:
            raise ValueError(
                f"Error: calculated decimal number of features {fc_features} for LENET5"
            )

        fc_features = int(fc_features)
        self.logger.info(f"LENET FC1 Features: {fc_features}")

        return fc_features
