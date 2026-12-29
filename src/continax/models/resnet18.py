"""Custom ResNet 18 implementation.
Based in part on:
https://www.geeksforgeeks.org/deep-learning/resnet18-from-scratch-using-pytorch/
(even though it has some mistakes in it, which I have hopefully fixed here.)

https://arxiv.org/pdf/1512.03385
"""

import logging
from dataclasses import replace

import equinox as eqx
import jax
import jax.random as jr

__all__ = ["ResNet18", "ResNetCfg"]


class ResNetCfg(eqx.Module):
    img_size: int = eqx.field(default=28, static=True)
    in_channels: int = eqx.field(default=1, static=True)
    activation: callable = eqx.field(default=jax.nn.relu, static=True)
    no_classes: int = 10
    layer_sizes: tuple = (64, 64, 128, 256, 512, 10)


class ResBlockCfg(eqx.Module):
    in_channels: int | None = eqx.field(default=None, static=True)
    out_channels: int | None = eqx.field(default=None, static=True)
    activation: callable = jax.nn.relu
    kernel_size: int = eqx.field(default=3, static=True)
    stride: int = eqx.field(default=2, static=True)


class CustomIdentity(eqx.nn.StatefulLayer):
    def __init__(
        self,
    ):
        pass

    def __call__(self, x, state, key=None):
        return x, state


class ResBlock(eqx.nn.StatefulLayer):
    """Single residual block class."""

    cfg: ResBlockCfg
    layers: list

    logger = logging.getLogger(__name__)

    def __init__(self, key: jax.Array | None = None, cfg: ResBlockCfg | None = None):
        """Initialization function for the res block."""

        if key is None:
            key = jr.key(0)

        if cfg is not None:
            self.cfg = replace(ResBlockCfg(), **cfg.__dict__)
        else:
            self.cfg = ResBlockCfg()

        if not self.cfg.no_classes != self.cfg.layer_sizes[-1]:
            raise ValueError(
                "Error: number of classes must be equal to final layer size."
            )

        self._check_cfg()
        self.layers = self._build_network(key)

    def _build_network(self, key):
        keys = jr.split(key, 3)

        conv1 = eqx.nn.Conv2d(
            in_channels=self.cfg.in_channels,
            out_channels=self.cfg.out_channels,
            kernel_size=self.cfg.kernel_size,
            padding=1,
            stride=self.cfg.stride,
            key=keys[0],
        )
        bn1 = eqx.nn.BatchNorm(
            input_size=self.cfg.out_channels, axis_name="batch", mode="batch"
        )
        conv2 = eqx.nn.Conv2d(
            in_channels=self.cfg.out_channels,
            out_channels=self.cfg.out_channels,
            kernel_size=self.cfg.kernel_size,
            padding=1,
            stride=1,
            key=keys[1],
        )
        bn2 = eqx.nn.BatchNorm(
            input_size=self.cfg.out_channels, axis_name="batch", mode="batch"
        )
        res_connection = eqx.nn.Sequential([CustomIdentity()])
        if self.cfg.stride != 1 or self.cfg.in_channels != self.cfg.out_channels:
            res_connection = eqx.nn.Sequential(
                [
                    eqx.nn.Conv2d(
                        in_channels=self.cfg.in_channels,
                        out_channels=self.cfg.out_channels,
                        kernel_size=1,
                        stride=self.cfg.stride,
                        key=keys[3],
                    ),
                    eqx.nn.BatchNorm(
                        input_size=self.cfg.out_channels,
                        axis_name="batch",
                        mode="batch",
                    ),
                ]
            )

        return [
            conv1,
            bn1,
            self.cfg.activation,
            conv2,
            bn2,
            res_connection,
            self.cfg.activation,
        ]

    def _check_cfg(self):
        if self.cfg.in_channels is None:
            raise ValueError(
                "Error: must specify a number of input channels for ResBlock."
            )
        if self.cfg.out_channels is None:
            raise ValueError(
                "Error: must specify a number of output channels for ResBlock"
            )

    def __call__(
        self, x: jax.Array, state: tuple, key=None
    ) -> tuple[jax.Array, eqx.nn.State]:
        out = x
        for layer in self.layers[:-2]:
            if isinstance(layer, eqx.nn.StatefulLayer):
                out, state = layer(out, state)
            else:
                out = layer(out)

        if isinstance(self.layers[-2], eqx.nn.StatefulLayer):
            out1, state = self.layers[-2](x, state)
        else:
            out1 = self.layers[-2](x)

        return self.layers[-1](out + out1), state


class ResNet18(eqx.Module):
    """18-layer resnet model"""

    cfg: ResNetCfg
    layers: list

    def __init__(self, key, cfg: ResNetCfg | dict | None = None) -> None:
        """Initialization function for the ResNet18 model."""

        if cfg is not None:
            self.cfg = replace(ResNetCfg(), **cfg.__dict__)
        else:
            self.cfg = ResNetCfg()

        self._check_cfg()
        self.layers = self._build_network(key)

    def _check_cfg(self):
        if self.cfg.img_size is None:
            raise ValueError("Must specify an image size.")
        if self.cfg.in_channels is None:
            raise ValueError("Must specify a number of input channels for the network.")
        if self.cfg.no_classes is None:
            raise ValueError("Must specify a number of classes over which to classify.")

    def _build_network(self, key):

        keys = jr.split(key, 6)

        # CONV1
        conv1 = eqx.nn.Conv2d(
            key=keys[0],
            in_channels=self.cfg.in_channels,
            out_channels=self.cfg.layer_sizes[0],
            stride=2,
            kernel_size=7,
        )
        bn1 = eqx.nn.BatchNorm(
            input_size=self.cfg.layer_sizes[0], axis_name="batch", mode="batch"
        )

        # CONV2
        maxpool2 = eqx.nn.MaxPool2d(kernel_size=3, stride=1)
        blocks2_cfg = replace(
            ResBlockCfg(),
            kernel_size=3,
            in_channels=self.cfg.layer_sizes[0],
            out_channels=self.cfg.layer_sizes[1],
        )
        layer2 = self._get_res_blocks(key=keys[1], cfg=blocks2_cfg, first_stride=1)
        bn2 = eqx.nn.BatchNorm(
            self.cfg.layer_sizes[1], axis_name="batch", mode="batch"
        )  # should probably move into layer

        # CONV3
        blocks3_config = ResBlockCfg(
            in_channels=self.cfg.layer_sizes[1], out_channels=self.cfg.layer_sizes[2]
        )
        layer3 = self._get_res_blocks(key=keys[2], cfg=blocks3_config)
        bn3 = eqx.nn.BatchNorm(self.cfg.layer_sizes[2], axis_name="batch", mode="batch")

        # CONV4
        blocks4_config = ResBlockCfg(
            in_channels=self.cfg.layer_sizes[2], out_channels=self.cfg.layer_sizes[3]
        )
        layer4 = self._get_res_blocks(key=keys[3], cfg=blocks4_config)
        bn4 = eqx.nn.BatchNorm(self.cfg.layer_sizes[3], axis_name="batch", mode="batch")

        # CONV5
        blocks5_config = ResBlockCfg(
            in_channels=self.cfg.layer_sizes[3], out_channels=self.cfg.layer_sizes[4]
        )
        layer5 = self._get_res_blocks(key=keys[4], cfg=blocks5_config)
        bn5 = eqx.nn.BatchNorm(self.cfg.layer_sizes[4], axis_name="batch", mode="batch")

        # Global Average Pool- Flattens every feature map channel into a
        # 1x1 matrix (number)
        global_average_pool = eqx.nn.AdaptiveAvgPool2d(target_shape=(1, 1))

        # FC layer must map 512 -> class no.
        fc = eqx.nn.Linear(
            self.cfg.layer_sizes[4],
            self.cfg.layer_sizes[5],
            key=keys[6],
        )

        return [
            conv1,
            bn1,
            self.cfg.activation,
            maxpool2,
            layer2,
            bn2,
            self.cfg.activation,
            layer3,
            bn3,
            self.cfg.activation,
            layer4,
            bn4,
            self.cfg.activation,
            layer5,
            bn5,
            self.cfg.activation,
            global_average_pool,
            fc,
        ]

    def __call__(self, x: jax.Array, state) -> jax.Array:
        for layer in self.layers[:-1]:
            if isinstance(layer, eqx.nn.StatefulLayer):
                x, state = layer(x, state)
            else:
                x = layer(x)

        x = x.flatten()
        x = self.layers[-1](x)
        return x, state

    def _get_res_blocks(
        self,
        key,
        cfg: dict | None = None,
        first_stride=2,
        no_blocks=2,
    ) -> eqx.nn.Sequential:
        strides = [first_stride] + [1] * (no_blocks - 1)
        layers = []
        keys = jr.split(key, len(strides))
        for i, s in enumerate(strides):
            block_cfg = replace(
                cfg,
                stride=s,
            )
            block = ResBlock(key=keys[i], cfg=block_cfg)
            layers.append(block)
            cfg = replace(cfg, in_channels=cfg.out_channels)

        return eqx.nn.Sequential(layers)
