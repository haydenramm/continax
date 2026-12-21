"""
Implementation adapted from https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/JAX/tutorial5/Inception_ResNet_DenseNet.html
"""

import equinox as eqx
import jax
import jax.numpy as jnp


class DenseNetCfg(eqx.Module):
    pass


class DenseBlockCfg(eqx.Module):
    pass


class TransitionLayerCfg(eqx.Module):
    pass


class DenseLayer(eqx.Module):
    bn_size: int  # Bottleneck size (factor of growth rate) for the output of the 1x1 convolution
    growth_rate: int  # Number of output channels of the 3x3 convolution
    act_fn: callable  # Activation function

    def __init__(self, name, bases, dict, /, **kwds):
        self.batch_norm = eqx.nn.BatchNorm()
        self.conv1 = eqx.nn.Conv2d(
            in_channels=self.in_chans,
            out_channels=self.bn_size * self.growth_rate,
            kernel_size=(1, 1),
            use_bias=False,
        )
        self.conv2 = eqx.nn.Conv2d(
            in_channels=self.bn_size * self.growth_rate,
            out_channels=self.bn_size * self.growth_rate,
            kernel_size=(3, 3),
            use_bias=False,
        )

    def __call__(self, x):
        z = self.batch_norm(x)
        z = self.act_fn(z)
        z = self.conv1(z)
        z = self.batch_norm(x)
        z = self.act_fn(z)
        z = self.conv2(z)
        x_out = jnp.concatenate([x, z], axis=-1)
        return x_out


class DenseBlock(eqx.Module):
    num_layers: int  # Number of dense layers to apply in the block
    bn_size: int  # Bottleneck size to use in the dense layers
    growth_rate: int  # Growth rate to use in the dense layers
    act_fn: callable  # Activation function to use in the dense layers
    layers: list

    def __init__(self, name, bases, dict, /, **kwds):
        self.layers = [
            DenseLayer(
                bn_size=self.bn_size, growth_rate=self.growth_rate, act_fn=self.act_fn
            )
            for i in self.num_layers
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TransitionLayer(eqx.Module):
    c_out: int  # Output feature size
    act_fn: callable  # Activation function
    layers: list
    batch_norm: eqx.Module
    conv: eqx.Module
    pool: eqx.Module

    def __init__(self, name, bases, dict, /, **kwds):

        self.batch_norm = eqx.nn.BatchNorm()

        self.conv = eqx.nn.Conv(
            out_channels=self.c_out, kernel_size=(1, 1), use_bias=False
        )
        self.pool = eqx.nn.AvgPool2d(kernel_size=(2, 2), stride=(2, 2))

    def __call__(self, x, train=True):
        x = self.batch_norm(x)
        x = self.act_fn(x)
        x = self.conv(x)
        x = self.pool(x)
        return x


class DenseNet(eqx.Module):
    num_classes: int
    act_fn: callable = jax.nn.relu
    num_layers: tuple = (6, 6, 6, 6)
    bn_size: int = 2
    growth_rate: int = 16
    cfg: dict | DenseNetCfg

    def __init__(self, key, cfg):
        self.cfg = cfg

    def __call__(self, x, train=True):
        c_hidden = (
            self.growth_rate * self.bn_size
        )  # The start number of hidden channels

        x = eqx.nn.Conv(c_hidden, kernel_size=(3, 3))(x)

        for block_idx, num_layers in enumerate(self.num_layers):
            x = DenseBlock(
                num_layers=num_layers,
                bn_size=self.bn_size,
                growth_rate=self.growth_rate,
                act_fn=self.act_fn,
            )(x, train=train)
            c_hidden += num_layers * self.growth_rate
            if (
                block_idx < len(self.num_layers) - 1
            ):  # Don't apply transition layer on last block
                x = TransitionLayer(c_out=c_hidden // 2, act_fn=self.act_fn)(
                    x, train=train
                )
                c_hidden //= 2

        x = eqx.nn.BatchNorm()(x, use_running_average=not train)
        x = self.act_fn(x)
        x = x.mean(axis=(1, 2))
        x = eqx.nn.Dense(self.num_classes)(x)
        return x
