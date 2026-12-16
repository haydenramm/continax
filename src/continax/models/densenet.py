"""
Implementation adapted from https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/JAX/tutorial5/Inception_ResNet_DenseNet.html
"""

import equinox as eqx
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

    @eqx.nn.compact
    def __call__(self, x, train=True):
        z = eqx.nn.BatchNorm()(x, use_running_average=not train)
        z = self.act_fn(z)
        z = eqx.nn.Conv(
            self.bn_size * self.growth_rate,
            kernel_size=(1, 1),
            use_bias=False,
        )(z)
        z = eqx.nn.BatchNorm()(z, use_running_average=not train)
        z = self.act_fn(z)
        z = eqx.nn.Conv(
            self.growth_rate,
            kernel_size=(3, 3),
            use_bias=False,
        )(z)
        x_out = jnp.concatenate([x, z], axis=-1)
        return x_out


class DenseBlock(eqx.Module):
    num_layers: int  # Number of dense layers to apply in the block
    bn_size: int  # Bottleneck size to use in the dense layers
    growth_rate: int  # Growth rate to use in the dense layers
    act_fn: callable  # Activation function to use in the dense layers

    @eqx.nn.compact
    def __call__(self, x, train=True):
        for _ in range(self.num_layers):
            x = DenseLayer(
                bn_size=self.bn_size, growth_rate=self.growth_rate, act_fn=self.act_fn
            )(x, train=train)
        return x


class TransitionLayer(eqx.Module):
    c_out: int  # Output feature size
    act_fn: callable  # Activation function

    @eqx.nn.compact
    def __call__(self, x, train=True):
        x = eqx.nn.BatchNorm()(x, use_running_average=not train)
        x = self.act_fn(x)
        x = eqx.nn.Conv(
            self.c_out,
            kernel_size=(1, 1),
            use_bias=False,
        )(x)
        x = eqx.nn.avg_pool(x, (2, 2), strides=(2, 2))
        return x


class DenseNet(eqx.Module):
    num_classes: int
    act_fn: callable = eqx.nn.relu
    num_layers: tuple = (6, 6, 6, 6)
    bn_size: int = 2
    growth_rate: int = 16

    @eqx.nn.compact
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
